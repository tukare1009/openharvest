"""The runs a server reads: found on disk, verified, and held in memory.

``root`` is a folder of run folders as ``python -m openharvest.backtest run
--out`` writes them, or a study folder (its runs are under ``runs/``), or a
folder holding studies. Nothing under it is ever written: replayed accounts
are cached in a separate folder.

A finished run's tables are read once, after every file has been checked
against the hash in its ``COMPLETE.json`` and each table against its
contract, and stay in memory. Markets are rebuilt from the run's spec (a
synthetic market is its own recipe) and shared between runs on the same one.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from ..backtest.market import BacktestError
from ..backtest.panels import Sources
from ..backtest.run import (
    COMPLETE,
    FAILED,
    MANIFEST,
    build_sources,
    inputs_hash,
    load_tables,
    verify,
)
from ..backtest.spec import RunSpec
from . import state
from .errors import ApiError, not_found, not_ready
from .state import Account

PARTIAL = ".partial"


@dataclass(frozen=True)
class Entry:
    """One run folder as found."""

    run_id: str
    folder: Path
    status: str  # done, failed, running or corrupt
    study: str | None
    digest: str  # changes whenever the run's content does
    manifest: dict[str, Any] | None = None
    failure: dict[str, Any] | None = None
    note: str | None = None


def _digest(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) else None


def read_entry(folder: Path, study: str | None) -> Entry | None:
    """What ``folder`` is: a finished run, a failed one, one still working, or not a run."""
    name = folder.name
    if name.endswith(PARTIAL):
        run_id = name[: -len(PARTIAL)]
        failure = _read_json(folder / FAILED)
        if failure is not None:
            return Entry(
                run_id,
                folder,
                "failed",
                study,
                _digest(folder / FAILED),
                failure=failure,
                note=str(failure.get("error", "The run stopped with an error.")),
            )
        return Entry(
            run_id,
            folder,
            "running",
            study,
            f"running-{folder.stat().st_mtime_ns}",
            note="The run has not finished: no COMPLETE.json yet.",
        )
    if not (folder / COMPLETE).is_file():
        return None
    manifest = _read_json(folder / MANIFEST)
    digest = _digest(folder / COMPLETE)
    if manifest is None:
        return Entry(
            name, folder, "corrupt", study, digest, note="manifest.json is missing or unreadable."
        )
    wrong = manifest_problem(manifest)
    if wrong is not None:
        return Entry(name, folder, "corrupt", study, digest, note=f"manifest.json {wrong}.")
    return Entry(name, folder, "done", study, digest, manifest=manifest)


# What the run list and the screens read from a manifest's summary.
SUMMARY_NUMBERS = (
    "days",
    "value",
    "growth",
    "index_growth",
    "tracking_error_realized",
    "losses_recognized",
    "gains_recognized",
    "taxes_paid",
    "open_lots",
    "trades",
)


def manifest_problem(manifest: dict[str, Any]) -> str | None:
    """What is wrong with a finished run's manifest, in a few words; None if it can be used."""
    spec, summary = manifest.get("spec"), manifest.get("summary")
    if not isinstance(spec, dict):
        return "has no spec"
    if not isinstance(summary, dict):
        return "has no summary"
    try:
        RunSpec.from_json(spec)
    except Exception as err:
        return f"has a spec that cannot be read ({type(err).__name__}: {err})"
    for name in ("first_day", "last_day"):
        try:
            date.fromisoformat(summary[name])
        except (KeyError, TypeError, ValueError):
            return f"has no usable {name} in its summary"
    for name in SUMMARY_NUMBERS:
        value = summary.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"has no usable {name} in its summary"
    inputs = manifest.get("inputs")
    if not isinstance(inputs, dict) or not isinstance(inputs.get("hash"), str):
        return "does not record the hash of its inputs"
    for name in ("statuses", "counters", "seconds", "code"):
        if not isinstance(manifest.get(name, {}), dict):
            return f"has a {name} entry of the wrong kind"
    return None


def _stamp(folder: Path) -> tuple[int, ...]:
    """Modification times of the files that say what a run folder is (0 where absent)."""
    out = []
    for name in (COMPLETE, MANIFEST, FAILED):
        try:
            out.append((folder / name).stat().st_mtime_ns)
        except OSError:
            out.append(0)
    if folder.name.endswith(PARTIAL):
        out.append(folder.stat().st_mtime_ns)
    return tuple(out)


def _run_folders(root: Path) -> list[tuple[Path, str | None]]:
    """Every candidate run folder under ``root``, with the study it belongs to."""
    out: list[tuple[Path, str | None]] = []
    if not root.is_dir():
        return out
    if (root / "study.json").is_file() and (root / "runs").is_dir():
        return [(p, root.name) for p in sorted((root / "runs").iterdir()) if p.is_dir()]
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if (child / "study.json").is_file() and (child / "runs").is_dir():
            out += [(p, child.name) for p in sorted((child / "runs").iterdir()) if p.is_dir()]
        else:
            out.append((child, None))
    return out


class Store:
    """Runs under one folder, with their tables, markets and replayed accounts."""

    def __init__(self, root: Path, cache: Path | None = None, *, accounts: int = 24) -> None:
        self.root = root
        self.cache = cache
        self._lock = threading.RLock()
        self._entries: dict[str, Entry] = {}
        self._seen: dict[Path, tuple[tuple[int, ...], Entry | None]] = {}
        self._tables: dict[str, tuple[str, dict[str, pl.DataFrame]]] = {}
        self._sources: OrderedDict[str, Sources] = OrderedDict()
        self._accounts: OrderedDict[tuple[str, str, date], Account] = OrderedDict()
        self._building: dict[tuple[str, str, date | None], threading.Lock] = {}
        self._replayers: OrderedDict[tuple[str, str], state.Replayer] = OrderedDict()
        # Rebuilds under way: run id -> the day asked for, days done, days to do.
        self._progress: dict[str, dict[str, Any]] = {}
        self._max_accounts = accounts
        self.scan()

    # ------------------------------------------------------------------ runs

    def scan(self) -> dict[str, Entry]:
        """Look at the folder again. Cheap: one listing and a small file per run."""
        found: dict[str, Entry] = {}
        seen: dict[Path, tuple[tuple[int, ...], Entry | None]] = {}
        for folder, study in _run_folders(self.root):
            # A folder is read again only when one of the files that decide
            # what it is has changed.
            stamp = _stamp(folder)
            known_folder = self._seen.get(folder)
            if known_folder is not None and known_folder[0] == stamp:
                entry = known_folder[1]
            else:
                entry = read_entry(folder, study)
            seen[folder] = (stamp, entry)
            if entry is None:
                continue
            # A finished run wins over a leftover partial folder of the same id.
            known = found.get(entry.run_id)
            if known is None or entry.status == "done":
                found[entry.run_id] = entry
        with self._lock:
            self._entries = found
            self._seen = seen
        return found

    def entries(self) -> list[Entry]:
        return list(self.scan().values())

    def studies(self) -> list[str]:
        return sorted({e.study for e in self._entries.values() if e.study})

    def version(self) -> str:
        """One value that changes when any run under the folder does."""
        h = hashlib.sha256()
        for e in sorted(self.entries(), key=lambda e: e.run_id):
            h.update(f"{e.run_id}:{e.status}:{e.digest};".encode())
        return h.hexdigest()

    def entry(self, run_id: str) -> Entry:
        entry = self._entries.get(run_id)
        # A run that was known is looked at again each time: it may have been
        # replaced by another run of the same id, or deleted.
        if entry is None or self._seen.get(entry.folder, ((), None))[0] != _stamp(entry.folder):
            entry = self.scan().get(run_id)
        if entry is None:
            raise not_found(
                f"There is no run {run_id} under {self.root}.",
                "List the runs with GET /api/runs, or start the server on the folder that "
                "holds the run.",
            )
        return entry

    def finished(self, run_id: str) -> Entry:
        entry = self.entry(run_id)
        if entry.status == "failed":
            raise not_ready(
                f"Run {run_id} failed and has no results: {entry.note}",
                "Fix the cause, then run it again with python -m openharvest.backtest run.",
            )
        if entry.status == "corrupt":
            raise not_ready(
                f"Run {run_id} cannot be read: {entry.note}",
                "Run it again, or remove its folder.",
            )
        if entry.status != "done":
            raise not_ready(
                f"Run {run_id} has no results to read: {entry.note}",
                "Wait for it to finish, or run it again.",
            )
        return entry

    def study_folder(self, name: str) -> Path:
        for folder in (self.root, self.root / name):
            if folder.name == name and (folder / "study.json").is_file():
                return folder
        raise not_found(f"There is no study {name} under {self.root}.", "See GET /api/runs.")

    # ---------------------------------------------------------------- tables

    def tables(self, run_id: str) -> dict[str, pl.DataFrame]:
        entry = self.finished(run_id)
        with self._lock:
            held = self._tables.get(run_id)
            if held is not None and held[0] == entry.digest:
                return held[1]
        try:
            tables = load_tables(entry.folder)
        except BacktestError as err:
            raise ApiError(
                409,
                "run_damaged",
                f"Run {run_id} cannot be read: {err}",
                "Check it with python -m openharvest.backtest check <folder>, then run it again.",
            ) from err
        with self._lock:
            self._tables[run_id] = (entry.digest, tables)
        return tables

    def verify(self, run_id: str) -> str | None:
        return verify(self.finished(run_id).folder)

    # --------------------------------------------------------------- markets

    def spec(self, run_id: str) -> RunSpec:
        manifest = self.finished(run_id).manifest
        assert manifest is not None
        return RunSpec.from_json(manifest["spec"])

    def sources(self, run_id: str) -> Sources:
        """The market, index and risk model the run read, checked to be the same inputs."""
        entry = self.finished(run_id)
        assert entry.manifest is not None
        spec = self.spec(run_id)
        key = json.dumps(spec.market.to_json(), sort_keys=True)
        with self._lock:
            sources = self._sources.get(key)
            if sources is not None:
                self._sources.move_to_end(key)
        if sources is None:
            try:
                sources = build_sources(spec.market)
            except Exception as err:
                raise ApiError(
                    409,
                    "inputs_unavailable",
                    f"The market run {run_id} read cannot be rebuilt: {type(err).__name__}: {err}",
                    "Make the run's inputs available where its spec says, or run it again here.",
                ) from err
            with self._lock:
                self._sources[key] = sources
                while len(self._sources) > 3:
                    self._sources.popitem(last=False)
        recorded = entry.manifest.get("inputs", {}).get("hash")
        if recorded != inputs_hash(sources, spec):
            raise ApiError(
                409,
                "inputs_changed",
                f"The inputs of run {run_id} are not the ones it was run on.",
                "Run it again on the current inputs; the read endpoints still serve its tables.",
            )
        return sources

    # -------------------------------------------------------------- accounts

    def account(self, run_id: str, on: date | None = None) -> Account:
        """The account after ``on`` (the run's last day when None). Built once, then held."""
        entry = self.finished(run_id)
        assert entry.manifest is not None
        tables = self.tables(run_id)
        resolved = on if on is not None else tables["daily"]["date"][-1]
        key = (run_id, entry.digest, resolved)
        with self._lock:
            account = self._accounts.get(key)
            if account is not None:
                self._accounts.move_to_end(key)
                return account
            gate = self._building.setdefault(key, threading.Lock())
        with gate:
            with self._lock:
                account = self._accounts.get(key)
            if account is None:
                replayer = self._replayer(run_id, entry.digest)
                inputs = str(entry.manifest["inputs"]["hash"])
                digest = entry.digest

                def cache_key(day: date) -> dict[str, str]:
                    return state.cache_key(run_id, digest, inputs, day)

                def progress(done: int, total: int) -> None:
                    self._progress[run_id] = {
                        "run_id": run_id,
                        "day": resolved.isoformat(),
                        "done": done,
                        "total": total,
                    }

                try:
                    account = state.build(
                        replayer, tables["daily"], on, cache_key, self.cache, progress
                    )
                finally:
                    self._progress.pop(run_id, None)
                with self._lock:
                    self._accounts[key] = account
                    while len(self._accounts) > self._max_accounts:
                        self._accounts.popitem(last=False)
        return account

    def _replayer(self, run_id: str, digest: str) -> state.Replayer:
        with self._lock:
            held = self._replayers.get((run_id, digest))
            if held is not None:
                self._replayers.move_to_end((run_id, digest))
                return held
        made = state.Replayer(self.spec(run_id), self.sources(run_id), run_id)
        with self._lock:
            held = self._replayers.setdefault((run_id, digest), made)
            while len(self._replayers) > 4:
                self._replayers.popitem(last=False)
        return held

    def progress(self) -> list[dict[str, Any]]:
        """Account rebuilds under way, for a client that wants to say how far one is."""
        return list(self._progress.values())

    @property
    def accounts_in_memory(self) -> int:
        return len(self._accounts)
