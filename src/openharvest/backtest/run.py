"""Run one backtest from a spec and write it where a partial run cannot pass for a finished one.

A run lives in ``<out>/<run_id>.partial/`` while it works (its checkpoint is
there) and is renamed to ``<out>/<run_id>/`` only after every table has been
validated and written and ``COMPLETE.json`` lists the hash of each file. A
folder without a ``COMPLETE.json`` that matches its files is not a finished
run, whatever else is in it.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from ..data.atomic import write_json
from ..data.store import write_parquet
from ..schemas import RUN
from . import panels, proc, strategies, synth
from .engine import Engine, Result
from .market import BacktestError
from .panels import Sources
from .spec import MarketSpec, RunSpec
from .tables import RUN_TABLES

COMPLETE = "COMPLETE.json"
MANIFEST = "manifest.json"
CHECKPOINT = "checkpoint.pkl"
FAILED = "FAILED.json"
# Counters that are not a rule being applied to something unusual.
_ROUTINE = ("actions_applied", "decisions")


def data_version(market: MarketSpec) -> str | None:
    """What names the data behind a ``store`` or ``real`` market as it is now."""
    if market.kind == "store":
        if not market.path:
            raise ValueError("a store market needs a path")
        return panels.version(Path(market.path))
    if market.kind == "real":
        from . import real

        return real.data_version(market)
    return None


def pin(spec: RunSpec, known: dict[str, str | None] | None = None) -> RunSpec:
    """``spec`` with the version of its data filled in, so that it is part of the run id.

    A synthetic market is its own recipe and has no version. A spec that
    already names a version is checked against the data as it is now: a run
    never reads data other than what its id says. ``known`` caches the answer
    per market across the runs of a study.
    """
    market = spec.market
    if market.kind == "synthetic":
        return spec
    key = replace(market, version=None).to_json().__repr__()
    if known is not None and key in known:
        current = known[key]
    else:
        current = data_version(market)
        if known is not None:
            known[key] = current
    if market.version is None:
        return replace(spec, market=replace(market, version=current))
    if market.version != current:
        raise BacktestError(
            f"the spec is pinned to data version {market.version}, the data is now {current}"
        )
    return spec


def inputs_hash(sources: Sources, spec: RunSpec) -> str:
    """One hash of everything a run's tables depend on: each input's fingerprint and
    the whole spec."""
    body = {**sources.inputs, "params": spec.canonical()}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def build_sources(market: MarketSpec) -> Sources:
    """The market, index and risk source a spec names."""
    if market.kind == "synthetic":
        made = synth.make(market.synth)
        return Sources(
            made.panel,
            made.index,
            made.risk,
            panels.describe(made.panel, made.index, "synthetic"),
        )
    if market.kind == "store":
        if not market.path:
            raise ValueError("a store market needs a path")
        found = panels.load(Path(market.path))
    else:
        from . import real

        found = real.sources(market)
    if market.version is not None and found.info.get("version") != market.version:
        raise BacktestError(
            f"the spec is pinned to data version {market.version}, the data read is "
            f"{found.info.get('version')}"
        )
    return found


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(folder: Path) -> str | None:
    """Why ``folder`` is not a finished run, or None if it is one.

    Every file ``COMPLETE.json`` lists must be there with the hash it had when
    the run finished.
    """
    try:
        listed = json.loads((folder / COMPLETE).read_text(encoding="utf-8"))["files"]
    except (OSError, ValueError, KeyError, TypeError):
        return f"no readable {COMPLETE}"
    if not isinstance(listed, dict) or not listed:
        return f"{COMPLETE} lists no files"
    for name, digest in listed.items():
        path = folder / name
        if not path.is_file():
            return f"{name} is missing"
        if _sha256(path) != digest:
            return f"{name} does not match its recorded hash"
    return None


def _replace_folder(source: Path, target: Path) -> None:
    """Rename a folder into place. Windows can hold a handle open for a moment."""
    for attempt in range(20):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05 * (attempt + 1))


def _remove(folder: Path) -> None:
    for attempt in range(20):
        try:
            shutil.rmtree(folder)
            return
        except FileNotFoundError:
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05 * (attempt + 1))


@dataclass(frozen=True)
class Outcome:
    """What :func:`execute` did with a run."""

    run_id: str
    folder: Path
    state: str  # "ran", "resumed" or "kept" (already finished, left alone)
    manifest: dict[str, Any]
    result: Result | None  # None when the finished run was kept
    redone: str | None = None  # why a run that looked finished was done again


def read_manifest(folder: Path) -> dict[str, Any]:
    out: dict[str, Any] = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    return out


def load_tables(folder: Path) -> dict[str, pl.DataFrame]:
    """A finished run's tables, each validated against its contract."""
    reason = verify(folder)
    if reason:
        raise BacktestError(f"{folder} is not a finished run: {reason}")
    return {t.name: t.validate(pl.read_parquet(folder / f"{t.name}.parquet")) for t in RUN_TABLES}


def execute(
    spec: RunSpec,
    out: Path,
    *,
    sources: Sources | None = None,
    code: dict[str, Any] | None = None,
    progress: Callable[[int, int], None] | None = None,
    fresh: bool = False,
) -> Outcome:
    """Run ``spec`` into ``out`` unless it is already finished there.

    A finished run is kept, and returned as it is, only if its files match
    the hashes in its ``COMPLETE.json`` **and** the inputs hash in its
    manifest is the one the inputs give now. Otherwise it is removed and done
    again, and the outcome says why (``redone``). A partial run is resumed
    from its checkpoint when the checkpoint passes its checksum and was
    written for the same inputs, settings and code (``fresh`` ignores it); a
    checkpoint that is not used is reported in the manifest and counted as a
    warning. If the run fails, ``FAILED.json`` in the partial folder says why
    and the exception is raised again.
    """
    spec = pin(spec)
    run_id = spec.run_id()
    final = out / run_id
    partial = out / f"{run_id}.partial"
    clock = time.perf_counter()
    redone: str | None = None
    if final.exists():
        redone = verify(final) if not fresh else "asked to run afresh"
        if redone is None:
            sources = sources if sources is not None else build_sources(spec.market)
            kept = read_manifest(final)
            if kept.get("inputs", {}).get("hash") == inputs_hash(sources, spec):
                return Outcome(run_id, final, "kept", kept, None)
            redone = "its inputs are not the ones it was run on"
        _remove(final)
    if fresh:
        _remove(partial)
    partial.mkdir(parents=True, exist_ok=True)
    (partial / FAILED).unlink(missing_ok=True)

    started = datetime.now(UTC)
    code = code if code is not None else proc.code_version()
    try:
        sources = sources if sources is not None else build_sources(spec.market)
        built = time.perf_counter() - clock
        optimizer = strategies.make(
            spec.strategy, tax=spec.tax, cost_rate=spec.run.cost_rate, min_trade=spec.run.min_trade
        )
        engine = Engine(
            sources.market,
            sources.index,
            sources.risk,
            optimizer,
            spec.tax,
            spec.run,
            run_id=run_id,
            identity={
                "inputs": inputs_hash(sources, spec),
                "strategy": spec.strategy.to_json(),
                "code": code,
            },
        )
        result = engine.run(checkpoint=partial / CHECKPOINT, progress=progress)
        optimizer = engine.optimizer  # a resumed run carries the checkpoint's
    except BaseException as err:
        write_json(
            partial / FAILED,
            {
                "run_id": run_id,
                "error": f"{type(err).__name__}: {err}",
                "traceback": traceback.format_exc(),
                "at": datetime.now(UTC).isoformat(),
            },
        )
        raise

    inputs = sources.inputs
    hashed = inputs_hash(sources, spec)
    finished = datetime.now(UTC)
    unusual = sum(v for k, v in result.counters.items() if k not in _ROUTINE)
    unusual += result.checkpoint_note is not None
    statuses = result.statuses
    run_row = RUN.conform(
        pl.DataFrame(
            {
                "run_id": [run_id],
                "kind": ["backtest"],
                "started": [started],
                "finished": [finished],
                "status": ["done"],
                "git_sha": [str(code.get("git_sha", "unknown"))],
                "params": [spec.canonical()],
                "inputs_hash": [hashed],
                "warnings": [unusual + statuses.get("relaxed", 0)],
                "fallbacks": [statuses.get("fallback", 0) + statuses.get("hold", 0)],
            },
            schema_overrides={"warnings": pl.Int32, "fallbacks": pl.Int32},
        )
    )
    tables = {"run": run_row, **result.tables}
    write_clock = time.perf_counter()
    files: dict[str, str] = {}
    rows: dict[str, int] = {}
    for table in RUN_TABLES:
        frame = table.validate(tables[table.name])
        path = partial / f"{table.name}.parquet"
        write_parquet(path, frame)
        files[path.name] = _sha256(path)
        rows[table.name] = len(frame)
    counters = getattr(optimizer, "counters", None)
    seconds = dict(result.seconds)
    seconds["sources"] = round(built, 4)
    seconds["write"] = round(time.perf_counter() - write_clock, 4)
    seconds["total"] = round(time.perf_counter() - clock, 4)
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "kind": "backtest",
        "status": "done",
        "started": started.isoformat(),
        "finished": finished.isoformat(),
        "code": code,
        "spec": spec.to_json(),
        "seed": spec.market.synth.seed if spec.market.kind == "synthetic" else None,
        "inputs": {**inputs, "hash": hashed},
        "sources": sources.info,
        "versions": proc.versions(),
        "threads": proc.threads_in_force(),
        "statuses": statuses,
        "reasons": result.reasons,
        "counters": result.counters,
        # Every flagged distribution met on a held security or an index member.
        "flagged": result.flagged,
        # Stock mergers a holder was cashed out of because the acquirer has no
        # price in the store (a taxable event the real deal may not have
        # been), and suspect closes of a held security or an index member
        # (mark carried, no trading that day).
        "mergers_cashed_out": result.cashed_out,
        "suspect_prices": result.suspect_prices,
        # Vendor price factors applied to a held position's share count (under
        # 1, or with no last close). Each needs reading: see docs/backtest.md.
        "factors_restated": result.factors_restated,
        # What the numbers may be used for. None for a synthetic market (its
        # own label is the market kind); for a real market on a store that is
        # not known to be complete, the sentence a reader must see first.
        "evidence_caveat": sources.info.get("evidence_caveat"),
        "checkpoint_not_used": result.checkpoint_note,
        "redone": redone,
        "optimizer": {
            "calls": counters.calls,
            "solves": counters.solves,
            "retries": counters.retries,
            "seconds": round(counters.seconds, 4),
        }
        if counters is not None
        else None,
        "seconds": seconds,
        "peak_rss_mb": round(proc.peak_rss_mb(), 1),
        "resumed_at": [sources.market.dates[d].isoformat() for d in result.resumed_at],
        "rows": rows,
        "summary": result.summary,
    }
    write_json(partial / MANIFEST, manifest)
    files[MANIFEST] = _sha256(partial / MANIFEST)
    (partial / CHECKPOINT).unlink(missing_ok=True)
    write_json(partial / COMPLETE, {"run_id": run_id, "files": files})
    _replace_folder(partial, final)
    state = "resumed" if result.resumed_at else "ran"
    return Outcome(run_id, final, state, manifest, result, redone)
