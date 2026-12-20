"""Fan a study's runs across processes; resume, survive failures, collect.

Layout of a study folder::

    study.json        the study spec; a folder holds one study
    panels/<id>/      each market, index and risk model, written once, memory-mapped by workers
    runs/<run_id>/    a finished run (see ``backtest.run``); ``<run_id>.partial/`` while it works
    attempts.jsonl    one line per start, finish, failure or death of a run
    tables/           every run table collected across runs, and ``runs.parquet``
    manifest.json     the study manifest

One command starts or resumes: a finished run that verifies is never run
again; one that fails verification is removed and redone; an unfinished one
picks up from its checkpoint. A run that raises is recorded and the study
goes on. A worker that dies takes only its own run with it: the run is tried
again, up to ``max_attempts`` times, in a new worker.

Windows starts processes by spawning, so a worker pays for its imports once
(measured and recorded in the manifest as ``startup_seconds``) and is then
reused for run after run. Each worker has its own pipe to the parent, so a
worker killed in the middle of a message cannot block the others.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import multiprocessing as mp
import os
import socket
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from multiprocessing.connection import wait
from pathlib import Path
from typing import Any

import polars as pl

from ..backtest import panels, proc
from ..backtest.market import BacktestError
from ..backtest.run import (
    FAILED,
    build_sources,
    execute,
    pin,
    read_manifest,
    verify,
)
from ..backtest.spec import MarketSpec, RunSpec
from ..backtest.tables import RUN_TABLES
from ..data.atomic import write_json
from .grid import StudySpec

FAULT_ENV = "OPENHARVEST_FAULT"
LOCK = "study.lock"
INCOMPLETE = "INCOMPLETE.json"
# States a run of a study can be in; only ``finished`` runs are collected.
STATES = ("finished", "corrupt", "stale", "failed", "partial", "pending")


class StudyError(RuntimeError):
    pass


@contextlib.contextmanager
def study_lock(folder: Path, log: Callable[[str], None] = print) -> Iterator[bool]:
    """Hold ``folder`` for one study run. Yields whether a stale lock was cleared.

    The lock is a file naming the process that holds it. A second run fails
    at once; a lock left by a process that no longer exists (on this machine)
    is cleared and reported.
    """
    path = folder / LOCK
    cleared = False
    for _ in range(2):
        try:
            handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                held = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                held = {}
            pid, host = int(held.get("pid", 0) or 0), held.get("host")
            if host == socket.gethostname() and not proc.pid_alive(pid):
                log(f"cleared a stale lock left by process {pid} (started {held.get('at')})")
                path.unlink(missing_ok=True)
                cleared = True
                continue
            raise StudyError(
                f"another study run is working in {folder}: process {pid} on {host}, "
                f"started {held.get('at')}. If it is gone, delete {path}."
            ) from None
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            json.dump({"pid": os.getpid(), "host": socket.gethostname(), "at": _now()}, out)
        break
    try:
        yield cleared
    finally:
        path.unlink(missing_ok=True)


def market_id(market: MarketSpec) -> str:
    text = json.dumps(market.to_json(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _log_attempt(folder: Path, **record: Any) -> None:
    with open(folder / "attempts.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"at": _now(), **record}, sort_keys=True) + "\n")


def attempts(folder: Path) -> list[dict[str, Any]]:
    path = folder / "attempts.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        with contextlib.suppress(ValueError):  # a line cut short by a kill
            out.append(json.loads(line))
    return out


def _fault_hook(run_id: str) -> Callable[[int, int], None] | None:
    """Fault injection for tests: die hard part-way through one run, once.

    ``OPENHARVEST_FAULT=<run_id>:<day index>:<marker path>`` makes the process
    running that run exit without any clean-up when it reaches that day,
    unless the marker file exists; the marker is created first, so the next
    attempt goes through. With ``always`` for the marker, every attempt dies.
    """
    raw = os.environ.get(FAULT_ENV, "")
    target, _, rest = raw.partition(":")
    if target != run_id:
        return None
    day_text, _, marker = rest.partition(":")
    at = int(day_text)

    def hook(day: int, last: int) -> None:
        if day < at:
            return
        if marker != "always":
            if Path(marker).exists():
                return
            Path(marker).write_text("killed once", encoding="utf-8")
        os._exit(77)

    return hook


def _run_one(
    spec_json: dict[str, Any],
    store: str | None,
    out: str,
    code: dict[str, Any],
    cache: dict[str, panels.Sources],
) -> dict[str, Any]:
    """Run one spec to completion in this process and describe what happened."""
    spec = RunSpec.from_json(spec_json)
    started = time.perf_counter()
    if store is None:
        sources = build_sources(spec.market)
    else:
        sources = cache.get(store) or panels.load(Path(store))
        cache[store] = sources
    outcome = execute(
        spec, Path(out), sources=sources, code=code, progress=_fault_hook(spec.run_id())
    )
    return {
        "run_id": outcome.run_id,
        "state": outcome.state,
        "redone": outcome.redone,
        "checkpoint_not_used": outcome.manifest.get("checkpoint_not_used"),
        "seconds": round(time.perf_counter() - started, 3),
        "peak_rss_mb": round(proc.peak_rss_mb(), 1),
        "peak_private_mb": round(proc.peak_private_mb(), 1),
    }


def _exit_with_parent() -> None:
    """Leave when the parent is gone, however it went, so no worker is orphaned."""
    parent = mp.parent_process()
    if parent is None:
        return

    def watch() -> None:
        parent.join()
        os._exit(70)

    threading.Thread(target=watch, name="parent-watch", daemon=True).start()


def _worker(conn: Any, out: str, code: dict[str, Any]) -> None:
    """A worker process: say when ready, then run what the parent sends until told to stop."""
    _exit_with_parent()
    conn.send(
        ("ready", {"pid": os.getpid(), "at": time.time(), "threads": proc.threads_in_force()})
    )
    cache: dict[str, panels.Sources] = {}
    while True:
        try:
            task = conn.recv()
        except (EOFError, OSError):
            return
        if task is None:
            return
        spec_json, store = task
        try:
            conn.send(("done", _run_one(spec_json, store, out, code, cache)))
        except Exception as err:  # the study goes on; the run is recorded as failed
            conn.send(
                (
                    "failed",
                    {
                        "run_id": RunSpec.from_json(spec_json).run_id(),
                        "error": f"{type(err).__name__}: {err}",
                        "traceback": traceback.format_exc(),
                    },
                )
            )


@dataclass
class _Worker:
    process: mp.process.BaseProcess
    conn: Any  # this end of the worker's pipe
    spawned: float
    ready: bool = False
    task: tuple[RunSpec, str | None] | None = None
    since: float = 0.0


@dataclass
class Progress:
    """Counts for one invocation of :func:`run_study`."""

    total: int = 0
    kept: int = 0  # finished before this invocation and left alone
    ran: int = 0
    resumed: int = 0  # finished from a checkpoint
    failed: int = 0
    redone_corrupt: int = 0  # looked finished, failed verification, removed and run again
    redone_stale: int = 0  # finished on other inputs than the present ones; run again
    checkpoints_discarded: int = 0  # a checkpoint was there and was not used
    threads: list[dict[str, Any]] = field(default_factory=list)  # as workers report
    worker_deaths: int = 0
    failures: list[dict[str, Any]] = field(default_factory=list)
    startup_seconds: list[float] = field(default_factory=list)
    run_seconds: list[float] = field(default_factory=list)
    worker_peak_rss_mb: dict[int, float] = field(default_factory=dict)
    worker_peak_private_mb: dict[int, float] = field(default_factory=dict)


def _weight(spec: RunSpec) -> tuple[int, int]:
    """Longest first: optimizer runs, then by how many days they cover."""
    span = spec.market.synth.n_days if spec.market.kind == "synthetic" else 0
    if spec.run.start is not None and spec.market.kind == "synthetic":
        span -= max((spec.run.start - spec.market.synth.start).days * 5 // 7, 0)
    return (1 if spec.strategy.name == "tax_aware" else 0, span)


def prepare(spec: StudySpec, folder: Path) -> None:
    """Create the study folder, or check that it holds this study."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "study.json"
    if path.exists():
        held = json.loads(path.read_text(encoding="utf-8"))
        if StudySpec.from_json(held).study_id() != spec.study_id():
            raise StudyError(f"{folder} holds another study ({held.get('name')!r})")
    else:
        write_json(path, spec.to_json())
    (folder / "runs").mkdir(exist_ok=True)


def load_spec(folder: Path) -> StudySpec:
    path = folder / "study.json"
    if not path.exists():
        raise StudyError(f"{folder} holds no study")
    return StudySpec.from_json(json.loads(path.read_text(encoding="utf-8")))


def build_panels(
    runs: Sequence[RunSpec], folder: Path, log: Callable[[str], None]
) -> tuple[dict[str, str | None], dict[str, Any]]:
    """Write each distinct market once. Returns the store of each market id, and timings."""
    stores: dict[str, str | None] = {}
    seconds = 0.0
    built = 0
    for spec in runs:
        mid = market_id(spec.market)
        if mid in stores:
            continue
        if spec.market.kind == "store":
            stores[mid] = spec.market.path
            continue
        store = folder / "panels" / mid
        if not (store / "meta.json").exists():
            started = time.perf_counter()
            sources = build_sources(spec.market)
            panels.save(store, sources.market, sources.index, sources.risk)
            seconds += time.perf_counter() - started
            built += 1
        stores[mid] = str(store)
    if built:
        log(f"wrote {built} market panels in {seconds:.1f} s")
    size = sum(panels.size_mb(Path(s)) for s in stores.values() if s)
    return stores, {
        "markets": len(stores),
        "built": built,
        "seconds": round(seconds, 2),
        "mb": size,
    }


def pinned_runs(spec: StudySpec) -> list[RunSpec]:
    """Every run of the study with the version of its data in its id."""
    known: dict[str, str | None] = {}
    return [pin(run, known) for run in spec.runs()]


def run_study(
    spec: StudySpec,
    folder: Path,
    *,
    workers: int | None = None,
    threads: int = 1,
    max_attempts: int = 2,
    run_timeout: float | None = None,
    limit: int | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Start or resume ``spec`` in ``folder``; returns the study manifest.

    ``workers``: processes to use; None for one per physical core (a second
    thread on a core added little when measured; ``docs/backtest.md``); 0 to
    run every run in this process, one after another. ``threads``: threads
    each worker's numerical libraries may use; set explicitly in every worker.
    With ``workers=0`` this process's own settings are whatever it started
    with; they are recorded, and reported if they are not ``threads``.
    ``limit`` stops after that many runs have been started in this invocation
    (the rest stay pending).
    """
    started_at, clock = _now(), time.perf_counter()
    prepare(spec, folder)
    with study_lock(folder, log) as stale_lock:
        return _run_locked(
            spec, folder, workers, threads, max_attempts, run_timeout, limit, log,
            started_at, clock, stale_lock,
        )  # fmt: skip


def _run_locked(
    spec: StudySpec,
    folder: Path,
    workers: int | None,
    threads: int,
    max_attempts: int,
    run_timeout: float | None,
    limit: int | None,
    log: Callable[[str], None],
    started_at: str,
    clock: float,
    stale_lock: bool,
) -> dict[str, Any]:
    out = folder / "runs"
    runs = pinned_runs(spec)
    progress = Progress(total=len(runs))
    code = proc.code_version()
    stores, panel_info = build_panels(runs, folder, log)
    states = classify(folder, runs, stores)
    todo: list[RunSpec] = []
    for run in runs:
        run_id = run.run_id()
        state, reason = states[run_id]
        if state == "finished":
            progress.kept += 1
            continue
        if state in ("corrupt", "stale"):
            log(f"{run_id}: looked finished but {reason}; running it again")
            _log_attempt(folder, run_id=run_id, event=state, error=reason)
            if state == "corrupt":
                progress.redone_corrupt += 1
            else:
                progress.redone_stale += 1
        todo.append(run)
    todo.sort(key=_weight, reverse=True)
    if limit is not None:
        todo = todo[:limit]
    queue = deque((run, stores[market_id(run.market)]) for run in todo)
    tried: dict[str, int] = {}
    if workers is None:
        workers = proc.physical_cores()
    workers = min(workers, len(queue))
    log(f"{spec.name}: {len(runs)} runs, {progress.kept} already finished, {len(queue)} to do")

    def finished(info: dict[str, Any]) -> None:
        if info["state"] == "resumed":
            progress.resumed += 1
        elif info["state"] == "ran":
            progress.ran += 1
        else:
            progress.kept += 1
        if info.get("checkpoint_not_used"):
            progress.checkpoints_discarded += 1
            log(f"{info['run_id']}: its checkpoint was not used: {info['checkpoint_not_used']}")
        progress.run_seconds.append(info["seconds"])
        _log_attempt(folder, event="done", **info)

    def failed(run_id: str, error: str, trace: str) -> None:
        progress.failed += 1
        progress.failures.append({"run_id": run_id, "error": error})
        _log_attempt(folder, run_id=run_id, event="failed", error=error, traceback=trace)
        log(f"{run_id}: failed: {error}")

    if workers == 0:
        progress.threads = [proc.threads_in_force()]
        if queue and not proc.capped(threads):
            log(
                f"this process was not started with {threads} thread(s) per library "
                f"({progress.threads[0]}); the runs use what it has"
            )
        cache: dict[str, panels.Sources] = {}
        for run, store in queue:
            _log_attempt(folder, run_id=run.run_id(), event="start", attempt=1, worker=0)
            try:
                finished(_run_one(run.to_json(), store, str(out), code, cache))
            except Exception as err:
                failed(run.run_id(), f"{type(err).__name__}: {err}", traceback.format_exc())
    elif queue:
        _pool(
            folder,
            out,
            code,
            queue,
            tried,
            workers,
            threads,
            max_attempts,
            run_timeout,
            progress,
            log,
            finished,
            failed,
        )

    counts = collect(folder, allow_partial=True)
    left = status(folder)["counts"]
    manifest: dict[str, Any] = {
        "study": spec.name,
        "study_id": spec.study_id(),
        "started": started_at,
        "finished": _now(),
        "seconds": round(time.perf_counter() - clock, 2),
        "code": code,
        "versions": proc.versions(),
        "workers": workers,
        "threads_per_worker": threads,
        "threads_in_force": progress.threads[:1],
        "cores": {"physical": proc.physical_cores(), "logical": os.cpu_count()},
        "complete": left["finished"] == progress.total,
        "runs": {
            "total": progress.total,
            **left,
            "kept": progress.kept,
            "ran": progress.ran,
            "resumed": progress.resumed,
            "failed_now": progress.failed,
            "redone_corrupt": progress.redone_corrupt,
            "redone_stale": progress.redone_stale,
            "checkpoints_discarded": progress.checkpoints_discarded,
            "worker_deaths": progress.worker_deaths,
            "stale_lock_cleared": stale_lock,
        },
        "failures": progress.failures,
        "panels": panel_info,
        "startup_seconds": [round(s, 2) for s in progress.startup_seconds],
        "run_seconds": {
            "sum": round(sum(progress.run_seconds), 1),
            "max": round(max(progress.run_seconds, default=0.0), 1),
        },
        "memory_mb": {
            "worker_peak_rss_max": max(progress.worker_peak_rss_mb.values(), default=0.0),
            "worker_peak_rss_sum": round(sum(progress.worker_peak_rss_mb.values()), 1),
            "worker_peak_private_sum": round(sum(progress.worker_peak_private_mb.values()), 1),
            "parent_peak_rss": round(proc.peak_rss_mb(), 1),
        },
        "collected": counts,
    }
    write_json(folder / "manifest.json", manifest)
    log(
        f"{spec.name}: {left['finished']} of {progress.total} finished "
        f"({progress.ran} ran, {progress.resumed} resumed, {progress.kept} kept, "
        f"{progress.failed} failed) in {manifest['seconds']:.1f} s"
    )
    return manifest


def _pool(
    folder: Path,
    out: Path,
    code: dict[str, Any],
    queue: deque[tuple[RunSpec, str | None]],
    tried: dict[str, int],
    n_workers: int,
    threads: int,
    max_attempts: int,
    run_timeout: float | None,
    progress: Progress,
    log: Callable[[str], None],
    finished: Callable[[dict[str, Any]], None],
    failed: Callable[[str, str, str], None],
) -> None:
    ctx = mp.get_context("spawn")
    pool: dict[int, _Worker] = {}
    next_id = 0

    def spawn() -> None:
        nonlocal next_id
        parent, child = ctx.Pipe(duplex=True)
        with proc.thread_cap(threads):
            process = ctx.Process(target=_worker, args=(child, str(out), code), daemon=True)
            process.start()
        child.close()
        pool[next_id] = _Worker(process, parent, time.time())
        next_id += 1

    def record(pid: int | None, info: dict[str, Any]) -> None:
        if pid is not None:
            progress.worker_peak_rss_mb[pid] = info["peak_rss_mb"]
            progress.worker_peak_private_mb[pid] = info["peak_private_mb"]

    def lost(wid: int, why: str) -> None:
        """A worker is gone. Its run goes back in the queue, or is given up."""
        worker = pool.pop(wid)
        with contextlib.suppress(OSError):
            worker.conn.close()
        if worker.process.is_alive():
            worker.process.kill()
        worker.process.join(timeout=10)
        progress.worker_deaths += 1
        if worker.task is None:
            return
        run, store = worker.task
        run_id = run.run_id()
        _log_attempt(folder, run_id=run_id, event="died", error=why, attempt=tried[run_id])
        if tried[run_id] < max_attempts:
            log(f"{run_id}: its worker died ({why}); trying again")
            queue.appendleft((run, store))
        else:
            failed(run_id, f"its worker died ({why})", "")

    try:
        while queue or any(w.task is not None for w in pool.values()):
            idle = [w for w in pool.values() if w.ready and w.task is None]
            starting = sum(1 for w in pool.values() if not w.ready)
            while len(pool) < n_workers and len(queue) > len(idle) + starting:
                spawn()
                starting += 1
            for wid, worker in list(pool.items()):
                if not (worker.ready and worker.task is None and queue):
                    continue
                run, store = queue.popleft()
                run_id = run.run_id()
                tried[run_id] = tried.get(run_id, 0) + 1
                try:
                    worker.conn.send((run.to_json(), store))
                except OSError:
                    worker.task = (run, store)
                    lost(wid, "its pipe closed")
                    continue
                worker.task, worker.since = (run, store), time.perf_counter()
                _log_attempt(
                    folder,
                    run_id=run_id,
                    event="start",
                    attempt=tried[run_id],
                    worker=wid,
                    pid=worker.process.pid,
                )
            by_conn = {w.conn: wid for wid, w in pool.items()}
            for conn in wait(list(by_conn), timeout=1.0):
                wid = by_conn[conn]
                worker = pool[wid]
                try:
                    kind, info = worker.conn.recv()
                except (EOFError, OSError):
                    worker.process.join(timeout=10)  # the pipe closes before the exit shows
                    lost(wid, f"exit code {worker.process.exitcode}")
                    continue
                if kind == "ready":
                    worker.ready = True
                    progress.threads.append(info["threads"])
                    progress.startup_seconds.append(info["at"] - worker.spawned)
                    continue
                worker.task = None
                if kind == "done":
                    record(worker.process.pid, info)
                    finished(info)
                else:
                    failed(info["run_id"], info["error"], info["traceback"])
            for wid, worker in list(pool.items()):
                if worker.task is None or run_timeout is None:
                    continue
                if time.perf_counter() - worker.since > run_timeout:
                    lost(wid, f"timed out after {run_timeout:.0f} s")
    finally:
        for worker in pool.values():
            with contextlib.suppress(OSError):
                worker.conn.send(None)
        for worker in pool.values():
            worker.process.join(timeout=10)
            if worker.process.is_alive():
                worker.process.kill()
            with contextlib.suppress(OSError):
                worker.conn.close()


# --------------------------------------------------------------------- reporting


def classify(
    folder: Path,
    runs: Sequence[RunSpec],
    stores: dict[str, str | None] | None = None,
    *,
    check: bool = True,
) -> dict[str, tuple[str, str]]:
    """The state of every run and, where it is not plainly finished or pending, why.

    One rule for ``run``, ``status`` and ``collect``. A run is ``finished``
    only if its folder is there, every file matches the hash in its
    ``COMPLETE.json`` (skipped with ``check=False``), and the inputs hash in
    its manifest is the one its panel store and spec give now. ``corrupt``: a
    file is missing or changed. ``stale``: it was run on other inputs, or
    the panel store it should be compared with is not there.
    """
    out = folder / "runs"
    last: dict[str, dict[str, Any]] = {}
    for record in attempts(folder):
        if "run_id" in record:
            last[record["run_id"]] = record
    expected: dict[str, dict[str, str] | str] = {}
    states: dict[str, tuple[str, str]] = {}
    for run in runs:
        run_id = run.run_id()
        final, partial = out / run_id, out / f"{run_id}.partial"
        if final.exists():
            bad = verify(final) if check else None
            if bad:
                states[run_id] = ("corrupt", bad)
                continue
            mid = market_id(run.market)
            if mid not in expected:
                store = (stores or {}).get(mid) or (
                    run.market.path if run.market.kind == "store" else str(folder / "panels" / mid)
                )
                try:
                    expected[mid] = panels.inputs_of(Path(str(store)))
                except BacktestError as err:
                    expected[mid] = str(err)
            inputs = expected[mid]
            if isinstance(inputs, str):
                states[run_id] = ("stale", f"its inputs cannot be checked ({inputs})")
                continue
            body = {**inputs, "params": run.canonical()}
            want = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
            try:
                have = read_manifest(final)["inputs"]["hash"]
            except (OSError, ValueError, KeyError, TypeError):
                have = None
            if have != want:
                states[run_id] = ("stale", "its inputs are not the ones it was run on")
            else:
                states[run_id] = ("finished", "")
        elif (partial / FAILED).exists() or last.get(run_id, {}).get("event") == "failed":
            states[run_id] = ("failed", last.get(run_id, {}).get("error", "see its FAILED.json"))
        elif partial.exists():
            states[run_id] = ("partial", "")
        else:
            states[run_id] = ("pending", "")
    return states


def status(folder: Path, *, check: bool = True) -> dict[str, Any]:
    """Where every run of the study stands, by the rule of :func:`classify`.

    ``check=False`` skips hashing the files of finished runs, which is the
    slow part; the answer may then call a damaged run finished, and says so.
    """
    spec = load_spec(folder)
    found = classify(folder, pinned_runs(spec), check=check)
    states: dict[str, list[str]] = {name: [] for name in STATES}
    for run_id, (state, _) in found.items():
        states[state].append(run_id)
    return {
        "study": spec.name,
        "study_id": spec.study_id(),
        "total": len(found),
        "files_checked": check,
        "counts": {k: len(v) for k, v in states.items()},
        "failed": [{"run_id": r, "error": found[r][1]} for r in states["failed"]],
        "unusable": [
            {"run_id": r, "state": found[r][0], "why": found[r][1]}
            for r in (*states["corrupt"], *states["stale"])
        ],
        "states": states,
    }


def _flat(prefix: str, value: Any, out: dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key, inner in value.items():
            _flat(f"{prefix}.{key}" if prefix else key, inner, out)
    elif isinstance(value, list):
        out[prefix] = json.dumps(value)
    else:
        out[prefix] = value


def summary_row(manifest: dict[str, Any]) -> dict[str, Any]:
    """One tidy row for a run: what defined it, then what came out."""
    spec = manifest["spec"]
    row: dict[str, Any] = {"run_id": manifest["run_id"], "strategy": spec["strategy"]["name"]}
    row["strategy_params"] = json.dumps(spec["strategy"]["params"], sort_keys=True)
    _flat("market", {k: v for k, v in spec["market"].items() if k != "options"}, row)
    _flat("tax", spec["tax"], row)
    _flat("run", spec["run"], row)
    row.update(manifest["summary"])
    for status_name in ("ok", "relaxed", "fallback", "hold"):
        row[f"status_{status_name}"] = manifest["statuses"].get(status_name, 0)
    for name, count in manifest["counters"].items():
        row[f"n_{name}"] = count
    row["seconds"] = manifest["seconds"]["total"]
    row["seconds_propose"] = manifest["seconds"].get("propose", 0.0)
    row["peak_rss_mb"] = manifest["peak_rss_mb"]
    row["git_sha"] = manifest["code"].get("git_sha")
    row["inputs_hash"] = manifest["inputs"]["hash"]
    return row


def collect(folder: Path, *, allow_partial: bool = False) -> dict[str, int]:
    """Join every finished run's tables into ``tables/``, one file per table.

    Which runs are finished is decided by :func:`classify`, file hashes
    included: exactly what ``status`` reports. If any run of the study is not
    finished the set is incomplete, and this refuses with the count of each
    state; with ``allow_partial`` it collects the finished ones and writes
    ``tables/INCOMPLETE.json`` naming every run left out and why (the file is
    removed when a later collection is complete).

    Each run's table is read and validated against its contract before it is
    joined, whatever the size of the result. Runs are joined in ``run_id``
    order, the first key of every run table, so the result is in contract
    order without a sort. Returns the row count of each table.
    """
    spec = load_spec(folder)
    out = folder / "runs"
    found = classify(folder, pinned_runs(spec))
    done = sorted(run_id for run_id, (state, _) in found.items() if state == "finished")
    left = {
        run_id: {"state": s, "why": why} for run_id, (s, why) in found.items() if s != "finished"
    }
    if left and not allow_partial:
        by_state = {s: sum(1 for v in left.values() if v["state"] == s) for s in STATES[1:]}
        raise StudyError(
            f"{folder}: {len(left)} of {len(found)} runs are not finished "
            f"({', '.join(f'{n} {s}' for s, n in by_state.items() if n)}); run the study "
            "again, or collect what there is with allow_partial"
        )
    target = folder / "tables"
    target.mkdir(exist_ok=True)
    if left:
        write_json(target / INCOMPLETE, {"finished": len(done), "left_out": left})
    else:
        (target / INCOMPLETE).unlink(missing_ok=True)
    counts: dict[str, int] = {}
    if not done:
        return counts
    for table in RUN_TABLES:
        paths = [out / run_id / f"{table.name}.parquet" for run_id in done]
        expected = 0
        for run_id, path in zip(done, paths, strict=True):
            part = table.validate(pl.read_parquet(path))
            if len(part) and part["run_id"].unique().to_list() != [run_id]:
                raise StudyError(f"{path} holds rows of another run")
            expected += len(part)
        temp = target / f".{table.name}.{os.getpid()}.tmp"
        try:
            pl.concat([pl.scan_parquet(p) for p in paths]).sink_parquet(temp, compression="zstd")
            rows = int(pl.scan_parquet(temp).select(pl.len()).collect().item())
            if rows != expected:
                raise StudyError(f"{table.name}: {rows} rows collected, the runs hold {expected}")
            os.replace(temp, target / f"{table.name}.parquet")
        finally:
            temp.unlink(missing_ok=True)
        counts[table.name] = rows
    rows_out = [summary_row(read_manifest(out / run_id)) for run_id in done]
    temp = target / f".runs.{os.getpid()}.tmp"
    try:
        pl.DataFrame(rows_out, infer_schema_length=None).write_parquet(temp, compression="zstd")
        os.replace(temp, target / "runs.parquet")
    finally:
        temp.unlink(missing_ok=True)
    counts["runs"] = len(rows_out)
    return counts
