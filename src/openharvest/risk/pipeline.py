"""Fit, update and store: the steps behind the commands in ``__main__``.

The same functions serve a synthetic panel and the real tables. A full fit
builds a model's outputs in a folder of its own and swaps it in when it is
complete, so a failed refit leaves the old model readable. An update continues
from the saved state and touches only the months it adds days to; it first
checks that the panel still continues the history the state was built from
and raises :class:`StateMismatch` naming the cause when it does not.

Threads. polars sizes its thread pool once, when it is first imported, from
``POLARS_MAX_THREADS``. The entry points here take ``polars_threads`` and
:func:`polars_threads_in_use` reports what the process really has; to change
it, call :func:`openharvest.risk.configure_threads` before anything imports
polars (``python -m openharvest.risk --polars-threads N`` does). The default
of 4 keeps the peak memory of a 3,000-stock fit near 1.5 GB; at 16 threads
the same fit peaked at 2.5 GB with no gain in time.
"""

from __future__ import annotations

import shutil
import time
import warnings
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from ..data.atomic import read_json
from ..data.paths import Layout
from ..data.store import write_parquet
from .baselines import PCAModel, ShrinkageModel
from .fundamental import (
    Chunk,
    FundamentalParams,
    HistoryMismatch,
    State,
    check_history,
    extend_state,
    new_state,
    run,
)
from .panel import Panel
from .realdata import TAIL_CALENDAR_DAYS, build_panel, coverage_by_year, load_inputs
from .store import (
    RiskStore,
    StateMismatch,
    TableWriter,
    chunk_frames,
    load_state,
    model_dir,
    risk_frames,
    save_state,
    side_frames,
    staging_dir,
    swap_in,
    write_meta,
    write_securities,
)

DEFAULT_POLARS_THREADS = 4
# Bounds on the forecast volatility of the cap-weighted portfolio of covered
# stocks, annualized, and on its change from one day to the next. US equity
# index volatility has stayed inside 5% to 90% on any trailing-quarter measure
# since 1929, and this forecast moves by a few percent a day (its largest
# one-day change on the stored panel is in the validation report). Outside
# these the cause is the data or the model, not the market.
VOL_LOW, VOL_HIGH, VOL_JUMP = 0.03, 1.0, 1.75


class ImplausibleForecast(RuntimeError):
    """The forecast-volatility history has a level or a jump that cannot be right."""


def check_forecast_history(
    folder: Path,
    *,
    low: float = VOL_LOW,
    high: float = VOL_HIGH,
    jump: float = VOL_JUMP,
    since: date | None = None,
) -> dict[str, object]:
    """Check every stored day's cap-weighted forecast volatility, not the last only.

    Raises :class:`ImplausibleForecast` naming the days when a level is
    outside ``low`` to ``high`` or one day's forecast is more than ``jump``
    times (or less than ``1 / jump`` of) the day before. ``since`` limits the
    days that can fail to those after it (an update checks what it added).
    Returns the history's summary.
    """
    diag = RiskStore(folder).side("diagnostics").drop_nulls("market_vol")
    if diag.is_empty():
        return {"days": 0}
    v = diag["market_vol"].to_numpy()
    d: list[date] = diag["date"].to_list()
    step = np.concatenate([[0.0], np.abs(np.diff(np.log(v)))])
    new = np.array([since is None or day > since for day in d])
    level = new & ((v < low) | (v > high))
    moved = new & (step > np.log(jump))
    at = int(step.argmax())
    summary: dict[str, object] = {
        "days": len(v),
        "min": float(v.min()),
        "median": float(np.median(v)),
        "max": float(v.max()),
        "max_day": d[int(v.argmax())].isoformat(),
        "largest_one_day_change": float(np.exp(step[at])),
        "largest_change_day": d[at].isoformat(),
        "bounds": {"low": low, "high": high, "jump": jump},
    }
    if level.any() or moved.any():
        days = [f"{d[i]} ({v[i]:.3f})" for i in np.flatnonzero(level | moved)[:10].tolist()]
        raise ImplausibleForecast(
            f"forecast volatility of the cap-weighted portfolio is implausible on "
            f"{int((level | moved).sum())} days: {int(level.sum())} outside {low:.0%} to "
            f"{high:.0%}, {int(moved.sum())} moving more than x{jump} in a day. First: "
            + ", ".join(days)
        )
    return summary


def polars_threads_in_use(asked: int | None = DEFAULT_POLARS_THREADS) -> int:
    """The size of polars' thread pool; warns when it is larger than ``asked``."""
    actual = pl.thread_pool_size()
    if asked is not None and actual > asked:
        warnings.warn(
            f"polars is running {actual} threads, {asked} were asked for: memory will be higher "
            "than documented. Call openharvest.risk.configure_threads() before polars is "
            "imported, or set POLARS_MAX_THREADS.",
            RuntimeWarning,
            stacklevel=3,
        )
    return actual


FUNDAMENTAL = "fundamental"
TABLE_DAYS = 16  # days turned into table rows at a time


def _run_to_store(
    state: State, panel: Panel, folder: Path, model: str, *, tables: bool = True
) -> dict[str, object]:
    """Advance ``state`` over ``panel``, writing tables month by month, then the state."""
    writer = TableWriter(folder)
    counts: dict[str, int] = {}
    n_sectors = len(state.sector_names)
    sids, factors = state.sids.copy(), state.factors
    imputed = np.zeros(len(state.styles))
    seen = 0
    first_date = panel.dates[0].isoformat() if panel.n_days else None
    if (folder / "meta.json").exists():
        kept = read_json(folder / "meta.json")
        if isinstance(kept, dict) and kept.get("first_date"):
            first_date = str(kept["first_date"])
    # Tables are built and written on one background thread while the next
    # block is computed (both release the interpreter lock). At most two
    # blocks wait, so memory stays bounded; an error surfaces at the next
    # block or at the end.
    waiting: deque[Future[None]] = deque()

    def write(chunk: Chunk, row: int) -> None:
        # A few days at a time: the long tables are many times the size of
        # the arrays they come from, and the peak follows the frame size.
        for start in range(0, len(chunk.dates), TABLE_DAYS):
            part = chunk.rows(start, start + TABLE_DAYS)
            writer.add(chunk_frames(model, sids, factors, n_sectors, part))
        stop = row + len(chunk.dates)
        flagged = None if panel.flagged is None else panel.flagged[row:stop]
        writer.add(side_frames(sids, chunk, panel.ret[row:stop], flagged))

    with ThreadPoolExecutor(max_workers=1) as pool:

        def sink(chunk: Chunk) -> None:
            nonlocal imputed, seen
            for key, value in chunk.counts.items():
                counts[key] = counts.get(key, 0) + value
            imputed = imputed + chunk.imputed.sum(axis=0)
            row = seen
            seen += len(chunk.dates)
            if tables:
                while len(waiting) >= 2:
                    waiting.popleft().result()
                waiting.append(pool.submit(write, chunk, row))

        run(state, panel, sink)
        while waiting:
            waiting.popleft().result()
    writer.close()
    write_securities(folder, state.sids, state.sector, state.sector_names)
    save_state(folder, state)
    summary: dict[str, object] = {
        "counts": counts,
        "rows_written": dict(writer.rows_written),
        "imputed_share": {
            name: float(v / seen) if seen else 0.0
            for name, v in zip(state.styles, imputed, strict=True)
        },
        "last_date": state.last_date.isoformat() if state.last_date else None,
        "days": state.n_days,
        "securities": len(state.sids),
    }
    write_meta(
        folder,
        model,
        state.factors,
        {
            "styles": list(state.styles),
            "sectors": list(state.sector_names),
            "params": asdict(state.params),
            "first_date": first_date,
            "last_date": summary["last_date"],
            "days": state.n_days,
        },
    )
    return summary


def fit_to_store(
    panel: Panel,
    folder: Path,
    params: FundamentalParams | None = None,
    *,
    model: str = FUNDAMENTAL,
    tables: bool = True,
    polars_threads: int | None = DEFAULT_POLARS_THREADS,
    check: Callable[[Path], object] | None = None,
) -> dict[str, object]:
    """A full fit of ``panel`` into ``folder``, replacing what the model had there.

    The fit is written to ``<folder>.new`` and swapped in only when it is
    complete: if it fails, ``folder`` is as it was. ``check`` is called with
    the finished folder before the swap; if it raises, the fit is discarded
    the same way.
    """
    threads = polars_threads_in_use(polars_threads)
    stage = staging_dir(folder)
    try:
        state = new_state(panel, params or FundamentalParams())
        out = _run_to_store(state, panel, stage, model, tables=tables)
        if check is not None:
            out["check"] = check(stage)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    swap_in(stage, folder)
    out["polars_threads"] = threads
    return out


def update_store(
    panel: Panel,
    folder: Path,
    params: FundamentalParams | None = None,
    *,
    model: str = FUNDAMENTAL,
    polars_threads: int | None = DEFAULT_POLARS_THREADS,
) -> dict[str, object]:
    """Continue the saved fit with the rows of ``panel`` after its last day.

    ``panel`` must contain the state's last day (so that a missing trading day
    shows) and should reach back over the trailing year; its rows up to that
    day are compared with what the state was built from and are otherwise
    ignored. It may hold securities the state has not seen, if they have no
    data on or before the state's last day.

    Raises :class:`StateMismatch`, naming the cause, when the state cannot be
    continued: a security with earlier data that the state never saw, returns
    or caps revised inside the trailing window, a calendar that differs or
    does not reach the state's last day, a changed sector, different
    parameters, or an unreadable state file. Nothing is written in that case.
    An update that equals a full fit is only promised when none of these
    holds; a revision older than the trailing window (252 trading days) is
    not seen, which is what the periodic full refit is for.
    """
    threads = polars_threads_in_use(polars_threads)
    state = load_state(folder, params)
    try:
        state = extend_state(state, panel.sids, panel.sector)
        shared = check_history(state, panel)
    except HistoryMismatch as error:
        raise StateMismatch(f"{error}: refit") from error
    last = state.last_date
    first = next((i for i, d in enumerate(panel.dates) if last is None or d > last), panel.n_days)
    if first == panel.n_days:
        return {"days_added": 0, "last_date": last.isoformat() if last else None}
    out = _run_to_store(state, panel.rows(first, panel.n_days), folder, model)
    out["days_added"] = panel.n_days - first
    out["history_days_checked"] = shared
    out["polars_threads"] = threads
    return out


def rebalance_days(dates: Sequence[date], every: int | str = "week") -> list[int]:
    """Day indices on a schedule: the last trading day of each week (``"week"``)
    or month (``"month"``), or every ``every``-th day."""
    if isinstance(every, int):
        return list(range(every - 1, len(dates), every))
    if every not in ("week", "month"):
        raise ValueError("every must be a number of days, 'week' or 'month'")
    key = [d.isocalendar()[:2] if every == "week" else (d.year, d.month) for d in dates]
    return [i for i in range(len(dates)) if i + 1 == len(dates) or key[i + 1] != key[i]]


def baseline_to_store(
    model: PCAModel | ShrinkageModel, folder: Path, days: Sequence[int]
) -> dict[str, object]:
    """Fit a baseline on the given day indices and store its forecasts.

    A baseline has no carried state and no single factor-return series (its
    factors are re-estimated at every fit), so ``factor_return`` is not
    written for it. Days without enough history are skipped and counted.
    """
    stage = staging_dir(folder)
    try:
        writer = TableWriter(stage)
        factors: tuple[str, ...] = ()
        done = skipped = 0
        for t in days:
            try:
                risk = model.risk_at(t)
            except LookupError:
                skipped += 1
                continue
            if len(risk.factors) > len(factors):
                factors = risk.factors
            writer.add(risk_frames(model.name, [int(s) for s in risk.symbols], risk))
            done += 1
        writer.close()
        write_meta(stage, model.name, factors, {"params": asdict(model.params)})
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    swap_in(stage, folder)
    return {
        "days": done,
        "skipped": skipped,
        "rows_written": dict(writer.rows_written),
        "floored_variances": getattr(model, "floored", 0),
    }


# --- real data ----------------------------------------------------------------------

REPORTS = "reports"


def write_reports(layout: Layout, folder: Path, stats: dict[str, object] | None) -> dict[str, str]:
    """Lists for the data stream under ``<data root>/risk/reports/``: the
    stock-day returns the model left out, and the share counts not taken as filed."""
    out = layout.root / "risk" / REPORTS
    out.mkdir(parents=True, exist_ok=True)
    held = RiskStore(folder).side("held_returns")
    write_parquet(out / "excluded_returns.parquet", held)
    held.write_csv(out / "excluded_returns.csv")
    written = {"excluded_returns": str(out / "excluded_returns.csv")}
    counts = None if stats is None else stats.get("share_counts_not_accepted")
    if isinstance(counts, pl.DataFrame):
        counts.sort(["sid", "available"]).write_csv(out / "share_counts_not_accepted.csv")
        written["share_counts_not_accepted"] = str(out / "share_counts_not_accepted.csv")
    return written


def real_panel(layout: Layout, start: date, end: date | None = None) -> Panel:
    """The panel of every priced common stock from ``start``."""
    return build_panel(load_inputs(layout, start, end))[0]


def _plain(stats: dict[str, object]) -> dict[str, object]:
    return {k: v for k, v in stats.items() if not isinstance(v, pl.DataFrame)}


def real_fit(
    layout: Layout,
    *,
    start: date,
    end: date | None = None,
    params: FundamentalParams | None = None,
    folder: Path | None = None,
    polars_threads: int | None = DEFAULT_POLARS_THREADS,
    reports: bool = True,
) -> dict[str, object]:
    """Full fit of the fundamental model on the stored tables from ``start``.

    Outputs go to ``<data root>/risk/fundamental`` unless ``folder`` is given.
    """
    began = time.perf_counter()
    inputs = load_inputs(layout, start, end)
    panel, stats = build_panel(inputs)
    del inputs
    built = time.perf_counter()
    folder = folder or model_dir(layout.root, FUNDAMENTAL)
    out = fit_to_store(
        panel, folder, params, polars_threads=polars_threads, check=check_forecast_history
    )
    out["panel"] = _plain(stats)
    out["coverage_by_year"] = coverage_by_year(panel)
    if reports:
        out["reports"] = write_reports(layout, folder, stats)
    out["seconds"] = {"panel": built - began, "fit": time.perf_counter() - built}
    return out


def real_update(
    layout: Layout,
    *,
    end: date | None = None,
    params: FundamentalParams | None = None,
    folder: Path | None = None,
    refit_on_mismatch: bool = False,
    start: date | None = None,
    polars_threads: int | None = DEFAULT_POLARS_THREADS,
    reports: bool = True,
) -> dict[str, object]:
    """Add the days after the saved state's last day. Reloads about 14 months of
    prices so that one-year windows are whole for the new days and the trailing
    year can be compared with the state.

    The days added are then checked with :func:`check_forecast_history`; an
    implausible one raises after it has been written, so the command fails
    and the days can be looked at.

    A :class:`StateMismatch` is raised as it is unless ``refit_on_mismatch``
    is set: then a full fit is made from the model's first day (``start``
    when the model's own record of it cannot be read) into a new folder and
    swapped in, and the cause is returned under ``"refit"``.
    """
    began = time.perf_counter()
    folder = folder or model_dir(layout.root, FUNDAMENTAL)
    try:
        state = load_state(folder, params)
        if state.last_date is None:
            raise StateMismatch("the saved state has no days: refit")
        inputs = load_inputs(layout, state.last_date - timedelta(days=TAIL_CALENDAR_DAYS), end)
        panel, stats = build_panel(inputs, extra_sids=state.sids.tolist())
        built = time.perf_counter()
        before = state.last_date
        out = update_store(panel, folder, params, polars_threads=polars_threads)
        if out.get("days_added"):
            out["check"] = check_forecast_history(folder, since=before)
    except StateMismatch as error:
        if not refit_on_mismatch:
            raise
        first = start
        try:
            meta = read_json(folder / "meta.json")
            if isinstance(meta, dict) and meta.get("first_date"):
                first = date.fromisoformat(str(meta["first_date"]))
        except (OSError, ValueError):
            pass
        if first is None:
            raise StateMismatch(f"{error} (and no start date is known for the refit)") from error
        out = real_fit(
            layout,
            start=first,
            end=end,
            params=params,
            folder=folder,
            polars_threads=polars_threads,
            reports=reports,
        )
        out["refit"] = str(error)
        return out
    out["panel"] = _plain(stats)
    if reports and out.get("days_added"):
        out["reports"] = write_reports(layout, folder, None)
    out["seconds"] = {"panel": built - began, "update": time.perf_counter() - built}
    return out


def real_baselines(
    layout: Layout, *, start: date, end: date | None = None, every: int | str = "week"
) -> dict[str, object]:
    """Store the two baselines for the real panel on a schedule.

    A baseline is refitted from its trailing window on every stored day, and
    Ledoit-Wolf carries one factor per day of its window, so neither is
    stored daily: the default is the last trading day of each week, which is
    the study's rebalance frequency. A consumer asking for another day gets a
    ``LookupError``; store a finer schedule if it needs one.
    """
    panel = real_panel(layout, start, end)
    days = rebalance_days(panel.dates, every)
    out: dict[str, object] = {"schedule": every, "days_on_schedule": len(days)}
    for model in (PCAModel(panel), ShrinkageModel(panel)):
        began = time.perf_counter()
        summary = baseline_to_store(model, model_dir(layout.root, model.name), days)
        summary["seconds"] = time.perf_counter() - began
        summary["schedule"] = every
        out[model.name] = summary
    return out
