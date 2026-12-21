"""Runs the study runner cannot express, on the engine itself (results 4 and 5b).

A run spec has no field for a portfolio held before the account is handed
over, nor for a risk model fitted on the market. These runs are described by
:class:`~openharvest.study.design.CustomRun` and run here through the
engine's public constructor with:

- an optimizer that buys and holds a legacy portfolio until the handover day
  and then defers to the strategy named (:class:`LegacyThen`), or
- a risk source fitted on the market (``study.fitted``).

Nothing in the engine, ledger, optimizer or risk model is changed. Each run
writes the same tables, validated against the same contracts, and a manifest
with the same fields as ``backtest.run.execute`` plus ``custom`` (the
description) under the run id the description hashes to. A finished folder
is kept only if ``backtest.run.verify`` passes and its inputs hash is the
same; an unfinished one resumes from its checkpoint.

Runs are grouped by market, so each worker builds a market (and fits its
models) once for all the runs on it.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import traceback
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ..backtest import proc, strategies
from ..backtest.engine import Engine
from ..backtest.panels import Sources, describe
from ..backtest.run import COMPLETE, FAILED, MANIFEST, inputs_hash, read_manifest, verify
from ..backtest.spec import RunSpec, StrategySpec
from ..backtest.synth import SynthSpec, make
from ..backtest.tables import RUN_TABLES
from ..data.atomic import write_json
from ..data.store import write_parquet
from ..interfaces import FactorRisk, Floats, LotBook, Optimizer, SolveStatus, TradeList
from ..lotbook import SHARE_GRID
from ..schemas import RUN
from .design import CustomRun
from .fitted import Models, source

CHECKPOINT = "checkpoint.pkl"
_GRID = float(10**SHARE_GRID)


def _empty(book: LotBook) -> TradeList:
    return TradeList(
        on=book.on,
        buys=np.zeros(len(book.symbols)),
        sells=np.zeros(book.n_lots),
        predicted_tax=0.0,
        predicted_te=0.0,
    )


@dataclass
class LegacyThen:
    """Buy a concentrated portfolio on the first day, hold it, then hand over.

    Before ``handover``: on the first decision, ``names`` index members drawn
    with ``seed`` are bought in equal amounts with all the cash (less the
    trading cost); after that nothing is traded except sales to cover
    negative cash, cheapest in tax first (``strategies.raise_cash``).
    Dividends and exit proceeds wait in cash. From ``handover`` on, every
    decision is ``inner``'s.
    """

    handover: date
    names: int
    seed: int
    inner: Optimizer
    cost_rate: float
    rates: Any
    bought: bool = False
    legacy: tuple[str, ...] = ()
    calls: int = field(default=0)
    # The account as the strategy is handed it: value, stocks, basis, the
    # embedded gain and the forecast tracking error before any trade.
    at_handover: dict[str, float] = field(default_factory=dict)

    @property
    def counters(self) -> Any:
        return getattr(self.inner, "counters", None)

    def propose(
        self, *, book: LotBook, risk: FactorRisk, target: Floats, prices: Floats, cash: float
    ) -> TradeList:
        self.calls += 1
        ok = np.isfinite(prices) & (prices > 0)
        if book.on >= self.handover:
            if not self.at_handover:
                price = np.where(ok, prices, 0.0)
                stocks = float(book.position() @ price)
                basis = float(book.basis.sum())
                value = stocks + cash
                held = book.position() * price / value if value > 0 else np.zeros_like(price)
                self.at_handover = {
                    "value": value,
                    "stocks": stocks,
                    "cash": float(cash),
                    "basis": basis,
                    "unrealized": stocks - basis,
                    "forecast_te": float(risk.tracking_error(held, target)),
                    "names": int((book.position() > 0).sum()),
                }
            return self.inner.propose(book=book, risk=risk, target=target, prices=prices, cash=cash)
        if not self.bought:
            members = np.flatnonzero(ok & (target > 0))
            rng = np.random.default_rng([self.seed, 4242])
            pick = np.sort(rng.choice(members, size=min(self.names, len(members)), replace=False))
            spend = cash * (1.0 - 1e-6) / (1.0 + self.cost_rate) / len(pick)
            buys = np.zeros(len(book.symbols))
            buys[pick] = np.floor(spend / prices[pick] * _GRID) / _GRID
            self.bought = True
            self.legacy = tuple(book.symbols[i] for i in pick)
            return TradeList(
                on=book.on,
                buys=buys,
                sells=np.zeros(book.n_lots),
                predicted_tax=0.0,
                predicted_te=0.0,
            )
        if cash >= 0 or not book.n_lots:
            return _empty(book)
        price = np.where(ok, prices, 0.0)
        sells = strategies.raise_cash(
            book,
            price,
            np.zeros(book.n_lots),
            -cash * (1 + 1e-6) + 0.01,
            self.cost_rate,
            self.rates,
        )
        return TradeList(
            on=book.on,
            buys=np.zeros(len(book.symbols)),
            sells=sells,
            predicted_tax=0.0,
            predicted_te=0.0,
            status=SolveStatus.OK,
        )


def _strategy(run: CustomRun, spec: RunSpec, handover: date | None) -> Optimizer:
    name = spec.strategy.name
    if name == "hold":
        # Keep the legacy portfolio, invest cash toward the index, sell nothing
        # to rebalance, not even a name that has left the index.
        inner: Optimizer = strategies.make(
            StrategySpec("no_harvest", {"sell_leavers": False}),
            tax=spec.tax,
            cost_rate=spec.run.cost_rate,
            min_trade=spec.run.min_trade,
        )
    else:
        inner = strategies.make(
            spec.strategy,
            tax=spec.tax,
            cost_rate=spec.run.cost_rate,
            min_trade=spec.run.min_trade,
        )
    if run.kind != "onboard":
        return inner
    assert handover is not None
    return LegacyThen(
        handover=handover,
        names=int(run.extra["legacy_names"]),
        seed=spec.market.synth.seed,
        inner=inner,
        cost_rate=float(spec.run.cost_rate),
        rates=spec.tax.rates,
    )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _replace(source_dir: Path, target: Path) -> None:
    for attempt in range(20):
        try:
            os.replace(source_dir, target)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05 * (attempt + 1))


@dataclass
class Market:
    """One market and what is built from it once for all its runs."""

    synth: SynthSpec
    sources: Sources
    models: Models | None = None

    @classmethod
    def build(cls, synth: SynthSpec, fit: tuple[str, ...] = ()) -> Market:
        made = make(synth)
        sources = Sources(
            made.panel, made.index, made.risk, describe(made.panel, made.index, "synthetic")
        )
        models = Models.build(made, fit) if fit else None
        return cls(synth, sources, models)


def execute(run: CustomRun, out: Path, market: Market, *, code: dict[str, Any]) -> dict[str, Any]:
    """Run ``run`` into ``out`` unless it is already finished there. Returns its manifest."""
    spec = RunSpec.from_json(run.spec)
    run_id = run.run_id()
    final, partial = out / run_id, out / f"{run_id}.partial"
    sources = market.sources
    risk_name = run.extra.get("risk")
    if risk_name is not None:
        assert market.models is not None
        sources = Sources(
            sources.market, sources.index, source(market.models, risk_name), sources.info
        )
    hashed = inputs_hash(sources, spec)
    redone = None
    if final.exists():
        redone = verify(final)
        if redone is None:
            kept = read_manifest(final)
            if kept.get("inputs", {}).get("hash") == hashed:
                return kept
            redone = "its inputs are not the ones it was run on"
        shutil.rmtree(final)
    partial.mkdir(parents=True, exist_ok=True)
    (partial / FAILED).unlink(missing_ok=True)
    started = datetime.now(UTC)
    clock = time.perf_counter()
    dates = sources.market.dates
    handover = None
    if run.kind == "onboard":
        first = dates.index(spec.run.start) if spec.run.start else 0
        handover = dates[first + int(run.extra["hold_days"])]
    try:
        optimizer = _strategy(run, spec, handover)
        engine = Engine(
            sources.market,
            sources.index,
            sources.risk,
            optimizer,
            spec.tax,
            spec.run,
            run_id=run_id,
            identity={"inputs": hashed, "custom": run.to_json(), "code": code},
        )
        result = engine.run(checkpoint=partial / CHECKPOINT)
        optimizer = engine.optimizer
    except BaseException as err:
        write_json(
            partial / FAILED,
            {
                "run_id": run_id,
                "error": f"{type(err).__name__}: {err}",
                "traceback": traceback.format_exc(),
                "custom": run.to_json(),
                "at": datetime.now(UTC).isoformat(),
            },
        )
        raise
    finished = datetime.now(UTC)
    statuses = result.statuses
    unusual = sum(
        v for k, v in result.counters.items() if k not in ("actions_applied", "decisions")
    )
    run_row = RUN.conform(
        pl.DataFrame(
            {
                "run_id": [run_id],
                "kind": ["backtest"],
                "started": [started],
                "finished": [finished],
                "status": ["done"],
                "git_sha": [str(code.get("git_sha", "unknown"))],
                "params": [json.dumps(run.to_json(), sort_keys=True, separators=(",", ":"))],
                "inputs_hash": [hashed],
                "warnings": [unusual + statuses.get("relaxed", 0)],
                "fallbacks": [statuses.get("fallback", 0) + statuses.get("hold", 0)],
            },
            schema_overrides={"warnings": pl.Int32, "fallbacks": pl.Int32},
        )
    )
    tables = {"run": run_row, **result.tables}
    files: dict[str, str] = {}
    rows: dict[str, int] = {}
    for table in RUN_TABLES:
        frame = table.validate(tables[table.name])
        path = partial / f"{table.name}.parquet"
        write_parquet(path, frame)
        files[path.name] = _sha256(path)
        rows[table.name] = len(frame)
    counters = getattr(optimizer, "counters", None)
    seconds = {k: round(v, 4) for k, v in result.seconds.items()}
    seconds["total"] = round(time.perf_counter() - clock, 4)
    extra: dict[str, Any] = {}
    if isinstance(optimizer, LegacyThen):
        extra = {
            "handover": handover.isoformat() if handover else None,
            "legacy": list(optimizer.legacy),
            "at_handover": optimizer.at_handover,
        }
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "kind": "backtest",
        "status": "done",
        "started": started.isoformat(),
        "finished": finished.isoformat(),
        "code": code,
        "spec": spec.to_json(),
        "custom": run.to_json(),
        **extra,
        "seed": spec.market.synth.seed,
        "inputs": {**sources.inputs, "hash": hashed},
        "sources": sources.info,
        "versions": proc.versions(),
        "threads": proc.threads_in_force(),
        "statuses": statuses,
        "reasons": result.reasons,
        "counters": result.counters,
        "flagged": result.flagged,
        "mergers_cashed_out": result.cashed_out,
        "suspect_prices": result.suspect_prices,
        "factors_restated": result.factors_restated,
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
        "resumed_at": [dates[d].isoformat() for d in result.resumed_at],
        "rows": rows,
        "summary": result.summary,
    }
    write_json(partial / MANIFEST, manifest)
    files[MANIFEST] = _sha256(partial / MANIFEST)
    (partial / CHECKPOINT).unlink(missing_ok=True)
    write_json(partial / COMPLETE, {"run_id": run_id, "files": files})
    _replace(partial, final)
    return manifest


def _group(runs: Iterable[CustomRun]) -> dict[str, list[CustomRun]]:
    """Runs by market (and by whether they need fitted models)."""
    out: dict[str, list[CustomRun]] = {}
    for run in runs:
        key = json.dumps(
            {"synth": run.spec["market"]["synth"], "fit": run.kind == "risk"}, sort_keys=True
        )
        out.setdefault(key, []).append(run)
    return out


def _work(
    key: str, raw: list[dict[str, Any]], out: str, code: dict[str, Any]
) -> list[dict[str, Any]]:
    """One worker's share: every run on one market."""
    meta = json.loads(key)
    runs = [CustomRun.from_json(r) for r in raw]
    fit = tuple(
        sorted({r.extra["risk"] for r in runs if r.extra.get("risk") not in (None, "truth")})
    )
    market = Market.build(SynthSpec.from_json(meta["synth"]), fit if meta["fit"] else ())
    done: list[dict[str, Any]] = []
    for run in runs:
        started = time.perf_counter()
        try:
            manifest = execute(run, Path(out), market, code=code)
            done.append(
                {
                    "run_id": run.run_id(),
                    "state": "finished",
                    "seconds": round(time.perf_counter() - started, 1),
                    "summary_seconds": manifest["seconds"]["total"],
                }
            )
        except Exception as err:  # recorded; the other runs go on
            done.append(
                {"run_id": run.run_id(), "state": "failed", "error": f"{type(err).__name__}: {err}"}
            )
    return done


def run_custom(
    runs: list[CustomRun],
    folder: Path,
    *,
    workers: int = 6,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run (or resume) every custom run into ``folder/runs``; write ``folder/custom.json``.

    Workers are spawned processes with one thread per numerical library, as
    in the study runner. A run that raises is recorded and the others go on.
    """
    out = folder / "runs"
    out.mkdir(parents=True, exist_ok=True)
    write_json(folder / "custom.json", {"runs": [r.to_json() for r in runs]})
    code = proc.code_version()
    groups = _group(runs)
    clock = time.perf_counter()
    results: list[dict[str, Any]] = []
    os.environ.update(proc.thread_env(1))
    if workers <= 0:
        for key, group in groups.items():
            results += _work(key, [r.to_json() for r in group], str(out), code)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            jobs = [
                pool.submit(_work, key, [r.to_json() for r in group], str(out), code)
                for key, group in sorted(groups.items(), key=lambda kv: -len(kv[1]))
            ]
            for job in as_completed(jobs):
                part = job.result()
                results += part
                left = len(runs) - len(results)
                log(f"{len(results)} of {len(runs)} custom runs done, {left} left")
    failed = [r for r in results if r["state"] != "finished"]
    manifest = {
        "runs": len(runs),
        "finished": len(results) - len(failed),
        "failed": failed,
        "seconds": round(time.perf_counter() - clock, 1),
        "workers": workers,
        "code": code,
        "at": datetime.now(UTC).isoformat(),
    }
    write_json(folder / "custom_manifest.json", manifest)
    return manifest


def finished(runs: list[CustomRun], folder: Path) -> dict[str, dict[str, Any]]:
    """Manifests of the runs that are finished and verify, by run id."""
    out: dict[str, dict[str, Any]] = {}
    for run in runs:
        path = folder / "runs" / run.run_id()
        if path.exists() and verify(path) is None:
            out[run.run_id()] = read_manifest(path)
    return out
