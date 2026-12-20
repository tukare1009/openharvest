"""Benchmarks with fixed seeds and sizes, and a check against a recorded baseline.

    uv run python -m benchmarks.run            # run and print
    uv run python -m benchmarks.run --save     # record this machine's baseline
    uv run python -m benchmarks.run --check    # fail if slower than the baseline
    uv run python -m benchmarks.run --smoke    # tiny sizes: only proves they run
    uv run python -m benchmarks.run --optimizer  # solve-time distribution by size
    uv run python -m benchmarks.run --backtest   # whole backtests and a study (minutes)
    uv run python -m benchmarks.run --api        # API response times against their budget

Time is the best of several repeats, which is the least noisy figure for a
single-threaded job. Peak memory is measured in a separate pass with
``tracemalloc`` and covers Python and numpy allocations only.

Baselines are per machine and are not committed (``benchmarks/baseline.json``
is git-ignored); the reference numbers are recorded in ``docs/engineering.md``.
CI runs ``--smoke`` only: shared runners are too noisy for a timing check, so
``--check`` is run on the reference machine before a change to a hot path merges.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import subprocess
import sys
import tempfile
import time
import tracemalloc
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from openharvest import Ledger, Method, smoke
from openharvest.backtest import proc as backtest_proc
from openharvest.backtest import run as backtest_run
from openharvest.backtest.spec import MarketSpec, RunConfig, RunSpec, StrategySpec
from openharvest.backtest.synth import SynthSpec
from openharvest.interfaces import LotBook
from openharvest.lotbook import export_lots
from openharvest.optimize import OptimizerConfig, TaxAwareOptimizer
from openharvest.risk.panel import Panel
from openharvest.study import grid as study_grid
from openharvest.study import runner as study_runner
from openharvest.synthetic import SyntheticMarket, make_market

Work = Callable[[], int]  # does the work and returns how many units it did
BASELINE = Path(__file__).parent / "baseline.json"
TOLERANCE = 1.25  # a scenario fails the check when it is this many times slower


@dataclass(frozen=True)
class Scenario:
    name: str
    what: str
    full: Callable[[], Work]  # sets up, then returns the work to be timed
    small: Callable[[], Work]
    unit: str


def ledger_churn(n_events: int, n_symbols: int = 50, seed: int = 0) -> Work:
    """Random buys and partial sales, dense enough to trigger wash sales often."""

    def work() -> int:
        rng = np.random.default_rng(seed)
        ledger = Ledger()
        symbols = [f"S{i}" for i in range(n_symbols)]
        price = rng.uniform(20, 200, n_symbols).round(2)
        day = date(2015, 1, 2)
        methods = [Method.FIFO, Method.LIFO, Method.HIFO]
        for n in range(n_events):
            if n % 40 == 0:
                day += timedelta(days=1)
                price = (price * np.exp(rng.normal(0, 0.02, n_symbols))).round(2).clip(1.0)
            i = int(rng.integers(n_symbols))
            held = ledger.position(symbols[i])
            if held == 0 or rng.random() < 0.55:
                ledger.buy(symbols[i], day, int(rng.integers(1, 200)), float(price[i]))
            else:
                qty = max(1, int(held * float(rng.uniform(0.1, 0.9))))
                ledger.sell(symbols[i], day, qty, float(price[i]), method=methods[n % 3])
        return n_events

    return work


def pipeline(n_stocks: int, n_days: int) -> Work:
    return lambda: smoke.run(n_stocks, n_days, seed=0).steps


def lot_export(n_stocks: int, repeats: int) -> Work:
    market = make_market(n_stocks, 260, seed=0)
    ledger = Ledger()
    for day in (0, 60, 120, 180, 240):
        for i, s in enumerate(market.symbols):
            ledger.buy(s, market.dates[day], 10, float(market.prices[day, i]))

    def work() -> int:
        for _ in range(repeats):
            export_lots(ledger, market.symbols, market.dates[-1])
        return repeats

    return work


def export_after_trades(n_stocks: int, lots_each: int, steps: int) -> Work:
    """Export a large book after a typical week: a fifth of the stocks bought, a few sold."""
    start = date(2015, 1, 2)
    symbols = [f"S{i}" for i in range(n_stocks)]
    ledger = Ledger()
    for k in range(lots_each):
        for s in symbols:
            ledger.buy(s, start + timedelta(days=7 * k), 10, 50 + k % 7)
    clock = [7 * lots_each]
    export_lots(ledger, symbols, start + timedelta(days=clock[0]))  # the first export is a full one

    def work() -> int:
        rng = np.random.default_rng(0)
        for _ in range(steps):
            clock[0] += 7
            day = start + timedelta(days=clock[0])
            for i in rng.choice(n_stocks, n_stocks // 5, replace=False):
                ledger.buy(symbols[int(i)], day, 10, 55)
            for i in rng.choice(n_stocks, max(n_stocks // 50, 1), replace=False):
                oldest = ledger.lots(symbols[int(i)])[0]
                ledger.sell(symbols[int(i)], day, oldest.qty, 60, picks=[(oldest.id, oldest.qty)])
            export_lots(ledger, symbols, day)
        return steps

    return work


def corporate_actions(n_stocks: int, years: int, lots_each: int = 20) -> Work:
    """Quarterly dividends on every stock, and each year a mix of every other action."""

    def work() -> int:
        rng = np.random.default_rng(0)
        start = date(2010, 1, 4)
        ledger = Ledger()
        names = [f"S{i}" for i in range(n_stocks)]
        for k in range(lots_each):
            for s in names:
                ledger.buy(s, start + timedelta(days=k), 10 + k, 40 + k % 9)
        events, born = 0, 0
        for quarter in range(4 * years):
            day = start + timedelta(days=100 + 91 * quarter)
            for s in names:
                ledger.dividend(s, day, "0.37")
            events += len(names)
            if quarter % 4:
                continue
            picked = [int(i) for i in rng.choice(n_stocks, 12 * (n_stocks // 100), replace=False)]
            for n, i in enumerate(picked):
                s, kind = names[i], n % 6
                born += 1
                if kind == 0:
                    ledger.split(s, day, 2 if n % 12 else "0.5")
                elif kind == 1:
                    ledger.return_of_capital(s, day, "1.25")
                elif kind == 2:
                    ledger.spin_off(s, day, f"C{born}", "0.25", "0.15")
                    ledger.cash_merger(f"C{born}", day, 30)
                elif kind == 3:
                    other = names[picked[n - 1]]
                    ledger.stock_merger(
                        s, day, other, "0.731", cash="2.5", into_price=45, cash_in_lieu=45
                    )
                    for k in range(lots_each):  # the stock is replaced in the universe
                        ledger.buy(s, day, 10 + k, 40 + k % 9)
                elif kind == 4:
                    ledger.rename(s, day, f"R{born}")
                    names[i] = f"R{born}"
                else:
                    ledger.delist(s, day, "0.5")
                    for k in range(lots_each):
                        ledger.buy(s, day, 10 + k, 40 + k % 9)
                events += 1
        return events

    return work


def market_build(n_stocks: int, n_days: int) -> Work:
    def work() -> int:
        make_market(n_stocks, n_days, seed=0)
        return n_days

    return work


def risk_eval(n_stocks: int, repeats: int) -> Work:
    market = make_market(n_stocks, 30, seed=0)
    risk, target = market.risk(0), market.weights(0)
    w = np.random.default_rng(0).dirichlet(np.ones(n_stocks))

    def work() -> int:
        for _ in range(repeats):
            risk.tracking_error(w, target)
        return repeats

    return work


def _risk_market(n_stocks: int, n_days: int) -> Panel:
    """A synthetic panel shaped like the real one: 12 sectors, 11 styles."""
    from openharvest.risk.simulate import SimSpec, simulate

    spec = SimSpec(n_stocks=n_stocks, n_days=n_days, n_sectors=12, extra_raw=5, keep_truth=False)
    return simulate(spec).panel


def risk_fit(n_stocks: int, n_days: int) -> Work:
    """Full fit of the fundamental risk model, in memory (no tables written)."""
    from openharvest.risk.fundamental import FundamentalParams, new_state, run

    panel = _risk_market(n_stocks, n_days)
    params = FundamentalParams(burn_in=min(126, n_days // 3))

    def work() -> int:
        run(new_state(panel, params), panel, lambda chunk: None)
        return n_days

    return work


def risk_update(n_stocks: int, n_days: int) -> Work:
    """One more day on a fitted state: what a nightly update costs before writing."""
    import copy

    from openharvest.risk.fundamental import FundamentalParams, new_state, run

    panel = _risk_market(n_stocks, n_days)
    state = new_state(panel, FundamentalParams(burn_in=min(126, n_days // 3)))
    run(state, panel.rows(0, n_days - 1), lambda chunk: None)
    last = panel.rows(n_days - 1, n_days)

    def work() -> int:
        run(copy.deepcopy(state), last, lambda chunk: None)
        return 1

    return work


def risk_load(n_stocks: int, n_days: int, repeats: int) -> Work:
    """Read one day's forecast back from the stored tables as a FactorRisk."""
    import atexit
    import shutil
    import tempfile

    from openharvest.risk import pipeline
    from openharvest.risk.fundamental import FundamentalParams
    from openharvest.risk.store import RiskStore

    panel = _risk_market(n_stocks, n_days)
    folder = Path(tempfile.mkdtemp(prefix="openharvest_bench_")) / "fundamental"
    atexit.register(shutil.rmtree, folder.parent, ignore_errors=True)
    pipeline.fit_to_store(panel, folder, FundamentalParams(burn_in=n_days - 25, beta_min_obs=20))
    day = panel.dates[-1]

    def work() -> int:
        for _ in range(repeats):
            RiskStore(folder).load(day)  # a new store each time: nothing cached
        return repeats

    return work


def optimizer_book(
    market: SyntheticMarket, day: int, n_lots: int, *, seed: int, value: float = 1e7
) -> tuple[LotBook, float]:
    """A lot book for ``day`` as arrays, without a ledger: a portfolio near the
    index, each stock's holding split over lots bought on random earlier days
    at that day's price. About one lot in forty is inside the wash window, and
    one stock in thirty cannot be bought. Returns the book and the cash."""
    n = len(market.symbols)
    rng = np.random.default_rng(seed)
    stock = np.sort(np.concatenate((np.arange(n), rng.integers(0, n, n_lots - n))))
    bought = rng.integers(max(day - 1260, 0), day + 1, n_lots)
    weight = market.weights(day) * np.exp(rng.normal(0, 0.15, n))
    weight /= weight.sum()
    share = rng.uniform(0.3, 1.7, n_lots)
    share /= np.bincount(stock, weights=share, minlength=n)[stock]
    shares = np.round(0.995 * value * weight[stock] * share / market.prices[day, stock], 6)
    shares = np.maximum(shares, 1e-6)
    age = np.array([(market.dates[day] - market.dates[b]).days for b in bought], dtype=np.int64)
    recent = np.bincount(stock, weights=np.where(age <= 30, shares, 0.0), minlength=n)
    book = LotBook(
        on=market.dates[day],
        ledger_version=0,
        symbols=tuple(market.symbols),
        lot_id=np.arange(n_lots, dtype=np.int64),
        stock=stock,
        shares=shares,
        basis=shares * market.prices[bought, stock],
        long_term=age > 366,
        days_to_long_term=np.maximum(367 - age, 0),
        age_days=age,
        origin=np.arange(n_lots, dtype=np.int64),
        is_replacement=np.zeros(n_lots, dtype=np.bool_),
        wash_eligible=np.ones(n_lots, dtype=np.bool_),
        exact_shares=(),  # only the ledger reads these, and nothing is booked here
        buy_blocked=rng.random(n) < 1 / 30,
        recent_purchases=recent,
    )
    return book, 0.005 * value


def optimizer_cases(
    n_stocks: int, n_lots: int, cases: int
) -> list[tuple[SyntheticMarket, int, LotBook, float]]:
    market = make_market(n_stocks, 1500, seed=0)
    out = []
    for k in range(cases):
        day = 1499 - 5 * k
        book, cash = optimizer_book(market, day, n_lots, seed=k)
        out.append((market, day, book, cash))
    return out


def optimize(n_stocks: int, n_lots: int, cases: int, config: OptimizerConfig | None = None) -> Work:
    """Solve ``cases`` different days. Setup (market, books) is not timed."""
    prepared = optimizer_cases(n_stocks, n_lots, cases)
    optimizer = TaxAwareOptimizer(config)

    def work() -> int:
        for market, day, book, cash in prepared:
            optimizer.propose(
                book=book,
                risk=market.risk(day),
                target=market.weights(day),
                prices=market.prices[day],
                cash=cash,
            )
        return cases

    return work


SCENARIOS = (
    Scenario(
        "ledger_churn",
        "50,000 random buys and partial sales on 50 symbols",
        lambda: ledger_churn(50_000),
        lambda: ledger_churn(1_000),
        "events",
    ),
    Scenario(
        "pipeline_500x3780",
        "15-year weekly synthetic pipeline, 500 stocks, stand-in optimizer",
        lambda: pipeline(500, 3780),
        lambda: pipeline(30, 120),
        "steps",
    ),
    Scenario(
        "lot_export_2500",
        "export 2,500 open lots on 500 stocks to arrays",
        lambda: lot_export(500, 20),
        lambda: lot_export(20, 2),
        "exports",
    ),
    Scenario(
        "lot_export_40000_step",
        "export 40,000 open lots on 500 stocks after 100 buys and 10 sales",
        lambda: export_after_trades(500, 80, 20),
        lambda: export_after_trades(20, 5, 2),
        "exports",
    ),
    Scenario(
        "corporate_actions",
        "15 years of dividends and corporate actions on 500 stocks, 20 lots each",
        lambda: corporate_actions(500, 15),
        lambda: corporate_actions(100, 2, 3),
        "events",
    ),
    Scenario(
        "market_500x3780",
        "generate a 15-year synthetic market of 500 stocks",
        lambda: market_build(500, 3780),
        lambda: market_build(20, 60),
        "days",
    ),
    Scenario(
        "risk_eval_500",
        "forecast tracking error of a 500-stock portfolio in factor form",
        lambda: risk_eval(500, 20_000),
        lambda: risk_eval(20, 10),
        "calls",
    ),
    Scenario(
        "risk_fit_500x3780",
        "fit the fundamental risk model over 15 years of 500 stocks, 24 factors",
        lambda: risk_fit(500, 3780),
        lambda: risk_fit(40, 150),
        "days",
    ),
    Scenario(
        "risk_update_3000",
        "advance a fitted risk model of 3,000 stocks by one day",
        lambda: risk_update(3000, 330),
        lambda: risk_update(40, 150),
        "days",
    ),
    Scenario(
        "risk_load_3000",
        "load one day's stored risk forecast for 3,000 stocks from parquet",
        lambda: risk_load(3000, 150, 20),
        lambda: risk_load(40, 150, 2),
        "loads",
    ),
    Scenario(
        "optimize_100x1000",
        "optimizer: 100 names, 1,000 lots, 20 days",
        lambda: optimize(100, 1_000, 20),
        lambda: optimize(10, 40, 2),
        "solves",
    ),
    Scenario(
        "optimize_500x3000",
        "optimizer: 500 names, 3,000 lots, 20 days (the budgeted size)",
        lambda: optimize(500, 3_000, 20),
        lambda: optimize(12, 50, 2),
        "solves",
    ),
    Scenario(
        "optimize_500x5000",
        "optimizer: 500 names, 5,000 lots, 20 days",
        lambda: optimize(500, 5_000, 20),
        lambda: optimize(12, 60, 2),
        "solves",
    ),
    Scenario(
        "optimize_1000x40000",
        "optimizer: 1,000 names, 40,000 lots, 10 days",
        lambda: optimize(1_000, 40_000, 10),
        lambda: optimize(15, 90, 2),
        "solves",
    ),
    Scenario(
        "optimize_500x3000_cap",
        "optimizer: 500 names, 3,000 lots, down to 250 names in one call, 10 days",
        lambda: optimize(500, 3_000, 10, OptimizerConfig(max_names=250, max_name_exits=None)),
        lambda: optimize(12, 50, 2, OptimizerConfig(max_names=6, max_name_exits=None)),
        "solves",
    ),
)

# Sizes for ``--optimizer``: names, lots, days solved, name cap, and the most
# names left in one call on the way to the cap (None: no limit, the whole way
# at once, which is the most work a call can be asked for).
OPTIMIZER_SIZES: tuple[tuple[int, int, int, int | None, int | None], ...] = (
    (100, 1_000, 40, None, None),
    (500, 3_000, 40, None, None),
    (500, 5_000, 40, None, None),
    (1_000, 5_000, 20, None, None),
    (1_000, 40_000, 20, None, None),
    (500, 3_000, 20, 250, 10),
    (500, 3_000, 20, 250, None),
)


def peak_rss_mb() -> float:
    """The process's peak resident memory so far, which includes the solver's
    own allocations (``tracemalloc`` does not see those)."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t)
                for name in (
                    "PeakWorkingSetSize",
                    "WorkingSetSize",
                    "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage",
                    "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage",
                    "PagefileUsage",
                    "PeakPagefileUsage",
                )
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(Counters),
            wintypes.DWORD,
        ]
        if not psapi.GetProcessMemoryInfo(
            kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            return float("nan")
        return float(counters.PeakWorkingSetSize) / 2**20
    import resource

    peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def optimizer_profile(sizes: tuple[tuple[int, int, int, int | None, int | None], ...]) -> None:
    """Per-solve time distribution and memory by problem size.

    Sizes run smallest first because the peak resident memory of a process
    only ever rises: each row's figure is the peak up to and including it.
    """
    print(
        f"{'names':>6}{'lots':>8}{'cap':>6}{'exits':>6}{'median':>10}{'p95':>10}{'max':>10}"
        f"{'solves':>8}{'in solver':>11}{'python MB':>11}{'peak RSS MB':>13}  statuses"
    )
    for n_stocks, n_lots, cases, cap, exits in sizes:
        prepared = optimizer_cases(n_stocks, n_lots, cases)
        config = OptimizerConfig(max_names=cap, max_name_exits=exits)
        optimizer = TaxAwareOptimizer(config)
        inputs = [
            {
                "book": book,
                "risk": market.risk(day),
                "target": market.weights(day),
                "prices": market.prices[day],
                "cash": cash,
            }
            for market, day, book, cash in prepared
        ]
        optimizer.propose(**inputs[0])  # load the solver before timing
        optimizer = TaxAwareOptimizer(config)
        times, solves, inside = [], 0, 0.0
        for kwargs in inputs:
            start = time.perf_counter()
            optimizer.propose(**kwargs)
            times.append(time.perf_counter() - start)
            solves += optimizer.last.solves
            inside += optimizer.last.solver_seconds
        rss = peak_rss_mb()
        tracemalloc.start()
        TaxAwareOptimizer(config).propose(**inputs[0])
        python_mb = tracemalloc.get_traced_memory()[1] / 2**20
        tracemalloc.stop()
        ms = np.array(times) * 1e3
        print(
            f"{n_stocks:>6}{n_lots:>8}{cap or '-':>6}{exits or '-':>6}{np.median(ms):>8.1f}ms"
            f"{np.percentile(ms, 95):>8.1f}ms{ms.max():>8.1f}ms{solves / cases:>8.1f}"
            f"{inside / sum(times):>10.0%}{python_mb:>11.1f}{rss:>13.0f}"
            f"  {optimizer.counters.by_status}"
        )


# ------------------------------------------------------------------ backtests
#
# Whole backtests and a study are measured apart from the scenarios above:
# each runs once, in a process of its own, so that the peak memory reported is
# that run's and nothing else's (the operating system's figure, not
# tracemalloc's), and so that the minutes they take stay out of ``--check``.


def _backtest_spec(strategy: str, n_index: int, n_days: int) -> RunSpec:
    return RunSpec(
        market=MarketSpec(synth=SynthSpec(n_index=n_index, n_days=n_days, seed=1)),
        strategy=StrategySpec(strategy),
        run=RunConfig(cost_rate="0.0005"),  # type: ignore[arg-type]
    )


def backtest_single(strategy: str, n_index: int, n_days: int) -> dict[str, Any]:
    """One run through ``backtest.run.execute``: build the market, simulate, write."""
    with tempfile.TemporaryDirectory() as folder:
        started = time.perf_counter()
        outcome = backtest_run.execute(_backtest_spec(strategy, n_index, n_days), Path(folder))
        wall = time.perf_counter() - started
        seconds = outcome.manifest["seconds"]
        return {
            "seconds": round(wall, 2),
            "sources_s": seconds["sources"],
            "propose_s": seconds.get("propose", 0.0),
            "booking_s": seconds.get("booking", 0.0),
            "export_s": seconds.get("export", 0.0),
            "checks_s": seconds.get("checks", 0.0),
            "marking_s": seconds.get("marking", 0.0),
            "actions_s": seconds.get("actions", 0.0),
            "checkpoint_s": seconds.get("checkpoint", 0.0),
            "finish_write_s": round(seconds.get("finish", 0.0) + seconds["write"], 2),
            "decisions": outcome.manifest["counters"]["decisions"],
            "trades": outcome.manifest["summary"]["trades"],
            "peak_rss_mb": round(backtest_proc.peak_rss_mb(), 0),
        }


def backtest_resume(strategy: str, n_index: int, n_days: int) -> dict[str, Any]:
    """What checkpoints cost: a run stopped at four fifths and picked up again."""

    class Stop(Exception):
        pass

    spec = _backtest_spec(strategy, n_index, n_days)
    stop_at = n_days * 4 // 5

    def stop(day: int, last: int) -> None:
        if day == stop_at:
            raise Stop

    with tempfile.TemporaryDirectory() as folder:
        sources = backtest_run.build_sources(spec.market)
        started = time.perf_counter()
        with contextlib.suppress(Stop):
            backtest_run.execute(spec, Path(folder), sources=sources, progress=stop)
        first = time.perf_counter() - started
        checkpoint = Path(folder) / f"{spec.run_id()}.partial" / backtest_run.CHECKPOINT
        size = checkpoint.stat().st_size / 2**20
        started = time.perf_counter()
        outcome = backtest_run.execute(spec, Path(folder), sources=sources)
        second = time.perf_counter() - started
        every = spec.run.checkpoint_every
        return {
            "seconds": round(first + second, 2),
            "to_the_stop_s": round(first, 2),
            "resumed_s": round(second, 2),
            "days_redone": stop_at - (stop_at // every) * every + 1,
            "checkpoint_mb": round(size, 2),
            "checkpoint_write_s": outcome.manifest["seconds"].get("checkpoint", 0.0),
            "peak_rss_mb": round(backtest_proc.peak_rss_mb(), 0),
        }


def backtest_study(n_index: int, n_days: int, workers: int) -> dict[str, Any]:
    """The small preset across processes, then started again with nothing to do."""
    spec = study_grid.small(n_index=n_index, n_days=n_days)
    with tempfile.TemporaryDirectory() as folder:
        quiet: Callable[[str], None] = lambda line: None  # noqa: E731
        first = study_runner.run_study(spec, Path(folder), workers=workers, log=quiet)
        again = study_runner.run_study(spec, Path(folder), workers=workers, log=quiet)
        return {
            "seconds": first["seconds"],
            "runs": first["runs"]["ran"],
            "failed": first["runs"]["failed"],
            "workers": workers,
            "run_seconds_sum": first["run_seconds"]["sum"],
            "worker_startup_s": max(first["startup_seconds"], default=0.0),
            "panels_mb": round(first["panels"]["mb"], 1),
            "worker_peak_rss_mb": first["memory_mb"]["worker_peak_rss_max"],
            "start_again_s": again["seconds"],
            "kept": again["runs"]["kept"],
            "peak_rss_mb": round(backtest_proc.peak_rss_mb(), 0),
        }


BACKTESTS: dict[str, tuple[str, Callable[[], dict[str, Any]], Callable[[], dict[str, Any]]]] = {
    "bt_threshold_500x3780": (
        "one backtest: 500 stocks, 15 years, weekly, threshold rule",
        lambda: backtest_single("threshold", 500, 3780),
        lambda: backtest_single("threshold", 15, 120),
    ),
    "bt_tax_aware_500x3780": (
        "one backtest: 500 stocks, 15 years, weekly, tax-aware optimizer (budget 180 s, 2 GB)",
        lambda: backtest_single("tax_aware", 500, 3780),
        lambda: backtest_single("tax_aware", 15, 120),
    ),
    "bt_resume_500x3780": (
        "the threshold backtest stopped at four fifths and resumed from its checkpoint",
        lambda: backtest_resume("threshold", 500, 3780),
        lambda: backtest_resume("threshold", 15, 600),
    ),
    "study_small_32": (
        "a study of 32 runs (100 stocks, 3 years) on 8 workers, then started again",
        lambda: backtest_study(100, 756, 8),
        lambda: backtest_study(8, 60, 2),
    ),
}


def study_fraction(
    seeds: int, workers: int | None, n_index: int = 500, n_days: int = 3780, starts: int = 12
) -> dict[str, Any]:
    """``seeds`` of the representative grid's ten markets, every start, strategy and convention."""
    spec = study_grid.representative(n_index=n_index, n_days=n_days, starts=starts, seeds=seeds)
    with tempfile.TemporaryDirectory() as folder:
        quiet: Callable[[str], None] = lambda line: None  # noqa: E731
        done = study_runner.run_study(spec, Path(folder), workers=workers, log=quiet)
        memory = done["memory_mb"]
        return {
            "seconds": done["seconds"],
            "runs": done["runs"]["ran"],
            "failed": done["runs"]["failed"],
            "workers": done["workers"],
            "run_seconds_sum": done["run_seconds"]["sum"],
            "longest_run_s": done["run_seconds"]["max"],
            "worker_peak_rss_mb": memory["worker_peak_rss_max"],
            "workers_peak_rss_sum_mb": memory["worker_peak_rss_sum"],
            "panels_mb": round(done["panels"]["mb"], 1),
            "peak_rss_mb": round(backtest_proc.peak_rss_mb(), 0),
        }


BACKTESTS["study_tenth_144"] = (
    "a tenth of the representative study: one market's 144 runs of 500 stocks, "
    "one worker per physical core (opt-in)",
    lambda: study_fraction(1, None),
    lambda: study_fraction(1, 2, 8, 120, 2),
)
# Too long for every pass: run only when named with --only.
OPT_IN = frozenset({"study_tenth_144"})


def backtests(only: list[str] | None, small: bool) -> int:
    """Run each backtest case in a fresh process and print what it reports."""
    failed = 0
    for name, (what, _, _) in BACKTESTS.items():
        if (only and name not in only) or (not only and not small and name in OPT_IN):
            continue
        command = [sys.executable, "-m", "benchmarks.run", "--backtest-case", name]
        done = subprocess.run(
            command + (["--smoke"] if small else []), capture_output=True, text=True, check=False
        )
        if done.returncode != 0:
            failed += 1
            print(f"{name}: failed\n{done.stderr}", file=sys.stderr)
            continue
        result = json.loads(done.stdout.strip().splitlines()[-1])
        seconds, peak = result.pop("seconds"), result.pop("peak_rss_mb")
        print(f"{name:<24}{seconds:>9.2f} s{peak:>8.0f} MB   {what}")
        print("    " + ", ".join(f"{k} {v}" for k, v in result.items()))
    return 1 if failed else 0


# What the API must answer in, in milliseconds at the 95th percentile, on the
# review fixture set (a 42,000-lot account among it). The front end's budget
# for any interaction is 100 ms end to end; these leave the rest for parsing
# and drawing. Three actions are compute, not interaction, and are named as
# exceptions with their own limits: the interface shows progress for each.
#   - a rebalance on the 42,000-lot account (the solve itself is the time);
#   - the first account of a run after a start (the run is replayed once);
#   - another day of a run (replayed from the nearest state kept).
API_BUDGET_MS = {
    "not modified (304)": 5.0,
    "read, from memory": 20.0,
    "read, from memory, the 6 MB lots payload": 30.0,
    "read, first build": 60.0,
    "harvest and drift, first build": 60.0,
    "rebalance, 100 names": 100.0,
    "exception: rebalance, 42,000 lots": 500.0,
    "exception: another day, 100 names": 1000.0,
    "exception: another day, 42,000 lots": 3000.0,
}


def api_profile(small: bool) -> int:
    """Time the API over loopback HTTP on fixture runs; fail if a budget is missed.

    The server is the real one (uvicorn on 127.0.0.1) in a thread of this
    process, and the client keeps its connection open as a browser does.
    """
    import shutil
    import socket
    import threading

    import httpx
    import uvicorn

    from openharvest.api import create_app
    from openharvest.api import fixtures as api_fixtures

    work = Path(tempfile.mkdtemp(prefix="openharvest-api-bench-"))
    try:
        started = time.perf_counter()
        made = api_fixtures.build(work / "runs", "small" if small else "review", lambda _: None)
        print(f"fixture runs built in {time.perf_counter() - started:.1f} s")
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        app = create_app(work / "runs", cache=work / "cache")
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        while not server.started:
            time.sleep(0.01)
        runs = made["runs"]
        store = app.state.store
        print("account rebuilt for the compute endpoints (once per run and day):")
        results: dict[str, list[float]] = {k: [] for k in API_BUDGET_MS}
        for name, label in (("main", "100 names"), ("many_lots", "42,000 lots")):
            first = store.account(runs[name])
            store._accounts.clear()
            again = store.account(runs[name])
            print(
                f"  {name:<10}{first.book.n_lots:>7,} lots   replay {first.seconds:6.2f} s   "
                f"from the cache file {again.seconds:6.2f} s"
            )
            # Another day of the run: from the states the replay kept, with
            # no cache file to help (each day is asked for once).
            days = store.tables(runs[name])["daily"]["date"]
            n = len(days)
            picks = {
                "first": 0,
                "middle": n // 2,
                "three quarters": 3 * n // 4,
                "last but one": n - 2,
            }
            spent = {}
            for where, i in picks.items():
                clock = time.perf_counter()
                store.account(runs[name], days[i])
                spent[where] = (time.perf_counter() - clock) * 1000.0
                clock = time.perf_counter()
                store.account(runs[name], days[i])
                spent[where + ", again"] = (time.perf_counter() - clock) * 1000.0
            results[f"exception: another day, {label}"] = [
                v for k, v in spent.items() if "again" not in k
            ]
            print("    another day, ms: " + ", ".join(f"{k} {v:.1f}" for k, v in spent.items()))

        rows: list[str] = []
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=120.0) as client:

            def timed(
                path: str, headers: dict[str, str] | None = None
            ) -> tuple[float, httpx.Response]:
                clock = time.perf_counter()
                response = client.get(path, headers=headers)
                took = (time.perf_counter() - clock) * 1000.0
                if response.status_code not in (200, 304):
                    raise RuntimeError(f"{path}: {response.status_code} {response.text[:200]}")
                return took, response

            def read(label: str, path: str, kind: str) -> None:
                cold, response = timed(path)
                tag = response.headers["etag"]
                warm = sorted(timed(path)[0] for _ in range(40))
                same = sorted(timed(path, {"If-None-Match": tag})[0] for _ in range(40))
                results[kind].append(cold)
                heavy = len(response.content) > 4_000_000
                results["read, from memory" + (", the 6 MB lots payload" if heavy else "")].append(
                    warm[37]
                )
                results["not modified (304)"].append(same[37])
                rows.append(
                    f"  {label:<34}{len(response.content) / 1024:>9,.0f} KB{cold:>9.1f}"
                    f"{warm[19]:>8.1f}{warm[37]:>8.1f}{same[37]:>8.1f}"
                )

            timed("/api/health")  # the first request of a process pays for its start-up
            for name in ("main", "many_lots"):
                run = runs[name]
                build = "read, first build"
                read(f"{name}: runs list", "/api/runs", build)
                read(f"{name}: summary", f"/api/runs/{run}/summary", build)
                read(
                    f"{name}: series 1200 px",
                    f"/api/runs/{run}/series?columns=relative,value&px=1200",
                    build,
                )
                read(f"{name}: lots", f"/api/runs/{run}/lots", build)
                read(f"{name}: realizations", f"/api/runs/{run}/realizations", build)
                read(f"{name}: trades", f"/api/runs/{run}/trades", build)
                read(f"{name}: tax years", f"/api/runs/{run}/tax-years", build)
                compute = "harvest and drift, first build"
                read(f"{name}: harvest", f"/api/runs/{run}/harvest", compute)
                read(f"{name}: drift", f"/api/runs/{run}/drift", compute)
            if "long" in runs:
                read(
                    "long: series 4,000 days, 1200 px",
                    f"/api/runs/{runs['long']}/series?columns=relative&px=1200",
                    "read, first build",
                )
            solves = []
            for k in range(6 if small else 20):
                took, _ = timed(f"/api/runs/{runs['main']}/rebalance?risk_aversion={50 + 25 * k}")
                solves.append(took)
            results["rebalance, 100 names"] = solves
            big = [
                timed(f"/api/runs/{runs['many_lots']}/rebalance?risk_aversion={100 + 50 * k}")[0]
                for k in range(3 if small else 8)
            ]
            results["exception: rebalance, 42,000 lots"] = big
            many = max(big)
        server.should_exit = True
        thread.join(timeout=10)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    print("request over loopback HTTP, ms:" + " " * 16 + "size    first  median    p95    304 p95")
    print("\n".join(rows))
    solves.sort()
    middle = solves[len(solves) // 2]
    print(
        f"  rebalance, {len(solves)} different settings, main: median {middle:.0f} ms, "
        f"max {solves[-1]:.0f} ms; many_lots ({len(big)} settings): max {many:.0f} ms"
    )
    missed = 0
    print("against the budget (worst case over the requests above):")
    for name, limit in API_BUDGET_MS.items():
        if not results[name]:
            continue  # the small set has no payload that size
        worst = max(results[name])
        ok = worst <= limit or small
        missed += not ok
        verdict = "met" if worst <= limit else "MISSED"
        print(f"  {name:<42}{worst:>9.1f} ms   budget {limit:>6.0f} ms   {verdict}")
    return 1 if missed else 0


def measure(setup: Callable[[], Work], repeats: int) -> tuple[float, int, float]:
    fn = setup()
    best, units = float("inf"), 0
    for _ in range(repeats):
        start = time.perf_counter()
        units = fn()
        best = min(best, time.perf_counter() - start)
    tracemalloc.start()
    fn()
    peak = tracemalloc.get_traced_memory()[1] / 2**20
    tracemalloc.stop()
    return best, units, peak


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save", action="store_true", help="record the baseline")
    mode.add_argument("--check", action="store_true", help="fail if slower than the baseline")
    mode.add_argument("--smoke", action="store_true", help="tiny sizes, no timing claims")
    mode.add_argument(
        "--optimizer", action="store_true", help="optimizer solve times and memory by size"
    )
    parser.add_argument(
        "--backtest", action="store_true", help="whole backtests and a study, one process each"
    )
    parser.add_argument(
        "--api", action="store_true", help="API response times over HTTP against their budget"
    )
    parser.add_argument("--backtest-case", help=argparse.SUPPRESS)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--only", action="append", help="scenario name; may be repeated")
    args = parser.parse_args(argv)
    if args.optimizer:
        optimizer_profile(OPTIMIZER_SIZES)
        return 0
    if args.backtest_case:
        _, full, small = BACKTESTS[args.backtest_case]
        print(json.dumps((small if args.smoke else full)()))
        return 0
    if args.backtest:
        return backtests(args.only, args.smoke)
    if args.api:
        return api_profile(args.smoke)

    chosen = [s for s in SCENARIOS if not args.only or s.name in args.only]
    results: dict[str, dict[str, float]] = {}
    for s in chosen:
        seconds, units, peak = measure(
            s.small if args.smoke else s.full, 1 if args.smoke else args.repeats
        )
        results[s.name] = {"seconds": round(seconds, 4), "units": units, "peak_mb": round(peak, 1)}
        rate = units / seconds if seconds > 0 else float("inf")
        print(f"{s.name:<20}{seconds:>9.3f} s{rate:>12,.0f} {s.unit}/s{peak:>9.1f} MB   {s.what}")

    if args.smoke:
        return 0 if args.only else backtests(None, True)
    if args.save:
        BASELINE.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"baseline written to {BASELINE}")
        return 0
    if args.check:
        if not BASELINE.exists():
            print("no baseline recorded on this machine; run with --save first", file=sys.stderr)
            return 2
        base = json.loads(BASELINE.read_text(encoding="utf-8"))
        slow = [
            f"{name}: {r['seconds']:.3f} s against {base[name]['seconds']:.3f} s"
            for name, r in results.items()
            if name in base and r["seconds"] > base[name]["seconds"] * TOLERANCE
        ]
        if slow:
            print("slower than the baseline:\n  " + "\n  ".join(slow), file=sys.stderr)
            return 1
        print("within the baseline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
