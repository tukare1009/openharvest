"""Benchmarks with fixed seeds and sizes, and a check against a recorded baseline.

    uv run python -m benchmarks.run            # run and print
    uv run python -m benchmarks.run --save     # record this machine's baseline
    uv run python -m benchmarks.run --check    # fail if slower than the baseline
    uv run python -m benchmarks.run --smoke    # tiny sizes: only proves they run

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
import json
import sys
import time
import tracemalloc
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from openharvest import Ledger, Method, smoke
from openharvest.lotbook import export_lots
from openharvest.synthetic import make_market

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
)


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
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--only", action="append", help="scenario name; may be repeated")
    args = parser.parse_args(argv)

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
        return 0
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
