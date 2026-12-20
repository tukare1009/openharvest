"""The runs the workbench is built, tested and reviewed on: real engine output, one command.

    uv run python -m openharvest.api.fixtures --out web/.fixtures            # the review set
    uv run python -m openharvest.api.fixtures --out <folder> --preset small  # tests and CI

Every run is the real backtester on the synthetic market with fixed seeds, so
the same command gives the same runs. Nothing is invented: the hard cases the
screens have to handle are found in what the engine produced, and
``cases.json`` records where (which run, which day, which settings) and what
the engine answered there. A case the engine did not produce is recorded as
missing, not faked.

Synthetic prices show the mechanics only; they say nothing about real markets.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from ..backtest.market import BacktestError
from ..backtest.run import execute
from ..backtest.spec import Flow, MarketSpec, RunConfig, RunSpec, StrategySpec, TaxConfig
from ..backtest.synth import SynthSpec
from ..data.atomic import write_json
from . import compute
from .errors import ApiError
from .store import Store

CASES = "cases.json"
COST = "0.0005"  # five basis points a side


@dataclass(frozen=True)
class Preset:
    """Sizes of the fixture set."""

    stocks: int  # index size of the main market
    days: int
    many_stocks: int  # the market of the many-lots run
    many_days: int
    long_days: int  # the long run for chart budgets; 0 leaves it out


PRESETS = {
    # A few seconds: what the tests and CI use.
    "small": Preset(stocks=40, days=300, many_stocks=60, many_days=120, long_days=0),
    # About a minute: what the screens are reviewed on. 42,000 open lots in the
    # many-lots run and a 4,000-day series in the long one.
    "review": Preset(stocks=100, days=1260, many_stocks=500, many_days=600, long_days=4000),
}


def specs(preset: Preset) -> dict[str, RunSpec]:
    """The runs of a preset, by the name ``cases.json`` gives them."""
    market = MarketSpec(synth=SynthSpec(n_index=preset.stocks, n_days=preset.days, seed=0))
    cfg = RunConfig(cost_rate=COST)  # type: ignore[arg-type]
    tax = TaxConfig()
    main = RunSpec(market=market, strategy=StrategySpec("tax_aware"), tax=tax, run=cfg)
    first = SynthSpec().start
    # A withdrawal about two fifths of the way in, larger than the cash on
    # hand, with fills a day late: cash is negative at that day's close.
    out_day = date.fromordinal(first.toordinal() + int(preset.days * 0.4 * 7 / 5))
    flagged = SynthSpec(
        n_index=preset.stocks, n_days=preset.days, seed=1, suspect_distributions=4.0
    )
    out = {
        "main": main,
        "threshold": replace(main, strategy=StrategySpec("threshold")),
        "no_harvest": replace(main, strategy=StrategySpec("no_harvest")),
        "unlimited": replace(main, tax=TaxConfig(convention="unlimited")),
        "withdrawal": replace(
            main,
            run=replace(cfg, fill_lag=1, flows=(Flow(out_day, -150_000),)),  # type: ignore[arg-type]
        ),
        # Stops at the first flagged distribution on a held security: a real failure.
        "failed": replace(
            main, market=MarketSpec(synth=flagged), run=replace(cfg, refuse_flagged=True)
        ),
        # No smallest trade: every dividend is reinvested in every name, so the
        # book has tens of thousands of lots and every loss is inside a wash window.
        "many_lots": RunSpec(
            market=MarketSpec(
                synth=SynthSpec(n_index=preset.many_stocks, n_days=preset.many_days, seed=0)
            ),
            strategy=StrategySpec("threshold"),
            tax=tax,
            run=RunConfig(min_trade=0.0),
        ),
    }
    # Securities that stop pricing with no exit row, held by an account that
    # never sells: positions carried at a stale mark.
    quiet = SynthSpec(
        n_index=preset.stocks, n_days=min(preset.days, 504), seed=2, quiet_endings=4.0
    )
    out["quiet"] = replace(
        main, market=MarketSpec(synth=quiet), strategy=StrategySpec("no_harvest")
    )
    if preset.long_days:
        out["long"] = RunSpec(
            market=MarketSpec(synth=SynthSpec(n_index=50, n_days=preset.long_days, seed=3)),
            strategy=StrategySpec("no_harvest"),
            tax=tax,
            run=cfg,
        )
    return out


def _first_stale_day(store: Store, run_id: str, tries: int = 12) -> str | None:
    """A day on which the account holds a security with no close, if the run has one."""
    sources = store.sources(run_id)
    daily = store.tables(run_id)["daily"]
    first, last = daily["date"][0], daily["date"][-1]
    close = sources.market.close
    gone = np.isfinite(close[:-1]) & ~np.isfinite(close[1:])
    days = sorted({int(d) + 1 for d in np.flatnonzero(gone.any(axis=1))})
    for day in days:
        on = sources.market.dates[day]
        if not first < on <= last:
            continue
        if tries == 0:
            break
        tries -= 1
        account = store.account(run_id, on)
        if bool((account.stale & (account.position > 0)).any()):
            return on.isoformat()
    return None


def find_cases(store: Store, runs: dict[str, str | None]) -> dict[str, Any]:
    """Where each hard case is in the runs, and what the engine says there."""
    cases: dict[str, Any] = {}

    def attempt(name: str, find: Callable[[], dict[str, Any] | None]) -> None:
        try:
            found = find()
        except ApiError as err:
            found = None
            cases[name] = {"found": False, "why": err.message}
            return
        cases[name] = {"found": True, **found} if found else {"found": False}

    main, many, out = runs.get("main"), runs.get("many_lots"), runs.get("withdrawal")

    def proposal(run: str, day: str | None, **settings: float) -> dict[str, Any]:
        on = date.fromisoformat(day) if day else None
        result = compute.rebalance(store.account(run, on), dict(settings))
        return {
            "run": run,
            "day": day,
            "settings": settings,
            "status": result["status"],
            "reason": result["reason"],
        }

    def negative_cash() -> dict[str, Any] | None:
        assert out is not None
        daily = store.tables(out)["daily"]
        below = daily.filter(daily["cash"] < 0)
        if not len(below):
            return None
        worst = below.sort("cash").row(0, named=True)
        return {"run": out, "day": worst["date"].isoformat(), "cash": float(worst["cash"])}

    def missing_price() -> dict[str, Any] | None:
        for run in (runs.get("quiet"), many, main):
            if run is None:
                continue
            day = _first_stale_day(store, run)
            if day is not None:
                return {"run": run, "day": day}
        return None

    def all_blocked() -> dict[str, Any] | None:
        # In the run with no smallest trade every name is bought again each
        # week, so from the second purchase on every loss is inside a window.
        assert many is not None
        days = store.tables(many)["daily"]["date"]
        for k in (*range(6, min(len(days), 40), 5), len(days) - 1):
            on = days[k]
            totals = compute.harvest(store.account(many, on))["totals"]
            if totals["lots"] > 0 and totals["available"] == 0:
                return {"run": many, "day": on.isoformat(), "lots": totals["lots"]}
        return None

    def with_status(want: str, tries: list[Callable[[], dict[str, Any]]]) -> dict[str, Any] | None:
        for make in tries:
            found = make()
            if found["status"] == want:
                return found
        return None

    assert main is not None
    held = store.account(main)
    names = int((held.position > 0).sum())
    attempt("negative_cash", negative_cash)
    attempt("missing_price", missing_price)
    attempt("all_blocked", all_blocked)
    attempt(
        "many_lots",
        lambda: {"run": many, "lots": store.account(many).book.n_lots} if many else None,
    )
    attempt(
        "relaxed",
        lambda: with_status(
            "relaxed", [lambda: proposal(main, None, max_names=max(names // 2, 1))]
        ),
    )
    plain = runs.get("no_harvest")
    attempt(
        "fallback",
        lambda: with_status(
            "fallback",
            [
                lambda: proposal(main, None, max_iterations=1, risk_aversion=10),
                lambda: proposal(main, None, max_iterations=1, risk_aversion=0),
                lambda: (
                    proposal(plain, None, max_iterations=1, risk_aversion=0)
                    if plain
                    else {"status": ""}
                ),
            ],
        ),
    )

    def hold() -> dict[str, Any] | None:
        tries: list[Callable[[], dict[str, Any]]] = [
            lambda: proposal(main, None, max_iterations=1),
            lambda: proposal(main, None, max_iterations=1, turnover_cap=0.0),
            # With risk weighed this heavily the threshold rule cannot beat holding.
            lambda: proposal(main, None, max_iterations=1, risk_aversion=100_000),
        ]
        tries += [
            (lambda run=run: proposal(run, None, max_iterations=1))
            for run in (runs.get("threshold"), many)
            if run
        ]
        negative = cases.get("negative_cash", {})
        if negative.get("found"):
            tries.insert(0, lambda: proposal(negative["run"], negative["day"], max_iterations=1))
        return with_status("hold", tries)

    attempt("hold", hold)
    return cases


def build(out: Path, preset: str = "review", log: Callable[[str], None] = print) -> dict[str, Any]:
    """Run the preset into ``out`` (finished runs are kept) and write ``cases.json``."""
    started = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    runs: dict[str, str | None] = {}
    for name, spec in specs(PRESETS[preset]).items():
        clock = time.perf_counter()
        try:
            outcome = execute(spec, out)
        except BacktestError as err:
            if name != "failed":
                raise
            runs[name] = spec.run_id()
            log(f"  {name}: {spec.run_id()} stopped as intended: {str(err)[:90]}")
            continue
        if name == "failed":
            raise RuntimeError(
                "the run that is meant to fail finished: no flagged distribution met a holding"
            )
        runs[name] = outcome.run_id
        seconds = time.perf_counter() - clock
        log(f"  {name}: {outcome.run_id} {outcome.state} in {seconds:.1f} s")
    store = Store(out)
    cases = find_cases(store, runs)
    result = {
        "preset": preset,
        "note": "Synthetic market: these runs show the mechanics only.",
        "runs": runs,
        "cases": cases,
    }
    write_json(out / CASES, result)
    for name, case in cases.items():
        log(f"  case {name}: {'found' if case.get('found') else 'NOT FOUND'}")
    log(f"fixtures in {out} ({time.perf_counter() - started:.1f} s)")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m openharvest.api.fixtures", description=__doc__)
    parser.add_argument("--out", required=True, help="folder to hold the runs")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="review")
    args = parser.parse_args(argv)
    result = build(Path(args.out), args.preset)
    print(json.dumps(result["runs"], indent=1))
    missing = [k for k, v in result["cases"].items() if not v.get("found")]
    if missing:
        print(f"cases not produced by these runs: {', '.join(missing)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
