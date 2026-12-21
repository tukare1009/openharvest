"""Properties that hold for any market, strategy and schedule of flows.

The markets are small synthetic ones with corporate actions of every kind
at many times their usual rate, so each example meets several of them.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np
import polars as pl
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from openharvest.backtest import strategies, synth
from openharvest.backtest.engine import Engine, Result
from openharvest.backtest.spec import Flow, RunConfig, StrategySpec, TaxConfig
from tests.examples import examples

EVENTFUL = {
    "splits": 20.0,
    "stock_dividends": 8.0,
    "returns_of_capital": 12.0,
    "spin_offs": 10.0,
    "cash_mergers": 10.0,
    "stock_mergers": 10.0,
    "delistings": 8.0,
    "worthless": 4.0,
    "ticker_changes": 5.0,
    "id_changes": 5.0,
    "suspect_distributions": 4.0,
    "rebuild_every": 21,
}
# With several actions on one security-day, securities that stop pricing
# without a row, and spin-off children that start trading late.
CROWDED = {**EVENTFUL, "same_day": 8.0, "quiet_endings": 3.0, "late_children": 0.5}


@st.composite
def cases(draw: st.DrawFn) -> dict[str, Any]:
    n_days = draw(st.integers(30, 90))
    flows = draw(
        st.lists(
            st.tuples(st.integers(1, n_days - 1), st.integers(-40_000, 40_000)),
            max_size=4,
            unique_by=lambda f: f[0],
        )
    )
    return {
        "market": synth.SynthSpec(
            n_index=draw(st.integers(3, 8)),
            n_days=n_days,
            seed=draw(st.integers(0, 10_000)),
            **draw(st.sampled_from([EVENTFUL, CROWDED])),  # type: ignore[arg-type]
        ),
        "strategy": draw(st.sampled_from(strategies.NAMES)),
        "decide": draw(st.sampled_from(["daily", "weekly", "monthly", 3])),
        "cost": draw(st.sampled_from([Fraction(0), Fraction(5, 10000), Fraction(1, 100)])),
        "convention": draw(st.sampled_from(["unlimited", "netted"])),
        "min_trade": draw(st.sampled_from([100.0, 0.0])),
        "flows": flows,
        "fill_lag": draw(st.sampled_from([0, 0, 1])),
    }


def simulate(case: dict[str, Any]) -> tuple[synth.SynthMarket, Result]:
    market = synth.make(case["market"])
    days = market.panel.dates
    tax = TaxConfig(convention=case["convention"])
    cfg = RunConfig(
        decide=case["decide"],
        cost_rate=case["cost"],
        initial_cash=Fraction(100_000),
        flows=tuple(Flow(days[d], Fraction(a)) for d, a in case["flows"] if a),
        checkpoint_every=0,
        fill_lag=case.get("fill_lag", 0),
        min_trade=case.get("min_trade", 100.0),
    )
    optimizer = strategies.make(
        StrategySpec(case["strategy"]), tax=tax, cost_rate=cfg.cost_rate, min_trade=cfg.min_trade
    )
    return market, Engine(market.panel, market.index, market.risk, optimizer, tax, cfg).run()


def check(case: dict[str, Any]) -> None:
    # Finishing at all is the first property: the engine checks cash, shares,
    # basis and value every day and stops on any difference, and it stops if
    # the ledger refuses a trade list or an action.
    market, result = simulate(case)
    daily = result.tables["daily"]
    ledger = result.ledger

    # The end value, from the ledger's lots and the last closes alone.
    close = market.panel.close
    column = {s: j for j, s in enumerate(market.panel.symbols)}
    stock = 0.0
    for symbol in ledger.symbols():
        series = close[:, column[symbol]]
        seen = series[np.isfinite(series)]
        stock += float(ledger.position(symbol)) * (float(seen[-1]) if len(seen) else 0.0)
    # (A security received in an action and never priced is marked at the
    # action's stated price, which the closes do not hold.)
    if result.counters["unpriced_receipts"] == 0:
        assert daily["value"][-1] == pytest.approx(stock + daily["cash"][-1], rel=1e-9, abs=1e-6)

    # Cash, from the ledger's totals and the flows and tax the tables record.
    flows = Fraction(100_000) + sum((Fraction(a) for _, a in case["flows"]), Fraction(0))
    moved = (
        ledger.proceeds_received
        + ledger.capital_returned
        + ledger.income_received
        - ledger.cost_paid
    )
    assert daily["cash"][-1] == pytest.approx(
        float(flows + moved) - daily["tax_paid"].sum(), rel=1e-9, abs=1e-6
    )

    # Tax booked on each decision's trades against the strategy's own forecast.
    decisions = daily.filter(pl.col("decision") & pl.col("predicted_tax").is_not_null())
    gap = (decisions["predicted_tax"] - decisions["booked_tax"]).abs().max() or 0.0
    late = bool(case.get("fill_lag"))
    if late:
        pass  # booked a day later at other prices: the forecast is of another list
    elif case["strategy"] == "index_tracker" or result.summary["disallowed"] > 0:
        # A strategy that washes its own losses forecasts tax as if it had not:
        # the gap is at most the top rate on what was disallowed.
        assert gap <= 0.408 * result.summary["disallowed"] + 1e-6
    else:
        assert gap < 1e-6
    if (
        case["strategy"] in ("threshold", "tax_aware")
        and not late
        and not any(a < 0 for _, a in case["flows"])
    ):
        # Harvesters never wash a loss unless a withdrawal forces their hand.
        assert result.summary["disallowed"] == 0.0

    # The same inputs give the same tables.
    _, again = simulate(case)
    for name, table in result.tables.items():
        assert table.equals(again.tables[name]), name
    assert again.summary == result.summary


def test_a_forced_sale_is_forecast_as_it_is_booked() -> None:
    # Found by the long property run: a withdrawal added a forced sale to a
    # rebalancing sale of the same lot, the two share counts summed in floats
    # to a hair under a grid point, and the booking sold a millionth of a
    # share less than the forecast assumed.
    check(
        {
            "market": synth.SynthSpec(n_index=3, n_days=57, seed=3, **EVENTFUL),  # type: ignore[arg-type]
            "strategy": "index_tracker",
            "decide": "daily",
            "cost": Fraction(1, 2000),
            "convention": "unlimited",
            "flows": [(17, -568)],
        }
    )


@settings(max_examples=8, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(cases())
def test_runs_conserve_reconcile_and_repeat(case: dict[str, Any]) -> None:
    check(case)


@pytest.mark.slow
@settings(max_examples=examples(250), deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(cases())
def test_runs_conserve_reconcile_and_repeat_many(case: dict[str, Any]) -> None:
    check(case)
