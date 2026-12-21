"""Filling a day late: ``fill_lag=1``.

By default a trade list is booked at the closes it was decided on. With a lag
of one day it is booked at the next day's closes, after that day's corporate
actions, flows and tax, restated for what happened in between.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import polars as pl
import pytest

from openharvest.backtest import synth
from openharvest.backtest.spec import Flow
from tests.backtest_fixtures import Scripted, action, hand_market, row, run_hand, weekdays

DAYS = weekdays("2024-01-02", 6)


def lagged(closes: Any, script: Any, actions: Any = (), **config: Any) -> Any:
    even = {sid: 1.0 / len(closes) for sid in closes}
    hand = hand_market(DAYS, closes, actions=list(actions), weights={0: even})
    config.setdefault("initial_cash", 1000)
    return run_hand(hand, Scripted(script), decide="daily", fill_lag=1, **config)


def test_a_list_is_booked_at_the_next_days_closes() -> None:
    # Decided on the first day at 100, filled on the second at 104.
    result = lagged({1: [100, 104, 104, 104, 104, 104]}, {DAYS[0]: {"buy": {"1": 5}}})
    trade = row(result, "trade")
    assert (trade["date"], trade["shares"], trade["price"]) == (DAYS[1], 5.0, 104.0)
    daily = result.tables["daily"]
    # The day of the decision shows nothing; the fill day carries the trade.
    # (Every later day fills the empty list of the day before.)
    assert daily["decision"].to_list() == [False, True, True, True, True, True]
    assert daily["traded"].to_list() == [0, 520.0, 0, 0, 0, 0]
    assert daily["value"].to_list() == [1000.0] * 6
    assert result.counters["decisions"] == 6 and result.counters["orders_unfilled"] == 1
    # The same script filled at once pays 100 and gains the 4%.
    hand = hand_market(DAYS, {1: [100, 104, 104, 104, 104, 104]})
    at_once = run_hand(
        hand, Scripted({DAYS[0]: {"buy": {"1": 5}}}), decide="daily", initial_cash=1000
    )
    assert at_once.tables["daily"]["value"][-1] == 1020.0


def test_purchases_are_scaled_to_the_cash_there_is_at_the_fill() -> None:
    # 10 shares at 100 would take all the cash; at the fill they cost 1,250.
    result = lagged({1: [100, 125, 125, 125, 125, 125]}, {DAYS[0]: {"buy": {"1": 10}}})
    trade = row(result, "trade")
    assert trade["shares"] == pytest.approx(8.0, abs=1e-5) and trade["shares"] <= 8.0
    assert result.counters["orders_scaled_down"] == 1
    assert 0 <= result.tables["daily"]["cash"][-1] < 0.01
    assert result.counters["negative_cash_days"] == 0


def test_a_withdrawal_on_the_fill_day_comes_out_first() -> None:
    result = lagged(
        {1: [100] * 6},
        {DAYS[0]: {"buy": {"1": 10}}},
        flows=(Flow(DAYS[1], Fraction(-400)),),
    )
    assert row(result, "trade")["shares"] == pytest.approx(6.0, abs=1e-5)
    assert result.tables["daily"]["flow"][1] == -400.0
    assert result.counters["negative_cash_days"] == 0


def test_a_split_between_decision_and_fill_restates_the_list() -> None:
    # Day 0: buy 10 of A and 4 of B (filled day 1). Day 2: decide to sell 5 of
    # the 10 A and buy 2 more B. Day 3: both split two for one before the fill:
    # half the lot is now 10 shares, and 2 B are 4.
    result = lagged(
        {1: [100, 100, 100, 50, 50, 50], 2: [20, 20, 20, 10, 10, 10]},
        {
            DAYS[0]: {"buy": {"1": 10, "2": 4}},
            DAYS[2]: {"sell": {"1": 5}, "buy": {"2": 2}},
        },
        actions=[
            action(1, 1, DAYS[3], "split", ratio=2.0),
            action(2, 2, DAYS[3], "split", ratio=2.0),
        ],
        initial_cash=2000,
    )
    trades = result.tables["trade"].filter(pl.col("date") == DAYS[3]).sort("sid")
    assert trades.select("sid", "shares", "price").rows() == [(1, -10.0, 50.0), (2, 4.0, 10.0)]
    assert (result.ledger.position("1"), result.ledger.position("2")) == (10, 12)
    assert result.counters["order_lines_dropped"] == 0
    assert result.tables["daily"]["value"].to_list() == [2000.0] * 6


def test_lines_that_cannot_be_booked_at_the_fill_are_dropped() -> None:
    # Decided on day 2: sell A, buy B and C. On day 3 A is bought out for cash
    # (its lot is gone), B has no price, and C is fine.
    result = lagged(
        {
            1: [100, 100, 100, None, None, None],
            2: [20, 20, 20, None, 20, 20],
            3: [10] * 6,
        },
        {
            DAYS[0]: {"buy": {"1": 5}},
            DAYS[2]: {"sell": {"1": 5}, "buy": {"2": 3, "3": 7}},
        },
        actions=[action(1, 1, DAYS[3], "merger_cash", cash=101.0)],
    )
    assert result.counters["order_lines_dropped"] == 2
    booked = result.tables["trade"].filter(pl.col("date") == DAYS[3])
    assert booked.select("sid", "shares").rows() == [(3, 7.0)]
    assert row(result, "realization")["kind"] == "merger_cash"


def test_a_name_neutralised_on_the_fill_day_is_not_traded() -> None:
    result = lagged(
        {1: [100, 100, 70, 70, 70, 70], 2: [10] * 6},
        {DAYS[1]: {"buy": {"1": 2, "2": 5}}},
        actions=[
            action(1, 1, DAYS[2], "cash_dividend", cash=30.0, source="v:suspect_distribution")
        ],
    )
    assert result.tables["trade"].select("sid", "shares").rows() == [(2, 5.0)]
    assert result.counters["order_lines_dropped"] == 1


@pytest.mark.parametrize("strategy", ["threshold", "tax_aware", "index_tracker", "no_harvest"])
def test_every_strategy_runs_with_a_lag_and_every_check_holds(strategy: str) -> None:
    # The engine's daily reconciliation of cash, shares, basis, proceeds and
    # value runs as always; finishing is passing it.
    made = synth.make(synth.SynthSpec(n_index=20, n_days=300, seed=4, same_day=10.0))
    hand: Any = type("M", (), {"panel": made.panel, "index": made.index, "risk": made.risk})()
    flows = (Flow(made.panel.dates[150], Fraction(-200_000)),)
    late = run_hand(hand, strategy, decide="weekly", cost_rate="0.0005", fill_lag=1, flows=flows)
    now = run_hand(hand, strategy, decide="weekly", cost_rate="0.0005", flows=flows)
    assert late.counters["decisions"] >= now.counters["decisions"] - 1
    daily = late.tables["daily"]
    # A fill is the day after its decision: no trade on the first day.
    assert daily["traded"][0] == 0.0 and daily["traded"][1] > 0.0
    # A harvester can now wash a little: a sale decided at a gain can fill at
    # a loss beside shares bought in the last 30 days. It stays small.
    assert late.summary["disallowed"] <= 0.001 * late.summary["losses_recognized"] + 150.0
    # Apart from the first day, which a late fill spends in cash, a day's
    # delay moves the result a little. (The threshold harvester on 20 names
    # tracks to about 6% a year, and which names it sells depends on the day.)
    excess = (daily["ret"] - daily["index_ret"])[2:].sum()
    base = (now.tables["daily"]["ret"] - now.tables["daily"]["index_ret"])[2:].sum()
    assert excess == pytest.approx(base, abs=0.15 if strategy == "threshold" else 0.03)
    # The withdrawal leaves cash negative for the one day it takes to fill the sales.
    assert late.counters["negative_cash_days"] <= 1 + now.counters["negative_cash_days"]


def test_names_left_out_of_a_decision_are_counted_once_when_the_fill_is_a_day_late() -> None:
    # Security 2 has no price on the third day; security 3 is under a dollar
    # on the first two. Counted at the decision, not again at the fill.
    closes = {1: [10] * 6, 2: [20, 20, None, 22, 22, 22], 3: [0.5, 0.5, 2, 2, 2, 2]}
    counts = []
    for lag in (0, 1):
        hand = hand_market(DAYS, closes, weights={0: {1: 0.5, 2: 0.3, 3: 0.2}})
        result = run_hand(hand, Scripted({}), decide="daily", fill_lag=lag, initial_cash=1000)
        counts.append((result.counters["missing_price_names"], result.counters["low_price_names"]))
    assert counts == [(1, 2), (1, 2)]
