"""Worked examples: one flow each, every number computed by hand in the comments.

The markets are invented. Trading cost is zero unless an example says
otherwise, the default rates apply (short-term 40.8%, long-term 23.8%,
dividends 23.8%, ordinary 37%), and a scripted strategy makes exactly the
trades the example names, so nothing in the expected numbers comes from the
code under test.
"""

from __future__ import annotations

from fractions import Fraction

import polars as pl
import pytest

from openharvest.backtest.spec import Flow, TaxConfig
from tests.backtest_fixtures import D, Scripted, action, hand_market, row, run_hand


def test_dividend_is_cash_income_and_taxed_as_income() -> None:
    # 2 Jan: buy 1,000 shares at 100 with 200,000 in cash -> 100,000 left.
    # 4 Jan: ex-date of a 1.00 dividend, close 101. Cash 101,000; stock 101,000.
    days = [D("2024-01-02"), D("2024-01-03"), D("2024-01-04"), D("2024-01-05")]
    hand = hand_market(
        days,
        {1: [100, 100, 101, 101]},
        actions=[action(1, 1, days[2], "cash_dividend", cash=1.0)],
    )
    result = run_hand(
        hand, Scripted({days[0]: {"buy": {"1": 1000}}}), decide="daily", initial_cash=200_000
    )

    income = row(result, "dividend_income")
    assert (income["date"], income["shares"], income["amount"]) == (days[2], 1000.0, 1000.0)
    daily = result.tables["daily"]
    assert daily["dividends"].to_list() == [0.0, 0.0, 1000.0, 0.0]
    assert daily["cash"].to_list() == [100_000.0, 100_000.0, 101_000.0, 101_000.0]
    assert daily["value"].to_list() == [200_000.0, 200_000.0, 202_000.0, 202_000.0]
    # The account's return on the ex-date is the 2,000 gained on 200,000.
    assert daily["ret"][2] == pytest.approx(0.01, abs=1e-15)
    # The lot's basis is untouched by the dividend.
    assert result.ledger.basis() == 100_000
    # Tax owed: 1,000 x 23.8% = 238, not yet settled (the year has not ended).
    s = result.summary
    assert s["tax_due"] == pytest.approx(238.0)
    assert s["value_after_tax_due"] == pytest.approx(202_000 - 238)
    # Sold out: a further 1,000 short-term gain (101 against 100) at 40.8% = 408.
    assert s["liquidation_tax"] == pytest.approx(238 + 408)
    assert s["liquidation_value"] == pytest.approx(202_000 - 646)
    assert result.counters["actions_applied"] == 1


def test_spin_off_across_a_decision_day() -> None:
    # 2 Jan: buy 100 parent at 100 (basis 10,000).
    # 4 Jan: spin-off, 0.5 child per parent, 20% of basis to the child.
    #   Parent closes 80, child 44: 8,000 + 50 x 44 = 10,200.
    #   The decision that day sees two lots and sells the child:
    #   proceeds 2,200 less basis 2,000 = 200 short-term gain.
    # 5 Jan: sell the parent at 90: 9,000 less basis 8,000 = 1,000 gain.
    days = [D("2024-01-02"), D("2024-01-03"), D("2024-01-04"), D("2024-01-05")]
    hand = hand_market(
        days,
        {1: [100, 100, 80, 90], 2: [None, None, 44, 45]},
        actions=[action(1, 1, days[2], "spin_off", ratio=0.5, other_sid=2, basis_fraction=0.2)],
    )
    script = Scripted(
        {
            days[0]: {"buy": {"1": 100}},
            days[2]: {"sell": {"2": 50}},
            days[3]: {"sell": {"1": 100}},
        }
    )
    result = run_hand(hand, script, decide="daily", initial_cash=10_000)

    book = script.books[days[2]]
    assert book.symbols == ("1", "2")
    assert book.shares.tolist() == [100.0, 50.0]
    assert book.basis.tolist() == [8000.0, 2000.0]
    # The child was never bought: it keeps the parent's purchase date.
    assert book.age_days.tolist() == [2, 2]
    daily = result.tables["daily"]
    assert daily["value"].to_list() == [10_000.0, 10_000.0, 10_200.0, 11_200.0]
    child = row(result, "realization", sid=2)
    assert (child["proceeds"], child["basis"]) == (2200.0, 2000.0)
    assert child["acquired"] == days[0]
    parent = row(result, "realization", sid=1)
    assert (parent["proceeds"], parent["basis"]) == (9000.0, 8000.0)
    assert child["origin"] == parent["origin"]  # both trace to the one purchase
    assert result.summary["tax_due"] == pytest.approx(1200 * 0.408)
    # The child is outside the index when the decision sees it.
    assert result.counters["held_outside_index"] == 1


def test_cash_merger_realizes_a_long_term_gain() -> None:
    # 3 Jan 2023: buy 100 at 50 (5,000 of 6,000 cash).
    # 1 Feb 2024: acquired for 60 in cash. Held over a year: long-term gain
    #   of 6,000 - 5,000 = 1,000. Cash 1,000 + 6,000 = 7,000.
    # 15 Apr 2024: tax for 2023 settles: nothing was realized, nothing is paid.
    # End: 1,000 x 23.8% = 238 owed for 2024.
    days = [D("2023-01-03"), D("2023-06-01"), D("2024-02-01"), D("2024-04-15"), D("2024-04-16")]
    hand = hand_market(
        days,
        {1: [50, 55, None, None, None], 2: [10, 10, 10, 10, 10]},
        actions=[action(1, 1, days[2], "merger_cash", cash=60.0)],
        weights={0: {1: 0.5, 2: 0.5}},
    )
    result = run_hand(
        hand, Scripted({days[0]: {"buy": {"1": 100}}}), decide="daily", initial_cash=6000
    )

    real = row(result, "realization")
    assert real["kind"] == "merger_cash"
    assert (real["sold"], real["proceeds"], real["basis"]) == (days[2], 6000.0, 5000.0)
    assert real["long_term"] is True
    assert result.tables["daily"]["value"].to_list() == [6000.0, 6500.0, 7000.0, 7000.0, 7000.0]
    assert result.ledger.position("1") == 0
    first = row(result, "tax_year", year=2023)
    assert (first["tax"], first["settled"]) == (0.0, days[3])
    owed = row(result, "tax_year", year=2024)
    assert (owed["long_term"], owed["tax"], owed["settled"]) == (1000.0, 238.0, None)
    assert result.summary["value_after_tax_due"] == pytest.approx(7000 - 238)
    # Nothing is left to sell, so selling out changes nothing.
    assert result.summary["liquidation_value"] == pytest.approx(7000 - 238)


def test_delisting_pays_its_last_value_and_worthless_pays_nothing() -> None:
    # 2 Jan: buy 100 of each at 20 (4,000 of 5,000 cash).
    # 4 Jan: security 1 is delisted at 5.00 a share: 500 in, loss 1,500.
    #        security 2 is delisted with nothing: it is worthless, loss 2,000.
    days = [D("2024-01-02"), D("2024-01-03"), D("2024-01-04"), D("2024-01-05")]
    hand = hand_market(
        days,
        {1: [20, 8, None, None], 2: [20, 2, None, None], 3: [10, 10, 10, 10]},
        actions=[
            action(1, 1, days[2], "delisting", cash=5.0),
            action(2, 2, days[2], "delisting", cash=0.0),
        ],
        weights={0: {1: 0.4, 2: 0.4, 3: 0.2}},
    )
    result = run_hand(
        hand,
        Scripted({days[0]: {"buy": {"1": 100, "2": 100}}}),
        decide="daily",
        initial_cash=5000,
    )

    paid = row(result, "realization", sid=1)
    assert (paid["kind"], paid["sold"], paid["proceeds"], paid["basis"]) == (
        "delisting",
        days[2],
        500.0,
        2000.0,
    )
    nothing = row(result, "realization", sid=2)
    assert (nothing["kind"], nothing["sold"], nothing["proceeds"]) == (
        "worthless",
        days[2],
        0.0,
    )
    assert result.tables["daily"]["value"].to_list() == [5000.0, 2000.0, 1500.0, 1500.0]
    assert result.tables["daily"]["cash"][-1] == 1500.0
    # Both losses are short-term: -3,500 x 40.8% = a saving of 1,428.
    assert result.summary["tax_due"] == pytest.approx(-1428.0)
    assert result.counters["actions_applied"] == 2


def test_withdrawal_forces_sales() -> None:
    # 2 Jan: the no-harvest strategy puts 100,000 into the one index stock at 100.
    # 4 Jan: the price is 110 and 22,000 is withdrawn. Cash is zero, so 200
    #   shares must go: 22,000 raised, gain 200 x 10 = 2,000 short-term.
    days = [D("2024-01-02"), D("2024-01-03"), D("2024-01-04"), D("2024-01-05")]
    hand = hand_market(days, {1: [100, 105, 110, 110]})
    result = run_hand(
        hand,
        "no_harvest",
        decide=1000,  # only the first day is scheduled, and the day of the flow
        initial_cash=100_000,
        flows=(Flow(days[2], Fraction(-22_000)),),
    )

    daily = result.tables["daily"]
    assert daily["decision"].to_list() == [True, False, True, False]
    assert daily["flow"].to_list() == [0.0, 0.0, -22_000.0, 0.0]
    sales = result.tables["trade"].filter(pl.col("shares") < 0)
    # Shares trade on a grid of a millionth; the sale rounds up to cover the cash.
    assert -sales["shares"].sum() == pytest.approx(200.0, abs=1e-3)
    assert 0 <= daily["cash"][2] < 0.2
    assert daily["value"][2] == pytest.approx(110_000 - 22_000, abs=0.01)
    # The withdrawal is not a loss: the day's return is the price move alone.
    assert daily["ret"][2] == pytest.approx(110 / 105 - 1, abs=1e-9)
    assert result.summary["gains_recognized"] == pytest.approx(2000.0, abs=0.02)
    assert result.counters["negative_cash_days"] == 0


CARRY_DAYS = [
    D("2023-01-03"),
    D("2023-06-01"),
    D("2024-01-02"),
    D("2024-04-15"),
    D("2024-06-03"),
    D("2025-04-15"),
    D("2025-04-16"),
]


def carry_run(convention: str):  # type: ignore[no-untyped-def]
    # 2023: buy 1,000 A at 100, sell at 90: short-term loss 10,000.
    # 2024: buy 1,000 B at 50, sell at 52: short-term gain 2,000.
    hand = hand_market(
        CARRY_DAYS,
        {1: [100, 90, 90, 90, 90, 90, 90], 2: [50, 50, 50, 50, 52, 52, 52]},
        weights={0: {1: 0.5, 2: 0.5}},
    )
    script = Scripted(
        {
            CARRY_DAYS[0]: {"buy": {"1": 1000}},
            CARRY_DAYS[1]: {"sell": {"1": 1000}},
            CARRY_DAYS[2]: {"buy": {"2": 1000}},
            CARRY_DAYS[4]: {"sell": {"2": 1000}},
        }
    )
    return run_hand(
        hand, script, tax=TaxConfig(convention=convention), decide="daily", initial_cash=100_000
    )


def test_loss_carryforward_across_two_tax_years() -> None:
    result = carry_run("netted")
    # 2023: the 10,000 loss offsets 3,000 of ordinary income at 37%: a saving
    #   of 1,110, received when the year settles on 15 Apr 2024. 7,000 carries.
    y23 = row(result, "tax_year", year=2023)
    assert (y23["short_term"], y23["tax"], y23["carry_out_short"]) == (-10_000.0, -1110.0, 7000.0)
    assert y23["settled"] == CARRY_DAYS[3]
    # 2024: gain 2,000 less the 7,000 carried = -5,000: 3,000 used at 37%
    #   (1,110 again, on 15 Apr 2025), 2,000 carries on.
    y24 = row(result, "tax_year", year=2024)
    assert (y24["carry_in_short"], y24["short_term"]) == (7000.0, 2000.0)
    assert (y24["tax"], y24["carry_out_short"], y24["settled"]) == (-1110.0, 2000.0, CARRY_DAYS[5])
    # 2025: nothing happens; the last 2,000 is worth 740, owed and unsettled.
    y25 = row(result, "tax_year", year=2025)
    assert (y25["carry_in_short"], y25["tax"], y25["carry_out_short"]) == (2000.0, -740.0, 0.0)
    assert y25["settled"] is None
    daily = result.tables["daily"]
    assert daily["tax_paid"].to_list() == [0, 0, 0, -1110.0, 0, -1110.0, 0]
    # Cash: 100,000 - 10,000 + 2,000 + 1,110 + 1,110.
    assert daily["cash"][-1] == 94_220.0
    assert result.summary["taxes_paid"] == -2220.0
    assert result.summary["tax_due"] == -740.0
    # A tax saving paid into the account is not investment return.
    assert daily["ret"][3] == 0.0


def test_the_unlimited_convention_takes_each_year_at_its_own_rate() -> None:
    result = carry_run("unlimited")
    y23 = row(result, "tax_year", year=2023)
    assert (y23["tax"], y23["carry_out_short"]) == (-4080.0, 0.0)  # -10,000 x 40.8%
    y24 = row(result, "tax_year", year=2024)
    assert (y24["tax"], y24["carry_in_short"]) == (816.0, 0.0)  # 2,000 x 40.8%
    assert result.tables["daily"]["cash"][-1] == 100_000 - 10_000 + 2_000 + 4080 - 816


def test_wash_sale_caused_by_a_contribution() -> None:
    # 2 Jan: buy 100 at 100.
    # 3 Jan: 9,000 is withdrawn; the 100 shares are sold at 90: loss 1,000.
    # 4 Jan: 5,000 is contributed and 50 shares are bought at 92, inside 30
    #   days of the loss: half the loss (500) is disallowed and moves into the
    #   new lot, whose basis is 50 x 92 + 500 = 5,100. The sold shares were
    #   held one day, so the new lot's holding period starts one day before
    #   its purchase: 3 Jan.
    days = [D("2024-01-02"), D("2024-01-03"), D("2024-01-04"), D("2024-01-05")]
    hand = hand_market(days, {1: [100, 90, 92, 92]})
    script = Scripted(
        {
            days[0]: {"buy": {"1": 100}},
            days[1]: {"sell": {"1": 100}},
            days[2]: {"buy": {"1": 50}},
        }
    )
    result = run_hand(
        hand,
        script,
        decide="daily",
        initial_cash=10_000,
        flows=(Flow(days[1], Fraction(-9000)), Flow(days[2], Fraction(5000))),
    )

    real = row(result, "realization")
    assert (real["proceeds"], real["basis"]) == (9000.0, 10_000.0)
    assert (real["wash_shares"], real["disallowed"]) == (50.0, 500.0)
    (lot,) = result.ledger.lots()
    assert (lot.qty, lot.basis, lot.holding_start) == (50, 5100, days[1])
    assert result.tables["daily"]["cash"].to_list() == [0.0, 0.0, 400.0, 400.0]
    # Only the allowed half counts: -500 x 40.8% = -204.
    assert result.summary["disallowed"] == 500.0
    assert result.summary["losses_recognized"] == 500.0
    assert result.summary["tax_due"] == pytest.approx(-204.0)
    # The book the strategy saw on 4 Jan said the purchase would be a wash sale.
    assert script.books[days[2]].buy_blocked.tolist() == [True]
