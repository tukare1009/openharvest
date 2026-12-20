"""The engine's stated rules, each with its counter, and the conservation checks.

Every case the engine has to decide (no price, no risk estimate, a name
leaving, an action on something not held, cash below zero, a trade list that
is not a plain success) is shown here doing what ``docs/backtest.md`` says it
does and counting that it did.
"""

from __future__ import annotations

import dataclasses
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from openharvest.backtest import run as run_module
from openharvest.backtest.engine import ConservationError, Engine
from openharvest.backtest.market import BacktestError
from openharvest.backtest.panels import Sources, describe
from openharvest.backtest.spec import Flow, RunConfig, RunSpec, TaxConfig
from openharvest.interfaces import SolveStatus
from tests.backtest_fixtures import (
    D,
    Hand,
    Scripted,
    action,
    engine_for,
    hand_market,
    row,
    run_hand,
    weekdays,
)

DAYS = weekdays("2024-01-02", 6)


def test_a_member_without_a_price_on_a_decision_day_is_left_out_of_the_target() -> None:
    # Security 3 does not trade on the third day. It keeps its last mark, the
    # strategy sees no price and no target for it, and the rest of the target
    # is scaled to sum to one.
    hand = hand_market(
        DAYS,
        {1: [10] * 6, 2: [20] * 6, 3: [30, 30, None, 33, 33, 33]},
        weights={0: {1: 0.5, 2: 0.3, 3: 0.2}},
    )
    script = Scripted({DAYS[0]: {"buy": {"1": 50, "2": 15, "3": 6}}})
    result = run_hand(hand, script, decide="daily", initial_cash=1000)

    seen = script.inputs[DAYS[2]]
    assert np.isnan(seen["prices"][2])
    assert seen["target"].tolist() == pytest.approx([0.625, 0.375, 0.0])
    assert result.counters["missing_price_names"] == 1
    assert result.counters["stale_marks"] == 1
    # Valued at the last close while it does not trade, then at the new one.
    assert result.tables["daily"]["value"].to_list() == [1000, 1000, 1000, 1018, 1018, 1018]
    # A trade in it that day cannot be booked, and the run stops saying so.
    bad = Scripted({DAYS[0]: {"buy": {"3": 6}}, DAYS[2]: {"sell": {"3": 6}}})
    with pytest.raises(BacktestError, match="2024-01-04: the trade list could not be booked"):
        run_hand(hand, bad, decide="daily", initial_cash=1000)


def test_a_security_the_risk_model_does_not_cover_gets_a_cautious_stand_in() -> None:
    hand = hand_market(
        DAYS,
        {1: [10] * 6, 2: [20] * 6, 3: [30] * 6},
        weights={0: {1: 0.5, 2: 0.3, 3: 0.2}},
        risk_for=[1, 2],
    )
    script = Scripted({})
    result = run_hand(hand, script, decide="daily", initial_cash=1000)

    risk = script.inputs[DAYS[0]]["risk"]
    assert risk.symbols == ("1", "2", "3")
    # Mean exposure of the covered names; 95th percentile of their specific
    # variances (0.05 and 0.09 -> 0.088).
    assert risk.exposures[2].tolist() == [1.0]
    assert risk.specific_var[2] == pytest.approx(0.088)
    assert result.counters["uncovered_names"] == len(DAYS)


def test_a_name_leaving_the_index_is_sold_at_the_rebuild() -> None:
    # The index drops security 2 with effect from the third day. The index
    # moves at that day's close and so does the account.
    hand = hand_market(
        DAYS,
        {1: [10] * 6, 2: [20, 20, 22, 22, 22, 22]},
        weights={0: {1: 0.5, 2: 0.5}, 2: {1: 1.0}},
    )
    result = run_hand(hand, "no_harvest", decide=1000, initial_cash=10_000)

    daily = result.tables["daily"]
    # Day three is a decision day only because the index is rebuilt on it.
    assert daily["decision"].to_list() == [True, False, True, False, False, False]
    sale = row(result, "realization")
    assert (sale["sid"], sale["sold"]) == (2, DAYS[2])
    assert sale["proceeds"] == pytest.approx(5500, abs=0.01)  # 250 shares at 22
    assert result.ledger.position("2") == 0
    assert result.counters["held_outside_index"] == 1
    # The index earned security 2's last-day return on the old weights.
    assert daily["index_ret"][2] == pytest.approx(0.05)
    assert daily["ret"][2] == pytest.approx(0.05, abs=1e-6)


def test_a_delisting_between_decisions_is_booked_on_its_day() -> None:
    hand = hand_market(
        DAYS,
        {1: [10] * 6, 2: [20, 20, None, None, None, None]},
        actions=[action(1, 2, DAYS[2], "delisting", cash=18.0)],
        weights={0: {1: 0.5, 2: 0.5}},
    )
    result = run_hand(hand, "no_harvest", decide=4, initial_cash=10_000)

    daily = result.tables["daily"]
    assert daily["decision"].to_list() == [True, False, False, False, True, False]
    sale = row(result, "realization")
    assert (sale["kind"], sale["sold"]) == ("delisting", DAYS[2])
    # 250 shares at 18 sit in cash until the next decision spends them.
    assert daily["cash"][2] == pytest.approx(4500, abs=0.01)
    assert daily["cash"][3] == pytest.approx(4500, abs=0.01)
    assert daily["cash"][4] < 1.0
    assert result.counters["decisions"] == 2


def test_tax_that_takes_cash_below_zero_forces_a_decision() -> None:
    # A 10.00 dividend on 100 shares is reinvested; the 238 of tax on it
    # falls due on 15 April with no cash in the account.
    days = [D("2023-01-03"), D("2023-06-01"), D("2023-06-02"), D("2024-04-15"), D("2024-04-16")]
    hand = hand_market(
        days,
        {1: [100, 100, 100, 100, 100]},
        actions=[action(1, 1, days[1], "cash_dividend", cash=10.0)],
    )
    result = run_hand(hand, "no_harvest", decide=2, initial_cash=10_000)

    daily = result.tables["daily"]
    assert daily["decision"].to_list() == [True, False, True, True, True]
    assert daily["tax_paid"][3] == pytest.approx(238.0)
    assert result.counters["decisions_forced"] == 1
    assert result.counters["negative_cash_days"] == 0
    assert 0 <= daily["cash"][3] < 0.2
    sold = -result.tables["trade"].filter(pl.col("shares") < 0)["shares"].sum()
    assert sold == pytest.approx(2.38, abs=1e-3)
    # Paying tax is not investment return.
    assert daily["ret"][3] == pytest.approx(0.0, abs=1e-12)


def test_cash_left_below_zero_is_counted_and_the_run_goes_on() -> None:
    days = [D("2023-01-03"), D("2023-06-01"), D("2024-04-15"), D("2024-04-16")]
    hand = hand_market(
        days,
        {1: [100, 100, 100, 100]},
        actions=[action(1, 1, days[1], "cash_dividend", cash=10.0)],
    )
    script = Scripted({days[0]: {"buy": {"1": 100}}, days[1]: {"buy": {"1": 10}}})
    result = run_hand(hand, script, decide="daily", initial_cash=10_000)

    assert result.tables["daily"]["cash"].to_list() == [0.0, 0.0, -238.0, -238.0]
    assert result.counters["negative_cash_days"] == 2
    # With cash below zero a list may not buy: that is refused, not booked.
    script = Scripted(
        {days[0]: {"buy": {"1": 100}}, days[1]: {"buy": {"1": 10}}, days[2]: {"buy": {"1": 1}}}
    )
    with pytest.raises(BacktestError, match="2024-04-15: the trade list could not be booked"):
        run_hand(hand, script, decide="daily", initial_cash=10_000)


def status_script() -> Scripted:
    return Scripted(
        {DAYS[0]: {"buy": {"1": 10}}, DAYS[2]: {"buy": {"1": 5}}},
        status={
            DAYS[1]: (SolveStatus.HOLD, "the solver failed"),
            DAYS[2]: (SolveStatus.FALLBACK, "second solver"),
            DAYS[3]: (SolveStatus.RELAXED, "risk limit loosened"),
            DAYS[4]: (SolveStatus.RELAXED, "risk limit loosened"),
        },
    )


def test_every_status_is_counted_and_whatever_the_list_holds_is_booked() -> None:
    hand = hand_market(DAYS, {1: [10] * 6})
    result = run_hand(hand, status_script(), decide="daily", initial_cash=1000)

    assert result.statuses == {"fallback": 1, "hold": 1, "ok": 2, "relaxed": 2}
    assert result.reasons == {
        "risk limit loosened": 2,
        "second solver": 1,
        "the solver failed": 1,
    }
    assert result.tables["daily"]["status"].to_list() == [
        "ok",
        "hold",
        "fallback",
        "relaxed",
        "relaxed",
        "ok",
    ]
    # The fallback day's trades are booked like any others.
    assert result.ledger.position("1") == 15


def test_the_run_row_reports_fallbacks_and_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hand = hand_market(DAYS, {1: [10] * 6}, actions=[action(1, 1, DAYS[1], "ticker_change")])
    sources = Sources(hand.panel, hand.index, hand.risk, describe(hand.panel, hand.index, "hand"))
    monkeypatch.setattr(run_module.strategies, "make", lambda *a, **k: status_script())
    spec = RunSpec(run=RunConfig(decide="daily", initial_cash=Fraction(1000)))
    outcome = run_module.execute(spec, tmp_path, sources=sources, code={"git_sha": "test"})

    run = pl.read_parquet(outcome.folder / "run.parquet").row(0, named=True)
    assert run["fallbacks"] == 2  # the hold and the fallback
    assert run["warnings"] == 3  # two relaxed solves and one ignored ticker change
    assert outcome.manifest["statuses"] == {"fallback": 1, "hold": 1, "ok": 2, "relaxed": 2}
    assert outcome.manifest["counters"]["ticker_changes_ignored"] == 1


def test_a_suspect_distribution_is_never_paid() -> None:
    # The price does not move on the flagged day here, so neutralising it
    # changes nothing; ``test_backtest_actions`` has the case where it does.
    hand = hand_market(
        DAYS,
        {1: [10] * 6},
        actions=[
            action(1, 1, DAYS[2], "cash_dividend", cash=4.0, source="tiingo:suspect_distribution"),
            action(2, 1, DAYS[3], "cash_dividend", cash=0.5),
        ],
    )
    result = run_hand(
        hand, Scripted({DAYS[0]: {"buy": {"1": 10}}}), decide="daily", initial_cash=1000
    )

    assert result.counters["suspect_distributions_neutralised"] == 1
    assert result.ledger.position("1") == 10
    assert result.tables["dividend_income"]["amount"].to_list() == [5.0]
    assert result.tables["daily"]["value"].to_list() == [1000, 1000, 1000, 1005, 1005, 1005]
    assert hand.panel.total_return[2, 0] == 0.0
    assert hand.panel.total_return[3, 0] == pytest.approx(0.05)


def test_an_action_on_a_security_that_is_not_held_changes_nothing() -> None:
    hand = hand_market(
        DAYS,
        {1: [10] * 6, 2: [20] * 6},
        actions=[
            action(1, 2, DAYS[1], "cash_dividend", cash=1.0),
            action(2, 2, DAYS[2], "split", ratio=2.0),
            action(3, 1, DAYS[3], "ticker_change"),
        ],
        weights={0: {1: 0.5, 2: 0.5}},
    )
    result = run_hand(
        hand, Scripted({DAYS[0]: {"buy": {"1": 10}}}), decide="daily", initial_cash=1000
    )
    assert result.counters["actions_not_held"] == 2
    assert result.counters["ticker_changes_ignored"] == 1
    assert result.counters["actions_applied"] == 0
    assert result.tables["daily"]["value"].to_list() == [1000] * 6


def test_a_split_restates_the_shares_and_nothing_else() -> None:
    hand = hand_market(
        DAYS,
        {1: [100, 100, 25, 25, 25, 25]},
        actions=[action(1, 1, DAYS[2], "split", ratio=4.0)],
    )
    result = run_hand(
        hand, Scripted({DAYS[0]: {"buy": {"1": 10}}}), decide="daily", initial_cash=1000
    )
    assert result.ledger.position("1") == 40
    assert result.ledger.basis() == 1000
    assert result.tables["daily"]["value"].to_list() == [1000] * 6
    assert len(result.tables["realization"]) == 0


def test_a_change_of_id_moves_the_lots_and_a_merger_into_nothing_pays_cash() -> None:
    hand = hand_market(
        DAYS,
        {
            1: [10, 10, None, None, None, None],
            2: [None, None, 10, 10, 10, 10],
            3: [50, 50, 50, None, None, None],
        },
        actions=[
            action(1, 1, DAYS[2], "ticker_change", other_sid=2),
            # Security 99 is not in this market: paid out at its stated worth,
            # two shares at 30.00 for each share held.
            action(2, 3, DAYS[3], "merger_stock", ratio=2.0, other_sid=99, other_price=30.0),
        ],
        weights={0: {1: 0.5, 3: 0.5}},
    )
    result = run_hand(
        hand, Scripted({DAYS[0]: {"buy": {"1": 10, "3": 4}}}), decide="daily", initial_cash=1000
    )

    assert result.ledger.position("1") == 0
    (lot,) = result.ledger.lots("2")
    assert (lot.qty, lot.basis, lot.acquired) == (10, 100, DAYS[0])
    paid = row(result, "realization")
    assert (paid["sid"], paid["proceeds"], paid["basis"]) == (3, 240.0, 200.0)
    assert result.counters["actions_other_missing"] == 1
    assert result.tables["daily"]["value"].to_list() == [1000, 1000, 1000, 1040, 1040, 1040]


# ------------------------------------------------------------------ conservation


def two_stock() -> Hand:
    return hand_market(
        DAYS,
        {1: [10, 11, 12, 11, 12, 13], 2: [20, 20, 21, 22, 21, 20]},
        actions=[action(1, 1, DAYS[3], "cash_dividend", cash=0.25)],
        weights={0: {1: 0.5, 2: 0.5}},
    )


def tampered(day: int, change: Any, **config: Any) -> Engine:
    """An engine whose state ``change`` corrupts after day ``day`` has been checked."""
    engine = engine_for(two_stock(), "index_tracker", decide="daily", initial_cash=10_000, **config)
    return engine, lambda done, last: change(engine) if done == day else None  # type: ignore[return-value]


@pytest.mark.parametrize("day", [0, 1, 2, 3, 4])
def test_lost_cash_stops_the_run_on_the_next_day_with_both_numbers(day: int) -> None:
    def lose(engine: Engine) -> None:
        engine.state.cash -= Fraction(1, 100)

    engine, hook = tampered(day, lose)  # type: ignore[misc]
    with pytest.raises(ConservationError) as caught:
        engine.run(progress=hook)
    message = str(caught.value)
    assert message.startswith(f"{DAYS[day + 1]}: ")
    # The value check comes first in the day: a cent of 10,000 is far outside
    # its tolerance. Both numbers are in the message.
    assert "value does not reconcile" in message
    assert "the account is worth" in message and "give" in message


def test_cash_is_checked_exactly() -> None:
    # A change far below the float tolerance of the value check: one
    # hundred-millionth of a dollar.
    def lose(engine: Engine) -> None:
        engine.state.cash -= Fraction(1, 10**8)

    engine, hook = tampered(1, lose)  # type: ignore[misc]
    with pytest.raises(ConservationError, match="cash does not reconcile") as caught:
        engine.run(progress=hook)
    message = str(caught.value)
    assert message.startswith(f"{DAYS[2]}: ")
    assert "the engine has" in message and "the ledger's flows give" in message


def test_shares_are_checked_per_security() -> None:
    def invent(engine: Engine) -> None:
        engine.state.expect["2"] += Fraction(1, 10**6)

    engine, hook = tampered(2, invent)  # type: ignore[misc]
    with pytest.raises(ConservationError, match="shares of 2 do not reconcile") as caught:
        engine.run(progress=hook)
    assert str(caught.value).startswith(f"{DAYS[3]}: ")
    assert "the ledger holds" in str(caught.value)


def test_basis_is_checked() -> None:
    def shift(engine: Engine) -> None:
        engine.state.mirror.basis += Fraction(1, 10**6)

    engine, hook = tampered(2, shift)  # type: ignore[misc]
    with pytest.raises(ConservationError, match="basis does not reconcile"):
        engine.run(progress=hook)


def test_a_trade_the_ledger_books_differently_stops_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from openharvest.backtest import engine as engine_module

    real = engine_module.apply_trades

    def skim(*args: Any, **kwargs: Any) -> Fraction:
        return real(*args, **kwargs) - Fraction(1, 100)  # type: ignore[no-any-return]

    monkeypatch.setattr(engine_module, "apply_trades", skim)
    with pytest.raises(ConservationError, match="2024-01-02: cash from trading"):
        run_hand(two_stock(), "index_tracker", decide="daily", initial_cash=10_000)


def test_a_return_that_does_not_match_the_prices_stops_the_run() -> None:
    hand = two_stock()
    wrong = hand.panel.total_return.copy()
    wrong[2, 1] += 0.001
    panel = dataclasses.replace(hand.panel, total_return=wrong)
    with pytest.raises(ConservationError) as caught:
        run_hand(
            Hand(panel, hand.index, hand.risk), "index_tracker", decide="daily", initial_cash=10_000
        )
    message = str(caught.value)
    assert message.startswith("2024-01-04: value does not reconcile")
    assert "largest difference in 2" in message


def test_a_dividend_the_ledger_records_differently_stops_the_run() -> None:
    engine = engine_for(two_stock(), "index_tracker", decide="daily", initial_cash=10_000)
    ledger = engine.state.ledger
    real = ledger.dividend

    def short(symbol: str, on: Any, per_share: Any) -> Any:
        return real(symbol, on, per_share / 2)

    ledger.dividend = short  # type: ignore[method-assign]
    with pytest.raises(ConservationError, match="2024-01-05: dividend on 1"):
        engine.run()


def test_flows_and_tax_do_not_trip_the_checks() -> None:
    # The same account with a contribution and a withdrawal reconciles every day.
    result = run_hand(
        two_stock(),
        "index_tracker",
        tax=TaxConfig(),
        decide="daily",
        initial_cash=10_000,
        flows=(Flow(DAYS[1], Fraction(2500)), Flow(DAYS[4], Fraction(-4000))),
    )
    assert result.tables["daily"]["flow"].to_list() == [0, 2500, 0, 0, -4000, 0]
    assert result.summary["flows_in"] == -1500


# ------------------------------------------------- found by the mutation pass


@pytest.mark.parametrize(("gap", "final"), [(30, False), (31, True)])
def test_a_loss_is_final_once_its_wash_window_has_closed(gap: int, final: bool) -> None:
    # A purchase up to 30 days after a loss sale can still disallow it.
    from datetime import timedelta

    days = [D("2024-01-02"), D("2024-01-03"), D("2024-01-03") + timedelta(days=gap)]
    hand = hand_market(days, {1: [10, 9, 9]})
    script = Scripted({days[0]: {"buy": {"1": 10}}, days[1]: {"sell": {"1": 10}}})
    result = run_hand(hand, script, decide="daily", initial_cash=1000)
    assert row(result, "realization")["final"] is final


def test_a_sale_booked_from_the_wrong_lot_stops_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    # Two lots of one stock at one price: selling the same number of shares
    # from the other lot moves the same cash, so only the lot check sees it.
    from openharvest.backtest import engine as engine_module

    real = engine_module.apply_trades

    def other_lot(ledger: Any, book: Any, trades: Any, *args: Any, **kwargs: Any) -> Any:
        if trades.sells.sum() > 0:
            trades = dataclasses.replace(trades, sells=trades.sells[::-1].copy())
        return real(ledger, book, trades, *args, **kwargs)

    monkeypatch.setattr(engine_module, "apply_trades", other_lot)
    hand = hand_market(DAYS, {1: [10] * 6})
    script = Scripted(
        {
            DAYS[0]: {"buy": {"1": 10}},
            DAYS[1]: {"buy": {"1": 10}},
            DAYS[2]: {"sell": {"1": 4}},  # oldest first: the first lot
        }
    )
    with pytest.raises(ConservationError, match="2024-01-04: sale of lot") as caught:
        run_hand(hand, script, decide="daily", initial_cash=1000)
    assert "the ledger sold" in str(caught.value) and "implies" in str(caught.value)


def test_trading_cost_is_in_the_basis_the_proceeds_and_the_liquidation_value() -> None:
    # Cost 1% of traded value. Buy 100 at 100: 10,000 plus 100 of cost, so
    # the basis is 10,100 and 900 of 11,000 is left. The price goes to 110.
    # Sold out: 11,000 less 110 of cost = 10,890; gain 790, short-term,
    # tax 322.32; what could be withdrawn is 900 + 10,890 - 322.32.
    hand = hand_market(DAYS, {1: [100, 100, 110, 110, 110, 110]})
    result = run_hand(
        hand,
        Scripted({DAYS[0]: {"buy": {"1": 100}}}),
        decide="daily",
        initial_cash=11_000,
        cost_rate=Fraction(1, 100),
    )
    trade = row(result, "trade")
    assert (trade["shares"], trade["price"], trade["cost"]) == (100.0, 100.0, 100.0)
    assert result.ledger.basis() == 10_100
    daily = result.tables["daily"]
    assert (daily["cash"][0], daily["cost"][0], daily["traded"][0]) == (900.0, 100.0, 10_000.0)
    # The cost is a loss of value on the day it is paid.
    assert daily["value"].to_list() == [10_900, 10_900, 11_900, 11_900, 11_900, 11_900]
    s = result.summary
    assert s["costs"] == 100.0
    assert s["liquidation_tax"] == pytest.approx(790 * 0.408)
    assert s["liquidation_value"] == pytest.approx(900 + 10_890 - 322.32)


def test_tax_kept_outside_the_account_is_recorded_and_stays_owed() -> None:
    # A 10.00 dividend on 100 shares in 2023: 238 of tax falls due on 15 April
    # 2024. Paid from elsewhere, it never touches the account's cash, and the
    # account still reports it as owed against its value.
    days = [D("2023-01-03"), D("2023-06-01"), D("2024-04-15"), D("2024-04-16")]
    hand = hand_market(
        days,
        {1: [100, 100, 100, 100]},
        actions=[action(1, 1, days[1], "cash_dividend", cash=10.0)],
    )
    result = run_hand(
        hand,
        Scripted({days[0]: {"buy": {"1": 100}}}),
        tax=TaxConfig(pay_from_account=False),
        decide="daily",
        initial_cash=10_000,
    )
    year = row(result, "tax_year", year=2023)
    assert (year["tax"], year["settled"], year["from_account"]) == (238.0, days[2], False)
    daily = result.tables["daily"]
    assert daily["cash"].to_list() == [0.0, 1000.0, 1000.0, 1000.0]
    assert daily["tax_paid"].to_list() == [0.0] * 4
    assert daily["tax_due"].to_list() == [0.0, 238.0, 238.0, 238.0]
    s = result.summary
    assert (s["taxes_paid"], s["taxes_outside"], s["tax_due"]) == (0.0, 238.0, 238.0)
    assert s["value_after_tax_due"] == 11_000 - 238
    assert s["liquidation_value"] == 11_000 - 238


def test_open_lots_are_written_at_each_year_end_and_on_the_last_day() -> None:
    days = [D("2023-01-03"), D("2023-12-29"), D("2024-01-02"), D("2024-12-31"), D("2025-01-02")]
    hand = hand_market(days, {1: [10, 11, 12, 13, 14]})
    script = Scripted({days[0]: {"buy": {"1": 10}}, days[2]: {"buy": {"1": 5}}})
    result = run_hand(hand, script, decide="daily", initial_cash=1000)
    snap = result.tables["lot_snapshot"]
    assert snap["date"].to_list() == [days[1], days[3], days[3], days[4], days[4]]
    assert snap["shares"].to_list() == [10.0, 10.0, 5.0, 10.0, 5.0]
    assert snap["basis"].to_list() == [100.0, 100.0, 60.0, 100.0, 60.0]
    last_only = run_hand(hand, script, decide="daily", initial_cash=1000, snapshots="final")
    assert last_only.tables["lot_snapshot"]["date"].to_list() == [days[4], days[4]]


def test_the_contract_lists_exactly_the_statuses_a_strategy_can_return() -> None:
    from openharvest.interfaces import SolveStatus
    from openharvest.schemas import BACKTEST_TABLES, DAILY, SOLVE_STATUS, TAX_YEAR

    assert tuple(s.value for s in SolveStatus) == SOLVE_STATUS
    assert BACKTEST_TABLES == (DAILY, TAX_YEAR)


def test_the_threshold_rule_spends_a_blocked_names_money_on_the_others() -> None:
    # Two stocks at 50, half the index each, 10,000 in. Six weeks later (so the
    # first purchase is outside the wash-sale window) the first falls to 40, a
    # 20% loss, and the rule sells all 100 shares for 4,000. It may not
    # buy the name back for 30 days. By default that 4,000 buys the second
    # stock (80 shares at 50); with ``spread_blocked`` off it waits in cash.
    from openharvest.backtest import strategies
    from openharvest.backtest.engine import Result
    from openharvest.backtest.spec import StrategySpec

    tax = TaxConfig(convention="unlimited")
    days = weekdays("2020-01-06", 32)
    hand = hand_market(
        days,
        {1: [50] * 30 + [40, 40], 2: [50] * 32},
        weights={0: {1: 0.5, 2: 0.5}},
    )

    def run(**params: object) -> Result:
        rule = strategies.make(
            StrategySpec("threshold", params), tax=tax, cost_rate=Fraction(0), min_trade=0.0
        )
        return run_hand(hand, rule, tax=tax, decide="daily", initial_cash=10_000, min_trade=0.0)

    spent, kept = run(), run(spread_blocked=False)
    for result in (spent, kept):
        sale = row(result, "realization")
        assert sale["shares"] == pytest.approx(100, rel=1e-5)
        assert sale["proceeds"] - sale["basis"] == pytest.approx(-1000, rel=1e-5)
    assert spent.tables["daily"]["cash"][30] == pytest.approx(0.0, abs=1.0)
    assert kept.tables["daily"]["cash"][30] == pytest.approx(4000.0, abs=1.0)
    bought = spent.tables["trade"].filter((pl.col("date") == days[30]) & (pl.col("shares") > 0))
    assert bought["sid"].to_list() == [2] and bought["shares"][0] == pytest.approx(80, rel=1e-4)
