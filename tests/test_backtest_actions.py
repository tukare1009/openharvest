"""Corporate actions that meet on one security-day, and the other awkward ones.

Every action row is read in one place, ``market.resolve``; the market's
returns and the engine's ledger calls both follow the steps it gives. Each
case here is small enough to work by hand, and each is checked three ways:
what the ledger ends up holding, what the account is worth, and what the
market says the day returned (the engine compares the last two every day, so
a run that finishes has passed that check on every day).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from openharvest.backtest import synth
from openharvest.backtest.market import (
    BacktestError,
    PanelRules,
    check_actions,
    holder_outcome,
)
from tests.backtest_fixtures import Scripted, action, hand_market, row, run_hand, weekdays

DAYS = weekdays("2024-01-02", 6)
BUY_10 = {DAYS[0]: {"buy": {"1": 10}}}


def run_one(
    closes: dict[int, list[float | None]],
    actions: list[dict[str, Any]],
    *,
    rules: PanelRules | None = None,
    script: dict[Any, Any] | None = None,
    weights: dict[int, dict[int, float]] | None = None,
    **config: Any,
) -> Any:
    hand = hand_market(DAYS, closes, actions=actions, rules=rules, weights=weights)
    config.setdefault("initial_cash", 1000)
    result = run_hand(hand, Scripted(script or BUY_10), decide="daily", **config)
    return hand, result


def values(result: Any) -> list[float]:
    return [round(v, 9) for v in result.tables["daily"]["value"].to_list()]


# ------------------------------------------------------------ split and dividend


def test_a_dividend_on_a_split_day_is_per_share_after_the_split() -> None:
    # 10 shares bought at 100. On the third day: two for one, and 1.00 a share.
    # The vendor quotes the 1.00 per share as it trades that day, after the
    # split: 20 shares x 1.00 = 20. Close 49: 20 x 49 + 20 = 1,000, no return.
    closes = {1: [100, 100, 49, 49, 49, 49]}
    rows = [
        action(1, 1, DAYS[2], "cash_dividend", cash=1.0),
        action(2, 1, DAYS[2], "split", ratio=2.0),
    ]
    hand, result = run_one(closes, rows)

    paid = row(result, "dividend_income")
    assert (paid["shares"], paid["amount"]) == (20.0, 20.0)
    assert result.ledger.position("1") == 20
    assert values(result) == [1000.0] * 6
    assert hand.panel.total_return[2, 0] == pytest.approx(0.0, abs=1e-15)
    assert hand.panel.price_return[2, 0] == pytest.approx(-0.02)
    assert hand.panel.stats.ambiguous_pairs == 0  # the two readings differ by 1%

    # The other reading, one switch: 1.00 per share before the split is 0.50
    # after it, 10 in all, and the day is a 1% loss for holder and index alike.
    hand, result = run_one(closes, rows, rules=PanelRules(dividends_per="pre_split"))
    assert row(result, "dividend_income")["amount"] == 10.0
    assert values(result)[2] == 990.0
    assert hand.panel.total_return[2, 0] == pytest.approx(-0.01)


def test_a_pair_whose_two_readings_differ_materially_is_counted_and_listed() -> None:
    # 3.00 on a two-for-one day: 6% of the price on one reading, 3% on the other.
    hand = hand_market(
        DAYS,
        {1: [100, 100, 47, 47, 47, 47]},
        actions=[
            action(1, 1, DAYS[2], "split", ratio=2.0),
            action(2, 1, DAYS[2], "cash_dividend", cash=3.0),
        ],
    )
    assert hand.panel.stats.ambiguous_pairs == 1
    (listed,) = hand.panel.reports["ambiguous_pairs"]
    assert (listed["date"], listed["sid"], listed["ratio"], listed["cash"]) == (
        DAYS[2].isoformat(),
        1,
        2.0,
        3.0,
    )
    assert listed["return_gap"] == pytest.approx(0.03)


def test_a_stock_dividend_ratio_is_a_share_multiplier() -> None:
    # 5% in stock and 1.00 in cash on one day. 10 shares become 10.5; the cash
    # is on the shares held after: 10.50. Close 99: 10.5 x 99 + 10.5 = 1,050.
    hand, result = run_one(
        {1: [105, 105, 99, 99, 99, 99]},
        [
            action(1, 1, DAYS[2], "stock_dividend", ratio=1.05),
            action(2, 1, DAYS[2], "cash_dividend", cash=1.0),
        ],
        initial_cash=1050,
    )
    (lot,) = result.ledger.lots("1")
    assert (float(lot.qty), lot.basis, lot.acquired) == (10.5, 1050, DAYS[0])
    assert row(result, "dividend_income")["amount"] == 10.5
    assert values(result) == [1050.0] * 6
    assert hand.panel.total_return[2, 0] == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize(
    ("kind", "ratio"),
    [("stock_dividend", 0.05), ("stock_dividend", 1.0), ("split", 20_000.0), ("split", 5e-5)],
)
def test_a_ratio_that_cannot_be_a_multiplier_is_refused(kind: str, ratio: float) -> None:
    # 0.05 is a 5% stock dividend written as a rate: applied as a multiplier it
    # would leave a twentieth of the shares.
    with pytest.raises(BacktestError, match="cannot be shares held after per share"):
        hand_market(DAYS, {1: [100] * 6}, actions=[action(1, 1, DAYS[2], kind, ratio=ratio)])


def test_a_split_and_a_stock_dividend_on_one_day_multiply() -> None:
    _, result = run_one(
        {1: [110, 110, 50, 50, 50, 50]},
        [
            action(1, 1, DAYS[2], "split", ratio=2.0),
            action(2, 1, DAYS[2], "stock_dividend", ratio=1.1),
        ],
        initial_cash=1100,
    )
    assert result.ledger.position("1") == 22
    assert values(result) == [1100.0] * 6


# ------------------------------------------------------- other pairs on one day


def test_a_split_and_a_return_of_capital() -> None:
    # Two for one, then 2.00 a share returned on the 20 shares: 40 in cash,
    # basis 1,000 - 40 = 960. Close 48: 960 + 40 = 1,000.
    _, result = run_one(
        {1: [100, 100, 48, 48, 48, 48]},
        [
            action(1, 1, DAYS[2], "return_of_capital", cash=2.0),
            action(2, 1, DAYS[2], "split", ratio=2.0),
        ],
    )
    (lot,) = result.ledger.lots("1")
    assert (lot.qty, lot.basis) == (20, 960)
    assert result.tables["daily"]["cash"][-1] == 40.0
    assert result.tables["dividend_income"].is_empty()
    assert values(result) == [1000.0] * 6


def test_a_dividend_and_a_return_of_capital() -> None:
    # 1.00 of income and 2.00 of capital a share: 10 taxed, 20 off the basis.
    _, result = run_one(
        {1: [100, 100, 97, 97, 97, 97]},
        [
            action(1, 1, DAYS[2], "cash_dividend", cash=1.0),
            action(2, 1, DAYS[2], "return_of_capital", cash=2.0),
        ],
    )
    (lot,) = result.ledger.lots("1")
    assert (lot.qty, lot.basis) == (10, 980)
    assert row(result, "dividend_income")["amount"] == 10.0
    assert values(result) == [1000.0] * 6
    assert result.summary["tax_due"] == pytest.approx(10 * 0.238)


def test_a_dividend_and_a_spin_off() -> None:
    # 1.00 a share, and half a child share (close 40) per share, 20% of basis.
    # 10 + 5 x 40 + 10 x 79 = 1,000.
    hand, result = run_one(
        {1: [100, 100, 79, 79, 79, 79], 2: [None, None, 40, 40, 40, 40]},
        [
            action(1, 1, DAYS[2], "spin_off", ratio=0.5, other_sid=2, basis_fraction=0.2),
            action(2, 1, DAYS[2], "cash_dividend", cash=1.0),
        ],
    )
    (parent,), (child,) = result.ledger.lots("1"), result.ledger.lots("2")
    assert (parent.qty, parent.basis, child.qty, child.basis) == (10, 800, 5, 200)
    assert values(result) == [1000.0] * 6
    assert hand.panel.total_return[2, 0] == pytest.approx(0.0, abs=1e-15)


def test_a_split_and_a_spin_off() -> None:
    # Two for one, then a quarter of a child share per share now held:
    # 20 shares at 40 and 5 children at 40.
    _, result = run_one(
        {1: [100, 100, 40, 40, 40, 40], 2: [None, None, 40, 40, 40, 40]},
        [
            action(1, 1, DAYS[2], "spin_off", ratio=0.25, other_sid=2, basis_fraction=0.2),
            action(2, 1, DAYS[2], "split", ratio=2.0),
        ],
    )
    assert (result.ledger.position("1"), result.ledger.position("2")) == (20, 5)
    assert values(result) == [1000.0] * 6


def test_a_dividend_on_the_day_a_security_is_bought_out() -> None:
    # Both are paid on the shares held coming into the day: 10 + 1,040.
    hand, result = run_one(
        {1: [100, 100, None, None, None, None], 2: [5] * 6},
        [
            action(1, 1, DAYS[2], "merger_cash", cash=104.0),
            action(2, 1, DAYS[2], "cash_dividend", cash=1.0),
        ],
    )
    assert row(result, "dividend_income")["amount"] == 10.0
    assert row(result, "realization")["proceeds"] == 1040.0
    assert values(result) == [1000, 1000, 1050, 1050, 1050, 1050]
    assert hand.panel.total_return[2, 0] == pytest.approx(0.05)


def test_a_split_on_the_day_a_security_leaves_is_dropped() -> None:
    # A delisting value is per share as last quoted. A split dated the same day
    # would halve it or double it depending on a reading nobody can check, so
    # it is not applied, and that is counted.
    hand, result = run_one(
        {1: [100, 100, None, None, None, None], 2: [5] * 6},
        [
            action(1, 1, DAYS[2], "split", ratio=2.0),
            action(2, 1, DAYS[2], "delisting", cash=90.0),
        ],
    )
    paid = row(result, "realization")
    assert (paid["kind"], paid["shares"], paid["proceeds"]) == ("delisting", 10.0, 900.0)
    assert result.counters["restatements_dropped_on_exit"] == 1
    assert hand.panel.stats.restatements_dropped_on_exit == 1
    assert values(result) == [1000, 1000, 900, 900, 900, 900]
    assert hand.panel.total_return[2, 0] == pytest.approx(-0.10)


def test_a_second_exit_on_one_day_is_reported_and_the_first_stands() -> None:
    hand, result = run_one(
        {1: [100, 100, None, None, None, None], 2: [5] * 6},
        [
            action(1, 1, DAYS[2], "merger_cash", cash=110.0),
            action(2, 1, DAYS[2], "worthless"),
        ],
    )
    assert row(result, "realization")["proceeds"] == 1100.0
    assert result.counters["conflicting_exits"] == 1
    assert hand.panel.reports["conflicting_exits"] == [
        {"date": DAYS[2].isoformat(), "sid": 1, "kind": "worthless"}
    ]


# ---------------------------------------------------------- receipts with no price


def test_a_spin_off_is_valued_at_the_childs_close_not_at_a_stated_price() -> None:
    # The row says the child is worth 50; it closes at 40. One value has to
    # serve the account, the index and the basis split, and it is the close.
    hand, result = run_one(
        {1: [100, 100, 80, 80, 80, 80], 2: [None, None, 40, 40, 40, 40]},
        [action(1, 1, DAYS[2], "spin_off", ratio=0.5, other_sid=2, other_price=50.0)],
    )
    assert values(result) == [1000.0] * 6
    assert result.counters["stated_price_not_used"] == 1
    assert hand.panel.stats.stated_price_not_used == 1
    # No basis fraction given: 200 of child against 800 of parent.
    assert result.counters["spin_offs_allocated_by_value"] == 1
    assert [float(lot.basis) for lot in result.ledger.lots()] == [800.0, 200.0]


def test_an_unpriced_child_is_worth_what_the_parent_dropped_until_it_trades() -> None:
    # The parent falls from 100 to 80 on the ex-date and the child has no price
    # and none stated: half a child per share is worth the 20 the parent lost,
    # 40 a child. Two days later it trades at 42 and returns 5%.
    hand, result = run_one(
        {1: [100, 100, 80, 80, 80, 80], 2: [None, None, None, None, 42, 42]},
        [action(1, 1, DAYS[2], "spin_off", ratio=0.5, other_sid=2)],
    )
    assert values(result) == [1000, 1000, 1000, 1000, 1010, 1010]
    assert result.counters["spin_offs_valued_by_parent_drop"] == 1
    assert result.counters["unpriced_receipts"] == 1
    assert result.counters["unmarked"] == 0  # it is marked, at the value it was booked at
    assert [float(lot.basis) for lot in result.ledger.lots()] == [800.0, 200.0]
    # The index sees the same day: no return on the ex-date, 5% on the child later.
    assert hand.panel.total_return[2, 0] == pytest.approx(0.0, abs=1e-15)
    assert hand.panel.total_return[4, 1] == pytest.approx(0.05)


def test_a_child_that_never_trades_is_written_off() -> None:
    # Nothing within the waiting time: the child is not booked, and the parent's
    # fall is a loss for the account and for the index.
    hand, result = run_one(
        {1: [100, 100, 80, 80, 80, 80], 2: [None] * 6},
        [action(1, 1, DAYS[2], "spin_off", ratio=0.5, other_sid=2)],
        rules=PanelRules(receipt_wait=2),
    )
    assert result.ledger.position("2") == 0
    assert values(result) == [1000, 1000, 800, 800, 800, 800]
    assert result.counters["spin_offs_written_off"] == 1
    assert hand.panel.stats.written_off == 1
    assert hand.panel.total_return[2, 0] == pytest.approx(-0.20)


def test_a_merger_into_a_security_with_no_close_that_day_uses_its_last_one() -> None:
    hand, result = run_one(
        {1: [100, 100, None, None, None, None], 3: [50, 50, None, 52, 52, 52]},
        [action(1, 1, DAYS[2], "merger_stock", ratio=2.0, other_sid=3)],
    )
    (lot,) = result.ledger.lots("3")
    assert (lot.qty, lot.basis, lot.acquired) == (20, 1000, DAYS[0])
    assert values(result) == [1000, 1000, 1000, 1040, 1040, 1040]
    assert result.counters["receipts_at_last_close"] == 1
    assert hand.panel.total_return[2, 0] == pytest.approx(0.0, abs=1e-15)


def test_a_merger_into_a_security_never_priced_carries_the_value_across() -> None:
    # Nothing says what the acquirer is worth on the day, so the holding keeps
    # its last value, 100 a share, as 2 shares at 50, until the acquirer trades.
    hand, result = run_one(
        {1: [100, 100, None, None, None, None], 3: [None, None, None, 52, 52, 52]},
        [action(1, 1, DAYS[2], "merger_stock", ratio=2.0, other_sid=3)],
    )
    assert values(result) == [1000, 1000, 1000, 1040, 1040, 1040]
    assert result.counters["receipts_valued_by_carry"] == 1
    assert hand.panel.total_return[3, 1] == pytest.approx(0.04)


def test_a_merger_paid_partly_in_cash() -> None:
    # 2 acquirer shares (close 30) and 10.00 for each share: 70 against a last
    # close of 60. Basis 600; cash 100 is a gain up to the lot's gain of 100.
    hand, result = run_one(
        {1: [60, 60, None, None, None, None], 3: [30] * 6},
        [action(1, 1, DAYS[2], "merger_stock", ratio=2.0, cash=10.0, other_sid=3)],
        initial_cash=600,
    )
    assert values(result) == [600, 600, 700, 700, 700, 700]
    boot = row(result, "realization")
    assert (boot["proceeds"], boot["basis"]) == (100.0, 0.0)
    (lot,) = result.ledger.lots("3")
    assert (lot.qty, lot.basis) == (20, 600)
    assert hand.panel.total_return[2, 0] == pytest.approx(70 / 60 - 1)


# ----------------------------------------------------------------- quiet endings


def test_a_security_that_stops_pricing_is_closed_at_its_last_price() -> None:
    # No delisting row: after three trading days with no price (the rule's
    # waiting time here) the holding is paid out at the last close.
    hand, result = run_one(
        {1: [10, 11, None, None, None, None], 2: [5] * 6},
        [],
        rules=PanelRules(stale_days=3),
        script={DAYS[0]: {"buy": {"1": 10}}},
    )
    paid = row(result, "realization")
    assert (paid["kind"], paid["sold"], paid["proceeds"], paid["basis"]) == (
        "delisting",
        DAYS[4],
        110.0,
        100.0,
    )
    assert result.counters["stale_marks"] == 2 and result.counters["stale_exits"] == 1
    assert hand.panel.stats.stale_exits == 1
    assert values(result) == [1000, 1010, 1010, 1010, 1010, 1010]
    # The index drops the name the same day, at no return.
    assert hand.panel.price_return[4, 0] == -1.0 and hand.panel.total_return[4, 0] == 0.0


def test_a_price_gap_shorter_than_the_wait_is_only_a_stale_mark() -> None:
    hand, result = run_one(
        {1: [10, 11, None, None, 12, 12], 2: [5] * 6}, [], rules=PanelRules(stale_days=3)
    )
    assert hand.panel.stats.stale_exits == 0
    assert result.tables["realization"].is_empty()
    assert values(result) == [1000, 1010, 1010, 1010, 1020, 1020]


# --------------------------------------------------------------- changes of id


def test_a_change_of_id_keeps_the_old_id_on_what_was_booked_before() -> None:
    # Buy 10, sell 4 under the old id, take a dividend, change id, sell 6.
    hand, result = run_one(
        {1: [10, 10, None, None, None, None], 2: [None, None, 10, 12, 12, 12], 3: [5] * 6},
        [
            action(1, 1, DAYS[1], "cash_dividend", cash=0.5),
            action(2, 1, DAYS[2], "ticker_change", other_sid=2),
        ],
        weights={0: {1: 0.5, 3: 0.5}},
        script={
            DAYS[0]: {"buy": {"1": 10}},
            DAYS[1]: {"sell": {"1": 4}},
            DAYS[3]: {"sell": {"2": 6}},
        },
    )
    assert result.tables["trade"].select("sid", "shares").rows() == [
        (1, 10.0),
        (1, -4.0),
        (2, -6.0),
    ]
    assert result.tables["realization"].select("sid", "shares").rows() == [(1, 4.0), (2, 6.0)]
    assert result.tables["dividend_income"]["sid"].to_list() == [1]
    assert result.counters["id_changes_as_exchange"] == 0


def test_a_change_into_an_id_with_a_loss_still_open_is_an_exchange() -> None:
    # A loss on security 2 was sold two days before security 1 becomes
    # security 2. The ledger cannot rename into an id with an open wash-sale
    # window, so the change is booked as a one-for-one exchange: the lots keep
    # their basis and dates and are not replacement shares for that loss.
    hand, result = run_one(
        {1: [10, 10, None, None, None, None], 2: [20, 18, 18, 18, 18, 18]},
        [action(1, 1, DAYS[2], "ticker_change", other_sid=2)],
        weights={0: {1: 0.5, 2: 0.5}},
        script={DAYS[0]: {"buy": {"1": 10, "2": 5}}, DAYS[1]: {"sell": {"2": 5}}},
    )
    assert result.counters["id_changes_as_exchange"] == 1
    (lot,) = result.ledger.lots("2")
    assert (lot.qty, lot.basis, lot.acquired) == (10, 100, DAYS[0])
    loss = row(result, "realization")
    assert (loss["proceeds"], loss["basis"], loss["disallowed"]) == (90.0, 100.0, 0.0)
    # 10 shares that were worth 10 each are now 10 shares at 18.
    assert values(result) == [1000, 990, 1070, 1070, 1070, 1070]
    assert hand.panel.total_return[2, 0] == pytest.approx(0.8)


# ------------------------------------------------------- flagged distributions


FLAGGED = {1: [100, 100, 100, 70, 70, 77]}
FLAG_ROWS = [
    action(1, 1, DAYS[3], "cash_dividend", cash=30.0, source="tiingo:suspect_distribution")
]


@pytest.mark.parametrize("strategy", ["threshold", "no_harvest", "tax_aware"])
def test_a_flagged_distribution_leaves_no_loss_to_take_or_to_carry(strategy: str) -> None:
    # The price falls 30% on a "dividend" of 30 the data builder did not
    # believe. Paying it would be trusting it; not paying it and marking the
    # price down would hand a 30% loss to whoever sells. The day is neutralised
    # instead: the shares are restated by 100/70, so value and basis carry
    # across, the name may not be traded that day, and afterwards it moves with
    # its price again (+10% on the last day).
    hand = hand_market(DAYS, FLAGGED, actions=FLAG_ROWS)
    result = run_hand(hand, strategy, decide="daily", initial_cash=10_000, min_trade=0.0)

    daily = result.tables["daily"]
    start = daily["value"][2]
    assert daily["value"][3] == pytest.approx(start, rel=1e-12)
    assert daily["value"][4] == pytest.approx(start, rel=1e-12)
    assert daily["value"][5] == pytest.approx(start * 1.1, rel=1e-3)
    assert result.tables["realization"].is_empty()  # the harvester found nothing to take
    assert result.tables["dividend_income"].is_empty()
    assert result.summary["tax_due"] == 0.0
    # Nothing is carried either: selling everything on the fifth day is no loss.
    cut = run_hand(hand, strategy, decide="daily", initial_cash=10_000, min_trade=0.0, end=DAYS[4])
    assert cut.summary["liquidation_tax"] == pytest.approx(0.0, abs=1e-6)
    assert cut.summary["liquidation_value"] == pytest.approx(cut.summary["value"], rel=1e-12)
    # The index: flat through the day, then with the price.
    level = hand.index.level
    assert level[3] == level[2] == 1.0 and level[5] == pytest.approx(1.1)
    assert result.counters["suspect_distributions_neutralised"] == 1
    assert result.counters["blocked_names"] == 1
    assert result.flagged == [
        {
            "date": DAYS[3].isoformat(),
            "sid": 1,
            "treatment": "day neutralised",
            "cash": 30.0,
            "held": True,
            "index_member": True,
        }
    ]
    assert hand.panel.reports["suspect"][0]["restated_by"] == pytest.approx(100 / 70)


def test_a_run_can_refuse_flagged_rows_outright() -> None:
    hand = hand_market(DAYS, FLAGGED, actions=FLAG_ROWS)
    with pytest.raises(BacktestError, match="flagged as suspect .* is held"):
        run_hand(hand, "no_harvest", decide="daily", refuse_flagged=True)
    # Held or not, an index member with a flagged row stops such a run.
    with pytest.raises(BacktestError, match="is an index member"):
        run_hand(hand, Scripted({}), decide="daily", refuse_flagged=True)
    # A security that is neither held nor in the index does not.
    aside = hand_market(
        DAYS,
        {1: FLAGGED[1], 2: [5] * 6},
        actions=FLAG_ROWS,
        weights={0: {2: 1.0}},
    )
    result = run_hand(aside, "no_harvest", decide="daily", refuse_flagged=True)
    assert result.flagged == []


def test_a_flagged_distribution_beside_a_real_one_and_a_split() -> None:
    # Two for one, 1.00 paid, and 9.00 more flagged, with a close of 40. The
    # split and the 1.00 are applied; what is left unexplained (100 against
    # 2 x 40 + 2) is neutralised: 20 shares restated by 98/80.
    hand, result = run_one(
        {1: [100, 100, 40, 40, 40, 40]},
        [
            action(1, 1, DAYS[2], "split", ratio=2.0),
            action(2, 1, DAYS[2], "cash_dividend", cash=1.0),
            action(3, 1, DAYS[2], "cash_dividend", cash=9.0, source="x:suspect_distribution"),
        ],
    )
    assert float(result.ledger.position("1")) == pytest.approx(20 * 98 / 80)
    assert row(result, "dividend_income")["amount"] == 20.0
    assert values(result) == [1000.0] * 6
    assert hand.panel.total_return[2, 0] == pytest.approx(0.0, abs=1e-15)


def test_a_flagged_distribution_on_an_exit_day_is_simply_not_paid() -> None:
    hand, result = run_one(
        {1: [100, 100, None, None, None, None], 2: [5] * 6},
        [
            action(1, 1, DAYS[2], "cash_dividend", cash=30.0, source="x:suspect_distribution"),
            action(2, 1, DAYS[2], "merger_cash", cash=100.0),
        ],
    )
    assert result.counters["suspect_distributions_refused"] == 1
    assert result.counters["suspect_distributions_neutralised"] == 0
    assert values(result) == [1000.0] * 6
    assert [f["treatment"] for f in result.flagged] == ["not paid"]


# ------------------------------------------------------ the pieces on their own


def test_holder_outcome_is_the_arithmetic_of_the_steps() -> None:
    hand = hand_market(
        DAYS,
        {1: [100, 100, 49, 49, 49, 49]},
        actions=[
            action(1, 1, DAYS[2], "split", ratio=2.0),
            action(2, 1, DAYS[2], "cash_dividend", cash=1.0),
        ],
    )
    steps = hand.panel.actions(2)
    assert [(s.do, s.ratio, s.cash) for s in steps] == [
        ("restate", 2.0, None),
        ("income", None, 1.0),
    ]
    total, price = holder_outcome(100.0, 49.0, steps)
    assert (total, price) == (pytest.approx(0.0, abs=1e-15), pytest.approx(-0.02))
    # No close today: the holding is carried at its last value plus the cash.
    assert holder_outcome(100.0, None, steps) == (pytest.approx(0.02), 0.0)


def test_closes_are_checked_against_the_actions_day_by_day() -> None:
    # The engine's own value check compares the ledger with returns built
    # from the same rows, so it cannot see a row that disagrees with the
    # prices. This check can: a halving with no split row, a split row with
    # no halving, a "dividend" of half the price, an exit far from the price.
    dates = weekdays("2024-01-02", 4)
    hand = hand_market(
        dates,
        {
            1: [100, 50, 50, 50],  # halves, no row
            2: [100, 100, 100, 100],  # a two-for-one row, no move
            3: [100, 100, 60, 60],  # pays 40
            4: [100, 100, None, None],  # delisted at 10
            5: [100, 101, 51, 52],  # a real two-for-one
        },
        actions=[
            action(1, 2, dates[1], "split", ratio=2.0),
            action(2, 3, dates[2], "cash_dividend", cash=40.0),
            action(3, 4, dates[2], "delisting", cash=10.0),
            action(4, 5, dates[2], "split", ratio=2.0),
        ],
        weights={0: {5: 1.0}},
    )
    odd = hand.panel.reports["inconsistent"]
    assert sorted((r["sid"], r["what"]) for r in odd) == [
        (1, "price move the actions do not explain"),
        (2, "price move the actions do not explain"),
        (3, "cash over a quarter of the last close"),
        (4, "exit value far from the last close"),
    ]
    assert hand.panel.stats.inconsistent == 4
    panel = hand.panel
    again = check_actions(
        panel.close, panel.symbols, panel.dates, panel.action_days, panel.action_table, panel.rules
    )
    assert again == odd


# ------------------------------------------------------------ the synthetic market


def test_the_synthetic_market_holds_every_pair_and_runs_clean() -> None:
    spec = synth.SynthSpec(
        n_index=30, n_days=500, seed=5, same_day=40.0, quiet_endings=3.0, late_children=0.5
    )
    made = synth.make(spec)
    table = made.panel.action_table
    by_day: dict[tuple[int, Any], set[str]] = {}
    for r in table.iter_rows(named=True):
        kind = "suspect" if r["source"].endswith("suspect_distribution") else r["kind"]
        by_day.setdefault((r["sid"], r["ex_date"]), set()).add(kind)
    pairs = {frozenset(k) for k in by_day.values() if len(k) == 2}
    for pair in synth.PAIRS:
        assert frozenset(pair) in pairs, pair
    exits = {"merger_cash", "merger_stock", "delisting", "worthless", "ticker_change"}
    with_exit = {next(iter(p - exits)) for p in pairs if p & exits and p - exits}
    assert with_exit == set(synth.EXIT_EXTRAS)
    stats = made.panel.stats
    assert stats.stale_exits > 0 and stats.neutralised > 0 and stats.unpriced_receipt > 0
    assert stats.restatements_dropped_on_exit > 0

    hand_like = type("M", (), {"panel": made.panel, "index": made.index, "risk": made.risk})()
    for strategy in ("index_tracker", "threshold"):
        result = run_hand(hand_like, strategy, decide="weekly", cost_rate="0.0005")
        assert result.counters["actions_applied"] > 100
        assert result.summary["days"] == 500


def test_returns_and_index_are_finite_and_an_exit_ends_the_weight() -> None:
    made = synth.make(synth.SynthSpec(n_index=30, n_days=400, seed=2, same_day=20.0))
    panel = made.panel
    assert np.isfinite(panel.total_return).all() and np.isfinite(panel.price_return).all()
    assert (panel.total_return >= -1.0 - 1e-12).all()
    assert np.isfinite(made.index.level).all() and (made.index.level > 0).all()
    weights = made.index.all_weights
    assert np.allclose(weights.sum(axis=1), 1.0)
    gone = panel.price_return == -1.0
    assert (weights[gone] == 0.0).all()


def test_shares_received_in_a_merger_do_not_get_the_acquirers_dividend_that_day() -> None:
    # The acquirer goes ex-dividend (1.00) on the day of the merger. Two of its
    # shares, at the close of 30, are what a target share becomes: the close is
    # ex-dividend, so the new holder is not paid it as well. Whoever held the
    # acquirer already is. The target's row comes first in the table.
    hand, result = run_one(
        {1: [60, 60, None, None, None, None], 3: [31, 31, 30, 30, 30, 30]},
        [
            action(1, 1, DAYS[2], "merger_stock", ratio=2.0, other_sid=3),
            action(2, 3, DAYS[2], "cash_dividend", cash=1.0),
        ],
        script={DAYS[0]: {"buy": {"1": 10, "3": 10}}},
        weights={0: {1: 0.5, 3: 0.5}},
    )
    assert row(result, "dividend_income")["amount"] == 10.0  # the 10 old shares only
    assert result.ledger.position("3") == 30
    assert values(result) == [1000, 1000, 1000, 1000, 1000, 1000]
    assert [(s.symbol, s.do) for s in hand.panel.actions(2)] == [("3", "income"), ("1", "exchange")]
    assert hand.panel.total_return[2, 0] == pytest.approx(0.0, abs=1e-15)
    assert hand.panel.total_return[2, 1] == pytest.approx(0.0, abs=1e-15)


def test_a_child_received_on_the_day_it_splits_is_received_after_the_split() -> None:
    # Half a child share per parent share, as the child trades that day.
    _, result = run_one(
        {1: [100, 100, 80, 80, 80, 80], 2: [80, 80, 40, 40, 40, 40]},
        [
            action(1, 1, DAYS[2], "spin_off", ratio=0.5, other_sid=2, basis_fraction=0.2),
            action(2, 2, DAYS[2], "split", ratio=2.0),
        ],
        script={DAYS[0]: {"buy": {"1": 10, "2": 5}}},
        weights={0: {1: 0.5, 2: 0.5}},
        initial_cash=1400,
    )
    assert result.ledger.position("2") == 10 + 5
    assert values(result) == [1400.0] * 6


def test_an_index_whose_every_member_is_written_off_is_refused() -> None:
    # One security, the whole index, delisted for nothing. The index level
    # would be zero and every return after it 0/0.
    days = weekdays("2020-01-06", 6)
    with pytest.raises(BacktestError, match="worth nothing on 2020-01-09"):
        hand_market(
            days,
            {1: [100, 100, 100, None, None, None]},
            actions=[action(0, 1, days[3], "delisting", cash=0.0)],
        )
    # With a second member the index goes on, and the holder books the loss.
    hand = hand_market(
        days,
        {1: [100, 100, 100, None, None, None], 2: [10] * 6},
        actions=[action(0, 1, days[3], "delisting", cash=0.0)],
        weights={0: {1: 0.5, 2: 0.5}},
    )
    assert hand.index.level[3] == pytest.approx(0.5) and hand.index.level[5] == pytest.approx(0.5)
