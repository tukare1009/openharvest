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
from openharvest.backtest.spec import RunConfig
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


def test_shares_received_in_a_merger_get_what_the_acquirer_pays_that_day() -> None:
    # The acquirer goes ex-dividend (1.00) on the day of the merger. A target
    # share becomes two acquirer shares **before** anything the acquirer does
    # that day, so the new holder is paid the dividend on them too, and what
    # the target holder receives is worth 2 x (30 + 1) = 62, the target's last
    # close. Whoever held the acquirer already is paid as well. The acquirer's
    # row comes first in the table; the order of booking does not follow it.
    hand, result = run_one(
        {1: [62, 62, None, None, None, None], 3: [31, 31, 30, 30, 30, 30]},
        [
            action(1, 3, DAYS[2], "cash_dividend", cash=1.0),
            action(2, 1, DAYS[2], "merger_stock", ratio=2.0, other_sid=3),
        ],
        script={DAYS[0]: {"buy": {"1": 10, "3": 10}}},
        weights={0: {1: 0.5, 3: 0.5}},
    )
    paid = row(result, "dividend_income")
    assert (paid["shares"], paid["amount"]) == (30.0, 30.0)  # 10 old shares and 20 received
    assert result.ledger.position("3") == 30
    assert values(result) == [1000, 1000, 1000, 1000, 1000, 1000]
    assert [(s.symbol, s.do) for s in hand.panel.actions(2)] == [("1", "exchange"), ("3", "income")]
    assert hand.panel.actions(2)[0].value == 31.0  # the close plus the day's dividend
    assert hand.panel.total_return[2, 0] == pytest.approx(0.0, abs=1e-15)
    assert hand.panel.total_return[2, 1] == pytest.approx(0.0, abs=1e-15)


def test_shares_received_in_a_merger_are_restated_with_the_acquirer_that_day() -> None:
    # The acquirer splits two for one on the day. One acquirer share per
    # target share, received before the split, is two shares at the close.
    hand, result = run_one(
        {1: [60, 60, None, None, None, None], 3: [60, 60, 30, 30, 30, 30]},
        [
            action(1, 1, DAYS[2], "merger_stock", ratio=1.0, other_sid=3),
            action(2, 3, DAYS[2], "split", ratio=2.0),
        ],
        initial_cash=600,
    )
    assert result.ledger.position("3") == 20
    assert values(result) == [600.0] * 6
    assert hand.panel.total_return[2, 0] == pytest.approx(0.0, abs=1e-15)


def test_kraft_into_kraft_heinz_by_hand() -> None:
    # The terms of 2015-07-06 with made-up prices: a Kraft share (last close
    # 80.00 here) became one Kraft Heinz share and 16.50 in cash. Kraft Heinz
    # has its first close that day, 66.00 here, and no row of its own.
    # 10 shares bought at 80.00 = 800.00. After: 10 shares at 66.00 and 165.00,
    # 825.00 in all, +3.125% on the day. The cash is boot: a gain up to the
    # lot's gain, here all 25.00 of it, and the rest of the 165.00 comes off
    # the basis: 800.00 - 140.00 = 660.00, which is 66.00 a share.
    hand, result = run_one(
        {1: [80.0, 80.0, None, None, None, None], 3: [None, None, 66.0, 66.0, 66.0, 66.0]},
        [action(1, 1, DAYS[2], "merger_stock", ratio=1.0, cash=16.5, other_sid=3)],
        initial_cash=800.0,
    )
    assert hand.panel.total_return[2, 0] == pytest.approx((66.0 + 16.5) / 80.0 - 1.0)
    assert values(result)[1:3] == [800.0, 825.0]
    (lot,) = result.ledger.lots("3")
    assert lot.qty == 10 and float(lot.basis) == pytest.approx(660.0)
    boot = row(result, "realization")
    assert boot["proceeds"] - boot["basis"] == pytest.approx(25.0)
    assert result.counters["mergers_cashed_out"] == 0 and hand.panel.stats.unpriced_receipt == 0


def test_a_stock_merger_into_a_security_with_no_price_is_a_cash_out() -> None:
    # The acquirer is not in the panel at all, or has no close from the day
    # on: its shares cannot be held or marked. The holder is cashed out at the
    # target's last close, 100, which is a sale the real deal may not have been.
    for closes, missing in (
        ({1: [80, 100, None, None, None, None]}, 1),
        ({1: [80, 100, None, None, None, None], 3: [45, 45, None, None, None, None]}, 0),
    ):
        hand, result = run_one(
            closes,
            [action(1, 1, DAYS[2], "merger_stock", ratio=2.0, cash=3.0, other_sid=3)],
            initial_cash=800,
        )
        assert result.ledger.position("1") == 0 and result.ledger.position("3") == 0
        assert values(result) == [800, 1000, 1000, 1000, 1000, 1000]
        sale = row(result, "realization")
        assert (sale["proceeds"], sale["basis"]) == (1000.0, 800.0)
        assert result.counters["mergers_cashed_out"] == 1
        assert result.counters["actions_other_missing"] == missing
        assert result.cashed_out == [
            {
                "date": DAYS[2].isoformat(), "sid": 1, "other_sid": 3, "shares": 10.0,
                "value": 1000.0,
            }
        ]  # fmt: skip
        stats = hand.panel.stats
        assert (stats.mergers_cashed_out, stats.other_missing) == (1, missing)
        listed = hand.panel.reports["mergers_cashed_out"][0]
        assert (listed["sid"], listed["other_sid"], listed["value"]) == (1, 3, 100.0)
        assert hand.panel.total_return[2, 0] == pytest.approx(0.0, abs=1e-15)


def test_exits_from_filings_and_confirmed_distributions_are_booked() -> None:
    # The sources the data layer writes since 2026-12-20: exits read from an
    # 8-K, a return of capital it confirmed, a special dividend it confirmed.
    dates = weekdays("2024-01-02", 5)
    hand = hand_market(
        dates,
        {
            1: [100, 100, None, None, None],  # bought for 104.00 in cash
            2: [50, 50, None, None, None],  # found worthless
            3: [100, 100, 70, 70, 70],  # returns 30.00 of capital
            4: [100, 100, 60, 60, 60],  # pays a special dividend of 40.00
            5: [10, 10, 10, 10, 10],
        },
        actions=[
            action(1, 1, dates[2], "merger_cash", cash=104.0, source="sec:8-K"),
            action(2, 2, dates[2], "worthless", source="sec:8-K"),
            action(3, 3, dates[2], "return_of_capital", cash=30.0,
                   source="tiingo:distribution_confirmed"),
            action(4, 4, dates[2], "cash_dividend", cash=40.0, source="tiingo:confirmed_special"),
        ],
        weights={0: dict.fromkeys(range(1, 6), 0.2)},
    )  # fmt: skip
    script = {dates[0]: {"buy": {"1": 1, "2": 1, "3": 1, "4": 1}}}
    result = run_hand(hand, Scripted(script), decide="daily", initial_cash=350)
    assert [round(v, 9) for v in result.tables["daily"]["value"].to_list()] == [
        350,
        350,
        304,
        304,
        304,
    ]  # +4 on the merger, -50 on the worthless one, nothing on the two distributions
    assert row(result, "dividend_income")["amount"] == 40.0
    (lot,) = result.ledger.lots("3")
    assert lot.basis == 70  # the 30.00 came off the basis and is not income
    assert sorted(result.tables["realization"]["proceeds"].to_list()) == [0.0, 104.0]
    # Large, and right: neither confirmed distribution is an exception.
    assert hand.panel.stats.inconsistent == 0 and hand.panel.stats.suspect == 0
    assert result.counters["suspect_distributions_refused"] == 0


# ------------------------------------------------------------ vendor price factors

GE = {1: [200.0, 200.0, 156.0, 156.0, 156.0, 156.0]}
GE_FACTOR = 1.25


def test_a_price_factor_is_value_that_left_not_a_split_ge_2024_by_hand() -> None:
    # The shape of General Electric on 2024-04-02, with made-up numbers: a
    # ``split`` row of 1.25 from ``tiingo:adjustment_factor``, last close 200,
    # close 156. GE Vernova left that day; nobody's GE share count changed.
    # Read as a split, 10 shares would become 12.5 at 156. Read as it is:
    #   value that left = 200 x (1 - 1/1.25) = 40 a share,
    #   the holder keeps 10 shares, now 1,560, and has 400 in cash,
    #   the basis falls from 2,000 to 1,600, and
    #   the day's return is (156 + 40) / 200 - 1 = -2%.
    left = 200.0 * (1.0 - 1.0 / GE_FACTOR)
    assert left == pytest.approx(40.0)
    hand, result = run_one(
        GE,
        [action(1, 1, DAYS[2], "split", ratio=GE_FACTOR, source="tiingo:adjustment_factor")],
        initial_cash=2000.0,
    )
    (step,) = hand.panel.actions(2)
    assert (step.do, step.kind, step.notes) == ("capital", "split", ("factors_as_capital",))
    assert step.cash == pytest.approx(left)
    assert result.ledger.position("1") == 10  # not 12.5
    (lot,) = result.ledger.lots("1")
    assert float(lot.basis) == pytest.approx(2000.0 - 10 * left)
    assert values(result)[2] == pytest.approx(1560.0 + 10 * left)
    assert hand.panel.total_return[2, 0] == pytest.approx((156.0 + left) / 200.0 - 1.0)
    assert hand.panel.total_return[2, 0] == pytest.approx(-0.02)
    assert hand.panel.price_return[2, 0] == pytest.approx(156.0 / 200.0 - 1.0)
    assert len(result.tables["dividend_income"]) == 0 and len(result.tables["realization"]) == 0
    assert result.counters["factors_as_capital"] == 1
    stats = hand.panel.stats
    assert (stats.factors_as_capital, stats.factors_restated, stats.inconsistent) == (1, 0, 0)
    assert hand.panel.reports["factors_as_capital"][0]["factor"] == GE_FACTOR
    # The same row from the vendor's ordinary source is a split, as before.
    _, split = run_one(GE, [action(1, 1, DAYS[2], "split", ratio=GE_FACTOR)], initial_cash=2000.0)
    assert float(split.ledger.position("1")) == pytest.approx(12.5)


def test_a_distribution_stated_as_a_factor_and_as_cash_is_paid_once() -> None:
    # The shape of Kellanova on 2023-10-02, with made-up numbers: a factor of
    # 1.06 and a "dividend" of 5.70 the same day, both for WK Kellogg leaving.
    # Last close 100: the factor says 100 x (1 - 1/1.06) = 5.66 left. One distribution, paid
    # once, as capital; paying both would add 6% to the day.
    left = 100.0 * (1.0 - 1.0 / 1.06)
    hand, result = run_one(
        {1: [100.0, 100.0, 94.0, 94.0, 94.0, 94.0]},
        [
            action(1, 1, DAYS[2], "cash_dividend", cash=5.7),
            action(2, 1, DAYS[2], "split", ratio=1.06, source="tiingo:adjustment_factor"),
        ],
        initial_cash=1000.0,
    )
    assert [(s.do, s.notes) for s in hand.panel.actions(2)] == [
        ("capital", ("factors_as_capital",)),
        ("skip", ("distributions_stated_twice",)),
    ]
    assert len(result.tables["dividend_income"]) == 0
    assert values(result)[2] == pytest.approx(940.0 + 10 * left)
    assert hand.panel.total_return[2, 0] == pytest.approx((94.0 + left) / 100.0 - 1.0)
    assert result.counters["distributions_stated_twice"] == 1
    assert hand.panel.stats.distributions_stated_twice == 1
    # An ordinary dividend on the day of a factor is a different payment: both are made.
    hand, result = run_one(
        {1: [100.0, 100.0, 93.0, 93.0, 93.0, 93.0]},
        [
            action(1, 1, DAYS[2], "cash_dividend", cash=0.5),
            action(2, 1, DAYS[2], "split", ratio=1.06, source="tiingo:adjustment_factor"),
        ],
        initial_cash=1000.0,
    )
    assert row(result, "dividend_income")["amount"] == 5.0
    assert hand.panel.stats.distributions_stated_twice == 0


@pytest.mark.parametrize(
    ("off", "same"), [(0.09, True), (-0.09, True), (0.11, False), (-0.11, False)]
)
def test_the_band_for_one_distribution_stated_twice_is_a_tenth(off: float, same: bool) -> None:
    left = 100.0 * (1.0 - 1.0 / 1.06)
    cash = left * (1.0 + off)
    hand, result = run_one(
        {1: [100.0, 100.0, 94.0, 94.0, 94.0, 94.0]},
        [
            action(1, 1, DAYS[2], "cash_dividend", cash=cash),
            action(2, 1, DAYS[2], "split", ratio=1.06, source="tiingo:adjustment_factor"),
        ],
        initial_cash=1000.0,
    )
    paid = left if same else left + cash
    assert hand.panel.total_return[2, 0] == pytest.approx((94.0 + paid) / 100.0 - 1.0)
    assert hand.panel.stats.distributions_stated_twice == int(same)
    assert len(result.tables["dividend_income"]) == int(not same)


def test_one_factor_stands_for_one_cash_row_and_no_more() -> None:
    # Two cash rows of the size the factor implies: the factor is one of them.
    # The other is a second payment and is made.
    left = 100.0 * (1.0 - 1.0 / 1.06)
    hand, result = run_one(
        {1: [100.0, 100.0, 88.0, 88.0, 88.0, 88.0]},
        [
            action(1, 1, DAYS[2], "cash_dividend", cash=5.7),
            action(2, 1, DAYS[2], "return_of_capital", cash=5.6),
            action(3, 1, DAYS[2], "split", ratio=1.06, source="tiingo:adjustment_factor"),
        ],
        initial_cash=1000.0,
    )
    assert sorted(s.do for s in hand.panel.actions(2)) == ["capital", "capital", "skip"]
    assert hand.panel.stats.distributions_stated_twice == 1
    assert hand.panel.total_return[2, 0] == pytest.approx((88.0 + left + 5.6) / 100.0 - 1.0)
    assert values(result)[2] == pytest.approx(880.0 + 10 * (left + 5.6))


def test_a_factor_under_one_or_with_no_last_close_restates_the_position() -> None:
    # Under one, shares were consolidated (0.955 new shares for one, as in a
    # merger into a new parent): there is no value that left to pay out.
    hand, result = run_one(
        {1: [95.5, 95.5, 100, 100, 100, 100]},
        [action(1, 1, DAYS[2], "split", ratio=0.955, source="tiingo:adjustment_factor")],
        initial_cash=955,
    )
    assert float(result.ledger.position("1")) == pytest.approx(9.55)
    assert values(result) == [955.0] * 6
    assert result.counters["factors_restated"] == 1
    assert (hand.panel.stats.factors_restated, hand.panel.stats.factors_as_capital) == (1, 0)
    # Listed for the manifest: the rule cannot tell a consolidation from a
    # reverse split with a distribution folded in, so a person must.
    assert result.factors_restated == [
        {"date": DAYS[2].isoformat(), "sid": 1, "factor": 0.955, "shares_before": 10.0}
    ]
    # No close before the day: nothing to measure what left against.
    hand = hand_market(
        DAYS,
        {1: [None, None, 100, 100, 100, 100], 2: [10] * 6},
        actions=[action(1, 1, DAYS[2], "split", ratio=1.2, source="tiingo:adjustment_factor")],
        weights={0: {2: 1.0}},
    )
    assert [s.do for s in hand.panel.actions(2)] == ["restate"]


# ------------------------------------------------------------ suspect closes, low prices


def test_a_suspect_close_is_not_a_mark_and_not_a_price_to_trade_at() -> None:
    # The third close is one the data layer does not stand behind (14.75 times
    # the one before, back the next day). The holding keeps its mark, the name
    # is out of that day's decision, and the next return is 101 over 100.
    closes = {1: [100, 100, 1475, 101, 101, 101], 2: [10] * 6}
    hand = hand_market(DAYS, closes, suspect=[(2, 1)], weights={0: {1: 0.5, 2: 0.5}})
    strategy = Scripted({DAYS[0]: {"buy": {"1": 5}}})
    result = run_hand(hand, strategy, decide="daily", initial_cash=1000)
    assert values(result) == [1000, 1000, 1000, 1005, 1005, 1005]
    assert np.isnan(hand.panel.close[2, 0]) and hand.panel.suspect(2) == (0,)
    assert hand.panel.total_return[2, 0] == 0.0
    assert hand.panel.total_return[3, 0] == pytest.approx(0.01)
    seen = strategy.inputs[DAYS[2]]
    assert np.isnan(seen["prices"][0]) and seen["target"].tolist() == [0.0, 1.0]
    assert result.counters["suspect_price_days"] == 1 and result.counters["stale_marks"] == 1
    assert result.suspect_prices == [
        {"date": DAYS[2].isoformat(), "sid": 1, "held": True, "index_member": True}
    ]
    stats = hand.panel.stats
    assert (stats.suspect_prices, stats.inconsistent) == (1, 0)  # not checked against it
    assert hand.panel.reports["suspect_prices"] == [
        {"date": DAYS[2].isoformat(), "sid": 1, "close": 1475.0}
    ]
    # Unmarked, the same close is a 1,375% day and two exceptions.
    raw = hand_market(DAYS, closes, weights={0: {1: 0.5, 2: 0.5}})
    assert raw.panel.total_return[2, 0] == pytest.approx(13.75)
    assert raw.panel.stats.inconsistent == 2


def test_a_suspect_close_after_the_exit_does_nothing() -> None:
    # The store has closes dated after a security's exit, marked suspect.
    raw, _ = run_one(
        {1: [100, 100, None, 7, None, None]},
        [action(1, 1, DAYS[2], "merger_cash", cash=100.0, source="sec:8-K")],
    )
    assert raw.panel.total_return[3, 0] == pytest.approx(-0.93)  # unmarked: a price again
    hand = hand_market(
        DAYS,
        {1: [100, 100, None, 7, None, None]},
        actions=[action(1, 1, DAYS[2], "merger_cash", cash=100.0, source="sec:8-K")],
        suspect=[(3, 1)],
    )
    assert hand.panel.stats.stale_exits == 0 and hand.panel.stats.suspect_prices == 1
    assert (hand.panel.total_return[3:, 0] == 0.0).all()


def test_no_new_position_under_a_dollar_and_one_already_held_can_be_sold() -> None:
    closes = {1: [100] * 6, 2: [0.5, 0.5, 2.0, 2.0, 0.8, 0.8]}
    hand = hand_market(DAYS, closes, weights={0: {1: 0.5, 2: 0.5}})
    script = {
        DAYS[0]: {"buy": {"1": 1}},
        DAYS[2]: {"buy": {"2": 10}},
        DAYS[5]: {"sell": {"2": 10}},
    }
    strategy = Scripted(script)
    result = run_hand(hand, strategy, decide="daily", initial_cash=1000)
    # Under a dollar and not held: no price is offered, and no target weight.
    first = strategy.inputs[DAYS[0]]
    assert np.isnan(first["prices"][1]) and first["target"].tolist() == [1.0, 0.0]
    # At 2.00 it can be bought. Back under a dollar it is held: priced, and sold.
    assert strategy.inputs[DAYS[2]]["prices"][1] == 2.0
    assert strategy.inputs[DAYS[4]]["prices"][1] == 0.8
    assert result.ledger.position("2") == 0
    assert result.counters["low_price_names"] == 2  # the first two days
    assert result.counters["missing_price_names"] == 0
    # The floor is a setting, and part of the run's identity.
    free = Scripted({DAYS[0]: {"buy": {"2": 10}}})
    result = run_hand(hand, free, decide="daily", initial_cash=1000, min_open_price=0.0)
    assert result.ledger.position("2") == 10 and result.counters["low_price_names"] == 0
    assert RunConfig().to_json()["min_open_price"] == 1.0
    with pytest.raises(ValueError, match="min_open_price"):
        RunConfig(min_open_price=-1.0)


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
