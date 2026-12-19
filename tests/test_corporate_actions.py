"""Worked examples of the corporate-action and income rules, one rule per test.

Every number here was worked out by hand from the rule as written in
``docs/tax-rules.md``; the arithmetic is in the comments.
"""

from __future__ import annotations

from datetime import date, timedelta
from fractions import Fraction as F

import pytest

from openharvest import Ledger, LedgerError
from openharvest.lots import Kind

D = date(2021, 3, 1)


def day(n: int) -> date:
    return D + timedelta(days=n)


def state(led: Ledger, symbols=("X", "Y", "Z")):
    """Everything a refused event must leave alone."""
    return (
        [
            (
                x.id,
                x.symbol,
                x.qty,
                x.basis,
                x.acquired,
                x.holding_start,
                x.origin,
                x.wash_adj,
                x.is_replacement,
                x.wash_eligible,
            )
            for x in led.lots()
        ],
        [
            (r.id, r.symbol, r.qty, r.proceeds, r.basis, r.wash_qty, r.disallowed, r.kind)
            for r in led.realizations
        ],
        [(i.id, i.symbol, i.on, i.shares, i.amount) for i in led.income],
        led.cost_paid,
        led.proceeds_received,
        led.income_received,
        led.capital_returned,
        led.version,
        {s: led.buy_blocked_until(s, day(60)) for s in symbols},
    )


# ------------------------------------------------------------------ dividends


def test_cash_dividend_is_income_and_leaves_basis_alone():
    led = Ledger()
    led.buy("X", day(0), 100, 10)
    led.buy("X", day(5), 20, 12)
    income = led.dividend("X", day(30), "0.25")  # 120 shares x $0.25
    assert (income.symbol, income.on, income.shares, income.amount) == ("X", day(30), 120, 30)
    assert led.income_received == 30
    assert led.basis("X") == 1000 + 240 and led.position("X") == 120
    assert led.realizations == [] and led.proceeds_received == 0
    led.dividend("X", day(120), "0.5")
    assert [i.amount for i in led.income] == [30, 60] and led.income_received == 90


def test_stock_dividend_spreads_basis_and_keeps_the_holding_period():
    led = Ledger()
    led.buy("X", day(0), 100, "10.5")  # basis 1,050
    led.stock_dividend("X", day(200), "0.05")  # 5 new shares
    (lot,) = led.lots("X")
    assert (lot.qty, lot.basis, lot.cost_per_share) == (105, 1050, 10)
    assert lot.acquired == day(0) and lot.holding_start == day(0)
    # All 105 shares, the 5 new ones included, are long-term a year after the purchase.
    (sale,) = led.sell("X", day(366), 105, 11)
    assert sale.long_term and sale.gain == 105
    assert led.income == []  # not income


def test_stock_dividend_is_exactly_a_split():
    a, b = Ledger(), Ledger()
    for led in (a, b):
        led.buy("X", day(0), 30, 10)
        led.sell("X", day(40), 10, 6)  # a loss still inside its window
    a.stock_dividend("X", day(41), F(1, 2))
    b.split("X", day(41), F(3, 2))
    assert state(a) == state(b)


# ---------------------------------------------------------- return of capital


def test_return_of_capital_reduces_basis():
    led = Ledger()
    led.buy("X", day(0), 100, 10)  # basis 1,000
    assert led.return_of_capital("X", day(30), 4) == []  # $400 back, all of it basis
    assert led.basis("X") == 600 and led.capital_returned == 400
    assert led.realizations == [] and led.proceeds_received == 0 and led.income == []
    # Sold later at the purchase price: the $400 comes back as gain.
    (sale,) = led.sell("X", day(60), 100, 10)
    assert sale.gain == 400


def test_return_of_capital_above_basis_is_a_gain_lot_by_lot():
    led = Ledger()
    (old,) = led.buy("X", date(2019, 1, 2), 10, 2)  # basis 20, long-term by 2021
    (new,) = led.buy("X", day(0), 10, 10)  # basis 100, short-term
    # $5 a share. Old lot: $50 against $20 of basis, $30 gain. New lot: basis 100 -> 50.
    (gain,) = led.return_of_capital("X", day(30), 5)
    assert (gain.kind, gain.lot_id, gain.qty) == (Kind.RETURN_OF_CAPITAL, old.id, 10)
    assert (gain.proceeds, gain.basis, gain.gain, gain.long_term) == (30, 0, 30, True)
    assert not gain.kind.closes_shares and led.position("X") == 20
    assert [(lot.id, lot.basis) for lot in led.lots("X")] == [(old.id, 0), (new.id, 50)]
    assert led.capital_returned == 20 + 50 and led.proceeds_received == 30
    # $6 more a share: the old lot has no basis left, the new lot has 50.
    first, second = led.return_of_capital("X", day(40), 6)
    assert (first.gain, first.long_term) == (60, True)
    assert (second.gain, second.long_term) == (10, False)
    assert led.basis("X") == 0 and led.capital_returned == 120


def test_return_of_capital_uses_a_wash_sale_adjustment_last():
    led = Ledger()
    led.buy("X", day(0), 100, 10)
    led.sell("X", day(40), 100, "7.5")  # -250
    led.buy("X", day(50), 100, 8)  # basis 800 + 250 disallowed = 1,050
    led.return_of_capital("X", day(60), 9)  # $900: basis 150, all of it the adjustment
    (lot,) = led.lots("X")
    assert (lot.basis, lot.wash_adj) == (150, 150)
    (gain,) = led.return_of_capital("X", day(70), 2)  # $200 against 150: gain 50
    (lot,) = led.lots("X")
    assert (lot.basis, lot.wash_adj, gain.gain) == (0, 0, 50)
    # Paid 1,000 + 800, received 750 + 900 + 200: a profit of 50, all recognized.
    assert sum(r.recognized for r in led.realizations) == 50


# --------------------------------------------------------------- cash mergers


def test_cash_merger_sells_every_lot_at_the_cash_price():
    led = Ledger()
    led.buy("X", day(0), 10, 10)
    led.buy("X", day(400), 10, 20)
    first, second = led.cash_merger("X", day(410), 15)
    assert (first.gain, first.long_term, first.kind) == (50, True, Kind.CASH_MERGER)
    assert (second.gain, second.long_term, second.kind) == (-50, False, Kind.CASH_MERGER)
    assert led.position("X") == 0 and led.lots("X") == [] and led.proceeds_received == 300
    assert first.kind.closes_shares


def test_cash_merger_losses_are_subject_to_the_wash_sale_rule():
    led = Ledger(identical=lambda s: {"A": "CO", "B": "CO"}.get(s, s))
    led.buy("A", day(0), 10, 10)
    led.buy("B", day(90), 4, 7)  # the other share class, 10 days before the merger
    (sale,) = led.cash_merger("A", day(100), 6)  # -40 on 10 shares
    # 4 of the 10 loss shares are replaced by the B shares: 16 disallowed.
    assert (sale.wash_qty, sale.disallowed, sale.recognized) == (4, 16, -24)
    (b,) = led.lots("B")
    assert (b.basis, b.wash_adj, b.is_replacement) == (28 + 16, 16, True)
    # The other 6 can still be washed by a purchase in the next 30 days.
    assert led.buy_blocked_until("B", day(101)) == day(130)
    led.buy("B", day(130), 6, 7)
    assert led.realizations[0].disallowed == 40


# -------------------------------------------------------------- stock mergers


def test_stock_merger_carries_basis_and_holding_period():
    led = Ledger()
    (x,) = led.buy("X", day(0), 10, 30)  # basis 300
    (y,) = led.buy("Y", day(200), 4, 25)
    assert led.stock_merger("X", day(400), "Y", F(3, 2)) == []  # no gain or loss
    assert led.position("X") == 0 and "X" not in led.symbols()
    first, second = led.lots("Y")  # the older purchase goes first
    assert (first.id, first.qty, first.basis, first.origin) == (x.id, 15, 300, x.origin)
    assert (first.acquired, first.holding_start) == (day(0), day(0))
    assert second.id == y.id
    assert led.realizations == [] and led.proceeds_received == 0
    # FIFO now sells the converted shares first, long-term on the old purchase date.
    (sale,) = led.sell("Y", day(401), 15, 25)
    assert (sale.lot_id, sale.long_term, sale.gain) == (x.id, True, 75)


def test_cash_in_lieu_of_a_fractional_share_is_a_sale_of_the_fraction():
    led = Ledger()
    (a,) = led.buy("X", day(0), 3, 10)  # basis 30
    (b,) = led.buy("X", day(10), 4, 12)  # basis 48
    # 1 Y for 2 X: 1.5 + 2 = 3.5 Y. The half share is paid out at $24 a share.
    (sale,) = led.stock_merger("X", day(50), "Y", F(1, 2), cash_in_lieu=24)
    # It comes from the oldest lot: half a Y share carrying 30 / 1.5 * 0.5 = 10 of basis.
    assert (sale.kind, sale.symbol, sale.lot_id, sale.qty) == (
        Kind.CASH_IN_LIEU,
        "Y",
        a.id,
        F(1, 2),
    )
    assert (sale.proceeds, sale.basis, sale.gain, sale.sold) == (12, 10, 2, day(50))
    assert [(lot.id, lot.qty, lot.basis) for lot in led.lots("Y")] == [(a.id, 1, 20), (b.id, 2, 48)]
    assert led.proceeds_received == 12 and led.version == 3  # one event, however much it did


def test_cash_in_lieu_spanning_lots_and_none_when_shares_are_whole():
    led = Ledger()
    led.buy("X", day(0), 1, 12)
    led.buy("X", day(1), 4, 12)
    # 3 Y for 8 X: 0.375 + 1.5 = 1.875 Y; 0.875 is paid out, all of lot one and 0.5 of lot two.
    one, two = led.stock_merger("X", day(50), "Y", F(3, 8), cash_in_lieu=40)
    assert (one.qty, one.proceeds, one.basis) == (F(3, 8), 15, 12)
    assert (two.qty, two.proceeds, two.basis) == (F(1, 2), 20, 16)
    assert led.position("Y") == 1 and led.basis("Y") == 32

    whole = Ledger()
    whole.buy("X", day(0), 4, 10)
    assert whole.stock_merger("X", day(50), "Y", F(1, 2), cash_in_lieu=24) == []
    assert whole.position("Y") == 2

    kept = Ledger()
    kept.buy("X", day(0), 3, 10)
    assert kept.stock_merger("X", day(50), "Y", F(1, 2)) == []  # no cash offered: fraction stays
    assert kept.position("Y") == F(3, 2)


def test_shares_received_in_a_merger_are_never_replacement_shares():
    led = Ledger()
    led.buy("X", day(0), 5, 10)
    led.buy("X", day(1), 5, 10)
    led.stock_merger("X", day(2), "Y", 1)
    assert all(not lot.wash_eligible for lot in led.lots("Y"))
    assert led.recent_purchases("Y", day(3)) == 0
    # Selling one at a loss: the other lot was "acquired" two days ago, but in an
    # exchange, not a purchase, so nothing is disallowed.
    (sale,) = led.sell("Y", day(3), 1, 4)
    assert (sale.gain, sale.disallowed) == (-6, 0)
    # A real purchase of Y in the window does replace it.
    led.buy("Y", day(10), 1, 4)
    assert led.realizations[0].disallowed == 6


def test_cash_and_stock_merger_recognizes_gain_up_to_the_cash():
    led = Ledger()
    (a,) = led.buy("X", date(2019, 1, 2), 10, 10)  # basis 100
    (b,) = led.buy("X", day(0), 10, 13)  # basis 130
    (c,) = led.buy("X", day(1), 10, 20)  # basis 200
    # Per X share: one Y share worth $12 plus $3 in cash, so $15 in all.
    first, second = led.stock_merger("X", day(30), "Y", 1, cash=3, into_price=12)
    # a: realized 150 - 100 = 50, more than the $30 of cash: recognize 30. Basis 100 - 30 + 30.
    assert (first.kind, first.lot_id, first.gain, first.long_term) == (Kind.BOOT, a.id, 30, True)
    # b: realized 150 - 130 = 20, less than the cash: recognize 20. Basis 130 - 30 + 20.
    assert (second.lot_id, second.gain, second.long_term) == (b.id, 20, False)
    # c: realized 150 - 200, a loss: nothing recognized. Basis 200 - 30.
    assert [(lot.id, lot.qty, lot.basis) for lot in led.lots("Y")] == [
        (a.id, 10, 100),
        (b.id, 10, 120),
        (c.id, 10, 170),
    ]
    assert first.symbol == "X" and not first.kind.closes_shares
    # $90 of cash: 50 was gain, 40 came out of basis.
    assert led.proceeds_received == 50 and led.capital_returned == 40


# ------------------------------------------------------------------ spin-offs


def test_spin_off_allocates_basis_and_carries_the_holding_period():
    led = Ledger()
    (p,) = led.buy("P", day(0), 100, 10)  # basis 1,000
    (child,) = led.spin_off("P", day(100), "C", F(1, 4), F(1, 5))  # 25 C shares, 20% of basis
    assert (child.symbol, child.qty, child.basis) == ("C", 25, 200)
    assert (child.acquired, child.holding_start, child.origin) == (day(0), day(0), p.origin)
    assert not child.wash_eligible
    (parent,) = led.lots("P")
    assert (parent.qty, parent.basis, parent.wash_eligible) == (100, 800, True)
    assert led.realizations == [] and led.capital_returned == 0
    # The child is long-term a year after the parent was bought, not after the spin-off.
    (sale,) = led.sell("C", day(366), 25, 10)
    assert sale.long_term and sale.gain == 50


def test_spin_off_splits_a_wash_sale_adjustment_with_the_basis():
    led = Ledger()
    led.buy("P", day(0), 10, 10)
    led.sell("P", day(300), 10, 6)  # -40
    led.buy("P", day(310), 10, 6)  # basis 60 + 40, holding period starts day 10
    (child,) = led.spin_off("P", day(320), "C", 2, F(1, 4))
    (parent,) = led.lots("P")
    assert (parent.basis, parent.wash_adj) == (75, 30)
    assert (child.qty, child.basis, child.wash_adj) == (20, 25, 10)
    assert child.holding_start == parent.holding_start == day(10)
    assert child.is_replacement and child.acquired == day(310)


def test_spun_off_shares_join_existing_child_lots_in_date_order():
    led = Ledger()
    (c1,) = led.buy("C", day(0), 1, 5)
    led.buy("P", day(10), 10, 10)
    (c2,) = led.buy("C", day(20), 1, 5)
    (child,) = led.spin_off("P", day(40), "C", 1, F(1, 2))  # 10 C shares at $5 of basis each
    assert [lot.id for lot in led.lots("C")] == [c1.id, child.id, c2.id]
    # Selling a spun-off share at a loss next to a purchase of C: c2 was bought
    # 20 days ago and does replace it (c1, 40 days ago, would not).
    (sale,) = led.sell("C", day(40), 1, 1, picks=[(child.id, 1)])
    assert sale.disallowed == 4
    assert [lot.is_replacement for lot in led.lots("C")] == [False, False, True]


# ------------------------------------------------------------- ticker changes


def test_rename_moves_lots_pending_losses_and_history():
    led = Ledger()
    (lot,) = led.buy("OLD", day(0), 20, 10)
    led.dividend("OLD", day(5), 1)
    led.sell("OLD", day(40), 10, 6)  # -40, inside its window until day 70
    led.rename("OLD", day(45), "NEW")
    assert led.symbols() == ["NEW"] and led.position("OLD") == 0
    (moved,) = led.lots("NEW")
    assert (moved.id, moved.qty, moved.basis, moved.acquired) == (lot.id, 10, 100, day(0))
    assert [r.symbol for r in led.realizations] == ["NEW"]
    assert [i.symbol for i in led.income] == ["NEW"]
    assert led.buy_blocked_until("NEW", day(46)) == day(70)
    assert led.buy_blocked_until("OLD", day(46)) is None
    (bought,) = led.buy("NEW", day(50), 10, 6)
    assert bought.wash_adj == 40 and led.realizations[0].disallowed == 40
    # A split after the rename still restates a pending loss made under the old name.
    led.sell("NEW", day(100), 4, 1, picks=[(moved.id, 4)])
    led.rename("NEW", day(101), "NEWER")
    led.split("NEWER", day(102), 2)
    assert led.realizations[-1].qty == 8


def test_rename_joins_the_identity_group_of_the_new_symbol():
    led = Ledger(identical=lambda s: {"A": "CO", "B": "CO"}.get(s, s))
    led.buy("T", day(0), 10, 10)
    led.buy("A", day(0), 10, 10)
    led.sell("T", day(40), 5, 6)  # -20, pending under T
    led.sell("A", day(40), 5, 6)  # -20, pending under the group
    led.rename("T", day(41), "B")
    # Both losses now block either class, and the A loss did not move anywhere.
    assert led.buy_blocked_until("A", day(42)) == day(70)
    led.buy("A", day(42), 10, 6)
    assert [r.disallowed for r in led.realizations] == [20, 20]
    # A later purchase under the new name is a recent purchase for the whole group.
    led.buy("B", day(80), 3, 6)
    assert led.recent_purchases("A", day(81)) == 3


def test_rename_leaves_other_members_of_the_old_group_alone():
    led = Ledger(identical=lambda s: {"A": "CO", "B": "CO"}.get(s, s))
    led.buy("A", day(0), 10, 10)
    led.buy("B", day(0), 10, 10)
    led.sell("A", day(40), 5, 6)
    led.sell("B", day(40), 5, 6)
    led.rename("B", day(41), "Z")  # B leaves the group
    assert led.buy_blocked_until("A", day(42)) == day(70)
    assert led.buy_blocked_until("Z", day(42)) == day(70)
    led.buy("Z", day(42), 10, 6)  # replaces only the loss that was B's
    assert [r.disallowed for r in led.realizations] == [0, 20]
    # A's recent purchases no longer include what is now Z.
    assert led.recent_purchases("A", day(42)) == 0


def test_rename_of_a_symbol_with_nothing_open_is_accepted():
    led = Ledger()
    led.rename("OLD", day(0), "NEW")
    assert led.version == 1 and led.symbols() == []


# ------------------------------------------------------ delisting, worthless


def test_delisting_closes_every_lot_at_the_terminal_value():
    led = Ledger()
    led.buy("X", day(0), 10, 10)
    (sale,) = led.delist("X", day(100), "0.5")
    assert (sale.kind, sale.proceeds, sale.gain, sale.sold) == (Kind.DELISTING, 5, -95, day(100))
    assert not sale.long_term and led.position("X") == 0


def test_worthless_security_is_a_loss_as_if_sold_on_the_last_day_of_the_year():
    led = Ledger()
    led.buy("X", date(2020, 6, 1), 10, 10)
    led.buy("X", date(2021, 2, 1), 10, 10)
    first, second = led.worthless("X", date(2021, 3, 1))
    assert first.kind is Kind.WORTHLESS and first.sold == date(2021, 3, 1)
    assert (first.proceeds, first.gain, second.gain) == (0, -100, -100)
    # Nine months held on 1 March, but more than a year by 31 December 2021.
    assert first.long_term
    # Bought 1 February 2021: not more than a year by 31 December 2021.
    assert not second.long_term
    assert led.position("X") == 0 and led.proceeds_received == 0

    # The same dates closed out for cash are judged on the day itself.
    paid = Ledger()
    paid.buy("X", date(2020, 6, 1), 10, 10)
    (sale,) = paid.delist("X", date(2021, 3, 1), "0.01")
    assert not sale.long_term


# ------------------------------------------------------------ refused events


def holding() -> Ledger:
    led = Ledger()
    led.buy("X", day(0), 10, 10)
    led.buy("Y", day(0), 5, 10)
    led.sell("Y", day(5), 2, 4)  # a loss on Y still inside its window
    led.dividend("X", day(6), 1)
    return led


@pytest.mark.parametrize(
    "bad",
    [
        lambda led: led.dividend("X", day(10), 0),
        lambda led: led.dividend("Z", day(10), 1),
        lambda led: led.dividend("X", day(1), 1),
        lambda led: led.return_of_capital("X", day(10), -1),
        lambda led: led.return_of_capital("Z", day(10), 1),
        lambda led: led.stock_dividend("X", day(10), 0),
        lambda led: led.cash_merger("X", day(10), 0),
        lambda led: led.cash_merger("Z", day(10), 5),
        lambda led: led.cash_merger("X", day(1), 5),
        lambda led: led.delist("X", day(10), 0),
        lambda led: led.delist("Z", day(10), 1),
        lambda led: led.worthless("Z", day(10)),
        lambda led: led.worthless("X", day(1)),
        lambda led: led.stock_merger("X", day(10), "Y", 0),
        lambda led: led.stock_merger("X", day(10), "X", 1),
        lambda led: led.stock_merger("Z", day(10), "Y", 1),
        lambda led: led.stock_merger("X", day(10), "Y", 1, cash=-1),
        lambda led: led.stock_merger("X", day(10), "Y", 1, cash=2),  # no price for Y
        lambda led: led.stock_merger("X", day(10), "Y", 1, cash=2, into_price=0),
        lambda led: led.stock_merger("X", day(10), "Y", 1, cash_in_lieu=-1),
        lambda led: led.stock_merger("X", day(1), "Y", 1),
        lambda led: led.spin_off("X", day(10), "C", 0, F(1, 5)),
        lambda led: led.spin_off("X", day(10), "C", 1, 1),
        lambda led: led.spin_off("X", day(10), "C", 1, F(-1, 5)),
        lambda led: led.spin_off("X", day(10), "X", 1, F(1, 5)),
        lambda led: led.spin_off("Z", day(10), "C", 1, F(1, 5)),
        lambda led: led.spin_off("X", day(1), "C", 1, F(1, 5)),
        lambda led: led.rename("X", day(10), "X"),
        lambda led: led.rename("X", day(10), "Y"),  # Y has open lots
        lambda led: led.rename("X", day(1), "W"),
    ],
)
def test_refused_events_leave_the_ledger_unchanged(bad):
    led = holding()
    before = state(led)
    with pytest.raises(LedgerError):
        bad(led)
    assert state(led) == before
    led.buy("X", day(6), 1, 10)  # the clock did not move either


def test_rename_is_refused_while_the_new_symbol_has_a_live_loss():
    led = Ledger()
    led.buy("X", day(0), 10, 10)
    led.buy("Y", day(0), 5, 10)
    led.sell("Y", day(5), 5, 4)  # Y fully sold at a loss: no lots, but a live loss
    before = state(led)
    with pytest.raises(LedgerError, match="in use"):
        led.rename("X", day(35), "Y")
    assert state(led) == before
    led.rename("X", day(36), "Y")  # the window has closed
    assert led.symbols() == ["Y"]


def test_every_accepted_event_counts_once():
    led = Ledger()
    led.buy("X", day(0), 7, 10)
    led.buy("Y", day(0), 1, 10)
    events = [
        lambda: led.dividend("X", day(1), 1),
        lambda: led.return_of_capital("X", day(1), 20),
        lambda: led.stock_dividend("X", day(1), F(1, 7)),
        lambda: led.spin_off("X", day(2), "C", 1, F(1, 2)),
        lambda: led.rename("C", day(2), "K"),
        lambda: led.stock_merger("X", day(3), "Y", F(1, 3), cash=1, into_price=9, cash_in_lieu=9),
        lambda: led.cash_merger("Y", day(4), 9),
        lambda: led.delist("K", day(5), 1),
    ]
    for n, event in enumerate(events, start=3):
        event()
        assert led.version == n
    led.buy("W", day(6), 1, 1)
    led.worthless("W", day(6))
    assert led.version == 12 and led.symbols() == []


def test_a_split_restates_only_its_own_pending_losses_in_a_group():
    led = Ledger(identical=lambda s: {"A": "CO", "B": "CO"}.get(s, s))
    led.buy("A", day(0), 10, 10)
    led.buy("B", day(0), 10, 10)
    led.sell("A", day(40), 4, 6)
    led.sell("B", day(40), 4, 6)
    led.split("A", day(41), 2)
    assert [(r.symbol, r.qty) for r in led.realizations] == [("A", 8), ("B", 4)]
    # 12 loss shares are waiting now: 8 post-split A shares and 4 B shares.
    led.buy("B", day(42), 12, 6)
    assert [(r.wash_qty, r.disallowed) for r in led.realizations] == [(8, 16), (4, 16)]


def test_cash_and_stock_merger_with_a_fractional_ratio():
    led = Ledger()
    (a,) = led.buy("X", day(0), 100, 20)  # basis 2,000
    (b,) = led.buy("X", day(1), 100, 24)  # basis 2,400
    (c,) = led.buy("X", day(2), 100, 27)  # basis 2,700
    # Per X share: 0.731 of a Y share worth $30, plus $5 in cash.
    # Per lot: stock worth 100 x 0.731 x 30 = 2,193 and 500 in cash, 2,693 in all.
    first, second = led.stock_merger("X", day(30), "Y", "0.731", cash=5, into_price=30)
    # a: realized 693, more than the cash: recognize 500. Basis 2,000 - 500 + 500.
    assert (first.lot_id, first.gain, first.qty) == (a.id, 500, 100)
    # b: realized 293, less than the cash: recognize 293. Basis 2,400 - 500 + 293.
    assert (second.lot_id, second.gain) == (b.id, 293)
    # c: realized -7, a loss: nothing recognized. Basis 2,700 - 500.
    assert [(lot.id, lot.qty, lot.basis) for lot in led.lots("Y")] == [
        (a.id, F("73.1"), 2000),
        (b.id, F("73.1"), 2193),
        (c.id, F("73.1"), 2200),
    ]
    # 1,500 of cash: 793 was gain, 707 came out of basis.
    assert led.proceeds_received == 793 and led.capital_returned == 707


def test_a_split_restates_a_loss_sale_only_while_its_window_is_open():
    # The same sale and the same split, with and without an unrelated purchase
    # between them, must leave the same record of the sale.
    for unrelated_buy in (False, True):
        led = Ledger()
        led.buy("X", day(0), 20, 10)
        led.sell("X", day(40), 10, 6)  # a loss; its window closes on day 70
        if unrelated_buy:
            led.buy("X", day(200), 1, 6)
        led.split("X", day(300), 2)
        assert led.realizations[0].qty == 10, unrelated_buy  # sold long ago: not restated

    inside = Ledger()
    inside.buy("X", day(0), 20, 10)
    inside.sell("X", day(40), 10, 6)
    inside.split("X", day(70), 2)  # the last day of the window
    assert inside.realizations[0].qty == 20
    after = Ledger()
    after.buy("X", day(0), 20, 10)
    after.sell("X", day(40), 10, 6)
    after.split("X", day(71), 2)
    assert after.realizations[0].qty == 10


# ------------------------------------------- an identity mapping that raises

GROUP = {"A": "G", "B": "G", "C": "G"}  # anything else is a KeyError


def grouped() -> Ledger:
    led = Ledger(identical=GROUP.__getitem__)
    led.buy("A", day(0), 10, 10)
    led.buy("B", day(1), 10, 10)
    led.sell("B", day(5), 2, 4)  # a loss still inside its window
    led.dividend("A", day(6), 1)
    return led


def group_state(led: Ledger):
    return state(led, ("A", "B"))


@pytest.mark.parametrize(
    "event",
    [
        lambda led: led.buy("Q", day(10), 1, 10),
        lambda led: led.stock_merger("A", day(10), "Q", 1),
        lambda led: led.stock_merger(
            "A", day(10), "Q", "0.5", cash=1, into_price=9, cash_in_lieu=9
        ),
        lambda led: led.spin_off("A", day(10), "Q", 1, F(1, 5)),
        lambda led: led.rename("A", day(10), "Q"),
        lambda led: led.rename("Q", day(10), "R"),
        lambda led: led.rename("Q", day(10), "C"),  # the new name is fine, the old one is not
        lambda led: led.split("Q", day(10), 2),
        lambda led: led.stock_dividend("Q", day(10), F(1, 2)),
    ],
)
def test_an_identity_mapping_that_raises_leaves_the_ledger_unchanged(event):
    led = grouped()
    before = group_state(led)
    with pytest.raises(KeyError):
        event(led)
    assert group_state(led) == before
    led.buy("A", day(6), 1, 10)  # the clock did not move either


def test_holdings_the_mapping_does_not_know_cannot_arise_and_known_ones_still_work():
    # Sales and close-outs act on a holding, and a holding can only exist for a
    # symbol the mapping accepted when it was bought or received. So these
    # events are exercised on known symbols, where they must work as usual.
    led = grouped()
    for event in (
        lambda: led.sell("Q", day(10), 1, 10),
        lambda: led.cash_merger("Q", day(10), 5),
        lambda: led.delist("Q", day(10), 1),
        lambda: led.worthless("Q", day(10)),
        lambda: led.dividend("Q", day(10), 1),
        lambda: led.return_of_capital("Q", day(10), 1),
    ):
        before = group_state(led)
        with pytest.raises(LedgerError):
            event()
        assert group_state(led) == before
    led.stock_merger("A", day(10), "B", 1)
    led.cash_merger("B", day(11), 9)
    assert led.symbols() == []
