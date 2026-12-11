"""Worked examples of the tax rules, one rule per test."""

from __future__ import annotations

from datetime import date, timedelta
from fractions import Fraction as F

import pytest

from openharvest import Ledger, LedgerError, Method, TaxRates, is_long_term

D = date(2021, 3, 1)


def day(n: int) -> date:
    return D + timedelta(days=n)


def test_irs_pub_550_example():
    # Buy 100 shares for $1,000, sell for $750, buy 100 again within 30 days
    # for $800: the $250 loss is disallowed and the new basis is $1,050.
    led = Ledger()
    led.buy("X", day(0), 100, 10)
    (sale,) = led.sell("X", day(40), 100, "7.5")
    assert sale.gain == -250 and sale.disallowed == 0
    (lot,) = led.buy("X", day(50), 100, 8)
    (sale,) = led.realizations
    assert sale.disallowed == 250 and sale.recognized == 0
    assert lot.basis == 1050 and lot.wash_adj == 250 and lot.is_replacement


def test_no_wash_on_day_31_but_wash_on_day_30():
    for gap, washed in ((30, True), (31, False)):
        led = Ledger()
        led.buy("X", day(0), 10, 10)
        led.sell("X", day(100), 10, 6)
        led.buy("X", day(100 + gap), 10, 6)
        assert (led.realizations[0].disallowed > 0) is washed


def test_partial_replacement_disallows_pro_rata():
    led = Ledger()
    led.buy("X", day(0), 100, 10)
    led.sell("X", day(40), 100, 6)  # loss of 400
    lots = led.buy("X", day(45), 40, 6)
    (sale,) = led.realizations
    assert sale.wash_qty == 40 and sale.disallowed == 160 and sale.recognized == -240
    assert [(lot.qty, lot.basis) for lot in lots] == [(40, 240 + 160)]


def test_purchase_larger_than_loss_is_split_into_two_lots():
    led = Ledger()
    led.buy("X", day(0), 10, 10)
    led.sell("X", day(40), 10, 6)
    replacement, rest = led.buy("X", day(41), 25, 6)
    assert (replacement.qty, replacement.basis, replacement.is_replacement) == (10, 100, True)
    assert (rest.qty, rest.basis, rest.is_replacement) == (15, 90, False)


def test_purchase_before_the_sale_counts():
    led = Ledger()
    led.buy("X", day(0), 10, 10)
    led.buy("X", day(50), 10, 7)
    (sale,) = led.sell("X", day(60), 10, 6)  # FIFO sells the day-0 lot
    assert sale.disallowed == 40
    (lot,) = led.lots("X")
    assert lot.basis == 70 + 40 and lot.is_replacement


def test_selling_part_of_one_purchase_is_not_a_wash_sale():
    led = Ledger()
    led.buy("X", day(0), 20, 10)
    (sale,) = led.sell("X", day(5), 10, 6)
    assert sale.disallowed == 0
    assert not led.lots("X")[0].is_replacement


def test_replacement_shares_absorb_only_one_loss():
    led = Ledger()
    led.buy("X", day(0), 10, 10)
    led.buy("X", day(1), 10, 10)
    led.buy("X", day(50), 10, 8)
    first, second = led.sell("X", day(60), 20, 6)
    assert first.disallowed == 40  # matched to the day-50 shares
    assert second.disallowed == 0  # nothing left to match


def test_holding_period_carries_over():
    led = Ledger()
    led.buy("X", day(0), 10, 10)
    led.sell("X", day(300), 10, 6)
    (lot,) = led.buy("X", day(310), 10, 6)
    assert lot.holding_start == day(10)
    # 100 days later the new shares are long-term: 300 days tacked on plus 100 held.
    (sale,) = led.sell("X", day(410), 10, 20)
    assert sale.long_term and sale.gain == 200 - (60 + 40)


def test_chained_wash_sales_keep_deferring_the_loss():
    led = Ledger()
    led.buy("X", day(0), 10, 10)
    led.sell("X", day(40), 10, 8)  # -20
    led.buy("X", day(41), 10, 8)  # basis 100
    led.sell("X", day(45), 10, 7)  # -30
    led.buy("X", day(46), 10, 7)  # basis 100
    assert led.basis("X") == 100
    assert sum(r.recognized for r in led.realizations) == 0
    led.sell("X", day(200), 10, 7)
    assert sum(r.recognized for r in led.realizations) == -30  # the whole economic loss


def test_long_term_boundary():
    assert not is_long_term(date(2020, 1, 2), date(2021, 1, 2))
    assert is_long_term(date(2020, 1, 2), date(2021, 1, 3))
    assert not is_long_term(date(2020, 2, 28), date(2021, 2, 28))
    assert is_long_term(date(2020, 2, 28), date(2021, 3, 1))
    assert not is_long_term(date(2019, 2, 28), date(2020, 2, 29))
    assert is_long_term(date(2019, 2, 28), date(2020, 3, 1))
    assert is_long_term(date(2020, 2, 29), date(2021, 3, 1))


def test_split_restates_shares_and_pending_losses():
    led = Ledger()
    led.buy("X", day(0), 10, 10)
    led.sell("X", day(40), 4, 5)  # loss of 20 on 4 shares
    led.split("X", day(41), 2)
    assert led.position("X") == 12 and led.basis("X") == 60
    led.buy("X", day(42), 4, "2.5")  # 4 new shares replace 2 old ones
    (sale,) = led.realizations
    assert sale.qty == 8 and sale.wash_qty == 4 and sale.disallowed == 10


def test_split_after_a_partly_matched_loss():
    led = Ledger()
    led.buy("X", day(0), 10, 10)
    led.sell("X", day(40), 10, 6)  # loss of 40 on 10 shares
    led.buy("X", day(41), 4, 6)  # 4 shares matched, 6 still unmatched
    led.split("X", day(42), 2)  # now 12 unmatched post-split shares
    lots = led.buy("X", day(43), 20, 3)
    (sale,) = led.realizations
    assert sale.qty == 20 and sale.wash_qty == 20 and sale.disallowed == 40
    assert [(lot.qty, lot.wash_adj) for lot in lots] == [(12, 24), (8, 0)]


def test_selling_part_of_a_replacement_lot_takes_its_share_of_the_adjustment():
    led = Ledger()
    led.buy("X", day(0), 10, 10)
    led.sell("X", day(40), 10, 6)
    led.buy("X", day(41), 10, 6)  # basis 60 + 40 disallowed
    (sale,) = led.sell("X", day(200), 4, 6)
    assert sale.basis == 40 and sale.gain == -16
    (lot,) = led.lots("X")
    assert (lot.qty, lot.basis, lot.wash_adj) == (6, 60, 24)


def test_substantially_identical_group():
    led = Ledger(identical=lambda s: {"GOOG": "ALPHABET", "GOOGL": "ALPHABET"}.get(s, s))
    led.buy("GOOG", day(0), 10, 100)
    led.sell("GOOG", day(40), 10, 80)
    assert led.buy_blocked_until("GOOGL", day(45)) == day(70)
    (lot,) = led.buy("GOOGL", day(45), 10, 80)
    assert lot.wash_adj == 200
    assert led.buy_blocked_until("GOOGL", day(46)) is None


def test_buy_blocked_until_and_recent_purchases():
    led = Ledger()
    led.buy("X", day(0), 10, 10)
    assert led.recent_purchases("X", day(30)) == 10
    assert led.recent_purchases("X", day(31)) == 0
    led.sell("X", day(40), 10, 6)
    assert led.buy_blocked_until("X", day(70)) == day(70)
    assert led.buy_blocked_until("X", day(71)) is None


def test_lot_selection_methods():
    def fresh() -> Ledger:
        led = Ledger()
        led.buy("X", date(2019, 1, 2), 10, 5)  # long-term, big gain
        led.buy("X", date(2020, 6, 1), 10, 12)  # long-term, loss
        led.buy("X", date(2021, 1, 4), 10, 15)  # short-term, bigger loss
        led.buy("X", date(2021, 1, 5), 10, 9)  # short-term, gain
        return led

    on = date(2021, 6, 1)
    costs = {
        Method.FIFO: [5, 12, 15, 9],
        Method.LIFO: [9, 15, 12, 5],
        Method.HIFO: [15, 12, 9, 5],
        # tax per share at 10: -5*.408, -2*.238, +1*.408, +5*.238
        Method.MIN_TAX: [15, 12, 9, 5],
    }
    for method, expected in costs.items():
        sales = fresh().sell("X", on, 40, 10, method=method, rates=TaxRates())
        assert [r.basis / r.qty for r in sales] == expected, method

    # MIN_TAX differs from HIFO when a long-term lot costs more per share
    led = Ledger()
    led.buy("X", date(2019, 1, 2), 10, 13)  # LT loss: -3 * .238 = -0.714
    led.buy("X", date(2021, 1, 4), 10, 12)  # ST loss: -2 * .408 = -0.816
    (sale,) = led.sell("X", on, 10, 10, method=Method.MIN_TAX)
    assert sale.basis == 120


def test_explicit_picks():
    led = Ledger()
    (a,) = led.buy("X", day(0), 10, 10)
    (b,) = led.buy("X", day(1), 10, 20)
    sales = led.sell("X", day(100), 8, 15, picks=[(b.id, 5), (a.id, 3)])
    assert [(r.lot_id, r.qty, r.gain) for r in sales] == [(b.id, 5, -25), (a.id, 3, 15)]


def test_fees_raise_basis_and_cut_proceeds():
    led = Ledger()
    led.buy("X", day(0), 10, 10, fees=5)
    (sale,) = led.sell("X", day(100), 10, 12, fees=3)
    assert sale.basis == 105 and sale.proceeds == 117 and sale.gain == 12


@pytest.mark.parametrize(
    "bad",
    [
        lambda led: led.sell("X", day(10), 11, 10),
        lambda led: led.sell("Y", day(10), 1, 10),
        lambda led: led.sell("X", day(10), 0, 10),
        lambda led: led.buy("X", day(10), -1, 10),
        lambda led: led.buy("X", D - timedelta(days=1), 1, 10),
        lambda led: led.sell("X", day(10), 5, 10, picks=[(1, 4)]),
        lambda led: led.sell("X", day(10), 5, 10, picks=[(999, 5)]),
        lambda led: led.sell("X", day(10), 1, 1, fees=2),
        lambda led: led.split("X", day(10), 0),
    ],
)
def test_rejected_events_leave_the_ledger_unchanged(bad):
    led = Ledger()
    led.buy("X", day(0), 10, 10)
    before = (led.lots(), led.realizations, led.cost_paid, led.proceeds_received)
    with pytest.raises(LedgerError):
        bad(led)
    after = (led.lots(), led.realizations, led.cost_paid, led.proceeds_received)
    assert [vars_of(x) for x in before[0]] == [vars_of(x) for x in after[0]]
    assert before[1:] == after[1:]
    led.buy("X", day(0), 1, 10)  # the clock did not move either


def vars_of(lot):
    return (lot.id, lot.qty, lot.basis, lot.acquired, lot.holding_start, lot.is_replacement)


def test_float_inputs_mean_their_decimal_value():
    led = Ledger()
    led.buy("X", day(0), 0.1, 0.3)
    assert led.basis("X") == F(3, 100)
