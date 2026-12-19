"""Bad input is refused with a clear error, everywhere a caller can supply it."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from fractions import Fraction

import pytest

from openharvest import Ledger, LedgerError, Lot, Method, select
from openharvest._num import frac

D = date(2020, 1, 2)


def lot(i: int, qty: int, cost: int) -> Lot:
    return Lot(i, "A", Fraction(qty), Fraction(qty * cost), D, D, i)


def test_frac_accepts_exact_types_and_refuses_the_rest():
    assert frac(Decimal("0.1")) == Fraction(1, 10)
    assert frac("1/3") == Fraction(1, 3)
    assert frac(0.1) == Fraction(1, 10)
    for bad in (float("nan"), float("inf"), Decimal("NaN")):
        with pytest.raises(ValueError):
            frac(bad)
    for bad in (True, None, [1]):
        with pytest.raises(TypeError):
            frac(bad)  # type: ignore[arg-type]


def test_min_tax_needs_a_price_and_a_date():
    with pytest.raises(ValueError, match="MIN_TAX"):
        select([lot(1, 5, 10)], Fraction(1), Method.MIN_TAX)


def test_select_refuses_an_unknown_method_and_too_few_shares():
    with pytest.raises(ValueError, match="unknown method"):
        select([lot(1, 5, 10)], Fraction(1), "fifo-ish")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not enough shares"):
        select([lot(1, 5, 10)], Fraction(6), Method.FIFO)


def test_picks_must_be_positive_and_fit_their_lot():
    ledger = Ledger()
    (a,) = ledger.buy("A", D, 5, 10)
    (b,) = ledger.buy("A", D, 5, 12)
    for picks in ([(a.id, 6), (b.id, 0)], [(a.id, 7), (b.id, -1)]):
        with pytest.raises(LedgerError, match="each pick"):
            ledger.sell("A", date(2020, 6, 1), 6, 11, picks=picks)
    assert ledger.position("A") == 10


def test_a_datetime_is_not_a_date():
    ledger = Ledger()
    with pytest.raises(LedgerError, match="datetime.date"):
        ledger.buy("A", datetime(2020, 1, 2, 9, 30), 1, 10)
    with pytest.raises(LedgerError, match="datetime.date"):
        ledger.buy("A", "2020-01-02", 1, 10)  # type: ignore[arg-type]
    assert ledger.symbols() == []
