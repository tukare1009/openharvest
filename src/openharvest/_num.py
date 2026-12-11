"""Exact arithmetic for quantities and money.

The ledger keeps every share count and dollar amount as a ``Fraction``. Tax
bookkeeping is full of pro-rata splits (part of a lot sold, part of a loss
disallowed), and exact rationals let the tests assert conservation laws with
``==`` instead of a tolerance.
"""

from __future__ import annotations

import math
from decimal import Decimal
from fractions import Fraction

Num = int | str | float | Decimal | Fraction

ZERO = Fraction(0)


def frac(x: Num) -> Fraction:
    """Convert a number to an exact Fraction.

    Floats go through ``repr`` so that ``0.1`` means one tenth, not the nearest
    binary double.
    """
    if isinstance(x, Fraction):
        return x
    if isinstance(x, bool):
        raise TypeError("bool is not a quantity")
    if isinstance(x, int):
        return Fraction(x)
    if isinstance(x, float):
        if not math.isfinite(x):
            raise ValueError(f"not a finite number: {x!r}")
        return Fraction(repr(x))
    if isinstance(x, Decimal):
        if not x.is_finite():
            raise ValueError(f"not a finite number: {x!r}")
        return Fraction(x)
    if isinstance(x, str):
        return Fraction(x)
    raise TypeError(f"cannot use {type(x).__name__} as a quantity")
