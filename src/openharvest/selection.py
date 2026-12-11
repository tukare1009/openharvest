"""Which lots to sell."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from enum import StrEnum
from fractions import Fraction

from .lots import Lot
from .tax import TaxRates

Picks = list[tuple[int, Fraction]]


class Method(StrEnum):
    FIFO = "fifo"  # oldest purchase first
    LIFO = "lifo"  # newest purchase first
    HIFO = "hifo"  # highest cost per share first
    MIN_TAX = "min_tax"  # lowest tax per share first, so the most valuable losses go first


def select(
    lots: Sequence[Lot],
    qty: Fraction,
    method: Method = Method.FIFO,
    *,
    price: Fraction | None = None,
    on: date | None = None,
    rates: TaxRates | None = None,
) -> Picks:
    """Choose ``(lot id, shares)`` pairs that add up to ``qty``.

    ``lots`` must be in acquisition order, which is how the ledger keeps them.
    Ties keep that order. ``MIN_TAX`` needs the sale ``price`` and date.
    """
    order = list(lots)
    if method is Method.LIFO:
        order.reverse()
    elif method is Method.HIFO:
        order.sort(key=lambda lot: -lot.cost_per_share)
    elif method is Method.MIN_TAX:
        if price is None or on is None:
            raise ValueError("MIN_TAX needs the sale price and date")
        r = rates or TaxRates()

        def tax_per_share(lot: Lot) -> Fraction:
            rate = r.long_term if lot.long_term_on(on) else r.short_term
            return (price - lot.cost_per_share) * rate

        order.sort(key=tax_per_share)
    elif method is not Method.FIFO:
        raise ValueError(f"unknown method: {method!r}")

    picks: Picks = []
    left = qty
    for lot in order:
        if left <= 0:
            break
        take = min(left, lot.qty)
        picks.append((lot.id, take))
        left -= take
    if left > 0:
        raise ValueError("not enough shares in the lots given")
    return picks
