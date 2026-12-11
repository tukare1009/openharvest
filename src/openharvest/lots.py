"""Tax lots and realized sales."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from fractions import Fraction

from ._num import ZERO


def one_year_after(d: date) -> date:
    try:
        return d.replace(year=d.year + 1)
    except ValueError:  # 29 February
        return date(d.year + 1, 3, 1)


def is_long_term(holding_start: date, sold: date) -> bool:
    """True when the shares were held for more than one year.

    The holding period starts the day after acquisition, so shares acquired on
    2 January are long-term from 3 January of the next year.
    """
    return sold >= one_year_after(holding_start + timedelta(days=1))


@dataclass(slots=True, eq=False)
class Lot:
    """Open shares from one purchase that share a basis and a holding period.

    ``basis`` is the total adjusted basis of the open shares. It includes any
    wash-sale loss that was added to these shares; ``wash_adj`` says how much.
    ``holding_start`` is the acquisition date used for the holding period. It
    is earlier than ``acquired`` when a wash sale carried over the holding
    period of the shares that were sold.
    """

    id: int
    symbol: str
    qty: Fraction
    basis: Fraction
    acquired: date
    holding_start: date
    origin: int
    wash_adj: Fraction = ZERO
    is_replacement: bool = False

    @property
    def cost_per_share(self) -> Fraction:
        return self.basis / self.qty

    def gain_at(self, price: Fraction) -> Fraction:
        """Unrealized gain of the whole lot at ``price`` per share."""
        return self.qty * price - self.basis

    def long_term_on(self, on: date) -> bool:
        return is_long_term(self.holding_start, on)


@dataclass(slots=True, eq=False)
class Realization:
    """Shares from one lot sold in one sale.

    ``wash_qty`` and ``disallowed`` can grow for 30 days after the sale, when a
    later purchase turns part of the loss into a wash sale. ``qty`` and
    ``wash_qty`` are restated in post-split shares if the stock splits while
    the sale is still inside that window.
    """

    id: int
    symbol: str
    lot_id: int
    origin: int
    qty: Fraction
    proceeds: Fraction
    basis: Fraction
    acquired: date
    holding_start: date
    sold: date
    long_term: bool
    wash_qty: Fraction = ZERO
    disallowed: Fraction = ZERO

    @property
    def gain(self) -> Fraction:
        """Economic gain: proceeds less adjusted basis. Negative for a loss."""
        return self.proceeds - self.basis

    @property
    def recognized(self) -> Fraction:
        """Gain or loss that counts for tax, after the wash-sale disallowance."""
        return self.gain + self.disallowed

    @property
    def unmatched(self) -> Fraction:
        """Loss shares not yet matched to replacement shares."""
        return self.qty - self.wash_qty if self.gain < 0 else ZERO
