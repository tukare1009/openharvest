"""Tax lots and realized sales."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from enum import StrEnum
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

    ``wash_eligible`` is false for shares the model treats as not bought:
    shares received in a stock merger or a spin-off. They keep the purchase
    date of the shares they came from, but the ledger never uses them as the
    replacement shares of a wash sale (``docs/tax-rules.md`` says where that
    is still to verify).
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
    wash_eligible: bool = True

    @property
    def cost_per_share(self) -> Fraction:
        return self.basis / self.qty

    def gain_at(self, price: Fraction) -> Fraction:
        """Unrealized gain of the whole lot at ``price`` per share."""
        return self.qty * price - self.basis

    def long_term_on(self, on: date) -> bool:
        return is_long_term(self.holding_start, on)


class Kind(StrEnum):
    """What produced a realization."""

    SALE = "sale"
    CASH_MERGER = "merger_cash"  # every share exchanged for cash
    CASH_IN_LIEU = "cash_in_lieu"  # a fractional share paid out in cash in a stock merger
    DELISTING = "delisting"  # closed out at a terminal value
    WORTHLESS = "worthless"  # closed out at zero
    RETURN_OF_CAPITAL = "return_of_capital"  # a distribution larger than the basis left
    BOOT = "merger_boot"  # gain recognized on the cash part of a cash-and-stock merger

    @property
    def closes_shares(self) -> bool:
        """False for a gain recognized on shares that stay open."""
        return self not in (Kind.RETURN_OF_CAPITAL, Kind.BOOT)


@dataclass(slots=True, eq=False)
class Realization:
    """Shares from one lot sold in one sale, or a gain recognized on a lot.

    ``wash_qty`` and ``disallowed`` can grow for 30 days after the sale, when a
    later purchase turns part of the loss into a wash sale. ``qty`` and
    ``wash_qty`` are restated in post-split shares if the stock splits while
    the sale is still inside that window.

    When ``kind.closes_shares`` is false nothing was sold: ``qty`` is the
    number of shares the cash was paid on, ``proceeds`` is the part of that
    cash recognized as gain, and ``basis`` is zero.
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
    kind: Kind = Kind.SALE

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


@dataclass(slots=True, eq=False)
class Income:
    """A cash dividend received on the shares held on its date.

    The ledger records the amount only. Whether a dividend is "qualified"
    depends on how long the shares are held around the ex-dividend date,
    including after it, and is not decided here (see ``docs/tax-rules.md``).
    """

    id: int
    symbol: str
    on: date
    shares: Fraction
    amount: Fraction
