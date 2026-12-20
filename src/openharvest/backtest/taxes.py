"""The tax side of a run: yearly results, carryforwards and what is owed.

The ledger records what was realized; this module turns a year of it into a
tax bill under the run's convention, and keeps an exact running view of the
realizations so that the bill can be estimated every day without re-reading
the whole history.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from fractions import Fraction

from .._num import ZERO
from ..ledger import Ledger
from ..lots import Lot, Realization
from ..tax import tax_netted
from .spec import TaxConfig


@dataclass(frozen=True)
class YearTax:
    """One calendar year's result and the tax on it. Exact."""

    year: int
    short_term: Fraction
    long_term: Fraction
    disallowed: Fraction
    dividends: Fraction
    carry_in_short: Fraction
    carry_in_long: Fraction
    tax: Fraction
    carry_out_short: Fraction
    carry_out_long: Fraction
    settled: date | None = None
    from_account: bool = False


def year_tax(
    cfg: TaxConfig,
    year: int,
    short: Fraction,
    long: Fraction,
    disallowed: Fraction,
    dividends: Fraction,
    carry_short: Fraction,
    carry_long: Fraction,
) -> YearTax:
    """The tax on one year's recognized results and dividends.

    ``unlimited``: each character at its own rate, a net loss is a saving at
    that rate at once, nothing carries forward. ``netted``: ``tax.tax_netted``
    with the carryforwards. Dividends are taxed at ``cfg.dividend`` either way.
    """
    income = dividends * cfg.dividend
    if cfg.convention == "unlimited":
        tax = short * cfg.short_term + long * cfg.long_term + income
        return YearTax(
            year, short, long, disallowed, dividends, carry_short, carry_long, tax, ZERO, ZERO
        )
    out = tax_netted(short, long, cfg.rates, carry_short=carry_short, carry_long=carry_long)
    return YearTax(
        year,
        short,
        long,
        disallowed,
        dividends,
        carry_short,
        carry_long,
        out.tax + income,
        out.carry_short,
        out.carry_long,
    )


def _zero3() -> list[Fraction]:
    return [ZERO, ZERO, ZERO]


@dataclass
class Mirror:
    """Running sums over the ledger's realizations, at a cost proportional to what is new.

    New realizations are added as they are booked. One already booked can
    change only while its wash-sale window is open (a later purchase disallows
    part of the loss), so copies of those are kept as the ``tail`` and read
    again from the ledger when :meth:`reread` is called; the caller does that
    when the ledger's own figures show a loss has been disallowed since.

    ``by_year`` gives each sale year's recognized short-term result, long-term
    result and disallowed loss; ``basis``, ``disallowed`` and ``proceeds`` are
    totals.
    """

    window_days: int
    count: int = 0  # realizations read so far
    year: dict[int, list[Fraction]] = field(default_factory=dict)
    basis: Fraction = ZERO
    disallowed: Fraction = ZERO
    proceeds: Fraction = ZERO
    tail: list[Realization] = field(default_factory=list)  # still inside their window

    def _add(self, r: Realization, sign: int) -> None:
        sums = self.year.setdefault(r.sold.year, _zero3())
        sums[1 if r.long_term else 0] += sign * r.recognized
        sums[2] += sign * r.disallowed
        self.basis += sign * r.basis
        self.disallowed += sign * r.disallowed
        self.proceeds += sign * r.proceeds

    def extend(self, new: list[Realization], today: date) -> None:
        """Add realizations booked since the last call, and let old ones leave the tail."""
        for r in new:
            self._add(r, 1)
        self.count += len(new)
        self.tail.extend(new)
        cutoff = today - timedelta(days=self.window_days)
        done = 0
        for r in self.tail:
            if r.sold >= cutoff:
                break
            done += 1
        if done:
            del self.tail[:done]

    def catch_up(self, ledger: Ledger, today: date) -> None:
        if ledger.n_realizations != self.count:
            self.extend(ledger.realizations_since(self.count), today)

    def reread(self, ledger: Ledger) -> None:
        """Replace the tail with the ledger's present copies of the same realizations."""
        first = self.count - len(self.tail)
        fresh = ledger.realizations_since(first)[: len(self.tail)]
        for r in self.tail:
            self._add(r, -1)
        for r in fresh:
            self._add(r, 1)
        self.tail = fresh

    def by_year(self, year: int) -> tuple[Fraction, Fraction, Fraction]:
        a = self.year.get(year, _zero3())
        return a[0], a[1], a[2]

    def final(self, year: int) -> bool:
        """No realization of ``year`` can change any more."""
        return all(r.sold.year != year for r in self.tail)


def chain(
    cfg: TaxConfig,
    years: range,
    results: dict[int, tuple[Fraction, Fraction, Fraction]],
    dividends: dict[int, Fraction],
    carry_short: Fraction,
    carry_long: Fraction,
) -> list[YearTax]:
    """Tax for consecutive ``years``, each carrying into the next."""
    out = []
    for y in years:
        short, long, disallowed = results.get(y, (ZERO, ZERO, ZERO))
        row = year_tax(
            cfg, y, short, long, disallowed, dividends.get(y, ZERO), carry_short, carry_long
        )
        carry_short, carry_long = row.carry_out_short, row.carry_out_long
        out.append(row)
    return out


def liquidation(
    lots: list[Lot], prices: dict[str, Fraction], on: date, cost_rate: Fraction
) -> tuple[Fraction, Fraction, Fraction]:
    """Selling every open lot on ``on``: proceeds after costs, short- and long-term gain.

    A lot with no price is taken to be worth nothing. Wash sales play no part:
    nothing is bought back.
    """
    proceeds = short = long = ZERO
    for lot in lots:
        net = lot.qty * prices.get(lot.symbol, ZERO) * (1 - cost_rate)
        proceeds += net
        if lot.long_term_on(on):
            long += net - lot.basis
        else:
            short += net - lot.basis
    return proceeds, short, long
