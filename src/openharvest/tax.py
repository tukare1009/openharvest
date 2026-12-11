"""Turning realized gains and losses into a tax bill.

Two conventions are provided because the choice drives the size of measured
tax alpha:

* ``tax_unlimited`` assumes every loss offsets a gain of the same character
  somewhere else in the investor's finances. Most published direct-indexing
  studies use this.
* ``tax_netted`` treats the account on its own: short- and long-term results
  net against each other, at most ``loss_cap`` of a net loss offsets ordinary
  income each year, and the rest carries forward.

Nothing here is tax advice. Rates are inputs, not recommendations.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

from ._num import ZERO, Num, frac
from .lots import Realization


@dataclass(frozen=True, slots=True)
class TaxRates:
    """Marginal rates. Defaults are the top US federal rates with the 3.8% NIIT."""

    short_term: Fraction = Fraction("0.408")
    long_term: Fraction = Fraction("0.238")
    ordinary: Fraction = Fraction("0.37")
    loss_cap: Fraction = Fraction(3000)


@dataclass(frozen=True, slots=True)
class RealizedSummary:
    """Net recognized results. Losses are negative; ``disallowed`` is positive."""

    short_term: Fraction
    long_term: Fraction
    disallowed: Fraction


@dataclass(frozen=True, slots=True)
class TaxOutcome:
    """``tax`` is negative when losses reduce tax on ordinary income."""

    tax: Fraction
    carry_short: Fraction
    carry_long: Fraction


def summarize(realizations: Iterable[Realization], year: int | None = None) -> RealizedSummary:
    """Net recognized short- and long-term results, for one sale year or all.

    A purchase in January can disallow a December loss, so a year's figures are
    final only once 30 days have passed after its last sale.
    """
    short = long = disallowed = ZERO
    for r in realizations:
        if year is not None and r.sold.year != year:
            continue
        if r.long_term:
            long += r.recognized
        else:
            short += r.recognized
        disallowed += r.disallowed
    return RealizedSummary(short, long, disallowed)


def tax_unlimited(short: Num, long: Num, rates: TaxRates | None = None) -> Fraction:
    """Tax when every loss offsets a gain of the same character elsewhere."""
    rates = rates or TaxRates()
    return frac(short) * rates.short_term + frac(long) * rates.long_term


def tax_netted(
    short: Num,
    long: Num,
    rates: TaxRates | None = None,
    *,
    carry_short: Num = 0,
    carry_long: Num = 0,
) -> TaxOutcome:
    """Tax for a stand-alone account with netting, the loss cap and carryforwards.

    ``carry_short`` and ``carry_long`` are loss carryforwards from earlier
    years, given as positive amounts.
    """
    rates = rates or TaxRates()
    s = frac(short) - frac(carry_short)
    lg = frac(long) - frac(carry_long)
    cap = rates.loss_cap

    if s >= 0 and lg >= 0:
        return TaxOutcome(s * rates.short_term + lg * rates.long_term, ZERO, ZERO)

    if s <= 0 and lg <= 0:
        used_short = min(-s, cap)
        used_long = min(-lg, cap - used_short)
        return TaxOutcome(
            -(used_short + used_long) * rates.ordinary, -s - used_short, -lg - used_long
        )

    net = s + lg
    if net >= 0:
        rate = rates.long_term if lg > 0 else rates.short_term
        return TaxOutcome(net * rate, ZERO, ZERO)
    used = min(-net, cap)
    left = -net - used
    if s < 0:
        return TaxOutcome(-used * rates.ordinary, left, ZERO)
    return TaxOutcome(-used * rates.ordinary, ZERO, left)
