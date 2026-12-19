"""One day's inputs in the units the optimizer works in.

Everything is a weight: a fraction of the portfolio's value before trading
(stocks at today's prices plus cash). A lot's sale is the weight sold from it;
a purchase is the weight bought. Taxes and costs are per dollar of value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..interfaces import Bools, FactorRisk, Floats, Ints, LotBook
from .config import OptimizerConfig

# How far from one the target weights may sum.
TARGET_SUM_TOLERANCE = 1e-6
# When cash is negative, sales must bring it at least this far above zero, as
# a fraction of the portfolio: $100 per $1,000,000.
CASH_MARGIN = 1e-4


@dataclass(frozen=True)
class Prepared:
    book: LotBook
    risk: FactorRisk
    value: float  # USD: stocks plus cash, before trading
    price: Floats  # per stock; 0 where the stock cannot be traded today
    lot_price: Floats  # per lot
    lot_weight: Floats  # per lot: its value over ``value``
    weight: Floats  # per stock, before trading
    target: Floats  # per stock
    cash: float  # weight
    cash_floor: float  # weight: cash may not end below this
    # Per lot: tax per dollar sold, rate times gain. Negative for a loss.
    unit_tax: Floats
    # Per lot: selling it would not book a gain. A sale of such a lot is a loss
    # sale for the wash rule (a lot at exactly zero is treated as one).
    loss_like: Bools
    can_sell: Bools  # per lot
    can_buy: Bools  # per stock
    # Per stock: its "substantially identical" group, named by the position of
    # the group's first stock (``LotBook.group``). Per-group arrays therefore
    # have one entry per stock, used only at those positions.
    group: Ints
    n_groups: int
    own_variance: Floats  # per stock: its variance on its own, factor part included

    @property
    def n(self) -> int:
        return int(self.price.shape[0])

    @property
    def n_lots(self) -> int:
        return self.book.n_lots


def prepare(
    cfg: OptimizerConfig,
    *,
    book: LotBook,
    risk: FactorRisk,
    target: Floats,
    prices: Floats,
    cash: float,
) -> Prepared:
    """Check the inputs and turn them into weights and masks.

    Raises ``ValueError`` for inputs that are not aligned or not usable:
    arrays of the wrong length, a risk model for other symbols, a target that
    is not a set of index weights (finite, not negative, summing to one within
    ``TARGET_SUM_TOLERANCE``), cash that is not finite. That is a caller's bug,
    not a solver failure, so it is not caught anywhere. Prices may be NaN, zero
    or negative: such a stock is simply not traded today.
    """
    n = len(book.symbols)
    if risk.symbols != book.symbols:
        raise ValueError("the risk model is not aligned to the lot book")
    if target.shape != (n,) or prices.shape != (n,):
        raise ValueError("target and prices must have one entry per stock of the lot book")
    if not np.isfinite(target).all() or (target < 0).any():
        raise ValueError("target weights must be finite and not negative")
    total = float(target.sum())
    if abs(total - 1.0) > TARGET_SUM_TOLERANCE:
        raise ValueError(f"target weights must sum to one; they sum to {total:.6g}")
    if not np.isfinite(cash):
        raise ValueError("cash must be finite")

    tradable = np.isfinite(prices) & (prices > 0)
    price = np.where(tradable, prices, 0.0)
    stock = book.stock
    lot_price = price[stock]
    lot_value = book.shares * lot_price
    value = float(lot_value.sum()) + cash
    scale = value if value > 0 else 1.0
    lot_weight = lot_value / scale
    weight = np.bincount(stock, weights=lot_weight, minlength=n)

    kappa = cfg.cost_rate
    live = lot_value > 0
    # Gain per dollar sold: proceeds after the cost, less the lot's basis.
    unit_gain = np.zeros(book.n_lots)
    np.divide(book.basis, lot_value, out=unit_gain, where=live)
    unit_gain = np.where(live, (1.0 - kappa) - unit_gain, 0.0)
    rate = np.where(book.long_term, float(cfg.rates.long_term), float(cfg.rates.short_term))
    unit_tax = rate * unit_gain
    # The ledger judges a loss exactly; a lot within rounding of zero is
    # treated as a loss here so that it can never be washed by surprise.
    gain = lot_value * (1.0 - kappa) - book.basis
    loss_like = gain <= 1e-9 * np.abs(book.basis) + 1e-12

    # A loss sale is washed by open shares bought in the window, unless they
    # come from the same purchase as the lot sold. ``recent_purchases`` counts
    # every such share in the stock's group; take off the lot's own purchase.
    recent = (
        (book.age_days <= book.wash_window_days)
        & (book.age_days >= 0)
        & book.wash_eligible
        & ~book.is_replacement
    )
    own = np.zeros(book.n_lots)
    if recent.any():
        key = np.stack((stock[recent], book.origin[recent]), axis=1)
        _, inverse = np.unique(key, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        own[recent] = np.bincount(inverse, weights=book.shares[recent])[inverse]
    others = book.recent_purchases[stock] - own
    washed = loss_like & (others > 1e-9)

    x = risk.exposures
    can_sell = live & ~washed
    can_buy = tradable & ~book.buy_blocked
    cash_weight = cash / scale
    return Prepared(
        book=book,
        risk=risk,
        value=value,
        price=price,
        lot_price=lot_price,
        lot_weight=lot_weight,
        weight=weight,
        target=target,
        cash=cash_weight,
        # The buffer never forces a sale, but negative cash does: it has to
        # come back above zero, by a margin that survives rounding sales down.
        cash_floor=min(cfg.cash_buffer, cash_weight) if cash_weight >= 0 else CASH_MARGIN,
        unit_tax=unit_tax,
        loss_like=loss_like,
        can_sell=can_sell,
        can_buy=can_buy,
        group=book.group,
        n_groups=n,
        own_variance=np.einsum("ik,kl,il->i", x, risk.factor_cov, x) + risk.specific_var,
    )


@dataclass(frozen=True)
class Terms:
    """The objective of a set of trades and its parts, per dollar of value."""

    risk: float
    tax: float
    cost: float

    @property
    def total(self) -> float:
        return self.risk + self.tax + self.cost


def evaluate(prep: Prepared, cfg: OptimizerConfig, sold: Floats, bought: Floats) -> Terms:
    """The objective of selling weight ``sold`` per lot and buying ``bought`` per stock."""
    active = (
        prep.weight - np.bincount(prep.book.stock, weights=sold, minlength=prep.n) + bought
    ) - prep.target
    return Terms(
        risk=cfg.risk_aversion * prep.risk.variance(active),
        tax=cfg.tax_weight * float(prep.unit_tax @ sold),
        cost=cfg.cost_rate * float(sold.sum() + bought.sum()),
    )
