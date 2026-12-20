"""From weights to a trade list the ledger will accept, and the checks on it.

``to_shares`` is the only place share counts are made. It rounds the way
``lotbook.apply_trades`` will, so the figures predicted from its output are the
figures the ledger books.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..interfaces import Bools, Floats
from ..lotbook import SHARE_GRID, WHOLE_LOT_TOLERANCE
from .config import Limits, OptimizerConfig
from .prepare import Prepared, Terms, evaluate

_GRID = float(10**SHARE_GRID)
# Weights below this are solver noise: ten cents in a million dollars.
NOISE = 1e-7


@dataclass(frozen=True)
class Shares:
    """A trade list in shares, with the weights it amounts to."""

    sells: Floats  # shares per lot
    buys: Floats  # shares per stock
    sold: Floats  # weight per lot
    bought: Floats  # weight per stock

    @property
    def empty(self) -> bool:
        return not (self.sells.any() or self.buys.any())


def _floor(shares: Floats) -> Floats:
    """Round share counts down to the share grid."""
    out: Floats = np.floor(shares * _GRID) / _GRID
    return out


def _by_stock(prep: Prepared, per_lot: Floats) -> Floats:
    out: Floats = np.bincount(prep.book.stock, weights=per_lot, minlength=prep.n)
    return out


def hold(prep: Prepared) -> Shares:
    zl, zs = np.zeros(prep.n_lots), np.zeros(prep.n)
    return Shares(zl, zs, zl.copy(), zs.copy())


def to_shares(
    prep: Prepared,
    cfg: OptimizerConfig,
    sold: Floats,
    bought: Floats,
    *,
    keep: Bools | None = None,
    noise: float = NOISE,
    cover: bool = True,
) -> Shares:
    """Round a solution in weights to tradable share counts.

    ``noise`` is the weight below which a trade is taken to be solver noise;
    pass zero for trades that did not come from a solver.

    Sales first: a sale that leaves less than the dust limit in a lot, or is
    within rounding of the lot, sells the whole lot; other sales are rounded
    down to the grid; sales below the dust limit are dropped, lot by lot and
    then stock by stock. ``keep`` marks lots whose sale must not be dropped
    (stocks being exited for the name cap).

    Then purchases: nothing is bought where a loss is sold in the same group
    or where the ledger blocks it, amounts are rounded down, dust is dropped,
    and the total is scaled down if the sales that survived no longer pay for
    it. When cash is negative and the surviving sales do not cover it, more
    is sold (``_cover``) unless ``cover`` is off. The result cannot be refused by ``apply_trades``
    for size or cash unless everything sellable is worth less than the debt.
    """
    book = prep.book
    value, dust = prep.value, cfg.min_trade
    price = prep.lot_price
    shares = book.shares
    with np.errstate(divide="ignore", invalid="ignore"):
        want = np.where(price > 0, sold * value / price, 0.0)
    want = np.where(prep.can_sell, np.minimum(want, shares), 0.0)
    notional = want * price
    whole = (want >= shares * (1.0 - 1e-7)) | (
        (notional >= dust) & ((shares - want) * price < dust) & (want > 0)
    )
    # An interior-point solution is never exactly zero: a sale or purchase
    # below the solver's noise is no trade, unless it is a whole (tiny) lot.
    want = np.where(whole | (sold >= noise), want, 0.0)
    bought = np.where(bought >= noise, bought, 0.0)
    part = _floor(want)
    whole |= (part >= shares * (1.0 - WHOLE_LOT_TOLERANCE)) & (part > 0)
    sells = np.where(whole, shares, part)
    forced = keep if keep is not None else np.zeros(prep.n_lots, dtype=np.bool_)
    sells = np.where((sells * price < dust) & ~forced, 0.0, sells)
    small = (_by_stock(prep, sells * price) < dust)[book.stock]
    sells = np.where(small & ~forced, 0.0, sells)
    sells = np.where(prep.can_sell & (sells > 0), sells, 0.0)
    if cover and prep.cash < 0:
        sells = _cover(prep, cfg, sells)

    # No purchase in a group where a loss is sold today: the ledger would
    # match the purchase to the loss.
    loss_sold = np.zeros(prep.n_groups, dtype=np.bool_)
    loss_sold[prep.group[book.stock[(sells > 0) & prep.loss_like]]] = True
    allowed = prep.can_buy & ~loss_sold[prep.group]
    with np.errstate(divide="ignore", invalid="ignore"):
        buys = np.where(allowed & (prep.price > 0), bought * value / prep.price, 0.0)
    buys = _floor(np.maximum(buys, 0.0))
    buys = np.where(buys * prep.price < dust, 0.0, buys)

    kappa = cfg.cost_rate
    proceeds = float((sells * price).sum()) * (1.0 - kappa)
    spend = float(buys @ prep.price) * (1.0 + kappa)
    budget = (prep.cash - prep.cash_floor) * value + proceeds
    budget -= 1e-9 * (abs(budget) + spend) + 1e-9
    if spend > budget:
        buys = _floor(buys * max(budget, 0.0) / spend) if spend > 0 else buys
        buys = np.where(buys * prep.price < dust, 0.0, buys)

    return Shares(
        sells=sells,
        buys=buys,
        sold=sells * price / value,
        bought=buys * prep.price / value,
    )


def _cover(prep: Prepared, cfg: OptimizerConfig, sells: Floats) -> Floats:
    """Add sales until negative cash is covered, cheapest tax first.

    The solver covers negative cash with a margin, but it may spread the
    sales over many lots in amounts below the dust limit, and dropping those
    leaves the cash uncovered: the ledger would refuse the list. What is
    missing is sold here from the lots that cost least in tax per dollar,
    each in an amount of at least the dust limit, rounded up to the grid.
    Lots worth less than the dust limit are sold only when the larger ones
    do not cover the debt. A list that already covers the debt is left as it
    is, even if it misses the solver's margin by a rounding.
    """
    price = prep.lot_price
    net = 1.0 - cfg.cost_rate
    proceeds = float((sells * price).sum()) * net
    if proceeds >= -prep.cash * prep.value:
        return sells
    short = (prep.cash_floor - prep.cash) * prep.value - proceeds
    sells = sells.copy()
    shares = prep.book.shares
    by_tax = np.argsort(prep.unit_tax, kind="stable")
    tiny = ((shares - sells) * price < cfg.min_trade)[by_tax]
    for i in np.concatenate([by_tax[~tiny], by_tax[tiny]]):
        if short <= 0:
            break
        left = shares[i] - sells[i]
        if not prep.can_sell[i] or price[i] <= 0 or left <= 0:
            continue
        unit = price[i] * net
        add = np.ceil(max(short, cfg.min_trade) / unit * _GRID) / _GRID
        # Sell the rest of the lot when it would not cover the amount, or
        # when what stayed behind would be dust.
        if add >= left or (left - add) * price[i] < cfg.min_trade:
            total = shares[i]
        else:
            # Back on the grid: the sum of two grid amounts need not be one.
            total = min(np.round((sells[i] + add) * _GRID) / _GRID, shares[i])
        short -= (total - sells[i]) * unit
        sells[i] = total
    return sells


def threshold_rule(prep: Prepared, cfg: OptimizerConfig) -> tuple[Floats, Floats]:
    """The stand-in's rule, in weights: the safe method behind the solver.

    Sell whole lots down more than ``fallback_threshold`` of their basis, in
    stocks with no purchase in the wash window; spend the cash toward index
    weights, skipping stocks that are blocked or were just sold. With no cost
    and no cash buffer this is ``smoke.ThresholdOptimizer``.
    """
    book = prep.book
    kappa = cfg.cost_rate
    # In dollars and in this order, so that a lot exactly at the threshold
    # falls on the same side as it does in the stand-in.
    gain = book.shares * prep.lot_price * (1.0 - kappa) - book.basis
    clean = book.recent_purchases[book.stock] == 0
    sell = (gain < -cfg.fallback_threshold * book.basis) & clean & prep.can_sell
    sold = np.where(sell, prep.lot_weight, 0.0)

    sold_group = np.zeros(prep.n_groups, dtype=np.bool_)
    sold_group[prep.group[book.stock[sell]]] = True
    after = prep.weight - _by_stock(prep, sold)
    budget = prep.cash - prep.cash_floor + (1.0 - kappa) * float(sold.sum())
    want = np.where(
        prep.can_buy & ~sold_group[prep.group], np.maximum(prep.target - after, 0.0), 0.0
    )
    total = float(want.sum()) * (1.0 + kappa)
    if total > 0 and budget > 0:
        bought = want * min(1.0, budget * (1.0 - 1e-9) / total)
    else:
        bought = np.zeros(prep.n)
    return sold, bought


def names_held(prep: Prepared, trades: Shares) -> int:
    """Stocks with shares left after the trades."""
    left = prep.book.position() - _by_stock(prep, trades.sells) + trades.buys
    floor = 1e-9 + 1e-12 * prep.book.position()
    return int((left > floor).sum())


def problems(prep: Prepared, cfg: OptimizerConfig, trades: Shares) -> list[str]:
    """Everything that would make the ledger refuse ``trades`` or wash a loss.

    An empty list means the trades are safe to book. This is the last gate
    before a trade list leaves the optimizer.
    """
    book = prep.book
    out: list[str] = []
    sells, buys = trades.sells, trades.buys
    if not (np.isfinite(sells).all() and np.isfinite(buys).all()):
        return ["a trade is not finite"]
    if (sells < 0).any() or (buys < 0).any():
        out.append("a trade is negative")
    if (sells > book.shares * (1.0 + WHOLE_LOT_TOLERANCE)).any():
        out.append("a sale exceeds its lot")
    if (sells[prep.lot_price <= 0] > 0).any() or (buys[prep.price <= 0] > 0).any():
        out.append("a stock without a price is traded")
    selling = sells > 0
    if (selling & ~prep.can_sell).any():
        out.append("a loss is sold against a recent purchase")
    if (buys[book.buy_blocked] > 0).any():
        out.append("a purchase would wash an earlier loss")
    loss_sold = np.zeros(prep.n_groups, dtype=np.bool_)
    loss_sold[prep.group[book.stock[selling & prep.loss_like]]] = True
    if (buys[loss_sold[prep.group]] > 0).any():
        out.append("a stock is bought on the day it is sold at a loss")
    kappa = cfg.cost_rate
    need = float(buys @ prep.price) * (1.0 + kappa) - float((sells * prep.lot_price).sum()) * (
        1.0 - kappa
    )
    if need > prep.cash * prep.value:
        out.append(
            "the purchases cost more than the cash available"
            if prep.cash >= 0
            else "the sales do not cover the negative cash"
        )
    return out


def within(prep: Prepared, limits: Limits, trades: Shares, *, slack: float = 1e-6) -> bool:
    """Whether ``trades`` respect the soft constraints, to within ``slack``."""
    if limits.turnover_cap is not None:
        turnover = float(trades.sold.sum() + trades.bought.sum())
        if turnover > limits.turnover_cap + slack:
            return False
    if limits.active_bound is not None:
        active = prep.weight - _by_stock(prep, trades.sold) + trades.bought - prep.target
        if (np.abs(active) > limits.active_bound + slack).any():
            return False
    return limits.max_names is None or names_held(prep, trades) <= limits.max_names


def predicted_tax(prep: Prepared, cfg: OptimizerConfig, trades: Shares) -> float:
    """Tax in USD on the trades at the configured rates; negative for net losses.

    Each lot's gain is its proceeds after the trading cost less the part of
    its basis that goes with the shares sold, which is what the ledger books.
    """
    book = prep.book
    proceeds = trades.sells * prep.lot_price * (1.0 - cfg.cost_rate)
    basis = np.zeros(prep.n_lots)
    np.divide(book.basis * trades.sells, book.shares, out=basis, where=book.shares > 0)
    rate = np.where(book.long_term, float(cfg.rates.long_term), float(cfg.rates.short_term))
    return float((rate * (proceeds - basis)).sum())


def predicted_te(prep: Prepared, cfg: OptimizerConfig, trades: Shares) -> float:
    """Forecast tracking error of the holdings after the trades and their cost."""
    held = prep.weight - _by_stock(prep, trades.sold) + trades.bought
    cost = cfg.cost_rate * float(trades.sold.sum() + trades.bought.sum())
    after = 1.0 - cost
    if after <= 0:
        return 0.0
    return prep.risk.tracking_error(held / after, prep.target)


def objective(prep: Prepared, cfg: OptimizerConfig, trades: Shares) -> Terms:
    return evaluate(prep, cfg, trades.sold, trades.bought)
