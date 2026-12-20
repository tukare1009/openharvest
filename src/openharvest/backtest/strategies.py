"""Reference strategies behind the ``Optimizer`` seam.

Four, by name (:func:`make`):

- ``index_tracker``: trade to the index weights at every decision, tax ignored.
- ``no_harvest``: buy toward the index with whatever cash there is; sell only
  a security that has left the index, or to cover negative cash.
- ``threshold``: the stand-in rule of ``smoke.ThresholdOptimizer`` (sell lots
  down more than a threshold, spend toward the index), made safe for missing
  prices, trading costs and negative cash.
- ``tax_aware``: ``optimize.TaxAwareOptimizer``.

Each reads only what the seam gives it. Share counts are put on the ledger's
share grid here, so what a strategy predicts is what the ledger books.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import numpy as np

from ..interfaces import (
    Bools,
    FactorRisk,
    Floats,
    LotBook,
    Optimizer,
    SolveStatus,
    TradeList,
)
from ..lotbook import SHARE_GRID, WHOLE_LOT_TOLERANCE
from ..optimize import OptimizerConfig, TaxAwareOptimizer
from ..smoke import ThresholdOptimizer
from ..tax import TaxRates
from .spec import StrategySpec, TaxConfig

NAMES = ("index_tracker", "no_harvest", "threshold", "tax_aware")
_GRID = float(10**SHARE_GRID)
# Purchases are sized to leave this fraction of the budget unspent, so that
# rounding can never make them unaffordable.
_SLACK = 1e-9
# Forced sales aim this far above the cash they have to raise.
_COVER = 1e-6


def _down(shares: Floats) -> Floats:
    out: Floats = np.floor(shares * _GRID) / _GRID
    return out


def _up(shares: float) -> float:
    return float(np.ceil(shares * _GRID) / _GRID)


def _usable(prices: Floats) -> Bools:
    out: Bools = np.isfinite(prices) & (prices > 0)
    return out


def _by_stock(book: LotBook, per_lot: Floats) -> Floats:
    out: Floats = np.bincount(book.stock, weights=per_lot, minlength=len(book.symbols))
    return out


def _oldest_first(book: LotBook, need: Floats) -> Floats:
    """Shares to sell per lot to sell ``need`` shares per stock, oldest lot first.

    A stock's lots are together and in purchase order in a lot book. A sale
    that reaches the end of a lot takes the lot's exact share count.
    """
    if not book.n_lots:
        return np.zeros(0)
    total = np.cumsum(book.shares)
    before = total - book.shares
    first = np.zeros(len(book.symbols))
    starts = np.flatnonzero(np.r_[True, book.stock[1:] != book.stock[:-1]])
    first[book.stock[starts]] = before[starts]
    left = need[book.stock] - (before - first[book.stock])
    whole = left >= book.shares * (1.0 - 1e-12)
    part = _down(np.clip(left, 0.0, book.shares))
    out: Floats = np.where(whole, book.shares, part)
    return out


def _lot_rate(book: LotBook, rates: TaxRates) -> Floats:
    out: Floats = np.where(book.long_term, float(rates.long_term), float(rates.short_term))
    return out


def raise_cash(
    book: LotBook, price: Floats, sells: Floats, need: float, cost_rate: float, rates: TaxRates
) -> Floats:
    """Add sales to ``sells`` worth ``need`` dollars after costs, cheapest in tax first.

    Lots are taken in order of tax per dollar raised. A loss that recent
    purchases would turn into a wash sale goes last: selling it raises the
    cash but wastes the loss. Returns the new per-lot sales; if everything
    sellable is not enough, everything is sold.
    """
    left = book.shares - sells
    lot_price = price[book.stock]
    worth = left * lot_price * (1.0 - cost_rate)
    open_ = worth > 0
    if need <= 0 or not open_.any():
        return sells
    safe = np.where(open_, book.shares * lot_price, 1.0)
    gain = (1.0 - cost_rate) - book.basis / safe  # per dollar sold
    washable = (gain < 0) & (book.recent_purchases[book.stock] > 0)
    key = _lot_rate(book, rates) * gain + np.where(washable, 1e6, 0.0)
    order = np.argsort(np.where(open_, key, np.inf), kind="stable")
    out = sells.copy()
    for j in order:
        if not open_[j] or need <= 0:
            break
        if worth[j] <= need:
            out[j] = book.shares[j]
            need -= float(worth[j])
        else:
            qty = _up(need / float(lot_price[j] * (1.0 - cost_rate)))
            out[j] = book.shares[j] if sells[j] + qty >= book.shares[j] else sells[j] + qty
            need = 0.0
    return out


def settle(
    book: LotBook,
    price: Floats,
    sells: Floats,
    buys: Floats,
    cash: float,
    cost_rate: float,
    rates: TaxRates,
    *,
    floor: float = 0.0,
) -> tuple[Floats, Floats]:
    """Make a trade list affordable, and make it cover negative cash.

    Purchases are scaled down to what cash above ``floor`` plus the sale
    proceeds pay for, costs included. If cash would still end below zero,
    nothing is bought and lots are sold to cover it (:func:`raise_cash`).
    """
    proceeds = float((sells * price[book.stock]).sum()) * (1.0 - cost_rate)
    spend = float(buys @ price) * (1.0 + cost_rate)
    budget = cash - floor + proceeds
    budget -= _SLACK * (abs(budget) + spend) + _SLACK
    if spend > budget:
        buys = _down(buys * (budget / spend)) if budget > 0 else np.zeros_like(buys)
        spend = float(buys @ price) * (1.0 + cost_rate)
    if cash + proceeds - spend < 0:
        buys = np.zeros_like(buys)
        short = -(cash + proceeds)
        if short > 0:
            sells = raise_cash(book, price, sells, short * (1.0 + _COVER) + 0.01, cost_rate, rates)
    # Say what the booking will do, so that the tax forecast is for what is
    # booked: a sale this close to a whole lot sells all of it, and any other
    # is on the share grid (two grid amounts added in floats can land a hair
    # under a grid point, which the booking would round a whole step down).
    whole = (sells > 0) & (sells >= book.shares * (1.0 - WHOLE_LOT_TOLERANCE))
    return np.where(whole, book.shares, np.round(sells * _GRID) / _GRID), buys


def predict(
    book: LotBook,
    risk: FactorRisk,
    target: Floats,
    price: Floats,
    sells: Floats,
    buys: Floats,
    cash: float,
    cost_rate: float,
    rates: TaxRates,
) -> tuple[float, float]:
    """Tax in USD on ``sells`` at ``rates``, and the forecast tracking error after the trades.

    The tax is each lot's proceeds after costs less the basis that goes with
    the shares sold, at the lot's rate. It does not know about wash sales, so
    it equals what the ledger books only for a strategy that avoids them.
    """
    lot_price = price[book.stock]
    proceeds = sells * lot_price * (1.0 - cost_rate)
    basis = np.zeros(book.n_lots)
    np.divide(book.basis * sells, book.shares, out=basis, where=book.shares > 0)
    tax = float((_lot_rate(book, rates) * (proceeds - basis)).sum())
    held = (book.position() - _by_stock(book, sells) + buys) * price
    traded = float((sells * lot_price).sum() + buys @ price)
    value = float(book.position() @ price) + cash - cost_rate * traded
    te = risk.tracking_error(held / value, target) if value > 0 else 0.0
    return tax, te


def concentrate(spend: Floats, min_trade: float) -> Floats:
    """Put a purchase budget where it is wanted most, so no purchase is under ``min_trade``.

    ``spend`` is dollars per stock. With a minimum, the whole total goes to
    the most wanted stocks in proportion to what each wanted, to as many of
    them as leaves every purchase at or above the minimum; if the total is
    under one minimum, nothing is bought and the cash waits. Without this a
    weekly trickle of dividends is spread over every underweight stock in
    hundreds of thousands of tiny purchases, each a tax lot.
    """
    total = float(spend.sum())
    if min_trade <= 0 or total <= 0:
        return spend
    order = np.argsort(-spend, kind="stable")
    ranked = spend[order]
    # With the k most wanted sharing the total, the smallest purchase is the k-th.
    smallest = ranked * total / np.cumsum(ranked)
    enough = np.flatnonzero((ranked > 0) & (smallest >= min_trade))
    out: Floats = np.zeros_like(spend)
    if len(enough):
        k = int(enough[-1]) + 1
        out[order[:k]] = ranked[:k] * (total / float(ranked[:k].sum()))
    return out


def _hold(book: LotBook, reason: str) -> TradeList:
    return TradeList(
        on=book.on,
        buys=np.zeros(len(book.symbols)),
        sells=np.zeros(book.n_lots),
        predicted_tax=0.0,
        predicted_te=0.0,
        status=SolveStatus.HOLD,
        reason=reason,
    )


def _check(book: LotBook, risk: FactorRisk, target: Floats, prices: Floats) -> None:
    n = len(book.symbols)
    if risk.symbols != book.symbols:
        raise ValueError("the risk model is not aligned to the lot book")
    if target.shape != (n,) or prices.shape != (n,):
        raise ValueError("target and prices must have one entry per stock of the lot book")


@dataclass(frozen=True)
class IndexTracker:
    """Hold the index: at each decision trade every stock to its target weight.

    Taxes are ignored: lots are sold oldest first and a loss may be washed by
    a later purchase. ``cash_buffer`` is the fraction of the account kept in
    cash; trades under ``min_trade`` dollars are skipped, except the sale of a
    stock that has left the index.
    """

    cash_buffer: float = 0.0
    min_trade: float = 100.0
    cost_rate: float = 0.0
    rates: TaxRates = TaxRates()

    def propose(
        self, *, book: LotBook, risk: FactorRisk, target: Floats, prices: Floats, cash: float
    ) -> TradeList:
        _check(book, risk, target, prices)
        ok = _usable(prices)
        price = np.where(ok, prices, 0.0)
        held = book.position()
        value = float(held @ price) + cash
        if value <= 0:
            return _hold(book, "the portfolio has no value")
        if not ok.any():
            return _hold(book, "nothing can be traded today")
        # Costs come out of the account, so aim at what will be left.
        invest = value * (1.0 - self.cash_buffer)
        safe = np.where(ok, price, 1.0)
        for _ in range(2):
            want = np.where(ok, target * invest / safe, held)
            gap = (want - held) * price
            cost = self.cost_rate * float(np.abs(gap).sum())
            invest = (value - cost) * (1.0 - self.cash_buffer)
        leaving = ok & (target == 0) & (held > 0)
        selling = ok & (gap < 0) & ((-gap >= self.min_trade) | leaving)
        need = np.where(selling, np.where(leaving, held * 2.0, held - want), 0.0)
        sells = _oldest_first(book, need)
        buys = _down(np.where(ok & (gap > 0) & (gap >= self.min_trade), gap / safe, 0.0))
        sells, buys = settle(
            book,
            price,
            sells,
            buys,
            cash,
            self.cost_rate,
            self.rates,
            floor=self.cash_buffer * value,
        )
        tax, te = predict(book, risk, target, price, sells, buys, cash, self.cost_rate, self.rates)
        return TradeList(on=book.on, buys=buys, sells=sells, predicted_tax=tax, predicted_te=te)


@dataclass(frozen=True)
class NoHarvest:
    """Buy and hold the index: the baseline a harvesting strategy is measured against.

    Cash above ``cash_buffer`` of the account is spent on the stocks furthest
    below their index weight, in proportion to the shortfall. Nothing is sold
    to rebalance or to realize a loss. A stock that has left the index is sold
    whole (``sell_leavers``), and negative cash is covered by the sales that
    cost least in tax. A purchase the ledger says would wash a loss is skipped.
    Purchases are concentrated so that none is under ``min_trade`` dollars
    (:func:`concentrate`).
    """

    cash_buffer: float = 0.0
    min_trade: float = 100.0
    cost_rate: float = 0.0
    rates: TaxRates = TaxRates()
    sell_leavers: bool = True

    def propose(
        self, *, book: LotBook, risk: FactorRisk, target: Floats, prices: Floats, cash: float
    ) -> TradeList:
        _check(book, risk, target, prices)
        ok = _usable(prices)
        price = np.where(ok, prices, 0.0)
        held = book.position()
        value = float(held @ price) + cash
        if value <= 0:
            return _hold(book, "the portfolio has no value")
        if not ok.any():
            return _hold(book, "nothing can be traded today")
        leaving = ok & (target == 0) & (held > 0) & self.sell_leavers
        sells = np.where(leaving[book.stock], book.shares, 0.0)
        proceeds = float((sells * price[book.stock]).sum()) * (1.0 - self.cost_rate)
        floor = self.cash_buffer * value
        budget = cash + proceeds - floor
        after = np.where(leaving, 0.0, held) * price
        want = np.where(ok & ~book.buy_blocked & ~leaving, np.maximum(target * value - after, 0), 0)
        total = float(want.sum()) * (1.0 + self.cost_rate)
        buys = np.zeros(len(book.symbols))
        if total > 0 and budget > 0:
            spend = concentrate(want * min(1.0, budget * (1.0 - _SLACK) / total), self.min_trade)
            buys = _down(spend / np.where(ok, price, 1.0))
        sells, buys = settle(
            book, price, sells, buys, cash, self.cost_rate, self.rates, floor=min(floor, cash)
        )
        tax, te = predict(book, risk, target, price, sells, buys, cash, self.cost_rate, self.rates)
        return TradeList(on=book.on, buys=buys, sells=sells, predicted_tax=tax, predicted_te=te)


def restrict(
    book: LotBook, risk: FactorRisk, target: Floats, prices: Floats, keep: Bools
) -> tuple[LotBook, FactorRisk, Floats, Floats, Bools]:
    """The same problem on the stocks marked ``keep`` only.

    Returns the smaller book, risk, target (rescaled to sum to one) and prices,
    and the mask of the lots kept. Group labels and lot order are preserved.
    """
    where = np.flatnonzero(keep)
    new_of = np.full(len(book.symbols), -1, dtype=np.int64)
    new_of[where] = np.arange(len(where))
    lots = keep[book.stock]
    first: dict[int, int] = {}
    group = np.array(
        [first.setdefault(int(g), k) for k, g in enumerate(book.group[where])], dtype=np.int64
    )
    symbols = tuple(book.symbols[i] for i in where)
    small = LotBook(
        on=book.on,
        ledger_version=book.ledger_version,
        symbols=symbols,
        lot_id=book.lot_id[lots],
        stock=new_of[book.stock[lots]],
        shares=book.shares[lots],
        basis=book.basis[lots],
        long_term=book.long_term[lots],
        days_to_long_term=book.days_to_long_term[lots],
        age_days=book.age_days[lots],
        origin=book.origin[lots],
        is_replacement=book.is_replacement[lots],
        wash_eligible=book.wash_eligible[lots],
        exact_shares=tuple(q for q, k in zip(book.exact_shares, lots, strict=True) if k),
        buy_blocked=book.buy_blocked[where],
        recent_purchases=book.recent_purchases[where],
        group=group,
        wash_window_days=book.wash_window_days,
    )
    small_risk = FactorRisk(
        as_of=risk.as_of,
        symbols=symbols,
        factors=risk.factors,
        exposures=risk.exposures[where],
        factor_cov=risk.factor_cov,
        specific_var=risk.specific_var[where],
    )
    kept = target[where]
    total = float(kept.sum())
    return small, small_risk, kept / total if total > 0 else kept, prices[where], lots


@dataclass(frozen=True)
class ThresholdHarvest:
    """``smoke.ThresholdOptimizer`` with the cases a real run meets handled around it.

    The rule itself is untouched: it is called on the stocks that have a price
    today, with no more cash than there is. Around it: purchases are scaled to
    what is affordable once trading costs and the cash buffer are counted, and
    negative cash is covered by forced sales, so the result is always
    something the ledger will book. Purchases are concentrated so that none is
    under ``min_trade`` dollars (:func:`concentrate`); zero leaves the rule's
    own spread. Money the rule leaves unspent because a stock may not be
    bought goes to the stocks that may, by index weight (``spread_blocked``).
    """

    threshold: float = 0.10
    min_trade: float = 100.0
    cash_buffer: float = 0.0
    cost_rate: float = 0.0
    rates: TaxRates = TaxRates()
    spread_blocked: bool = True  # False leaves blocked stocks' money in cash
    rule: ThresholdOptimizer = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "rule", ThresholdOptimizer(self.threshold, self.rates))

    def propose(
        self, *, book: LotBook, risk: FactorRisk, target: Floats, prices: Floats, cash: float
    ) -> TradeList:
        _check(book, risk, target, prices)
        ok = _usable(prices)
        price = np.where(ok, prices, 0.0)
        value = float(book.position() @ price) + cash
        if value <= 0:
            return _hold(book, "the portfolio has no value")
        if not ok.any() or float(target[ok].sum()) <= 0:
            return _hold(book, "nothing can be traded today")
        floor = self.cash_buffer * value
        spendable = max(cash - floor, 0.0)
        sells = np.zeros(book.n_lots)
        buys = np.zeros(len(book.symbols))
        if ok.all():
            inner = self.rule.propose(
                book=book, risk=risk, target=target, prices=prices, cash=spendable
            )
            sells, buys = inner.sells.copy(), inner.buys.copy()
        else:
            small, small_risk, small_target, small_prices, lots = restrict(
                book, risk, target, prices, ok
            )
            inner = self.rule.propose(
                book=small,
                risk=small_risk,
                target=small_target,
                prices=small_prices,
                cash=spendable,
            )
            sells[lots] = inner.sells
            buys[ok] = inner.buys
        # The rule buys each stock up to its index weight and no further, so the
        # money meant for a stock it may not buy (a wash-sale block, or just sold)
        # would wait in cash. Spend it on the stocks it may buy, in proportion
        # to their index weights.
        sold = _by_stock(book, sells) > 0
        open_ = ok & ~book.buy_blocked & ~sold & (target > 0)
        proceeds = float((sells * price[book.stock]).sum())
        left = (spendable + proceeds) * (1.0 - _SLACK) - float(buys @ price)
        if self.spread_blocked and left > 0 and open_.any():
            share = np.where(open_, target, 0.0)
            buys = buys + left * share / float(share.sum()) / np.where(ok, price, 1.0)
        buys = _down(concentrate(buys * price, self.min_trade) / np.where(ok, price, 1.0))
        sells, buys = settle(
            book, price, sells, buys, cash, self.cost_rate, self.rates, floor=min(floor, cash)
        )
        tax, te = predict(book, risk, target, price, sells, buys, cash, self.cost_rate, self.rates)
        return TradeList(on=book.on, buys=buys, sells=sells, predicted_tax=tax, predicted_te=te)


def make(
    spec: StrategySpec, *, tax: TaxConfig, cost_rate: Fraction, min_trade: float = 100.0
) -> Optimizer:
    """Build the strategy ``spec`` names, with the run's rates, trading cost and trade floor.

    The cost rate, the rates and the smallest trade are the run's, never the
    strategy's own: a strategy cannot predict with numbers the ledger is not
    booked with, and every strategy in a study works under the same floor.
    """
    params: dict[str, Any] = dict(spec.params)
    if {"rates", "cost_rate", "min_trade"} & params.keys():
        raise ValueError(
            "tax rates, cost_rate and min_trade are set by the run, not by the strategy"
        )
    rates, kappa = tax.rates, float(cost_rate)
    params["min_trade"] = float(min_trade)
    if spec.name == "index_tracker":
        return IndexTracker(cost_rate=kappa, rates=rates, **params)
    if spec.name == "no_harvest":
        return NoHarvest(cost_rate=kappa, rates=rates, **params)
    if spec.name == "threshold":
        return ThresholdHarvest(cost_rate=kappa, rates=rates, **params)
    if spec.name == "tax_aware":
        return TaxAwareOptimizer(OptimizerConfig(rates=rates, cost_rate=kappa, **params))
    raise ValueError(f"unknown strategy {spec.name!r}; choose from {NAMES}")
