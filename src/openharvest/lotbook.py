"""Between the exact ledger and array code: export lots, apply trades."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date, timedelta
from fractions import Fraction

import numpy as np

from ._num import ZERO, Num, frac
from .interfaces import Floats, LotBook, TradeList
from .ledger import Ledger
from .lots import one_year_after

SHARE_GRID = 6  # decimal places of a share that trades are rounded to
_GRID = 10**SHARE_GRID
WHOLE_LOT_TOLERANCE = 1e-6  # a sale this close to a whole lot sells all of it


def export_lots(ledger: Ledger, symbols: Sequence[str], on: date) -> LotBook:
    """Snapshot the ledger's open lots and wash-sale restrictions as arrays."""
    index = {s: i for i, s in enumerate(symbols)}
    lots = [lot for lot in ledger.iter_lots() if lot.qty]
    unknown = {lot.symbol for lot in lots} - index.keys()
    if unknown:
        raise ValueError(f"ledger holds symbols outside the universe: {sorted(unknown)[:5]}")
    held = {lot.symbol for lot in lots}
    blocked = np.zeros(len(symbols), dtype=np.bool_)
    recent = np.zeros(len(symbols))
    for s, i in index.items():
        blocked[i] = ledger.buy_blocked_until(s, on) is not None
        if s in held:
            recent[i] = float(ledger.recent_purchases(s, on))
    to_long = [
        max((one_year_after(lot.holding_start + timedelta(days=1)) - on).days, 0) for lot in lots
    ]
    return LotBook(
        on=on,
        ledger_version=ledger.version,
        symbols=tuple(symbols),
        lot_id=np.array([lot.id for lot in lots], dtype=np.int64),
        stock=np.array([index[lot.symbol] for lot in lots], dtype=np.int64),
        shares=np.array([float(lot.qty) for lot in lots], dtype=np.float64),
        basis=np.array([float(lot.basis) for lot in lots], dtype=np.float64),
        long_term=np.array([d == 0 for d in to_long], dtype=np.bool_),
        days_to_long_term=np.array(to_long, dtype=np.int64),
        age_days=np.array([(on - lot.acquired).days for lot in lots], dtype=np.int64),
        origin=np.array([lot.origin for lot in lots], dtype=np.int64),
        is_replacement=np.array([lot.is_replacement for lot in lots], dtype=np.bool_),
        exact_shares=tuple(lot.qty for lot in lots),
        buy_blocked=blocked,
        recent_purchases=recent,
    )


def _to_grid(x: float) -> Fraction:
    """Round a share count down to the share grid.

    The float is read as its shortest decimal form first, so a value already
    on the grid (0.000249) stays there instead of losing a unit to binary error.
    """
    return Fraction(math.floor(frac(x) * _GRID), _GRID)


def apply_trades(
    ledger: Ledger,
    book: LotBook,
    trades: TradeList,
    prices: Floats,
    *,
    cash: Num,
    cost_rate: Num = 0,
) -> Fraction:
    """Book ``trades`` in the ledger at ``prices``. Returns the change in cash.

    Everything is checked before the ledger is touched, so a refused trade
    list leaves it unchanged: the list must be for the book's day, the book
    must still match the ledger, no sale may exceed its lot, and the buys must
    be affordable from ``cash`` plus the sale proceeds.

    A sale within ``WHOLE_LOT_TOLERANCE`` of a whole lot sells the lot's exact
    share count, so solver rounding leaves no dust. Other quantities are
    rounded down to the share grid. ``cost_rate`` is a trading cost as a
    fraction of traded value, booked as fees.
    """
    n = len(book.symbols)
    if trades.on != book.on:
        raise ValueError(f"trade list is for {trades.on}, the book is for {book.on}")
    if trades.sells.shape != book.shares.shape or trades.buys.shape != (n,):
        raise ValueError("trade list does not match the lot book")
    if prices.shape != (n,):
        raise ValueError("prices do not match the lot book")
    if book.ledger_version != ledger.version:
        raise ValueError("the lot book is stale: the ledger has changed since it was exported")
    over = trades.sells > book.shares * (1 + WHOLE_LOT_TOLERANCE)
    if over.any():
        j = int(np.flatnonzero(over)[0])
        raise ValueError(
            f"sale of {trades.sells[j]} shares exceeds lot {int(book.lot_id[j])} "
            f"({book.shares[j]} shares)"
        )
    rate = frac(cost_rate)
    if not 0 <= rate < 1:
        raise ValueError("cost_rate must be in [0, 1)")

    picks: dict[int, list[tuple[int, Fraction]]] = {}
    for i in np.flatnonzero(trades.sells > 0):
        j = int(i)
        whole = trades.sells[j] >= book.shares[j] * (1 - WHOLE_LOT_TOLERANCE)
        qty = book.exact_shares[j] if whole else _to_grid(float(trades.sells[j]))
        if qty > 0:
            picks.setdefault(int(book.stock[j]), []).append((int(book.lot_id[j]), qty))
    buys = {int(k): _to_grid(float(trades.buys[k])) for k in np.flatnonzero(trades.buys > 0)}
    buys = {k: q for k, q in buys.items() if q > 0}
    traded = sorted(picks.keys() | buys.keys())
    if any(not (np.isfinite(prices[k]) and prices[k] > 0) for k in traded):
        raise ValueError("a traded stock has no usable price")
    price = {k: frac(float(prices[k])) for k in traded}
    sold = {k: sum((q for _, q in chosen), ZERO) for k, chosen in picks.items()}
    proceeds = sum((q * price[k] * (1 - rate) for k, q in sold.items()), ZERO)
    spend = sum((q * price[k] * (1 + rate) for k, q in buys.items()), ZERO)
    if spend - proceeds > frac(cash):
        raise ValueError(
            f"trades need {float(spend - proceeds):,.2f} in cash, "
            f"{float(frac(cash)):,.2f} available"
        )

    paid, received = ledger.cost_paid, ledger.proceeds_received
    for k, chosen in picks.items():
        ledger.sell(
            book.symbols[k], book.on, sold[k], price[k], sold[k] * price[k] * rate, picks=chosen
        )
    for k, qty in buys.items():
        ledger.buy(book.symbols[k], book.on, qty, price[k], qty * price[k] * rate)
    change = (ledger.proceeds_received - received) - (ledger.cost_paid - paid)
    if change != proceeds - spend:
        raise AssertionError("the ledger booked a different amount of cash than was checked")
    return change
