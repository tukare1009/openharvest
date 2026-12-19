"""Between the exact ledger and array code: export lots, apply trades."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
from fractions import Fraction

import numpy as np

from ._num import ZERO
from .interfaces import Floats, LotBook, TradeList
from .ledger import Ledger
from .lots import one_year_after

SHARE_GRID = 6  # decimal places of a share that trades are rounded to
_GRID = 10**SHARE_GRID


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
        symbols=tuple(symbols),
        lot_id=np.array([lot.id for lot in lots], dtype=np.int64),
        stock=np.array([index[lot.symbol] for lot in lots], dtype=np.int64),
        shares=np.array([float(lot.qty) for lot in lots], dtype=np.float64),
        basis=np.array([float(lot.basis) for lot in lots], dtype=np.float64),
        long_term=np.array([d == 0 for d in to_long], dtype=np.bool_),
        days_to_long_term=np.array(to_long, dtype=np.int64),
        exact_shares=tuple(lot.qty for lot in lots),
        buy_blocked=blocked,
        recent_purchases=recent,
    )


def _to_grid(x: float) -> Fraction:
    """Round a share count down to the share grid."""
    return Fraction(int(x * _GRID), _GRID)


def apply_trades(ledger: Ledger, book: LotBook, trades: TradeList, prices: Floats) -> Fraction:
    """Book ``trades`` in the ledger at ``prices``. Returns the change in cash.

    Sales go first. A sale of a whole lot uses the ledger's exact share count,
    so no dust is left behind; anything else is rounded down to the share grid.
    """
    if trades.sells.shape != book.shares.shape or trades.buys.shape != (len(book.symbols),):
        raise ValueError("trade list does not match the lot book")
    paid, received = ledger.cost_paid, ledger.proceeds_received
    picks: dict[int, list[tuple[int, Fraction]]] = {}
    for j in np.flatnonzero(trades.sells > 0):
        whole = trades.sells[j] >= book.shares[j] * (1 - 1e-12)
        qty = book.exact_shares[j] if whole else _to_grid(float(trades.sells[j]))
        if qty > 0:
            picks.setdefault(int(book.stock[j]), []).append((int(book.lot_id[j]), qty))
    for i, chosen in picks.items():
        total = sum((q for _, q in chosen), ZERO)
        ledger.sell(book.symbols[i], book.on, total, float(prices[i]), picks=chosen)
    for k in np.flatnonzero(trades.buys > 0):
        qty = _to_grid(float(trades.buys[k]))
        if qty > 0:
            ledger.buy(book.symbols[k], book.on, qty, float(prices[k]))
    return (ledger.proceeds_received - received) - (ledger.cost_paid - paid)
