"""Between the exact ledger and array code: export lots, apply trades."""

from __future__ import annotations

import math
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from fractions import Fraction
from itertools import chain

import numpy as np

from ._num import ZERO, Num, frac
from .interfaces import Floats, Ints, LotBook, TradeList
from .ledger import Ledger
from .lots import Lot, one_year_after

SHARE_GRID = 6  # decimal places of a share that trades are rounded to
_GRID = 10**SHARE_GRID
WHOLE_LOT_TOLERANCE = 1e-6  # a sale this close to a whole lot sells all of it


# What one lot contributes to an export, kept with the exact values it was
# derived from: (qty, basis, holding_start, is_replacement, shares as a float,
# basis as a float, ordinal of the first long-term day).
_Derived = tuple[Fraction, Fraction, date, bool, float, float, int]

# Columns of a block's integer array.
_ID, _LONG_FROM, _ACQUIRED, _ORIGIN, _REPLACEMENT, _ELIGIBLE = range(6)
_COLUMNS = 6
_DAY = timedelta(days=1)


@dataclass(slots=True)
class _Block:
    """One symbol's open lots as arrays, as of ledger version ``seen``."""

    seen: int
    derived: dict[int, _Derived]  # by lot id
    # Shape (lots, 6): id, first long-term day, acquired day, origin, replacement, eligible.
    ints: Ints
    floats: Floats  # shape (lots, 2): shares, basis
    exact: tuple[Fraction, ...]


# Derived arrays per ledger. An entry goes when its ledger does.
_BLOCKS: weakref.WeakKeyDictionary[Ledger, dict[str, _Block]] = weakref.WeakKeyDictionary()
# Identity groups per ledger, for the universe they were last asked for. A
# ledger's grouping of a symbol never changes, so this is computed once.
_GROUPS: weakref.WeakKeyDictionary[Ledger, tuple[tuple[str, ...], Ints]] = (
    weakref.WeakKeyDictionary()
)


def _groups(ledger: Ledger, symbols: tuple[str, ...]) -> Ints:
    """Per symbol: the position of the first symbol in the same identity group."""
    cached = _GROUPS.get(ledger)
    if cached is not None and (cached[0] is symbols or cached[0] == symbols):
        return cached[1]
    first: dict[str, int] = {}
    out = np.array(
        [first.setdefault(ledger.identity_group(s), i) for i, s in enumerate(symbols)],
        dtype=np.int64,
    )
    out.flags.writeable = False  # shared by every export of this ledger
    _GROUPS[ledger] = (symbols, out)
    return out


def _block(seen: int, lots: Sequence[Lot], old: _Block | None, *, grown: bool) -> _Block:
    """Build a symbol's block, converting only the lots that are new or changed.

    ``grown`` says the lots ``old`` was built from are all still there,
    unchanged, at the front of ``lots``; then only the new ones are read and
    their rows are added to the old arrays.

    Otherwise every lot is visited, but a lot's earlier conversion is reused
    when its quantity, basis and holding start are the very objects that were
    converted. They are immutable and the ledger replaces them on every
    change, so a reused value cannot be stale; a closed lot's entry is simply
    not carried over.
    """
    known = old.derived if old is not None else {}
    derived: dict[int, _Derived] = {}
    if grown and old is not None:
        derived, lots = known, lots[len(old.exact) :]
    ints: list[tuple[int, int, int, int, int, int]] = []
    floats: list[tuple[float, float]] = []
    for lot in lots:
        d = known.get(lot.id)
        if (
            d is None
            or d[0] is not lot.qty
            or d[1] is not lot.basis
            or d[2] is not lot.holding_start
            or d[3] is not lot.is_replacement
        ):
            d = (
                lot.qty,
                lot.basis,
                lot.holding_start,
                lot.is_replacement,
                float(lot.qty),
                float(lot.basis),
                one_year_after(lot.holding_start + _DAY).toordinal(),
            )
        derived[lot.id] = d
        ints.append((lot.id, d[6], lot.acquired.toordinal(), lot.origin, d[3], lot.wash_eligible))
        floats.append((d[4], d[5]))
    int_rows = np.array(ints, dtype=np.int64).reshape(-1, _COLUMNS)
    float_rows = np.array(floats, dtype=np.float64).reshape(-1, 2)
    exact = tuple([lot.qty for lot in lots])
    if grown and old is not None:
        int_rows = np.concatenate((old.ints, int_rows))
        float_rows = np.concatenate((old.floats, float_rows))
        exact = old.exact + exact
    return _Block(seen, derived, int_rows, float_rows, exact)


def export_lots(ledger: Ledger, symbols: Sequence[str], on: date) -> LotBook:
    """Snapshot the ledger's open lots and wash-sale restrictions as arrays.

    Lots are in the ledger's order: symbols as first bought, then acquisition
    order. The work is proportional to what changed since the last export of
    this ledger, not to the number of open lots. ``on`` must not be before the
    ledger's last event: the ledger holds the present, not its history.
    """
    if ledger.as_of is not None and on < ledger.as_of:
        raise ValueError(f"cannot export lots as of {on}: the ledger is at {ledger.as_of}")
    symbols = symbols if isinstance(symbols, tuple) else tuple(symbols)
    index = {s: i for i, s in enumerate(symbols)}
    blocks = _BLOCKS.setdefault(ledger, {})
    current: dict[str, _Block] = {}
    for symbol, changed, rewritten, lots in ledger.held():
        block = blocks.get(symbol)
        if block is None or block.seen < changed:
            grown = block is not None and block.seen >= rewritten
            block = _block(ledger.version, lots, block, grown=grown)
        current[symbol] = block
    _BLOCKS[ledger] = current
    unknown = current.keys() - index.keys()
    if unknown:
        raise ValueError(f"ledger holds symbols outside the universe: {sorted(unknown)[:5]}")

    blocked = np.zeros(len(symbols), dtype=np.bool_)
    recent = np.zeros(len(symbols))
    for s, i in index.items():
        blocked[i] = ledger.buy_blocked_until(s, on) is not None
        if s in current:
            recent[i] = float(ledger.recent_purchases(s, on))

    if current:
        ints = np.concatenate([b.ints for b in current.values()])
        floats = np.concatenate([b.floats for b in current.values()])
        stock = np.repeat(
            np.array([index[s] for s in current], dtype=np.int64),
            [len(b.exact) for b in current.values()],
        )
    else:
        ints = np.zeros((0, _COLUMNS), dtype=np.int64)
        floats = np.zeros((0, 2), dtype=np.float64)
        stock = np.zeros(0, dtype=np.int64)
    day = on.toordinal()
    to_long = np.maximum(ints[:, _LONG_FROM] - day, 0)
    return LotBook(
        on=on,
        ledger_version=ledger.version,
        symbols=symbols,
        lot_id=ints[:, _ID].copy(),
        stock=stock,
        shares=floats[:, 0].copy(),
        basis=floats[:, 1].copy(),
        long_term=to_long == 0,
        days_to_long_term=to_long,
        age_days=day - ints[:, _ACQUIRED],
        origin=ints[:, _ORIGIN].copy(),
        is_replacement=ints[:, _REPLACEMENT] != 0,
        wash_eligible=ints[:, _ELIGIBLE] != 0,
        exact_shares=tuple(chain.from_iterable(b.exact for b in current.values())),
        buy_blocked=blocked,
        recent_purchases=recent,
        group=_groups(ledger, symbols),
        wash_window_days=ledger.wash_window_days,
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
