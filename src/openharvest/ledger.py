"""A tax-lot ledger for one taxable account, with the wash-sale rule.

Events go in date order: ``buy``, ``sell`` and ``split``. The ledger keeps the
open lots and every realized sale, and applies the wash-sale rule as it goes.
The rules it models, and the simplifications, are written up in
``docs/tax-rules.md``.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Iterator
from datetime import date, datetime, timedelta
from fractions import Fraction

from ._num import ZERO, Num, frac
from .lots import Lot, Realization, is_long_term
from .selection import Method, select
from .tax import TaxRates


class LedgerError(ValueError):
    """An event the ledger cannot apply. The ledger is left unchanged."""


class Ledger:
    """Tax lots and realized sales for one account.

    ``identical`` maps a symbol to its "substantially identical" group, so two
    share classes of one company can be made to wash against each other. By
    default every symbol is its own group. ``wash_sales=False`` gives a plain
    lot ledger, which is useful as a baseline.
    """

    def __init__(
        self,
        *,
        wash_sales: bool = True,
        wash_window_days: int = 30,
        identical: Callable[[str], str] | None = None,
    ) -> None:
        self._wash = wash_sales
        self._window = timedelta(days=wash_window_days)
        self._identical = identical or (lambda symbol: symbol)
        self._lots: dict[str, list[Lot]] = {}
        self._realizations: list[Realization] = []
        self._pending: dict[str, list[Realization]] = {}
        self._group: dict[str, list[str]] = {}
        # Per symbol: the version after the last event that changed its lots in
        # any way, and after the last one that did more than add lots at the end.
        self._changed: dict[str, int] = {}
        self._rewritten: dict[str, int] = {}
        self._next_id = 1
        self._clock: date | None = None
        self.version = 0  # goes up by one with every accepted event
        self.cost_paid = ZERO
        self.proceeds_received = ZERO

    # ------------------------------------------------------------------ events

    def buy(self, symbol: str, on: date, qty: Num, price: Num, fees: Num = 0) -> list[Lot]:
        """Buy shares. Returns the lots created.

        One purchase becomes several lots when part of it replaces shares sold
        at a loss in the previous 30 days: those shares take on the disallowed
        loss and the old holding period, so they need a lot of their own.
        """
        q, p, f = frac(qty), frac(price), frac(fees)
        if q <= 0 or p < 0 or f < 0:
            raise LedgerError("buy needs a positive quantity and non-negative price and fees")
        self._check_date(on)
        self._clock = on
        self.version += 1

        origin = self._new_id()
        lot: Lot | None = Lot(origin, symbol, q, q * p + f, on, on, origin)
        self.cost_paid += q * p + f
        key = self._identical(symbol)
        created: list[Lot] = []
        if self._wash:
            for real in self._live_pending(key, on):
                if lot is None:
                    break
                m = min(real.unmatched, lot.qty)
                if m == lot.qty:
                    piece, lot = lot, None
                else:
                    piece = self._split_off(lot, m)
                self._apply_wash(real, piece, m)
                created.append(piece)
        if lot is not None:
            created.append(lot)
        self._lots.setdefault(symbol, []).extend(created)
        self._changed[symbol] = self.version
        members = self._group.setdefault(key, [])
        if symbol not in members:
            members.append(symbol)
        return [copy.copy(c) for c in created]

    def sell(
        self,
        symbol: str,
        on: date,
        qty: Num,
        price: Num,
        fees: Num = 0,
        *,
        method: Method = Method.FIFO,
        picks: Iterable[tuple[int, Num]] | None = None,
        rates: TaxRates | None = None,
    ) -> list[Realization]:
        """Sell shares. Returns one realization per lot touched.

        ``picks`` names the lots to sell as ``(lot id, shares)`` and must add up
        to ``qty``; otherwise ``method`` chooses. ``fees`` reduce the proceeds.
        """
        q, p, f = frac(qty), frac(price), frac(fees)
        if q <= 0 or p < 0 or f < 0:
            raise LedgerError("sell needs a positive quantity and non-negative price and fees")
        self._check_date(on)
        lots = self._lots.get(symbol, [])
        if q > sum((lot.qty for lot in lots), ZERO):
            raise LedgerError(f"cannot sell {q} {symbol}: more than is held")
        net = q * p - f
        if net < 0:
            raise LedgerError("fees exceed the sale proceeds")
        by_id = {lot.id: lot for lot in lots}
        if picks is None:
            chosen = select(lots, q, method, price=p, on=on, rates=rates)
        else:
            chosen = [(lot_id, frac(n)) for lot_id, n in picks]
            ids = [lot_id for lot_id, _ in chosen]
            if len(set(ids)) != len(ids) or any(i not in by_id for i in ids):
                raise LedgerError("picks must name distinct open lots of this symbol")
            if any(n <= 0 or n > by_id[i].qty for i, n in chosen):
                raise LedgerError("each pick must be positive and no more than its lot holds")
            if sum((n for _, n in chosen), ZERO) != q:
                raise LedgerError("picks must add up to the quantity sold")

        self._clock = on
        self.version += 1
        self.proceeds_received += net
        out: list[Realization] = []
        for lot_id, take in chosen:
            lot = by_id[lot_id]
            basis = lot.basis * take / lot.qty
            adj = lot.wash_adj * take / lot.qty
            out.append(
                Realization(
                    id=self._new_id(),
                    symbol=symbol,
                    lot_id=lot_id,
                    origin=lot.origin,
                    qty=take,
                    proceeds=net * take / q,
                    basis=basis,
                    acquired=lot.acquired,
                    holding_start=lot.holding_start,
                    sold=on,
                    long_term=is_long_term(lot.holding_start, on),
                )
            )
            lot.qty -= take
            lot.basis -= basis
            lot.wash_adj -= adj
        lots[:] = [lot for lot in lots if lot.qty > 0]
        self._touch(symbol)
        self._realizations.extend(out)

        if self._wash:
            key = self._identical(symbol)
            for real in out:
                if real.gain >= 0:
                    continue
                # Shares bought in the 30 days before the sale and still held.
                for cand in self._recent_lots(key, on, exclude_origin=real.origin):
                    if real.unmatched == 0:
                        break
                    m = min(real.unmatched, cand.qty)
                    piece = cand
                    if m < cand.qty:
                        piece = self._split_off(cand, m)
                        siblings = self._lots[cand.symbol]
                        at = next(i for i, x in enumerate(siblings) if x is cand)
                        siblings.insert(at, piece)
                    self._apply_wash(real, piece, m)
                    self._touch(cand.symbol)
                if real.unmatched > 0:
                    self._pending.setdefault(key, []).append(real)
        return [copy.copy(r) for r in out]

    def split(self, symbol: str, on: date, ratio: Num) -> None:
        """Apply a stock split. ``ratio`` is new shares per old share (2 for 2-for-1)."""
        r = frac(ratio)
        if r <= 0:
            raise LedgerError("split ratio must be positive")
        self._check_date(on)
        self._clock = on
        self.version += 1
        for lot in self._lots.get(symbol, []):
            lot.qty *= r
        self._touch(symbol)
        for real in self._pending.get(self._identical(symbol), []):
            if real.symbol == symbol:
                real.qty *= r
                real.wash_qty *= r

    # ----------------------------------------------------------------- queries

    def symbols(self) -> list[str]:
        return [s for s, lots in self._lots.items() if lots]

    def lots(self, symbol: str | None = None) -> list[Lot]:
        """Copies of the open lots, in acquisition order within each symbol."""
        names = [symbol] if symbol is not None else list(self._lots)
        return [copy.copy(lot) for s in names for lot in self._lots.get(s, [])]

    def iter_lots(self) -> Iterator[Lot]:
        """The open lots themselves, not copies, for read-only bulk export.

        Do not modify what this yields; use :meth:`lots` when in doubt.
        """
        for lots in self._lots.values():
            yield from lots

    def held(self) -> Iterator[tuple[str, int, int, list[Lot]]]:
        """Each symbol with open lots: name, two change stamps and the lots themselves.

        The first stamp is the value :attr:`version` had after the last event
        that changed the symbol's lots at all; the second, after the last
        event that did anything other than add lots at the end of the list.
        A reader that derived something from the lots at version ``v`` can
        reuse all of it when the first stamp is at most ``v``, and reuse what
        it derived for the lots it saw, in place, when the second is. The
        lots are in acquisition order and must not be modified.
        """
        for symbol, lots in self._lots.items():
            if lots:
                yield symbol, self._changed[symbol], self._rewritten.get(symbol, 0), lots

    def position(self, symbol: str) -> Fraction:
        return sum((lot.qty for lot in self._lots.get(symbol, [])), ZERO)

    def basis(self, symbol: str | None = None) -> Fraction:
        """Total adjusted basis of the open lots."""
        names = [symbol] if symbol is not None else list(self._lots)
        return sum((lot.basis for s in names for lot in self._lots.get(s, [])), ZERO)

    @property
    def realizations(self) -> list[Realization]:
        """Copies of every realized sale, in the order they happened."""
        return [copy.copy(r) for r in self._realizations]

    def buy_blocked_until(self, symbol: str, on: date) -> date | None:
        """Last day on which buying would turn a recent loss into a wash sale.

        ``None`` means a purchase on ``on`` is clean.
        """
        # Loss sales are kept in sale order, so the newest one that still has
        # unmatched shares sets the date and older ones need not be read.
        for real in reversed(self._pending.get(self._identical(symbol), ())):
            end = real.sold + self._window
            if end < on:
                break
            if real.unmatched > 0:
                return end
        return None

    def recent_purchases(self, symbol: str, on: date) -> Fraction:
        """Open shares bought in the last 30 days that could act as replacements.

        A loss sold on ``on`` from an earlier purchase is disallowed up to this
        many shares.
        """
        key = self._identical(symbol)
        return sum((lot.qty for lot in self._recent_lots(key, on, exclude_origin=None)), ZERO)

    # --------------------------------------------------------------- internals

    def _new_id(self) -> int:
        n = self._next_id
        self._next_id += 1
        return n

    def _touch(self, symbol: str) -> None:
        """Record that this event changed existing lots of ``symbol``."""
        self._changed[symbol] = self._rewritten[symbol] = self.version

    def _check_date(self, on: date) -> None:
        if not isinstance(on, date) or isinstance(on, datetime):
            raise LedgerError("dates must be datetime.date")
        if self._clock is not None and on < self._clock:
            raise LedgerError(f"events must be in date order: {on} is before {self._clock}")

    def _split_off(self, lot: Lot, m: Fraction) -> Lot:
        """Take ``m`` shares out of ``lot`` as a new lot with a pro-rata basis."""
        basis = lot.basis * m / lot.qty
        adj = lot.wash_adj * m / lot.qty
        piece = Lot(
            self._new_id(),
            lot.symbol,
            m,
            basis,
            lot.acquired,
            lot.holding_start,
            lot.origin,
            adj,
            lot.is_replacement,
        )
        lot.qty -= m
        lot.basis -= basis
        lot.wash_adj -= adj
        return piece

    @staticmethod
    def _apply_wash(real: Realization, piece: Lot, m: Fraction) -> None:
        """Disallow the loss on ``m`` shares of ``real`` and move it into ``piece``."""
        disallowed = -real.gain * m / real.qty
        real.wash_qty += m
        real.disallowed += disallowed
        piece.basis += disallowed
        piece.wash_adj += disallowed
        piece.holding_start = piece.acquired - (real.sold - real.holding_start)
        piece.is_replacement = True

    def _live_pending(self, key: str, on: date) -> list[Realization]:
        """Loss sales in the last 30 days that still have unmatched shares, oldest first."""
        live = [
            r for r in self._pending.get(key, []) if r.unmatched > 0 and r.sold + self._window >= on
        ]
        if live:
            self._pending[key] = live
        else:
            self._pending.pop(key, None)
        return live

    def _recent_lots(self, key: str, on: date, *, exclude_origin: int | None) -> list[Lot]:
        """Open lots bought in the last 30 days that have not yet replaced anything."""
        # Lots are kept in acquisition order, so only the tail of each list is read.
        first = on - self._window
        found: list[Lot] = []
        for s in self._group.get(key, ()):
            tail: list[Lot] = []
            for lot in reversed(self._lots.get(s, ())):
                if lot.acquired < first:
                    break
                if lot.acquired <= on and not lot.is_replacement and lot.origin != exclude_origin:
                    tail.append(lot)
            found.extend(reversed(tail))
        found.sort(key=lambda lot: lot.acquired)
        return found
