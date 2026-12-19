"""A tax-lot ledger for one taxable account, with the wash-sale rule.

Events go in date order: trades (``buy``, ``sell``), share restatements
(``split``, ``stock_dividend``), cash distributions (``dividend``,
``return_of_capital``), reorganizations (``cash_merger``, ``stock_merger``,
``spin_off``, ``rename``) and exits (``delist``, ``worthless``). The ledger
keeps the open lots, every realization and every dividend, and applies the
wash-sale rule as it goes. An event it refuses raises ``LedgerError`` and
changes nothing. The rules it models, and the simplifications, are written up
in ``docs/tax-rules.md``.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterable, Iterator
from datetime import date, datetime, timedelta
from fractions import Fraction

from ._num import ZERO, Num, frac
from .lots import Income, Kind, Lot, Realization, is_long_term
from .selection import Method, select
from .tax import TaxRates


class LedgerError(ValueError):
    """An event the ledger cannot apply. The ledger is left unchanged."""


def _itself(symbol: str) -> str:
    """The default identity group: a symbol is identical only to itself."""
    return symbol


class Ledger:
    """Tax lots and realized sales for one account.

    ``identical`` maps a symbol to its "substantially identical" group, so two
    share classes of one company can be made to wash against each other. By
    default every symbol is its own group. ``wash_sales=False`` gives a plain
    lot ledger, which is useful as a baseline.

    Every event asks ``identical`` for the groups it needs before it changes
    anything, so a mapping that raises for an unknown symbol refuses the event
    and leaves the ledger as it was. A ledger can be pickled when ``identical``
    can; the default can.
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
        self._identical = identical or _itself
        self._lots: dict[str, list[Lot]] = {}
        self._realizations: list[Realization] = []
        self._income: list[Income] = []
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
        self.proceeds_received = ZERO  # sale proceeds and cash recognized as gain
        self.income_received = ZERO  # cash dividends
        self.capital_returned = ZERO  # cash that reduced basis instead of being a gain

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
        key = self._identical(symbol)
        self._accept(on)

        origin = self._new_id()
        lot: Lot | None = Lot(origin, symbol, q, q * p + f, on, on, origin)
        self.cost_paid += q * p + f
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

        key = self._identical(symbol)
        self._accept(on)
        out = self._close(symbol, key, on, [(by_id[i], n) for i, n in chosen], net, Kind.SALE)
        return [copy.copy(r) for r in out]

    def split(self, symbol: str, on: date, ratio: Num) -> None:
        """Apply a stock split. ``ratio`` is new shares per old share (2 for 2-for-1).

        A reverse split has a ratio below one. Fractional shares stay in the
        lots; nothing is paid out in cash.
        """
        r = frac(ratio)
        if r <= 0:
            raise LedgerError("split ratio must be positive")
        self._check_date(on)
        key = self._identical(symbol)
        self._accept(on)
        for lot in self._lots.get(symbol, []):
            lot.qty *= r
        self._touch(symbol)
        # A loss sale is restated only while its window is open. The list may
        # still hold older ones, because it is tidied only when the group is
        # next bought, and restating those would make a sale record depend on
        # unrelated later events.
        for real in self._pending.get(key, []):
            if real.symbol == symbol and real.sold + self._window >= on:
                real.qty *= r
                real.wash_qty *= r

    def stock_dividend(self, symbol: str, on: date, rate: Num) -> None:
        """Apply a stock dividend of ``rate`` new shares per share held (0.05 for 5%).

        A dividend paid in the same stock is not income. Each lot's basis is
        spread over its old and new shares and the new shares take the old
        holding period, which is exactly a split of ``1 + rate``.
        """
        r = frac(rate)
        if r <= 0:
            raise LedgerError("stock dividend rate must be positive")
        self.split(symbol, on, 1 + r)

    def dividend(self, symbol: str, on: date, per_share: Num) -> Income:
        """Record a cash dividend of ``per_share`` on every share held. Basis is unchanged."""
        amount = frac(per_share)
        if amount <= 0:
            raise LedgerError("a dividend must be positive")
        self._check_date(on)
        shares = self._held(symbol)
        self._accept(on)
        income = Income(self._new_id(), symbol, on, shares, shares * amount)
        self._income.append(income)
        self.income_received += income.amount
        return copy.copy(income)

    def return_of_capital(self, symbol: str, on: date, per_share: Num) -> list[Realization]:
        """Apply a return-of-capital distribution of ``per_share`` on every share held.

        The cash reduces each lot's basis. Where it is more than a lot's
        basis, the excess is a gain on that lot, long- or short-term by the
        lot's holding period; those gains are returned.
        """
        amount = frac(per_share)
        if amount <= 0:
            raise LedgerError("a return of capital must be positive")
        self._check_date(on)
        self._held(symbol)
        self._accept(on)
        out = [
            real
            for lot in self._lots[symbol]
            if (real := self._recover(lot, on, lot.qty * amount, ZERO, Kind.RETURN_OF_CAPITAL))
            is not None
        ]
        self._touch(symbol)
        self._realizations.extend(out)
        return [copy.copy(r) for r in out]

    def cash_merger(self, symbol: str, on: date, price: Num) -> list[Realization]:
        """Every share of ``symbol`` is exchanged for ``price`` in cash.

        This is a sale of every lot on ``on``, and the wash-sale rule applies
        to its losses as it does to any sale.
        """
        return self._liquidate(symbol, on, price, Kind.CASH_MERGER)

    def delist(self, symbol: str, on: date, value: Num) -> list[Realization]:
        """Close every lot of ``symbol`` at a terminal ``value`` per share, as a sale on ``on``.

        ``value`` must be positive; use :meth:`worthless` for a security with
        nothing left.
        """
        return self._liquidate(symbol, on, value, Kind.DELISTING)

    def worthless(self, symbol: str, on: date) -> list[Realization]:
        """Close every lot of ``symbol`` at zero because it became worthless.

        The loss counts as a sale on the last day of the calendar year, so the
        holding period is measured to 31 December of ``on``'s year. The
        realization is dated ``on``, which is also the date the wash-sale
        window is measured from.
        """
        return self._liquidate(symbol, on, ZERO, Kind.WORTHLESS)

    def stock_merger(
        self,
        symbol: str,
        on: date,
        into: str,
        ratio: Num,
        *,
        cash: Num = 0,
        into_price: Num | None = None,
        cash_in_lieu: Num | None = None,
    ) -> list[Realization]:
        """Exchange every share of ``symbol`` for ``ratio`` shares of ``into``.

        Each lot moves to ``into`` with its basis, purchase date and holding
        period. The model treats the shares received as not bought, so they
        are never the replacement shares of a wash sale. With ``cash`` that is
        a simplification still to verify: a lot whose whole gain is recognized
        may count as acquired for the wash-sale rule (``docs/tax-rules.md``).

        ``cash`` is cash paid per old share on top of the stock. It needs
        ``into_price``, the value of one ``into`` share on ``on``. Per lot, a
        gain is recognized up to the cash received and a loss is not
        recognized at all; the new basis is the old basis, less the cash,
        plus the gain recognized.

        ``cash_in_lieu`` is the price per ``into`` share paid for a fractional
        share. When given, the fractional part of the shares received is sold
        at that price, oldest lot first, as an ordinary sale. When omitted the
        fraction stays in the lots.

        Returns the gains on cash received followed by the cash-in-lieu sale.
        """
        r, c = frac(ratio), frac(cash)
        value = frac(into_price) if into_price is not None else None
        lieu = frac(cash_in_lieu) if cash_in_lieu is not None else None
        if r <= 0 or c < 0:
            raise LedgerError("a merger needs a positive ratio and non-negative cash")
        if into == symbol:
            raise LedgerError("a merger needs a different security to merge into")
        if c > 0 and (value is None or value <= 0):
            raise LedgerError("a cash-and-stock merger needs the price of the stock received")
        if lieu is not None and lieu < 0:
            raise LedgerError("the cash-in-lieu price must not be negative")
        self._check_date(on)
        self._held(symbol)
        key = self._identical(into)
        self._accept(on)

        moved = self._lots.pop(symbol)
        out: list[Realization] = []
        for lot in moved:
            if value is not None and c > 0:
                real = self._recover(lot, on, lot.qty * c, lot.qty * r * value, Kind.BOOT)
                if real is not None:
                    out.append(real)
            lot.symbol = into
            lot.qty *= r
            lot.wash_eligible = False
        self._realizations.extend(out)
        self._touch(symbol)
        self._receive(into, key, moved)

        if lieu is not None:
            received = sum((lot.qty for lot in moved), ZERO)
            fraction = received - math.floor(received)
            if fraction > 0:
                by_id = {lot.id: lot for lot in moved}
                chosen = [(by_id[i], n) for i, n in select(moved, fraction)]  # oldest first
                out += self._close(into, key, on, chosen, fraction * lieu, Kind.CASH_IN_LIEU)
        return [copy.copy(x) for x in out]

    def spin_off(
        self, symbol: str, on: date, child: str, ratio: Num, basis_fraction: Num
    ) -> list[Lot]:
        """Distribute ``ratio`` shares of ``child`` per share of ``symbol``. Returns the new lots.

        ``basis_fraction`` of each lot's basis moves to its new ``child`` lot;
        the rest stays with the parent. The child lot keeps the parent lot's
        purchase date and holding period. It was not bought, so it can never
        be the replacement shares of a wash sale. Fractional child shares stay
        in the lots.
        """
        r, part = frac(ratio), frac(basis_fraction)
        if r <= 0 or not 0 <= part < 1:
            raise LedgerError("a spin-off needs a positive ratio and a basis fraction in [0, 1)")
        if child == symbol:
            raise LedgerError("a spin-off needs a different security for the child")
        self._check_date(on)
        self._held(symbol)
        key = self._identical(child)
        self._accept(on)
        created: list[Lot] = []
        for lot in self._lots[symbol]:
            basis, adj = lot.basis * part, lot.wash_adj * part
            created.append(
                Lot(
                    self._new_id(),
                    child,
                    lot.qty * r,
                    basis,
                    lot.acquired,
                    lot.holding_start,
                    lot.origin,
                    adj,
                    lot.is_replacement,
                    False,
                )
            )
            lot.basis -= basis
            lot.wash_adj -= adj
        self._touch(symbol)
        self._receive(child, key, created)
        return [copy.copy(lot) for lot in created]

    def rename(self, symbol: str, on: date, new: str) -> None:
        """Change a security's symbol from ``symbol`` to ``new``.

        Open lots, loss sales still inside their wash-sale window, past
        realizations and dividends all follow, and the security joins the
        identity group of its new symbol. ``new`` must not be in use: no open
        lots and no loss sale still inside its window.
        """
        if new == symbol:
            raise LedgerError("the new symbol is the same as the old one")
        self._check_date(on)
        key, old_key = self._identical(new), self._identical(symbol)
        if self._lots.get(new) or any(
            real.symbol == new and real.unmatched > 0 and real.sold + self._window >= on
            for real in self._pending.get(key, ())
        ):
            raise LedgerError(f"cannot rename {symbol} to {new}: {new} is in use")
        self._accept(on)

        waiting = self._pending.pop(old_key, [])
        for real in self._realizations:
            if real.symbol == symbol:
                real.symbol = new
        for income in self._income:
            if income.symbol == symbol:
                income.symbol = new
        # ``waiting`` holds the same objects, already renamed. Losses of other
        # members of the old group stay where they were.
        staying = [real for real in waiting if real.symbol != new]
        moving = [real for real in waiting if real.symbol == new]
        if staying:
            self._pending[old_key] = staying
        if moving:
            both = self._pending.get(key, []) + moving
            both.sort(key=lambda real: (real.sold, real.id))
            self._pending[key] = both

        lots = self._lots.pop(symbol, [])
        for lot in lots:
            lot.symbol = new
        self._touch(symbol)
        self._receive(new, key, lots)

    # ----------------------------------------------------------------- queries

    def symbols(self) -> list[str]:
        return [s for s, lots in self._lots.items() if lots]

    def lots(self, symbol: str | None = None) -> list[Lot]:
        """Copies of the open lots, in acquisition order within each symbol."""
        names = [symbol] if symbol is not None else list(self._lots)
        return [copy.copy(lot) for s in names for lot in self._lots.get(s, [])]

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
        """Copies of every realization, in the order they happened."""
        return [copy.copy(r) for r in self._realizations]

    @property
    def n_realizations(self) -> int:
        """How many realizations there are so far."""
        return len(self._realizations)

    def realizations_since(self, n: int) -> list[Realization]:
        """Copies of the realizations after the first ``n``, in order.

        With :attr:`n_realizations` read before a batch of events this gives
        what the batch realized, at a cost proportional to the batch and not
        to the whole history. A realization can still change after it is
        returned (a later purchase can disallow an earlier loss); these are
        copies as of now.
        """
        if n < 0:
            raise ValueError("n must not be negative")
        return [copy.copy(r) for r in self._realizations[n:]]

    @property
    def wash_window_days(self) -> int:
        """Days either side of a loss sale in which a purchase washes it."""
        return self._window.days

    def identity_group(self, symbol: str) -> str:
        """The "substantially identical" group ``symbol`` belongs to."""
        return self._identical(symbol)

    @property
    def income(self) -> list[Income]:
        """Copies of every cash dividend, in the order they were paid."""
        return [copy.copy(i) for i in self._income]

    @property
    def as_of(self) -> date | None:
        """Date of the last accepted event. The ledger cannot answer for an earlier day."""
        return self._clock

    def buy_blocked_until(self, symbol: str, on: date) -> date | None:
        """Last day on which buying would turn a recent loss into a wash sale.

        ``None`` means a purchase on ``on`` is clean. ``on`` must not be before
        the last event: losses whose window has closed are forgotten.
        """
        self._check_date(on)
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
        many shares. ``on`` must not be before the last event.
        """
        self._check_date(on)
        key = self._identical(symbol)
        return sum((lot.qty for lot in self._recent_lots(key, on, exclude_origin=None)), ZERO)

    # --------------------------------------------------------------- internals

    def _new_id(self) -> int:
        n = self._next_id
        self._next_id += 1
        return n

    def _accept(self, on: date) -> None:
        """Count an event that passed every check. Nothing may be refused after this."""
        self._clock = on
        self.version += 1

    def _held(self, symbol: str) -> Fraction:
        """Shares of ``symbol`` held, refusing the event when there are none."""
        lots = self._lots.get(symbol)
        if not lots:
            raise LedgerError(f"no {symbol} is held")
        return sum((lot.qty for lot in lots), ZERO)

    def _touch(self, symbol: str) -> None:
        """Record that this event changed existing lots of ``symbol``."""
        self._changed[symbol] = self._rewritten[symbol] = self.version

    def _check_date(self, on: date) -> None:
        if not isinstance(on, date) or isinstance(on, datetime):
            raise LedgerError("dates must be datetime.date")
        if self._clock is not None and on < self._clock:
            raise LedgerError(f"{on} is before the last event, {self._clock}: dates go forward")

    def _close(
        self,
        symbol: str,
        key: str,
        on: date,
        chosen: list[tuple[Lot, Fraction]],
        net: Fraction,
        kind: Kind,
    ) -> list[Realization]:
        """Sell ``chosen`` shares of ``symbol`` for ``net`` in total and apply the wash rule.

        ``key`` is the symbol's identity group, looked up by the caller before
        the event was accepted.
        """
        q = sum((take for _, take in chosen), ZERO)
        # A worthless security counts as sold on the last day of the year.
        held_to = date(on.year, 12, 31) if kind is Kind.WORTHLESS else on
        self.proceeds_received += net
        out: list[Realization] = []
        for lot, take in chosen:
            basis = lot.basis * take / lot.qty
            adj = lot.wash_adj * take / lot.qty
            out.append(
                Realization(
                    id=self._new_id(),
                    symbol=symbol,
                    lot_id=lot.id,
                    origin=lot.origin,
                    qty=take,
                    proceeds=net * take / q,
                    basis=basis,
                    acquired=lot.acquired,
                    holding_start=lot.holding_start,
                    sold=on,
                    long_term=is_long_term(lot.holding_start, held_to),
                    kind=kind,
                )
            )
            lot.qty -= take
            lot.basis -= basis
            lot.wash_adj -= adj
        lots = self._lots[symbol]
        lots[:] = [lot for lot in lots if lot.qty > 0]
        self._touch(symbol)
        self._realizations.extend(out)

        if self._wash:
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
        return out

    def _liquidate(self, symbol: str, on: date, price: Num, kind: Kind) -> list[Realization]:
        """Close every lot of ``symbol`` at ``price`` per share."""
        p = frac(price)
        if p <= 0 and kind is not Kind.WORTHLESS:
            raise LedgerError("the cash paid per share must be positive")
        self._check_date(on)
        q = self._held(symbol)
        key = self._identical(symbol)
        self._accept(on)
        chosen = [(lot, lot.qty) for lot in self._lots[symbol]]
        return [copy.copy(r) for r in self._close(symbol, key, on, chosen, q * p, kind)]

    def _recover(
        self, lot: Lot, on: date, cash: Fraction, stock_value: Fraction, kind: Kind
    ) -> Realization | None:
        """Take ``cash`` received on ``lot`` out of its basis; return any gain recognized.

        ``stock_value`` is the value of stock received with the cash in a
        merger, zero for a plain distribution. The gain is what the lot is
        worth above its basis, but no more than the cash; the rest of the cash
        comes out of the basis. With no stock this is "cash above the basis".

        The part of the basis that is a wash-sale adjustment is used last: it
        is what the basis would be without it that is used first, so a ledger
        with the wash-sale rule and one without stay the deferred loss apart.
        """

        def gain_on(basis: Fraction) -> Fraction:
            return min(cash, max(stock_value + cash - basis, ZERO))

        gain = gain_on(lot.basis)
        plain = lot.basis - lot.wash_adj
        lot.basis += gain - cash
        lot.wash_adj = lot.basis - (plain + gain_on(plain) - cash)
        self.capital_returned += cash - gain
        if gain == 0:
            return None
        self.proceeds_received += gain
        return Realization(
            id=self._new_id(),
            symbol=lot.symbol,
            lot_id=lot.id,
            origin=lot.origin,
            qty=lot.qty,
            proceeds=gain,
            basis=ZERO,
            acquired=lot.acquired,
            holding_start=lot.holding_start,
            sold=on,
            long_term=is_long_term(lot.holding_start, on),
            kind=kind,
        )

    def _receive(self, symbol: str, key: str, lots: list[Lot]) -> None:
        """Add lots that arrive with their own purchase dates, keeping date order.

        ``key`` is the symbol's identity group, looked up before the event was accepted.
        """
        if not lots:
            return
        have = self._lots.get(symbol)
        if have:
            have.extend(lots)
            have.sort(key=lambda lot: lot.acquired)  # stable: lots already there go first
        else:
            self._lots[symbol] = lots
        members = self._group.setdefault(key, [])
        if symbol not in members:
            members.append(symbol)
        self._touch(symbol)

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
            lot.wash_eligible,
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
                if lot.wash_eligible and not lot.is_replacement and lot.origin != exclude_origin:
                    tail.append(lot)
            found.extend(reversed(tail))
        found.sort(key=lambda lot: lot.acquired)
        return found
