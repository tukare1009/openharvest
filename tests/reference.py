"""A deliberately naive tax model used to cross-check the real ledger.

It tracks every share as its own object and sells first-in, first-out. There
are no lots to split and no pro-rata arithmetic, so the bookkeeping mistakes a
lot-based engine can make are not possible here: every rule is stated for one
share. It is slow, handles whole shares only, and takes whole-number ratios
for splits, mergers and spin-offs. Each symbol is identical only to itself.

The rules are written from ``docs/tax-rules.md``, not from the ledger's code.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, timedelta
from fractions import Fraction

from openharvest import is_long_term

WINDOW = timedelta(days=30)
ZERO = Fraction(0)


@dataclass(eq=False)
class Share:
    symbol: str
    cost: Fraction
    acquired: date
    holding_start: date
    origin: int
    replacement: bool = False
    bought: bool = True  # false once it has been through a merger or came from a spin-off


@dataclass(eq=False)
class SoldShare:
    """One share sold, or a gain recognized on one share that stays open."""

    symbol: str
    gain: Fraction
    sold: date
    holding_start: date
    origin: int
    long_term: bool
    disallowed: Fraction = ZERO
    washed: bool = False


class ReferenceLedger:
    def __init__(self) -> None:
        self.shares: list[Share] = []  # every open share, oldest purchase first per symbol
        self.sold: list[SoldShare] = []
        self.cash = ZERO  # everything received less everything paid
        self.income = ZERO  # cash dividends
        self.returned = ZERO  # cash that came out of basis
        self._origin = 0

    def open(self, symbol: str) -> list[Share]:
        return [s for s in self.shares if s.symbol == symbol]

    def _waiting(self, symbol: str, on: date) -> list[SoldShare]:
        """Losses on ``symbol`` that a purchase on ``on`` would still disallow."""
        return [
            s
            for s in self.sold
            if s.symbol == symbol and s.gain < 0 and not s.washed and s.sold + WINDOW >= on
        ]

    def _wash(self, loss: SoldShare, share: Share) -> None:
        loss.washed = True
        loss.disallowed = -loss.gain
        share.cost += -loss.gain
        share.holding_start = share.acquired - (loss.sold - loss.holding_start)
        share.replacement = True

    def _arrive(self, symbol: str, arriving: list[Share]) -> None:
        """Shares that come with their own purchase dates join in date order."""
        for s in arriving:
            s.symbol = symbol
            s.bought = False
        self.shares.extend(arriving)
        self.shares.sort(key=lambda s: s.acquired)  # stable: shares already there go first

    # ------------------------------------------------------------------ trades

    def buy(self, symbol: str, on: date, qty: int, price: Fraction, fees: Fraction) -> None:
        self._origin += 1
        cost = price + fees / qty
        self.cash -= qty * price + fees
        new = [Share(symbol, cost, on, on, self._origin) for _ in range(qty)]
        for loss, share in zip(self._waiting(symbol, on), new, strict=False):
            self._wash(loss, share)
        self.shares.extend(new)

    def sell(
        self,
        symbol: str,
        on: date,
        qty: int,
        price: Fraction,
        fees: Fraction = ZERO,
        *,
        held_to: date | None = None,
    ) -> None:
        out = self.open(symbol)[:qty]
        gone = {id(s) for s in out}
        self.shares = [s for s in self.shares if id(s) not in gone]
        each = price - fees / qty
        self.cash += qty * price - fees
        records = [
            SoldShare(
                symbol,
                each - s.cost,
                on,
                s.holding_start,
                s.origin,
                is_long_term(s.holding_start, held_to or on),
            )
            for s in out
        ]
        self.sold.extend(records)
        for loss in records:
            if loss.gain >= 0:
                continue
            for share in self.open(symbol):
                if (
                    share.bought
                    and not share.replacement
                    and share.origin != loss.origin
                    and on - WINDOW <= share.acquired <= on
                ):
                    self._wash(loss, share)
                    break

    # -------------------------------------------------------- share restatements

    def split(self, symbol: str, on: date, ratio: int) -> None:
        """Also a stock dividend: ``ratio`` shares where there was one, same total cost."""
        restated: list[Share] = []
        for s in self.shares:
            if s.symbol != symbol:
                restated.append(s)
                continue
            restated.extend(replace(s, cost=s.cost / ratio) for _ in range(ratio))
        self.shares = restated
        waiting = {id(s) for s in self._waiting(symbol, on)}
        sold: list[SoldShare] = []
        for s in self.sold:
            if id(s) in waiting:
                sold.extend(
                    SoldShare(
                        symbol, s.gain / ratio, s.sold, s.holding_start, s.origin, s.long_term
                    )
                    for _ in range(ratio)
                )
            else:
                sold.append(s)
        self.sold = sold

    # ------------------------------------------------------- cash distributions

    def dividend(self, symbol: str, on: date, per_share: Fraction) -> None:
        """Income. The shares are untouched."""
        paid = len(self.open(symbol)) * per_share
        self.cash += paid
        self.income += paid

    def return_of_capital(self, symbol: str, on: date, per_share: Fraction) -> None:
        """Cash comes out of a share's cost; what the cost cannot absorb is a gain."""
        for s in self.open(symbol):
            self.cash += per_share
            if per_share <= s.cost:
                s.cost -= per_share
                self.returned += per_share
            else:
                gain = per_share - s.cost
                self.returned += s.cost
                s.cost = ZERO
                self.sold.append(
                    SoldShare(
                        symbol,
                        gain,
                        on,
                        s.holding_start,
                        s.origin,
                        is_long_term(s.holding_start, on),
                    )
                )

    # ---------------------------------------------------------- reorganizations

    def cash_merger(self, symbol: str, on: date, price: Fraction) -> None:
        """Every share is sold for the cash price. Also a delisting at a terminal value."""
        self.sell(symbol, on, len(self.open(symbol)), price)

    def worthless(self, symbol: str, on: date) -> None:
        """Sold for nothing; long- or short-term as if sold on 31 December."""
        self.sell(symbol, on, len(self.open(symbol)), ZERO, held_to=date(on.year, 12, 31))

    def stock_merger(
        self,
        symbol: str,
        on: date,
        into: str,
        ratio: int,
        cash: Fraction = ZERO,
        into_price: Fraction = ZERO,
    ) -> None:
        """Each share becomes ``ratio`` shares of ``into`` and may come with cash.

        With cash: a share worth more than it cost has a gain, recognized up
        to the cash; a share worth less recognizes nothing. The cost carried
        over is the old cost, less the cash, plus the gain recognized.
        """
        arriving: list[Share] = []
        for s in self.open(symbol):
            cost = s.cost
            if cash > 0:
                self.cash += cash
                worth = ratio * into_price + cash
                gain = min(worth - cost, cash) if worth > cost else ZERO
                self.returned += cash - gain
                cost = cost - cash + gain
                if gain > 0:
                    self.sold.append(
                        SoldShare(
                            symbol,
                            gain,
                            on,
                            s.holding_start,
                            s.origin,
                            is_long_term(s.holding_start, on),
                        )
                    )
            arriving.extend(
                Share(into, cost / ratio, s.acquired, s.holding_start, s.origin, s.replacement)
                for _ in range(ratio)
            )
        self.shares = [s for s in self.shares if s.symbol != symbol]
        self._arrive(into, arriving)

    def spin_off(self, symbol: str, on: date, child: str, ratio: int, part: Fraction) -> None:
        """Each share keeps ``1 - part`` of its cost and yields ``ratio`` child shares."""
        arriving: list[Share] = []
        for s in self.open(symbol):
            moved = s.cost * part
            s.cost -= moved
            arriving.extend(
                Share(child, moved / ratio, s.acquired, s.holding_start, s.origin, s.replacement)
                for _ in range(ratio)
            )
        self._arrive(child, arriving)

    def can_rename(self, new: str, on: date) -> bool:
        return not self.open(new) and not self._waiting(new, on)

    def rename(self, symbol: str, on: date, new: str) -> None:
        """The same security under a new name: everything about it follows."""
        for s in self.shares:
            if s.symbol == symbol:
                s.symbol = new
        for r in self.sold:
            if r.symbol == symbol:
                r.symbol = new
