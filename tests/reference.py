"""A deliberately naive wash-sale model used to cross-check the real ledger.

It tracks every share as its own object and sells first-in, first-out. There
are no lots to split and no pro-rata arithmetic, so the bookkeeping mistakes a
lot-based engine can make are not possible here. It is slow and only handles
whole shares and whole-number splits.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from fractions import Fraction

from openharvest import is_long_term

WINDOW = timedelta(days=30)


@dataclass(eq=False)
class Share:
    cost: Fraction
    acquired: date
    holding_start: date
    origin: int
    replacement: bool = False


@dataclass(eq=False)
class SoldShare:
    gain: Fraction
    sold: date
    holding_start: date
    origin: int
    long_term: bool
    disallowed: Fraction = Fraction(0)
    washed: bool = False


class ReferenceLedger:
    def __init__(self) -> None:
        self.open: list[Share] = []
        self.sold: list[SoldShare] = []
        self._origin = 0

    def _wash(self, loss: SoldShare, share: Share) -> None:
        loss.washed = True
        loss.disallowed = -loss.gain
        share.cost += -loss.gain
        share.holding_start = share.acquired - (loss.sold - loss.holding_start)
        share.replacement = True

    def buy(self, on: date, qty: int, price: Fraction, fees: Fraction) -> None:
        self._origin += 1
        cost = price + fees / qty
        new = [Share(cost, on, on, self._origin) for _ in range(qty)]
        waiting = [s for s in self.sold if s.gain < 0 and not s.washed and s.sold + WINDOW >= on]
        for loss, share in zip(waiting, new, strict=False):
            self._wash(loss, share)
        self.open.extend(new)

    def sell(self, on: date, qty: int, price: Fraction, fees: Fraction) -> None:
        out, self.open = self.open[:qty], self.open[qty:]
        each = price - fees / qty
        records = [
            SoldShare(
                each - s.cost, on, s.holding_start, s.origin, is_long_term(s.holding_start, on)
            )
            for s in out
        ]
        self.sold.extend(records)
        for loss in records:
            if loss.gain >= 0:
                continue
            for share in self.open:
                if (
                    not share.replacement
                    and share.origin != loss.origin
                    and on - WINDOW <= share.acquired <= on
                ):
                    self._wash(loss, share)
                    break

    def split(self, on: date, ratio: int) -> None:
        self.open = [
            Share(s.cost / ratio, s.acquired, s.holding_start, s.origin, s.replacement)
            for s in self.open
            for _ in range(ratio)
        ]
        restated: list[SoldShare] = []
        for s in self.sold:
            if s.gain < 0 and not s.washed and s.sold + WINDOW >= on:
                restated.extend(
                    SoldShare(s.gain / ratio, s.sold, s.holding_start, s.origin, s.long_term)
                    for _ in range(ratio)
                )
            else:
                restated.append(s)
        self.sold = restated
