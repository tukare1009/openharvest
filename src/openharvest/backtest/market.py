"""What a backtest reads: a market, an index and a risk forecast.

Three small protocols keep the engine away from where the numbers come from.
The synthetic market (``synth.py``) and the real price store (``real.py``)
both end up as a :class:`MarketPanel`; an ``index_membership`` table becomes a
:class:`TableIndex`; risk comes through the ``RiskSource`` seam unchanged.

Identity: a symbol at every seam is ``str(sid)``. The market's ``symbols`` is
the one list everything else is aligned to: the ledger, the lot book, the
index weights and the risk request are all built from it.

Conventions, all for the close of a trading day ``t``:

- ``close[t, i]`` is the raw price, NaN where the security did not trade.
- ``total_return[t, i]`` is what one dollar held at the previous usable close
  earned by the close of ``t``, with every distribution and exchange counted
  at its ex-date value. ``price_return[t, i]`` is the part of that still in
  the security (a split is no return; a dividend leaves the price lower; an
  exit leaves nothing, so it is -1).
- A corporate action takes effect on its ex-date before that day's close.
  :func:`resolve` is the one place an action row is read; the returns here
  and the engine's ledger calls both follow its steps.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Protocol

import numpy as np
import polars as pl

from ..interfaces import FactorRisk, Floats
from ..schemas import CORPORATE_ACTION, INDEX_MEMBERSHIP

# How a vendor row is marked when a "dividend" is too large to be one. The
# data package writes ``tiingo:suspect_distribution``; any source ending this
# way is refused.
SUSPECT_SUFFIX = "suspect_distribution"
STALE_SOURCE = "derived:stale_price"
# A close the data package does not stand behind (``tiingo:suspect_price``):
# never a mark and never a price to trade at.
SUSPECT_PRICE_SUFFIX = "suspect_price"
# A ``split`` row that is the vendor's price factor for value that left the
# company as something other than cash (a spin-off), not a share split:
# ``docs/data.md``. The close fell by the factor and no share count changed.
FACTOR_SUFFIX = "adjustment_factor"
# Distributions the data package checked against the filing. Large, and right.
CONFIRMED_SUFFIXES = ("distribution_confirmed", "confirmed_special")
# A price factor and a cash row on one day within this of each other are the
# same distribution stated twice.
SAME_DISTRIBUTION = 0.1

RESTATEMENTS = ("split", "stock_dividend")
DISTRIBUTIONS = ("cash_dividend", "return_of_capital")
EXITS = ("merger_cash", "merger_stock", "delisting", "worthless")


class BacktestError(RuntimeError):
    """A backtest cannot go on. The message says the day and what failed."""


@dataclass(frozen=True)
class PanelRules:
    """The choices made when action rows are turned into what happens to a holder.

    ``dividends_per``: a cash amount on the ex-date of a split is per share as
    quoted that day, that is per share **after** the split (``post_split``,
    what the price vendors report), or per share before it (``pre_split``).
    ``stale_days``: a security with no price for this many trading days and no
    exit row is closed at its last price. ``receipt_wait``: a spun-off company
    with no price and no stated price must trade within this many trading days
    to be booked at all. ``pair_band``: a split and a distribution on one day
    are reported when the two readings of the amount differ by more than this
    in the day's return. ``move_band``: bounds outside which a price move with
    no action row, or left after one, is reported.
    """

    dividends_per: str = "post_split"
    stale_days: int = 20
    receipt_wait: int = 10
    pair_band: float = 0.02
    move_band: tuple[float, float] = (0.6, 1.7)

    def __post_init__(self) -> None:
        if self.dividends_per not in ("post_split", "pre_split"):
            raise ValueError("dividends_per must be post_split or pre_split")
        if self.stale_days < 1 or self.receipt_wait < 0:
            raise ValueError("stale_days must be positive and receipt_wait not negative")

    def to_json(self) -> dict[str, Any]:
        return {
            "dividends_per": self.dividends_per,
            "stale_days": self.stale_days,
            "receipt_wait": self.receipt_wait,
            "pair_band": self.pair_band,
            "move_band": list(self.move_band),
        }

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> PanelRules:
        raw = dict(raw)
        if "move_band" in raw:
            raw["move_band"] = tuple(raw["move_band"])
        return cls(**raw)


@dataclass(frozen=True, slots=True)
class Step:
    """One corporate action as it will be applied: every choice already made.

    Built once, by :func:`resolve`. The market's returns are computed from the
    steps (:func:`holder_outcome`) and the engine applies the same steps through
    the ledger, so the two cannot read a row differently.

    ``do`` is what happens to a holder, in the order the steps are listed:

    - ``restate``: the share count is multiplied by ``ratio``.
    - ``neutralise``: the same, with a ratio chosen so that the day's return
      is zero (a flagged distribution; see :func:`resolve`).
    - ``income``, ``capital``: ``cash`` per share now held is received.
    - ``spin_off``: ``ratio`` shares of ``other`` per share, each worth ``value``.
    - ``cash_out``: every share becomes ``value`` in cash. ``worthless``: nothing.
    - ``exchange``: every share becomes ``ratio`` shares of ``other``, each
      worth ``value``, plus ``cash``.
    - ``skip``: nothing; ``notes`` says why.
    """

    id: int
    symbol: str
    kind: str  # the kind in the action table
    do: str
    ratio: float | None = None
    cash: float | None = None
    other: str | None = None
    basis_fraction: float | None = None
    value: float | None = None
    notes: tuple[str, ...] = ()  # counters raised when the step meets a holding
    source: str = ""


def holder_outcome(prev: float, close: float | None, steps: Sequence[Step]) -> tuple[float, float]:
    """Total and price return of one security-day for a holder of it.

    One share worth ``prev`` at the last close goes through ``steps`` in order
    and is valued at ``close`` (carried at ``prev`` if there is none today).
    """
    shares, cash, gone = 1.0, 0.0, False
    for s in steps:
        ratio = float(s.ratio) if s.ratio is not None else 1.0
        amount = float(s.cash) if s.cash is not None else 0.0
        value = float(s.value) if s.value is not None else 0.0
        if s.do in ("restate", "neutralise"):
            shares *= ratio
        elif s.do in ("income", "capital"):
            cash += shares * amount
        elif s.do == "spin_off":
            cash += shares * ratio * value
        elif s.do == "cash_out":
            cash += shares * value
            gone = True
        elif s.do == "worthless":
            gone = True
        elif s.do == "exchange":
            cash += shares * (ratio * value + amount)
            gone = True
        if gone:
            break
    if gone:
        return cash / prev - 1.0, -1.0
    stock = shares * close if close is not None else prev
    return (stock + cash) / prev - 1.0, stock / prev - 1.0


class MarketSource(Protocol):
    """Prices, returns, corporate actions and the trading calendar."""

    @property
    def dates(self) -> Sequence[date]: ...

    @property
    def symbols(self) -> tuple[str, ...]: ...

    @property
    def close(self) -> Floats:
        """Shape (days, stocks). Raw USD per share; NaN where there is no price."""
        ...

    @property
    def total_return(self) -> Floats:
        """Shape (days, stocks). Simple total return over the day; 0 where undefined."""
        ...

    @property
    def price_return(self) -> Floats:
        """Shape (days, stocks). The part of the total return left in the security."""
        ...

    @property
    def fingerprint(self) -> str:
        """A hash of everything above, for the run manifest."""
        ...

    def actions(self, day: int) -> Sequence[Step]:
        """Steps whose ex-date is day index ``day``, in the order to apply them."""
        ...

    def blocked(self, day: int) -> Sequence[int]:
        """Columns that may not be traded on ``day`` whatever their close says."""
        ...

    def suspect(self, day: int) -> Sequence[int]:
        """Columns whose stored close on ``day`` was suspect and is not in ``close``."""
        ...

    def group(self, symbol: str) -> str:
        """The "substantially identical" group of ``symbol`` (itself by default)."""
        ...


class IndexSource(Protocol):
    """Target weights by day, aligned to a market's symbols."""

    @property
    def name(self) -> str: ...

    @property
    def level(self) -> Floats:
        """Shape (days,). Total-return level; 1.0 until the index starts."""
        ...

    @property
    def fingerprint(self) -> str: ...

    def weights(self, day: int) -> Floats:
        """Weights at the close of ``day``; zero for non-members. Sums to one,
        or is all zero before the index starts."""
        ...

    def is_rebuild(self, day: int) -> bool: ...


def sids(symbols: Sequence[str]) -> list[int]:
    """The security ids behind ``symbols``; raises if one is not ``str(sid)``."""
    out = []
    for s in symbols:
        if not (s.isascii() and s.isdigit()) or str(int(s)) != s:
            raise ValueError(f"symbol {s!r} is not the string form of a security id")
        out.append(int(s))
    if len(set(out)) != len(out):
        raise ValueError("symbols must be unique")
    return out


def _hash(*parts: bytes) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(len(p).to_bytes(8, "little"))
        h.update(p)
    return h.hexdigest()[:16]


def _array_bytes(a: np.ndarray) -> bytes:
    return np.ascontiguousarray(a).tobytes()


COUNTS = (
    "suspect",
    "neutralised",
    "other_missing",
    "unpriced_receipt",
    "written_off",
    "stale_exits",
    "restatements_dropped_on_exit",
    "conflicting_exits",
    "ambiguous_pairs",
    "stated_price_not_used",
    "inconsistent",
    "suspect_prices",
    "factors_as_capital",
    "factors_restated",
    "distributions_stated_twice",
    "mergers_cashed_out",
)
# At most this many rows of each report are kept; the counts are complete.
REPORT_ROWS = 200


@dataclass(frozen=True)
class PanelStats:
    """What building a panel had to decide. Reported, never silent."""

    actions: int = 0
    outside_universe: int = 0  # the security is not one of the panel's symbols
    outside_calendar: int = 0  # ex-date before the first or after the last day
    moved_to_trading_day: int = 0  # ex-date was not a trading day; next one used
    suspect: int = 0  # flagged distributions; none is paid
    neutralised: int = 0  # of those, security-days whose return was set to zero
    other_missing: int = 0  # merger or spin-off into a security the panel lacks
    unpriced_receipt: int = 0  # security received had never had a price
    written_off: int = 0  # spin-offs not booked: the child never priced in time
    stale_exits: int = 0  # securities closed at their last price after going quiet
    restatements_dropped_on_exit: int = 0  # a split on the day the security exits
    conflicting_exits: int = 0  # a second exit row on one security-day
    ambiguous_pairs: int = 0  # split and distribution on one day, readings differ
    stated_price_not_used: int = 0  # ``other_price`` differs from the close used
    inconsistent: int = 0  # price moves the action table does not explain
    suspect_prices: int = 0  # closes marked suspect: not a mark, not tradable that day
    factors_as_capital: int = 0  # vendor price factors paid as a return of capital
    factors_restated: int = 0  # vendor price factors applied to the share count
    distributions_stated_twice: int = 0  # a factor and a cash row for one distribution
    mergers_cashed_out: int = 0  # stock mergers into a security with no price: cashed out

    def as_dict(self) -> dict[str, int]:
        return {k: int(getattr(self, k)) for k in self.__dataclass_fields__}


@dataclass(frozen=True)
class MarketPanel:
    """A dense (days, stocks) market with its corporate actions.

    The arrays may be memory-mapped; nothing here writes to them.
    """

    dates: tuple[date, ...]
    symbols: tuple[str, ...]
    close: Floats
    total_return: Floats
    price_return: Floats
    action_table: pl.DataFrame  # CORPORATE_ACTION rows inside the panel
    action_days: tuple[int, ...]  # day index of each row of ``action_table``
    stats: PanelStats
    fingerprint: str
    groups: dict[str, str] = field(default_factory=dict)  # symbol -> identity group
    rules: PanelRules = field(default_factory=PanelRules)
    steps: dict[int, tuple[Step, ...]] = field(default_factory=dict, repr=False)
    no_trade: dict[int, tuple[int, ...]] = field(default_factory=dict, repr=False)
    reports: dict[str, list[dict[str, Any]]] = field(default_factory=dict, repr=False)
    # day -> columns whose stored close that day was marked suspect. ``close``
    # is NaN there: the mark is carried and the security cannot be traded.
    suspect_days: dict[int, tuple[int, ...]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        shape = (len(self.dates), len(self.symbols))
        for a in (self.close, self.total_return, self.price_return):
            if a.shape != shape:
                raise ValueError(f"panel arrays must have shape {shape}")

    def actions(self, day: int) -> tuple[Step, ...]:
        return self.steps.get(day, ())

    def blocked(self, day: int) -> tuple[int, ...]:
        return self.no_trade.get(day, ())

    def suspect(self, day: int) -> tuple[int, ...]:
        return self.suspect_days.get(day, ())

    def group(self, symbol: str) -> str:
        return self.groups.get(symbol, symbol)


def previous_close(close: Floats) -> Floats:
    """The last usable close strictly before each day; NaN where there is none."""
    usable = np.isfinite(close) & (close > 0)
    days = np.arange(close.shape[0])[:, None]
    last = np.maximum.accumulate(np.where(usable, days, -1), axis=0)
    filled = np.where(last >= 0, np.take_along_axis(close, np.maximum(last, 0), axis=0), np.nan)
    out = np.full_like(close, np.nan)
    out[1:] = filled[:-1]
    return out


@dataclass
class Resolved:
    """What :func:`resolve` decided."""

    steps: dict[int, tuple[Step, ...]]
    seeds: dict[tuple[int, int], float]  # (day, column) -> value of a first receipt
    no_trade: dict[int, tuple[int, ...]]
    counts: dict[str, int]
    reports: dict[str, list[dict[str, Any]]]


def _multiplier(kind: str, ratio: Any, where: str) -> float:
    """A split or stock-dividend ratio, checked: it must be able to be a share multiplier."""
    ok = ratio is not None and bool(np.isfinite(ratio)) and 1e-4 <= ratio <= 1e4
    if ok and kind == "stock_dividend" and not 1.0 < ratio <= 3.0:
        ok = False
    if not ok:
        raise BacktestError(
            f"{where}: a {kind} ratio of {ratio!r} cannot be shares held after per share "
            "held before (2.0 for two-for-one, 1.05 for a 5% stock dividend)"
        )
    return float(ratio)


def _ordered(steps: Sequence[Step]) -> tuple[Step, ...]:
    """A day's steps in the order they are booked.

    1. A security that is exchanged for another (a stock merger, a change of
       id), all of its steps. Its holder has the shares received **before**
       the security received does anything that day, so they are restated
       with it and are paid what it pays; :func:`resolve` values them
       accordingly (the close, restated, plus the day's cash). A security
       exchanged into one that is itself exchanged that day goes first.
    2. Every other security's steps.
    3. A security that spins off another, from its spin-off on. A spun-off
       share is received **after** everything else that day: the child has
       already been restated and has already paid, and is worth its close.

    A security's own steps keep their order.
    """
    leaving = {s.symbol: s.other for s in steps if s.do == "exchange"}
    order: list[str] = []
    todo = list(leaving)
    while todo:
        # Not received by anything still waiting: nothing is left to hand it shares.
        ready = [x for x in todo if not any(leaving[y] == x for y in todo if y != x)]
        order += ready or todo
        todo = [x for x in todo if x not in order]
    early = [s for symbol in order for s in steps if s.symbol == symbol]
    late: set[str] = set()
    first: list[Step] = []
    last: list[Step] = []
    for s in steps:
        if s.symbol in leaving:
            continue
        if s.do == "spin_off":
            late.add(s.symbol)
        (last if s.symbol in late else first).append(s)
    return (*early, *first, *last)


def resolve(
    close: Floats,
    symbols: Sequence[str],
    dates: Sequence[date],
    days: Sequence[int],
    table: pl.DataFrame,
    rules: PanelRules,
) -> Resolved:
    """Turn action rows into steps: the one place where a row is read.

    For each security-day the steps are, in order:

    1. **Restatements** (split, stock dividend). Dropped, and counted, on a
       day the security also exits: an exit's cash is per share as last
       quoted, before any restatement. A ``split`` row whose source ends in
       ``adjustment_factor`` is not a split: it is the factor ``f`` by which
       the vendor's close fell when value left the company in a form the
       vendor does not report (a spin-off). No share count changed. With a
       last close ``p0`` and ``f > 1`` the holder is paid ``p0 * (1 - 1/f)``
       a share as a return of capital: the position is unchanged, its basis
       falls by the amount, and the day's return is the close plus the
       amount over ``p0``. (The shares of the new company are not in the
       store; cash that reduces basis is the nearest thing to receiving them
       tax-free and selling at no gain.) With ``f < 1`` or no last close the
       factor restates the position, counted. A cash row the same day
       within ``SAME_DISTRIBUTION`` of the amount is the same distribution
       stated a second time and is not paid, counted.
    2. **Distributions** (cash dividend, return of capital), each per share
       held after step 1: the amount on a split's ex-date is taken as per
       post-split share (``rules.dividends_per``; ``pre_split`` divides it by
       the split ratio). A pair whose two readings differ by more than
       ``rules.pair_band`` in the day's return is counted and reported.
    3. **Spin-offs.** The child is valued at its close that day; failing that
       at its last close; failing that at the row's ``other_price``; failing
       that at the parent's drop that day (last close, restated, less today's
       close and cash), provided it gets a price within ``rules.receipt_wait``
       trading days. A child with none of these is not booked at all and the
       parent's drop is a loss. A missing basis split is taken from the day's
       values.
    4. **The exit**, if any (cash merger, delisting, worthless, stock merger,
       change of id). A delisting worth nothing is a worthless security. A
       stock merger pays shares of the acquirer, received before the
       acquirer's own steps that day and so worth its close restated by its
       splits plus what it pays that day (failing a close: its last close,
       then ``other_price``). An acquirer the panel does not have, or one
       with no close on or after the day, cannot be held: the merger is a
       **cash-out** at ``ratio * other_price + cash``, or at the security's
       last close when no price is stated, counted and listed
       (``mergers_cashed_out``). That realizes a gain or loss the real deal
       may not have. A change of id into a security the panel lacks is
       cashed out the same way (``other_missing``).
    5. **A flagged distribution.** Never paid. If the security has a close
       today and one before, the day is neutralised: the holder's shares are
       restated by the ratio that makes the day's total return zero, as if the
       unexplained drop had been paid in stock, so value and basis carry
       across it and no loss appears that a sale could realize. The security
       may not be traded that day. The price itself is not changed, and from
       the next day returns are close to close again. Without both closes, or
       on an exit day, the amount is simply not paid.

    A security with no price for ``rules.stale_days`` trading days and no exit
    row in that time is closed at its last price on that day (a derived
    delisting, counted). The same holds for a security received in an exchange
    at a stated or carried price that then never trades.
    """
    n_days, n = close.shape
    index = {s: i for i, s in enumerate(symbols)}
    usable = np.isfinite(close) & (close > 0)
    prev = previous_close(close)
    counts = dict.fromkeys(COUNTS, 0)
    reports: dict[str, list[dict[str, Any]]] = {}
    seeds: dict[tuple[int, int], float] = {}
    blocked: dict[int, list[int]] = {}
    out: dict[int, list[Step]] = {}

    def report(name: str, **row: Any) -> None:
        counts[name] += 1
        rows = reports.setdefault(name, [])
        if len(rows) < REPORT_ROWS:
            rows.append(row)

    def receipt(day: int, j: int, stated: Any) -> tuple[float | None, list[str]]:
        """The value of a share of column ``j`` received on ``day``, if it has one."""
        if usable[day, j]:
            return float(close[day, j]), []
        if np.isfinite(prev[day, j]):
            return float(prev[day, j]), ["receipts_at_last_close"]
        if stated is not None and stated > 0:
            return float(stated), []
        return None, []

    def seed(day: int, j: int, value: float, stated: Any, notes: list[str]) -> None:
        if not usable[day, j] and not np.isfinite(prev[day, j]):
            counts["unpriced_receipt"] += 1
            notes.append("unpriced_receipts")
            seeds[(day, j)] = value
        if stated is not None and abs(float(stated) / value - 1.0) > 0.005:
            counts["stated_price_not_used"] += 1
            notes.append("stated_price_not_used")

    groups: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for day, r in zip(days, table.iter_rows(named=True), strict=True):
        groups.setdefault((day, index[str(r["sid"])]), []).append(r)
    exit_days: dict[int, list[int]] = {}

    def is_exit(r: dict[str, Any]) -> bool:
        return r["kind"] in EXITS or (r["kind"] == "ticker_change" and r["other_sid"] is not None)

    Plain = list[tuple[dict[str, Any], str, dict[str, Any]]]

    def own(
        rows: list[dict[str, Any]], p0: float | None, leaving: bool, day: int, i: int, count: bool
    ) -> tuple[Plain, float, float, list[dict[str, Any]]]:
        """A security-day's restatements and distributions: (row, do, values)
        in order, the share factor, the cash per share then held, and the
        flagged rows. ``count`` is false when another security's exchange
        only wants to know what a share received that day goes on to get."""
        on, symbol = dates[day], symbols[i]
        where = f"{on}, security {symbol}"
        base = {"date": on.isoformat(), "sid": int(symbol)}
        items: Plain = []
        factor, paid = 1.0, 0.0
        left: list[float] = []  # value that left by a price factor, not yet matched to cash
        for vendor_factor in (False, True):  # real restatements first
            for r in rows:
                if r["kind"] not in RESTATEMENTS:
                    continue
                if str(r["source"]).endswith(FACTOR_SUFFIX) != vendor_factor:
                    continue
                ratio = _multiplier(r["kind"], r["ratio"], where)
                if leaving:
                    if count:
                        counts["restatements_dropped_on_exit"] += 1
                    items.append((r, "skip", {"notes": ("restatements_dropped_on_exit",)}))
                elif vendor_factor and ratio > 1.0 and p0 is not None:
                    amount = p0 / factor * (1.0 - 1.0 / ratio)
                    if count:
                        report("factors_as_capital", **base, factor=ratio, cash=amount)
                    items.append((r, "capital", {"cash": amount, "notes": ("factors_as_capital",)}))
                    paid += amount
                    left.append(amount)
                else:
                    note = ("factors_restated",) if vendor_factor else ()
                    if count and vendor_factor:
                        report("factors_restated", **base, factor=ratio)
                    items.append((r, "restate", {"ratio": ratio, "notes": note}))
                    factor *= ratio
        flagged = []
        for r in rows:
            if r["kind"] == "ticker_change" and r["other_sid"] is None:
                items.append((r, "skip", {"notes": ("ticker_changes_ignored",)}))
            if r["kind"] not in DISTRIBUTIONS:
                continue
            if str(r["source"]).endswith(SUSPECT_SUFFIX):
                if count:
                    counts["suspect"] += 1
                flagged.append(r)
                continue
            cash = float(r["cash"])
            if rules.dividends_per == "pre_split":
                cash /= factor
            twin = next((a for a in left if abs(cash / a - 1.0) <= SAME_DISTRIBUTION), None)
            if twin is not None:
                left.remove(twin)
                if count:
                    report("distributions_stated_twice", **base, cash=cash, by_factor=twin)
                items.append((r, "skip", {"cash": cash, "notes": ("distributions_stated_twice",)}))
                continue
            do = "income" if r["kind"] == "cash_dividend" else "capital"
            items.append((r, do, {"cash": cash}))
            paid += cash
        return items, factor, paid, flagged

    def received(day: int, j: int, stated: Any) -> tuple[float | None, list[str]]:
        """What a share of column ``j`` received on ``day`` before ``j``'s own
        steps is worth: its close restated by the day's splits, plus the cash
        it pays that day."""
        value, notes = receipt(day, j, stated)
        if value is not None and usable[day, j] and (day, j) in groups:
            theirs = groups[(day, j)]
            last = float(prev[day, j]) if np.isfinite(prev[day, j]) else None
            _, factor, paid, _ = own(theirs, last, any(is_exit(r) for r in theirs), day, j, False)
            value = factor * (value + paid)
        return value, notes

    for (day, i), unsorted in sorted(groups.items()):
        rows = sorted(unsorted, key=lambda r: r["action_id"])
        symbol, on = symbols[i], dates[day]
        p0 = float(prev[day, i]) if np.isfinite(prev[day, i]) else None
        px = float(close[day, i]) if usable[day, i] else None
        steps: list[Step] = []

        def step(r: dict[str, Any], do: str, symbol: str = symbol, **values: Any) -> Step:
            return Step(r["action_id"], symbol, r["kind"], do, source=r["source"], **values)

        leaving = [r for r in rows if is_exit(r)]
        for r in leaving[1:]:
            report("conflicting_exits", date=on.isoformat(), sid=int(symbol), kind=r["kind"])
            steps.append(step(r, "skip", notes=("conflicting_exits",)))
        plain, factor, paid, flagged = own(rows, p0, bool(leaving), day, i, True)
        steps += [step(r, do, **values) for r, do, values in plain]
        pending: list[tuple[dict[str, Any], dict[str, Any]]] = []
        if factor != 1.0 and paid > 0 and p0 is not None:
            other_reading = paid * factor if rules.dividends_per == "pre_split" else paid / factor
            gap = abs(paid - other_reading) * factor / p0
            if gap > rules.pair_band:
                report(
                    "ambiguous_pairs",
                    date=on.isoformat(),
                    sid=int(symbol),
                    ratio=factor,
                    cash=paid,
                    return_gap=gap,
                )
        for r in flagged:
            base = {"date": on.isoformat(), "sid": int(symbol), "cash": float(r["cash"])}
            if leaving or p0 is None or px is None:
                # Nothing to neutralise against: the amount is simply not paid.
                note = ("suspect_distributions_refused",)
                steps.append(step(r, "skip", cash=float(r["cash"]), notes=note))
                reports.setdefault("suspect", []).append({**base, "treatment": "not paid"})
            else:
                pending.append((r, base))
        for r in rows:
            if r["kind"] != "spin_off":
                continue
            j = index.get(str(r["other_sid"]))
            ratio = float(r["ratio"])
            if j is None:
                counts["other_missing"] += 1
                steps.append(step(r, "skip", notes=("actions_other_missing",)))
                continue
            stated = r["other_price"]
            value, notes = receipt(day, j, stated)
            if value is None:
                drop = (p0 / factor - px - paid) if (p0 is not None and px is not None) else 0.0
                soon = bool(usable[day + 1 : day + 1 + rules.receipt_wait, j].any())
                if drop > 0 and soon:
                    value = drop / ratio
                    notes.append("spin_offs_valued_by_parent_drop")
            if value is None:
                counts["written_off"] += 1
                steps.append(step(r, "skip", notes=("spin_offs_written_off",)))
                continue
            seed(day, j, value, stated, notes)
            part = r["basis_fraction"]
            if part is None:
                parent = px if px is not None else (p0 / factor if p0 is not None else 0.0)
                worth = ratio * value
                part = worth / (worth + parent) if worth + parent > 0 else 0.0
                notes.append("spin_offs_allocated_by_value")
            steps.append(
                step(
                    r,
                    "spin_off",
                    ratio=ratio,
                    other=symbols[j],
                    value=value,
                    basis_fraction=float(part),
                    notes=tuple(notes),
                )
            )
            paid += ratio * value
        if leaving:
            r = leaving[0]
            kind = r["kind"]
            exit_days.setdefault(i, []).append(day)
            if kind in ("merger_cash", "delisting"):
                worth = float(r["cash"] or 0.0)
                steps.append(
                    step(r, "cash_out", value=worth) if worth > 0 else step(r, "worthless")
                )
            elif kind == "worthless":
                steps.append(step(r, "worthless"))
            else:
                ratio = float(r["ratio"]) if kind == "merger_stock" else 1.0
                cash = float(r["cash"] or 0.0)
                stated = r["other_price"]
                j = index.get(str(r["other_sid"]))
                gone = j is not None and not usable[day:, j].any()
                if j is None or (gone and kind == "merger_stock"):
                    worth = ratio * float(stated) + cash if stated is not None else (p0 or 0.0)
                    missing: tuple[str, ...] = ()
                    if j is None:
                        counts["other_missing"] += 1
                        missing += ("actions_other_missing",)
                    if kind == "merger_stock":
                        missing += ("mergers_cashed_out",)
                        report(
                            "mergers_cashed_out",
                            date=on.isoformat(),
                            sid=int(symbol),
                            other_sid=int(r["other_sid"]),
                            value=worth,
                            why="the acquirer is not in the panel"
                            if j is None
                            else "the acquirer has no price on or after the day",
                        )
                    into = str(r["other_sid"])  # for the record only: nothing is received
                    steps.append(
                        step(r, "cash_out", value=worth, notes=missing, other=into)
                        if worth > 0
                        else step(r, "worthless", notes=missing, other=into)
                    )
                else:
                    value, notes = received(day, j, stated)
                    if value is None and p0 is not None and p0 > cash:
                        value = (p0 - cash) / ratio
                        notes.append("receipts_valued_by_carry")
                    if value is None:
                        unpriced = ("unpriced_receipts",)
                        steps.append(
                            step(r, "cash_out", value=cash, notes=unpriced)
                            if cash > 0
                            else step(r, "worthless", notes=unpriced)
                        )
                    else:
                        seed(day, j, value, stated, notes)
                        steps.append(
                            step(
                                r,
                                "exchange",
                                ratio=ratio,
                                cash=cash,
                                other=symbols[j],
                                value=value,
                                notes=tuple(notes),
                            )
                        )
        for r, base in pending:
            neutral = None
            if (day, i) not in seeds and p0 is not None and px is not None:
                live = [s for s in steps if s.do != "skip"]
                total, price = holder_outcome(p0, px, live)
                stock = (1.0 + price) * p0
                rest = (1.0 + total) * p0 - stock
                if stock > 0 and p0 - rest > 0:
                    neutral = (p0 - rest) / stock
            if neutral is None:
                note = ("suspect_distributions_refused",)
                steps.append(step(r, "skip", cash=float(r["cash"]), notes=note))
                reports.setdefault("suspect", []).append({**base, "treatment": "not paid"})
            else:
                counts["neutralised"] += 1
                steps.append(step(r, "neutralise", ratio=neutral, cash=float(r["cash"])))
                blocked.setdefault(day, []).append(i)
                reports.setdefault("suspect", []).append(
                    {**base, "treatment": "day neutralised", "restated_by": neutral}
                )
        out[day] = [*out.get(day, []), *steps]

    # Securities that stop pricing with no exit row.
    wait = rules.stale_days
    stale_id = -1
    seeded: dict[int, list[tuple[int, float]]] = {}
    for (day, j), value in seeds.items():
        seeded.setdefault(j, []).append((day, value))
    for i in range(n):
        priced_days = np.flatnonzero(usable[:, i])
        if not len(priced_days) and i not in seeded:
            continue
        # Only the end of a priced stretch can go stale.
        ends = priced_days[np.append(np.diff(priced_days) > wait, True)[: len(priced_days)]]
        marks = sorted([(int(d), float(close[d, i])) for d in ends] + seeded.get(i, []))
        exits = exit_days.get(i, [])
        for day, value in marks:
            due = day + wait
            if due >= n_days or any(day <= e <= due for e in exits):
                continue
            if ((priced_days > day) & (priced_days <= due)).any():
                continue
            counts["stale_exits"] += 1
            out.setdefault(due, []).append(
                Step(
                    stale_id,
                    symbols[i],
                    "delisting",
                    "cash_out",
                    value=value,
                    notes=("stale_exits",),
                    source=STALE_SOURCE,
                )
            )
            stale_id -= 1
    return Resolved(
        steps={d: _ordered(s) for d, s in sorted(out.items()) if s},
        seeds=seeds,
        no_trade={d: tuple(sorted(c)) for d, c in sorted(blocked.items())},
        counts=counts,
        reports=reports,
    )


def returns_from(
    close: Floats, symbols: Sequence[str], resolved: Resolved
) -> tuple[Floats, Floats]:
    """Total and price returns implied by raw closes and the resolved steps.

    A security-day with steps is :func:`holder_outcome` of them; any other is
    close over last close. A security first received at a stated or implied
    value has that value as its "last close" until it trades.
    """
    index = {s: i for i, s in enumerate(symbols)}
    usable = np.isfinite(close) & (close > 0)
    ref = close
    if resolved.seeds:
        ref = np.array(close, dtype=np.float64)
        for (day, j), value in resolved.seeds.items():
            ref[day, j] = value
    prev = previous_close(ref)
    known = np.isfinite(prev)
    safe_prev = np.where(known, prev, 1.0)
    price_return = np.where(known & usable, close / safe_prev - 1.0, 0.0)
    total_return = price_return.copy()
    by_security: dict[tuple[int, int], list[Step]] = {}
    for day, steps in resolved.steps.items():
        for s in steps:
            if s.do != "skip":
                by_security.setdefault((day, index[s.symbol]), []).append(s)
    for (day, i), todo in by_security.items():
        if not known[day, i]:
            continue
        px = float(close[day, i]) if usable[day, i] else None
        total_return[day, i], price_return[day, i] = holder_outcome(float(prev[day, i]), px, todo)
    return total_return, price_return


def check_actions(
    close: Floats,
    symbols: Sequence[str],
    dates: Sequence[date],
    days: Sequence[int],
    table: pl.DataFrame,
    rules: PanelRules,
) -> list[dict[str, Any]]:
    """Closes against the action table, day by day, without the resolved steps.

    The engine's value check compares the ledger with returns that are built
    from the same action rows, so it cannot tell whether the rows agree with
    the prices. This does: on each security-day the close, restated by that
    day's split ratios, over the last close should lie inside
    ``rules.move_band`` (it is a price move, not an unrecorded split); a cash
    amount should not exceed a quarter of the last close unless it is flagged;
    a delisting or cash-merger value should lie inside the same band of the
    last close. A distribution the data package confirmed against the filing
    (``CONFIRMED_SUFFIXES``) explains its day and is not an exception. A
    suspect close is not in ``close`` at all (:func:`build_panel` removes
    it), so neither it nor the day after is judged against it. Every
    exception is returned.
    """
    lo, hi = rules.move_band
    index = {s: i for i, s in enumerate(symbols)}
    usable = np.isfinite(close) & (close > 0)
    prev = previous_close(close)
    factor = np.ones(close.shape)
    quiet = np.ones(close.shape, dtype=np.bool_)  # no row that explains a large move
    out: list[dict[str, Any]] = []
    for day, r in zip(days, table.iter_rows(named=True), strict=True):
        i = index[str(r["sid"])]
        kind, p0 = r["kind"], prev[day, i]
        base = {"date": dates[day].isoformat(), "sid": int(r["sid"]), "kind": kind}
        if kind in RESTATEMENTS and r["ratio"]:
            factor[day, i] *= float(r["ratio"])
        elif kind in DISTRIBUTIONS:
            flagged = str(r["source"]).endswith(SUSPECT_SUFFIX)
            confirmed = str(r["source"]).endswith(CONFIRMED_SUFFIXES)
            large = bool(np.isfinite(p0)) and float(r["cash"]) > 0.25 * p0
            if flagged or large or confirmed:
                quiet[day, i] = False
            if large and not flagged and not confirmed:
                out.append(
                    {
                        **base,
                        "what": "cash over a quarter of the last close",
                        "cash": float(r["cash"]),
                        "last_close": float(p0),
                    }
                )
        elif kind in ("merger_cash", "delisting") and r["cash"] and np.isfinite(p0):
            quiet[day, i] = False
            if not lo <= float(r["cash"]) / p0 <= hi:
                out.append(
                    {
                        **base,
                        "what": "exit value far from the last close",
                        "cash": float(r["cash"]),
                        "last_close": float(p0),
                    }
                )
        else:
            quiet[day, i] = False
    both = usable & np.isfinite(prev)
    move = np.where(both, close * factor / np.where(both, prev, 1.0), 1.0)
    odd = quiet & ((move < lo) | (move > hi))
    for day, i in zip(*np.nonzero(odd), strict=True):
        out.append(
            {
                "date": dates[int(day)].isoformat(),
                "sid": int(symbols[int(i)]),
                "kind": "split" if factor[day, i] != 1.0 else "none",
                "what": "price move the actions do not explain",
                "move": float(move[day, i]),
            }
        )
    return out


def build_panel(
    dates: Sequence[date],
    symbols: Sequence[str],
    close: Floats,
    actions: pl.DataFrame,
    *,
    groups: dict[str, str] | None = None,
    rules: PanelRules | None = None,
    suspect: np.ndarray | None = None,
) -> MarketPanel:
    """Check the inputs, place each action on a trading day and derive the returns.

    ``actions`` must meet the ``corporate_action`` contract. A row for a
    security outside ``symbols`` or dated outside the calendar is left out and
    counted. An ex-date that is not a trading day moves to the next one.

    ``suspect`` (days, stocks) marks closes the data package does not stand
    behind. Each is taken out of ``close``: the security keeps its last mark
    that day, cannot be traded, and the next day's return is measured from
    the last good close. They are counted and listed.
    """
    rules = rules or PanelRules()
    dates = tuple(dates)
    symbols = tuple(symbols)
    ids = sids(symbols)
    if list(dates) != sorted(set(dates)):
        raise ValueError("dates must be strictly increasing")
    close = np.asarray(close, dtype=np.float64)
    if close.shape != (len(dates), len(symbols)):
        raise ValueError("close must have shape (days, stocks)")
    suspect_days: dict[int, tuple[int, ...]] = {}
    suspect_rows: list[dict[str, Any]] = []
    if suspect is not None and suspect.any():
        if suspect.shape != close.shape:
            raise ValueError("suspect must have the shape of close")
        marked = suspect & np.isfinite(close)
        for day in np.flatnonzero(marked.any(axis=1)).tolist():
            cols = np.flatnonzero(marked[day])
            suspect_days[day] = tuple(int(c) for c in cols)
            suspect_rows += [
                {"date": dates[day].isoformat(), "sid": ids[c], "close": float(close[day, c])}
                for c in cols.tolist()
            ]
        close = np.where(marked, np.nan, close)
    table = CORPORATE_ACTION.validate(actions)
    n_all = len(table)
    table = table.filter(pl.col("sid").is_in(ids))
    outside_universe = n_all - len(table)
    ordinals = np.array([d.toordinal() for d in dates], dtype=np.int64)
    ex = np.array([d.toordinal() for d in table["ex_date"].to_list()], dtype=np.int64)
    at = np.searchsorted(ordinals, ex, side="left")
    inside = (at < len(dates)) & (ex >= ordinals[0]) if len(dates) else np.zeros(0, dtype=bool)
    moved = int((ordinals[at[inside]] != ex[inside]).sum()) if inside.any() else 0
    table = table.filter(pl.Series(inside))
    days = tuple(int(d) for d in at[inside])
    # Applied by day, so keep the table in that order.
    order = np.argsort(np.array(days, dtype=np.int64), kind="stable")
    table = table[order.tolist()] if len(order) else table
    days = tuple(days[int(k)] for k in order)
    return assemble(
        dates,
        symbols,
        close,
        table,
        days,
        groups or {},
        rules,
        outside_universe,
        int((~inside).sum()),
        moved,
        suspect_days,
        suspect_rows,
    )


def assemble(
    dates: tuple[date, ...],
    symbols: tuple[str, ...],
    close: Floats,
    table: pl.DataFrame,
    days: tuple[int, ...],
    groups: dict[str, str],
    rules: PanelRules,
    outside_universe: int = 0,
    outside_calendar: int = 0,
    moved: int = 0,
    suspect_days: dict[int, tuple[int, ...]] | None = None,
    suspect_rows: Sequence[dict[str, Any]] = (),
) -> MarketPanel:
    """A panel from closes and placed action rows: resolve, derive, check, hash."""
    resolved = resolve(close, symbols, dates, days, table, rules)
    resolved.counts["suspect_prices"] = len(suspect_rows)
    if suspect_rows:
        resolved.reports["suspect_prices"] = list(suspect_rows)[:REPORT_ROWS]
    total, price = returns_from(close, symbols, resolved)
    odd = check_actions(close, symbols, dates, days, table, rules)
    resolved.counts["inconsistent"] = len(odd)
    if odd:
        resolved.reports["inconsistent"] = odd[:REPORT_ROWS]
    stats = PanelStats(
        actions=len(table),
        outside_universe=outside_universe,
        outside_calendar=outside_calendar,
        moved_to_trading_day=moved,
        **resolved.counts,
    )
    return MarketPanel(
        dates=dates,
        symbols=symbols,
        close=close,
        total_return=total,
        price_return=price,
        action_table=table,
        action_days=days,
        stats=stats,
        fingerprint=panel_fingerprint(dates, symbols, close, table, groups, rules),
        groups=dict(groups),
        rules=rules,
        steps=resolved.steps,
        no_trade=resolved.no_trade,
        reports=resolved.reports,
        suspect_days=dict(suspect_days or {}),
    )


def panel_fingerprint(
    dates: Sequence[date],
    symbols: Sequence[str],
    close: Floats,
    table: pl.DataFrame,
    groups: dict[str, str],
    rules: PanelRules,
) -> str:
    """A hash of everything a panel is built from."""
    return _hash(
        ",".join(d.isoformat() for d in dates).encode(),
        ",".join(symbols).encode(),
        _array_bytes(close),
        table.write_csv().encode(),
        repr(sorted(groups.items())).encode(),
        json.dumps(rules.to_json(), sort_keys=True).encode(),
    )


@dataclass(frozen=True)
class TableIndex:
    """An index defined by an ``index_membership`` table, carried day by day.

    On a rebuild's effective day the index moves to the table's weights **at
    that day's close**: the day's own return is earned on the old members. A
    row dated ``t`` may hold what became public by the close of ``t``, so this
    is the first moment an investor could act on it, and a portfolio that
    trades at the same close can follow it exactly.

    Between rebuilds the weights drift with ``price_return``: a member that
    exits drops out, and everything the index receives (dividends, exit
    proceeds, spun-off shares) is put back across the members in proportion.
    The level compounds ``weights @ total_return``.
    """

    name: str
    all_weights: Floats  # shape (days, stocks)
    level: Floats  # shape (days,)
    rebuild_days: frozenset[int]
    fingerprint: str
    dropped: int = 0  # members left out at a rebuild: not in the market, or no price

    def weights(self, day: int) -> Floats:
        out: Floats = self.all_weights[day]
        return out

    def is_rebuild(self, day: int) -> bool:
        return day in self.rebuild_days


def build_index(
    market: MarketSource, membership: pl.DataFrame, name: str | None = None
) -> TableIndex:
    """Carry an ``index_membership`` table through ``market``'s calendar."""
    table = INDEX_MEMBERSHIP.validate(membership)
    names = table["index"].unique().to_list()
    if name is None:
        if len(names) != 1:
            raise ValueError(f"the membership table holds several indexes: {sorted(names)}")
        name = names[0]
    table = table.filter(pl.col("index") == name)
    if table.is_empty():
        raise ValueError(f"no index named {name!r} in the membership table")
    dates = list(market.dates)
    n_days, n = len(dates), len(market.symbols)
    column = {int(s): i for i, s in enumerate(market.symbols)}
    ordinals = np.array([d.toordinal() for d in dates], dtype=np.int64)
    close = market.close
    rebuilds: dict[int, Floats] = {}
    dropped = 0
    for (effective,), rows in table.group_by(["effective"], maintain_order=True):
        day = int(np.searchsorted(ordinals, effective.toordinal(), side="left"))
        if day >= n_days:
            continue
        w = np.zeros(n)
        for sid, weight in zip(rows["sid"].to_list(), rows["weight"].to_list(), strict=True):
            i = column.get(sid)
            if i is None or not (np.isfinite(close[day, i]) and close[day, i] > 0):
                dropped += 1
                continue
            w[i] = weight
        if w.sum() <= 0:
            raise ValueError(f"index {name}: no member of the {effective} rebuild is priced")
        # Two rebuilds landing on one trading day: the later one stands.
        rebuilds[day] = w / w.sum()

    total, price = market.total_return, market.price_return
    weights = np.zeros((n_days, n))
    level = np.ones(n_days)
    w = np.zeros(n)
    live = False
    for t in range(n_days):
        if t and live:
            level[t] = level[t - 1] * (1.0 + float(w @ total[t]))
            if not level[t] > 0:
                # Every member went to nothing at once. There is no return to
                # measure against after that, so say so instead of dividing by zero.
                raise BacktestError(
                    f"index {name}: worth nothing on {market.dates[t]}; "
                    "every member was written off that day"
                )
            w = w * (1.0 + price[t])
            left = float(w.sum())
            if left > 0:
                w = w / left
            else:
                live = False
        elif t:
            level[t] = level[t - 1]
        if t in rebuilds:
            w, live = rebuilds[t], True
        weights[t] = w
    fingerprint = _hash(
        name.encode(),
        market.fingerprint.encode(),
        table.write_csv().encode(),
    )
    return TableIndex(
        name=name,
        all_weights=weights,
        level=level,
        rebuild_days=frozenset(rebuilds),
        fingerprint=fingerprint,
        dropped=dropped,
    )


# --------------------------------------------------------------------------- risk


@dataclass(frozen=True)
class StaticRisk:
    """A ``RiskSource`` with one factor structure for every day, held as arrays.

    The synthetic market's true covariance has this form. The arrays may be
    memory-mapped.
    """

    dates: tuple[date, ...]
    symbols: tuple[str, ...]
    factors: tuple[str, ...]
    exposures: Floats
    factor_cov: Floats
    specific_var: Floats

    def risk(self, day: int) -> FactorRisk:
        return FactorRisk(
            as_of=self.dates[day],
            symbols=self.symbols,
            factors=self.factors,
            exposures=np.asarray(self.exposures),
            factor_cov=np.asarray(self.factor_cov),
            specific_var=np.asarray(self.specific_var),
        )

    @property
    def fingerprint(self) -> str:
        return _hash(
            ",".join(self.symbols).encode(),
            ",".join(self.factors).encode(),
            _array_bytes(self.exposures),
            _array_bytes(self.factor_cov),
            _array_bytes(self.specific_var),
        )


# The specific variance given to a stock the risk source does not cover: this
# quantile of the covered stocks' specific variances.
UNCOVERED_QUANTILE = 0.95


def align_risk(risk: FactorRisk, symbols: tuple[str, ...]) -> tuple[FactorRisk, int]:
    """``risk`` for exactly ``symbols``, in that order, and how many were not covered.

    A stock the forecast does not cover is treated as an average stock with a
    high stock-only risk: the mean factor exposures of the covered stocks asked
    for and the ``UNCOVERED_QUANTILE`` of their specific variances. It stays in
    the problem (it may be held, and the ledger's book must be whole), and the
    caller counts it. If nothing asked for is covered there is no forecast to
    lean on and ``BacktestError`` is raised.
    """
    if risk.symbols == symbols:
        return risk, 0
    row = {s: i for i, s in enumerate(risk.symbols)}
    take = np.array([row.get(s, -1) for s in symbols], dtype=np.int64)
    covered = take >= 0
    missing = int((~covered).sum())
    if symbols and not covered.any():
        raise BacktestError("the risk source covers none of the securities asked for")
    k = risk.exposures.shape[1]
    exposures = np.zeros((len(symbols), k))
    specific = np.zeros(len(symbols))
    exposures[covered] = risk.exposures[take[covered]]
    specific[covered] = risk.specific_var[take[covered]]
    if missing:
        exposures[~covered] = exposures[covered].mean(axis=0)
        specific[~covered] = float(np.quantile(specific[covered], UNCOVERED_QUANTILE))
    return (
        FactorRisk(
            as_of=risk.as_of,
            symbols=symbols,
            factors=risk.factors,
            exposures=exposures,
            factor_cov=risk.factor_cov,
            specific_var=specific,
        ),
        missing,
    )
