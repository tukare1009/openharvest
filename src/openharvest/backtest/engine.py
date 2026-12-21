"""The backtest loop: one account, one strategy, day by day.

The ledger is the book of record. The engine applies corporate actions and
trades through it, asks it what is held, and keeps only a record of the flows
it sent, which is what the conservation checks compare the ledger with.

A simulated day, in order (``docs/backtest.md`` has the reasons):

1. Corporate actions with this ex-date, through the ledger.
2. Marks: each security at today's close, or its last close if it has none.
3. The value check: yesterday's holdings at the market's total returns must
   give today's value.
4. Scheduled cash flows, then the tax settlement if one is due.
5. On a decision day: lot book, risk forecast and target for the securities
   that are members or held; the strategy proposes; the trades are booked.
6. Exact checks of cash, shares and basis against the ledger; the day's row.
"""

from __future__ import annotations

import hashlib
import pickle
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from .._num import ZERO, frac
from ..data.atomic import write_bytes
from ..interfaces import Floats, LotBook, Optimizer, RiskSource, SolveStatus, TradeList
from ..ledger import Ledger, LedgerError
from ..lotbook import SHARE_GRID, WHOLE_LOT_TOLERANCE, apply_trades, export_lots
from ..schemas import DIVIDEND_INCOME, LOT_SNAPSHOT, REALIZATION, TRADE
from ..tax import summarize
from .market import (
    BacktestError,
    IndexSource,
    MarketSource,
    Step,
    align_risk,
    sids,
)
from .spec import RunConfig, TaxConfig
from .tables import DAILY, TAX_YEAR
from .taxes import Mirror, YearTax, chain, liquidation

_GRID = 10**SHARE_GRID
CHECKPOINT_VERSION = 3
# A checkpoint file is this, the SHA-256 of the rest, then the rest.
CHECKPOINT_MAGIC = b"openharvest-checkpoint-3\n"
_OTHER_VERSION = re.compile(rb"openharvest-checkpoint-\d+\n")

COUNTERS = (
    "actions_applied",
    "actions_not_held",  # an action on a security the account does not hold: nothing to do
    "suspect_distributions_refused",  # a flagged distribution on a held security, not paid
    "suspect_distributions_neutralised",  # of those, days restated so that no loss appears
    "restatements_dropped_on_exit",  # a split on the day the held security exits
    "conflicting_exits",  # a second exit row for a held security on one day
    "spin_offs_valued_by_parent_drop",  # child had no price; valued at the parent's drop
    "spin_offs_written_off",  # child never priced in time; not booked
    "receipts_at_last_close",  # security received had no close that day; last one used
    "receipts_valued_by_carry",  # acquirer never priced; valued to carry the holding
    "stated_price_not_used",  # the row's other_price differs from the close used
    "stale_exits",  # held security closed at its last price after it stopped pricing
    "id_changes_as_exchange",  # change of id into an id in use, booked as an exchange
    "blocked_names",  # securities kept out of a decision on a neutralised day
    "factors_as_capital",  # a vendor price factor paid to a holder as a return of capital
    "factors_restated",  # a vendor price factor applied to a held position's share count
    "distributions_stated_twice",  # a cash row not paid: a price factor already covers it
    "mergers_cashed_out",  # a held stock merger into a security with no price, cashed out
    "suspect_price_days",  # a held security or index member whose close that day is suspect
    "low_price_names",  # names kept out of a decision: not held, close under min_open_price
    "risk_first_day",  # decisions on the first day, served that day's own forecast
    "risk_rows_filled",  # forecast rows the risk store had to make up, by cause:
    "risk_rows_filled_not_yet_priced",  # the security's first close is after the forecast day
    "risk_rows_filled_after_last_price",  # its last close is before the forecast day
    "risk_rows_filled_never_priced",  # it has no close in the panel at all
    "risk_rows_filled_while_priced",  # it has closes on both sides: the model lacks it
    "orders_replaced",  # a pending trade list overtaken by a newer decision
    "orders_unfilled",  # a trade list still pending when the run ended
    "order_lines_dropped",  # lines of a delayed trade list that could not be booked
    "orders_scaled_down",  # delayed lists whose purchases no longer fitted the cash
    "ticker_changes_ignored",  # a ticker change that keeps the security id
    "actions_other_missing",  # merger or spin-off into a security the market does not carry
    "spin_offs_allocated_by_value",  # no basis fraction given; split by the day's prices
    "unpriced_receipts",  # a security received with no price that day
    "first_marks",  # a held security got its first usable price
    "stale_marks",  # security-days held with no close that day, marked at the last one
    "unmarked",  # security-days held with no price ever seen, valued at zero
    "decisions",
    "decisions_forced",  # an unscheduled decision because cash was negative
    "decisions_skipped",  # a decision day with no target or no usable price
    "missing_price_names",  # securities left out of a decision for want of a price
    "uncovered_names",  # securities the risk source did not cover at a decision
    "held_outside_index",  # securities held at a decision with no target weight
    "negative_cash_days",  # days that ended with cash below zero
    "tax_years_settled_early",  # a year settled while a wash-sale window was still open
)


def _exact(x: float | None, what: str) -> Fraction:
    """A number from an action row as an exact value; the row must have it."""
    if x is None:
        raise BacktestError(f"a corporate action is missing its {what}")
    return frac(float(x))


class ConservationError(BacktestError):
    """The engine's record of its flows and the ledger disagree."""


@dataclass(frozen=True)
class _Groups:
    """A picklable identity mapping for the ledger."""

    of: dict[str, str]

    def __call__(self, symbol: str) -> str:
        return self.of.get(symbol, symbol)


@dataclass
class _Order:
    """A trade list waiting for its fill day (``RunConfig.fill_lag``)."""

    day: int  # the decision day
    symbols: tuple[str, ...]
    lot_id: np.ndarray
    lot_shares: Floats  # shares of each lot at the decision
    sells: Floats  # per lot
    buys: Floats  # per symbol
    blocked: np.ndarray  # purchases the ledger called wash sales at the decision
    status: SolveStatus
    reason: str
    predicted_te: float
    predicted_tax: float


@dataclass
class State:
    """Everything a run has to carry from one day to the next. It pickles."""

    ledger: Ledger
    cash: Fraction
    day: int  # the next day to simulate
    mark: Floats  # last usable close per security; NaN before the first
    seen: np.ndarray  # a usable close has been seen, in the run or before it
    holding: Floats  # value of each position at the last close simulated
    held_before: Floats  # shares of each position then
    cash_before: float
    value_before: float
    flows_in: Fraction = ZERO  # scheduled flows so far, net
    taxes_paid: Fraction = ZERO  # settled from the account
    taxes_outside: Fraction = ZERO  # settled, but not from the account
    cost_paid: Fraction = ZERO  # what the engine's purchases cost, fees included
    capital_returned: Fraction = ZERO  # distributions that reduced basis
    proceeds: Fraction = ZERO  # what sales, exits and recognized cash brought in
    booked_sid: dict[int, int] = field(default_factory=dict)  # realization -> sid then
    income_sid: dict[int, int] = field(default_factory=dict)  # dividend -> sid then
    flagged: list[tuple[Any, ...]] = field(default_factory=list)  # suspect rows met
    cashed_out: list[tuple[Any, ...]] = field(default_factory=list)  # mergers cashed out
    suspect_prices: list[tuple[Any, ...]] = field(default_factory=list)  # suspect closes met
    factors_restated: list[tuple[Any, ...]] = field(default_factory=list)  # f < 1 rows applied
    early_years: set[int] = field(default_factory=set)  # settled inside a wash window
    pending: _Order | None = None
    expect: dict[str, Fraction] = field(default_factory=dict)  # shares the flows imply
    mirror: Mirror = field(default_factory=lambda: Mirror(30))
    dividends: dict[int, Fraction] = field(default_factory=dict)  # by year
    carry_short: Fraction = ZERO
    carry_long: Fraction = ZERO
    next_tax_year: int = 0  # first year not yet settled
    tax_years: list[YearTax] = field(default_factory=list)
    daily: list[tuple[Any, ...]] = field(default_factory=list)
    trades: list[tuple[Any, ...]] = field(default_factory=list)
    snapshots: list[tuple[Any, ...]] = field(default_factory=list)
    counters: dict[str, int] = field(default_factory=lambda: dict.fromkeys(COUNTERS, 0))
    statuses: dict[str, int] = field(default_factory=dict)
    reasons: dict[str, int] = field(default_factory=dict)
    seconds: dict[str, float] = field(default_factory=dict)
    resumed_at: list[int] = field(default_factory=list)  # days a checkpoint was picked up


@dataclass(frozen=True)
class _Plan:
    """A trade list as the ledger will book it, worked out before it does."""

    picks: dict[int, list[tuple[int, Fraction]]]  # stock position -> (lot id, shares)
    buys: dict[int, Fraction]
    price: dict[int, Fraction]
    change: Fraction  # cash in less cash out
    cost: Fraction  # what the purchases cost, fees included
    fees: Fraction
    traded: Fraction  # value bought plus value sold


def plan_trades(book: LotBook, trades: TradeList, prices: Floats, rate: Fraction) -> _Plan:
    """Round ``trades`` the way the booking does, in exact numbers.

    This restates the share-grid rule of ``lotbook.apply_trades`` on purpose:
    the engine derives what it expects independently, books through the
    ledger, and compares.
    """
    picks: dict[int, list[tuple[int, Fraction]]] = {}
    for i in np.flatnonzero(trades.sells > 0):
        j = int(i)
        whole = trades.sells[j] >= book.shares[j] * (1 - WHOLE_LOT_TOLERANCE)
        qty = (
            book.exact_shares[j]
            if whole
            else Fraction(int(frac(float(trades.sells[j])) * _GRID // 1), _GRID)
        )
        if qty > 0:
            picks.setdefault(int(book.stock[j]), []).append((int(book.lot_id[j]), qty))
    buys = {
        int(k): Fraction(int(frac(float(trades.buys[k])) * _GRID // 1), _GRID)
        for k in np.flatnonzero(trades.buys > 0)
    }
    buys = {k: q for k, q in buys.items() if q > 0}
    price = {k: frac(float(prices[k])) for k in sorted(picks.keys() | buys.keys())}
    sold = sum((q * price[k] for k, chosen in picks.items() for _, q in chosen), ZERO)
    bought = sum((q * price[k] for k, q in buys.items()), ZERO)
    return _Plan(
        picks=picks,
        buys=buys,
        price=price,
        change=sold * (1 - rate) - bought * (1 + rate),
        cost=bought * (1 + rate),
        fees=(sold + bought) * rate,
        traded=sold + bought,
    )


def run_days(market: MarketSource, cfg: RunConfig) -> tuple[int, int]:
    """First and last day index of the run, inclusive."""
    dates = market.dates
    ordinals = np.array([d.toordinal() for d in dates], dtype=np.int64)
    first = 0 if cfg.start is None else int(np.searchsorted(ordinals, cfg.start.toordinal()))
    last = (
        len(dates) - 1
        if cfg.end is None
        else int(np.searchsorted(ordinals, cfg.end.toordinal(), side="right")) - 1
    )
    if not 0 <= first <= last < len(dates):
        raise ValueError(
            f"the run's days ({cfg.start} to {cfg.end}) are not inside the market's "
            f"({dates[0]} to {dates[-1]})"
        )
    return first, last


def _period(d: date, every: str) -> tuple[int, int]:
    if every == "month":
        return d.year, d.month
    if every == "quarter":
        return d.year, (d.month - 1) // 3
    return d.year, 0


def flow_schedule(market: MarketSource, cfg: RunConfig) -> dict[int, Fraction]:
    """Scheduled cash by day index. A flow dated on a closed day moves to the next open one."""
    dates = market.dates
    first, last = run_days(market, cfg)
    ordinals = np.array([d.toordinal() for d in dates], dtype=np.int64)
    out: dict[int, Fraction] = {}
    for f in cfg.flows:
        day = int(np.searchsorted(ordinals, f.on.toordinal()))
        if not first <= day <= last:
            raise ValueError(f"the cash flow on {f.on} is outside the run")
        out[day] = out.get(day, ZERO) + f.amount
    for r in cfg.recurring:
        for day in range(first + 1, last + 1):
            d = dates[day]
            if _period(d, r.every) == _period(dates[day - 1], r.every):
                continue
            if (r.first and d < r.first) or (r.last and d > r.last):
                continue
            out[day] = out.get(day, ZERO) + r.amount
    return {day: amount for day, amount in out.items() if amount != 0}


def decision_days(
    market: MarketSource, index: IndexSource, cfg: RunConfig, flows: dict[int, Fraction]
) -> set[int]:
    dates = market.dates
    first, last = run_days(market, cfg)
    days = {first}
    for day in range(first, last + 1):
        if isinstance(cfg.decide, int):
            hit = (day - first) % cfg.decide == 0
        elif cfg.decide == "daily" or day + 1 >= len(dates):
            hit = True
        elif cfg.decide == "weekly":
            hit = dates[day + 1].isocalendar()[:2] != dates[day].isocalendar()[:2]
        else:
            hit = (dates[day + 1].year, dates[day + 1].month) != (dates[day].year, dates[day].month)
        if hit or (cfg.decide_on_rebuild and index.is_rebuild(day)):
            days.add(day)
    if cfg.decide_on_flow:
        days |= set(flows)
    return days


def tax_days(market: MarketSource, cfg: RunConfig, tax: TaxConfig) -> dict[int, int]:
    """Day index on which each calendar year's tax is settled, for years settled in the run."""
    dates = market.dates
    first, last = run_days(market, cfg)
    ordinals = np.array([d.toordinal() for d in dates], dtype=np.int64)
    out: dict[int, int] = {}
    for year in range(dates[first].year, dates[last].year):
        due = date(year + 1, tax.pay_month, tax.pay_day)
        day = int(np.searchsorted(ordinals, due.toordinal()))
        if first < day <= last:
            out[day] = year
    return out


@dataclass(frozen=True)
class Result:
    """What a finished run hands back."""

    run_id: str
    tables: dict[str, pl.DataFrame]  # every run table except ``run``
    summary: dict[str, Any]
    counters: dict[str, int]
    statuses: dict[str, int]
    reasons: dict[str, int]
    seconds: dict[str, float]
    resumed_at: list[int]
    ledger: Ledger
    flagged: list[dict[str, Any]] = field(default_factory=list)  # suspect rows met
    # Stock mergers a holder was cashed out of, with the value; suspect closes
    # of a held security or an index member.
    cashed_out: list[dict[str, Any]] = field(default_factory=list)
    suspect_prices: list[dict[str, Any]] = field(default_factory=list)
    factors_restated: list[dict[str, Any]] = field(default_factory=list)
    checkpoint_note: str | None = None  # why a checkpoint found was not used


class Engine:
    """One backtest. Build it, then call :meth:`run`."""

    def __init__(
        self,
        market: MarketSource,
        index: IndexSource,
        risk: RiskSource,
        optimizer: Optimizer,
        tax: TaxConfig,
        cfg: RunConfig,
        *,
        run_id: str = "run",
        identity: dict[str, Any] | None = None,
    ) -> None:
        # ``identity``: what else must match for a checkpoint to be picked up
        # (the caller's input hashes, strategy and code version).
        self.identity = dict(identity or {})
        self.checkpoint_note: str | None = None
        self.market, self.index, self.risk, self.optimizer = market, index, risk, optimizer
        self.tax, self.cfg, self.run_id = tax, cfg, run_id
        self.symbols = tuple(market.symbols)
        self.sid = dict(zip(self.symbols, sids(self.symbols), strict=True))
        self.col = {s: i for i, s in enumerate(self.symbols)}
        self.first, self.last = run_days(market, cfg)
        self.flows = flow_schedule(market, cfg)
        self.decide_on = decision_days(market, index, cfg, self.flows)
        self.tax_on = tax_days(market, cfg, tax)
        dates = market.dates
        self.snapshot_on = {self.last}
        if cfg.snapshots == "year_end":
            self.snapshot_on |= {
                d for d in range(self.first, self.last) if dates[d + 1].year != dates[d].year
            }
        self.rate = cfg.cost_rate
        self.state = self._fresh()
        self._attach()

    # ------------------------------------------------------------------ state

    def _fresh(self) -> State:
        n = len(self.symbols)
        groups = {s: self.market.group(s) for s in self.symbols}
        mapping = {s: g for s, g in groups.items() if g != s}
        ledger = Ledger(
            wash_sales=self.cfg.wash_sales,
            wash_window_days=self.cfg.wash_window_days,
            identical=_Groups(mapping) if mapping else None,
        )
        close = self.market.close
        before = close[: self.first]
        seen = (
            (np.isfinite(before) & (before > 0)).any(axis=0)
            if self.first
            else np.zeros(n, dtype=np.bool_)
        )
        # Marks carry in from before the run: the last usable close, however old,
        # which is also what the market's returns are measured from.
        mark = np.full(n, np.nan)
        left = int(seen.sum())
        for t in range(self.first - 1, -1, -1):
            if not left:
                break
            ok = np.isfinite(close[t]) & (close[t] > 0) & np.isnan(mark)
            mark[ok] = close[t][ok]
            left -= int(ok.sum())
        cash = self.cfg.initial_cash
        return State(
            ledger=ledger,
            cash=cash,
            day=self.first,
            mark=mark,
            seen=seen,
            holding=np.zeros(n),
            held_before=np.zeros(n),
            cash_before=float(cash),
            value_before=0.0,
            mirror=Mirror(self.cfg.wash_window_days),
            next_tax_year=self.market.dates[self.first].year,
        )

    def _attach(self) -> None:
        """Rebuild what is derived from the ledger. Called on a fresh or loaded state."""
        self._qty: dict[str, Fraction] = {}
        self._stamp: dict[str, tuple[int, Fraction, int]] = {}  # symbol -> (stamp, basis, lots)
        self._basis = ZERO
        self._pos = np.zeros(len(self.symbols))
        self._priced_span: tuple[np.ndarray, np.ndarray] | None = None
        self._synced = -1
        self._active: tuple[np.ndarray, tuple[str, ...]] | None = None
        self._sync()

    def _checkpoint_header(self) -> dict[str, Any]:
        return {
            "version": CHECKPOINT_VERSION,
            "run_id": self.run_id,
            "market": self.market.fingerprint,
            "index": self.index.fingerprint,
            "tax": self.tax.to_json(),
            "run": self.cfg.to_json(),
            "days": (self.first, self.last),
            "identity": self.identity,
        }

    def save(self, path: Path) -> None:
        """Write the run's exact state. Atomic: a reader sees the old file or the new."""
        payload = pickle.dumps(
            (self._checkpoint_header(), self.state, self.optimizer),
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        write_bytes(path, CHECKPOINT_MAGIC + hashlib.sha256(payload).digest() + payload)

    def load(self, path: Path) -> bool:
        """Pick up a checkpoint if it is this run's. Returns whether it was used.

        The file must match its own SHA-256 and its header must equal this
        run's: the same inputs, settings, strategy and code version. Anything
        else is not an error, but the file is not used: the run starts from
        the beginning and ``checkpoint_note`` says why.
        """
        try:
            raw = path.read_bytes()
        except OSError as err:
            self.checkpoint_note = f"unreadable ({type(err).__name__})"
            return False
        n = len(CHECKPOINT_MAGIC)
        digest, payload = raw[n : n + 32], raw[n + 32 :]
        if raw[:n] != CHECKPOINT_MAGIC and _OTHER_VERSION.match(raw):
            # Whole and well-formed, in a layout this code does not read.
            self.checkpoint_note = "written by another version of the code"
            return False
        if raw[:n] != CHECKPOINT_MAGIC or hashlib.sha256(payload).digest() != digest:
            self.checkpoint_note = "damaged: it does not match its checksum"
            return False
        try:
            header, state, optimizer = pickle.loads(payload)
        except Exception as err:  # written by other code: the same as no file
            self.checkpoint_note = f"unreadable ({type(err).__name__})"
            return False
        if header != self._checkpoint_header() or not isinstance(state, State):
            self.checkpoint_note = "written for other inputs, settings or code"
            return False
        self.state, self.optimizer = state, optimizer
        state.resumed_at.append(state.day)
        self._attach()
        self._deep_check(self.market.dates[max(state.day - 1, self.first)])
        return True

    # --------------------------------------------------------------- the loop

    def run(
        self,
        *,
        checkpoint: Path | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> Result:
        """Simulate every remaining day and return the result.

        With ``checkpoint``, a matching file there is picked up first and the
        state is written to it every ``cfg.checkpoint_every`` trading days.
        ``progress`` is called with (day index, last day index) after each day.
        """
        if checkpoint is not None and checkpoint.exists():
            self.load(checkpoint)
        st = self.state
        every = self.cfg.checkpoint_every
        while st.day <= self.last:
            day = st.day
            self._step(day)
            st.day = day + 1
            done = day - self.first + 1
            if checkpoint is not None and every and done % every == 0 and day < self.last:
                started = time.perf_counter()
                self._deep_check(self.market.dates[day])
                self.save(checkpoint)
                self._clock("checkpoint", started)
            if progress is not None:
                progress(day, self.last)
        return self._finish()

    def _clock(self, name: str, started: float) -> None:
        sec = self.state.seconds
        sec[name] = sec.get(name, 0.0) + time.perf_counter() - started

    def _step(self, day: int) -> None:
        st = self.state
        on = self.market.dates[day]
        started = time.perf_counter()
        for action in self.market.actions(day):
            self._apply(action, day, on)
        self._clock("actions", started)

        started = time.perf_counter()
        close = self.market.close[day]
        priced = np.isfinite(close) & (close > 0)
        mark_before = st.mark.copy()
        st.mark[priced] = close[priced]
        self._sync()
        for i in getattr(self.market, "suspect", lambda _day: ())(day):
            has = bool(self._pos[i] > 0)
            member = day > 0 and bool(self.index.weights(day - 1)[i] > 0)
            if has or member:
                st.counters["suspect_price_days"] += 1
                st.suspect_prices.append((on, self.sid[self.symbols[i]], has, member))
        self._check_value(day, on, priced, mark_before)
        st.seen |= priced

        flow = self.flows.get(day, ZERO)
        if flow:
            st.cash += flow
            st.flows_in += flow
        tax_paid = self._settle(day, on) if day in self.tax_on else ZERO
        self._clock("marking", started)

        scheduled = day in self.decide_on
        decided: dict[str, Any] = {}
        if st.pending is not None and day >= st.pending.day + self.cfg.fill_lag:
            decided = self._fill(day, on)
        if scheduled or (st.cash < 0 and st.pending is None):
            if not scheduled:
                st.counters["decisions_forced"] += 1
            decided = self._decide(day, on) or decided

        started = time.perf_counter()
        self._sync()
        self._check_exact(on)
        marks = np.nan_to_num(st.mark)
        held = self._pos > 0
        stale = held & ~priced
        st.counters["stale_marks"] += int((stale & np.isfinite(st.mark)).sum())
        st.counters["unmarked"] += int((stale & ~np.isfinite(st.mark)).sum())
        holding = self._pos * marks
        cash = float(st.cash)
        value = float(holding.sum()) + cash
        if st.cash < 0:
            st.counters["negative_cash_days"] += 1
        before = st.value_before
        ret = (value - float(flow) + float(tax_paid)) / before - 1.0 if before > 0 else 0.0
        level = self.index.level
        index_ret = float(level[day] / level[day - 1] - 1.0) if day > self.first else 0.0
        dividends = self._dividends_today
        self._dividends_today = 0.0
        st.daily.append(
            (
                on,
                value,
                cash,
                float(flow),
                float(tax_paid),
                self._tax_due(on),
                dividends,
                decided.get("cost", 0.0),
                decided.get("traded", 0.0),
                ret,
                index_ret,
                float(level[day] / level[self.first]),
                bool(decided),
                decided.get("status"),
                decided.get("forecast_te"),
                decided.get("predicted_te"),
                decided.get("predicted_tax"),
                decided.get("booked_tax"),
                int(held.sum()),
                decided.get("lots"),
            )
        )
        if day in self.snapshot_on:
            self._snapshot(on)
        st.holding, st.held_before = holding, self._pos.copy()
        st.cash_before, st.value_before = cash, value
        self._clock("checks", started)

    _dividends_today = 0.0

    # ------------------------------------------------------- corporate actions

    def _apply(self, a: Step, day: int, on: date) -> None:
        """Apply one resolved step through the ledger, if the security is held.

        What each step is worth was decided once, in ``market.resolve``; the
        market's returns were computed from the same steps.
        """
        st = self.state
        ledger = st.ledger
        counters = st.counters
        if a.do == "skip" and "ticker_changes_ignored" in a.notes:
            counters["ticker_changes_ignored"] += 1
            return
        held = ledger.position(a.symbol)
        flagged = a.do == "neutralise" or "suspect_distributions_refused" in a.notes
        if flagged:
            i = self.col[a.symbol]
            member = day > 0 and bool(self.index.weights(day - 1)[i] > 0)
            if held or member:
                st.flagged.append(
                    (on, self.sid[a.symbol], a.do, float(a.cash or 0.0), bool(held), member)
                )
                if self.cfg.refuse_flagged:
                    raise BacktestError(
                        f"{on}: security {a.symbol} has a distribution flagged as suspect "
                        f"(action {a.id}) and is {'held' if held else 'an index member'}; "
                        "the run is set to refuse flagged rows (refuse_flagged)"
                    )
        if held == 0:
            counters["actions_not_held"] += 1
            return
        for note in a.notes:
            counters[note] += 1
        expect = st.expect
        try:
            if a.do == "skip":
                return
            if a.do in ("restate", "neutralise"):
                ratio = _exact(a.ratio, "ratio")
                if "factors_restated" in a.notes:
                    # A vendor factor applied to the share count. Right for a
                    # consolidation, wrong for a reverse split the vendor
                    # folded a distribution into: listed so each can be read.
                    st.factors_restated.append(
                        (on, self.sid[a.symbol], float(a.ratio or 0.0), float(held))
                    )
                ledger.split(a.symbol, on, ratio)
                expect[a.symbol] = held * ratio
                if a.do == "neutralise":
                    counters["suspect_distributions_neutralised"] += 1
            elif a.do == "income":
                per_share = _exact(a.cash, "cash amount")
                paid = held * per_share
                income = ledger.dividend(a.symbol, on, per_share)
                if income.amount != paid or income.shares != held:
                    raise ConservationError(
                        f"{on}: dividend on {a.symbol}: the ledger recorded {income.amount} "
                        f"on {income.shares} shares, the engine expected {paid} on {held}"
                    )
                st.cash += paid
                st.dividends[on.year] = st.dividends.get(on.year, ZERO) + paid
                self._dividends_today += float(paid)
            elif a.do == "capital":
                per_share = _exact(a.cash, "cash amount")
                paid = held * per_share
                gains = ledger.return_of_capital(a.symbol, on, per_share)
                gain = sum((g.proceeds for g in gains), ZERO)
                st.cash += paid
                st.capital_returned += paid - gain
                st.proceeds += gain
            elif a.do == "cash_out":
                self._cash_out(a, on, held, _exact(a.value, "value"))
            elif a.do == "worthless":
                self._cash_out(a, on, held, ZERO)
            elif a.do == "exchange":
                self._exchange(a, day, on, held)
            elif a.do == "spin_off":
                child: str = a.other  # type: ignore[assignment]
                ratio = _exact(a.ratio, "ratio")
                ledger.spin_off(a.symbol, on, child, ratio, _exact(a.basis_fraction, "basis"))
                expect[child] = expect.get(child, ZERO) + held * ratio
                self._receipt_mark(a, day)
            else:
                raise BacktestError(f"{on}: unknown step {a.do!r} for action {a.id}")
        except LedgerError as err:
            raise BacktestError(
                f"{on}: the ledger refused action {a.id} ({a.kind} on {a.symbol}): {err}"
            ) from err
        counters["actions_applied"] += 1

    def _cash_out(self, a: Step, on: date, held: Fraction, value: Fraction) -> None:
        st = self.state
        if value > 0:
            if a.kind == "delisting":
                st.ledger.delist(a.symbol, on, value)
            else:
                st.ledger.cash_merger(a.symbol, on, value)
        else:
            st.ledger.worthless(a.symbol, on)
        st.cash += held * value
        st.proceeds += held * value
        st.expect.pop(a.symbol, None)
        if "mergers_cashed_out" in a.notes:
            st.cashed_out.append(
                (on, self.sid[a.symbol], int(a.other or 0), float(held), float(held * value))
            )

    def _receipt_mark(self, a: Step, day: int) -> None:
        """A security received before it has ever had a price is marked at the step's value."""
        st = self.state
        j = self.col[a.other]  # type: ignore[index]
        close = self.market.close[day, j]
        if not (np.isfinite(close) and close > 0) and not np.isfinite(st.mark[j]):
            st.mark[j] = float(a.value)  # type: ignore[arg-type]
            st.seen[j] = True

    def _keep_ids(self, symbol: str) -> None:
        """Before a rename: past rows keep the security id in force when they were booked."""
        st = self.state
        sid = self.sid[symbol]
        for r in st.ledger.realizations:
            if r.symbol == symbol:
                st.booked_sid.setdefault(r.id, sid)
        for i in st.ledger.income:
            if i.symbol == symbol:
                st.income_sid.setdefault(i.id, sid)

    def _exchange(self, a: Step, day: int, on: date, held: Fraction) -> None:
        """A stock merger, or a ticker change that gives the security a new id.

        A change of id is a rename in the ledger: lots, open wash-sale windows
        and the identity group all follow. If the new id is already in use (it
        is held, or a loss on it is still inside its window) the ledger cannot
        rename into it, and the change is booked as a one-for-one stock
        exchange instead: lots keep their basis and holding period, and the
        shares received are not replacement shares for the loss. Counted.
        """
        st = self.state
        ledger = st.ledger
        other: str = a.other  # type: ignore[assignment]
        ratio = _exact(a.ratio, "ratio")
        cash = frac(float(a.cash)) if a.cash else ZERO
        renamed = False
        if a.kind == "ticker_change":
            self._keep_ids(a.symbol)
            try:
                ledger.rename(a.symbol, on, other)
                renamed = True
            except LedgerError:
                st.counters["id_changes_as_exchange"] += 1
        if not renamed:
            into_price = _exact(a.value, "value") if cash > 0 else None
            gains = ledger.stock_merger(
                a.symbol, on, other, ratio, cash=cash, into_price=into_price
            )
            paid = held * cash
            gain = sum((g.proceeds for g in gains), ZERO)
            st.cash += paid
            st.capital_returned += paid - gain
            st.proceeds += gain
        st.expect.pop(a.symbol, None)
        st.expect[other] = st.expect.get(other, ZERO) + held * ratio
        self._receipt_mark(a, day)

    # ------------------------------------------------------------------ taxes

    def _year_rows(self, through: int) -> list[YearTax]:
        st = self.state
        years = range(st.next_tax_year, through + 1)
        results = {y: st.mirror.by_year(y) for y in years}
        return chain(self.tax, years, results, st.dividends, st.carry_short, st.carry_long)

    def _tax_due(self, on: date) -> float:
        """Tax on what is realized so far and has not been taken from the account."""
        self._refresh(on)
        due = sum((row.tax for row in self._year_rows(on.year)), ZERO)
        return float(due + self.state.taxes_outside)

    def _settle(self, day: int, on: date) -> Fraction:
        """Settle the tax for the year that falls due today. Returns what left the account."""
        st = self.state
        year = self.tax_on[day]
        self._refresh(on)
        # Once a year the running view is checked against the book of record.
        exact = summarize(st.ledger.realizations, year)
        view = st.mirror.by_year(year)
        if (exact.short_term, exact.long_term, exact.disallowed) != view:
            raise ConservationError(
                f"{on}: realized results for {year} differ: the ledger has "
                f"{(exact.short_term, exact.long_term, exact.disallowed)}, the engine {view}"
            )
        income = sum((i.amount for i in st.ledger.income if i.on.year == year), ZERO)
        if income != st.dividends.get(year, ZERO):
            raise ConservationError(
                f"{on}: dividends for {year} differ: the ledger has {income}, "
                f"the engine {st.dividends.get(year, ZERO)}"
            )
        if not st.mirror.final(year):
            st.counters["tax_years_settled_early"] += 1
            st.early_years.add(year)
        paid = ZERO
        for row in self._year_rows(year):
            from_account = self.tax.pay_from_account
            if from_account:
                st.cash -= row.tax
                st.taxes_paid += row.tax
                paid += row.tax
            else:
                st.taxes_outside += row.tax
            st.tax_years.append(
                YearTax(**{**row.__dict__, "settled": on, "from_account": from_account})
            )
            st.carry_short, st.carry_long = row.carry_out_short, row.carry_out_long
        st.next_tax_year = year + 1
        return paid

    # --------------------------------------------------------------- decisions

    def _universe(self, day: int) -> tuple[np.ndarray, tuple[str, ...]]:
        """Members of the index today and everything held, in the market's order."""
        active = np.flatnonzero((self.index.weights(day) > 0) | (self._pos > 0))
        if self._active is not None and np.array_equal(self._active[0], active):
            return self._active
        self._active = (active, tuple(self.symbols[i] for i in active))
        return self._active

    def _prices(
        self, day: int, active: np.ndarray, count: bool = True
    ) -> tuple[Floats, np.ndarray]:
        """Today's closes for ``active`` (NaN where a name cannot be traded) and the mask.

        ``count`` is false when a delayed list is filled: the names were
        counted at the decision, and a decision is counted once.
        """
        st = self.state
        prices = self.market.close[day, active].astype(np.float64)
        usable = np.isfinite(prices) & (prices > 0)
        st.counters["missing_price_names"] += int((~usable).sum()) if count else 0
        blocked = self.market.blocked(day)
        if len(blocked):
            stop = np.isin(active, np.asarray(blocked)) & usable
            st.counters["blocked_names"] += int(stop.sum())
            usable &= ~stop
        floor = self.cfg.min_open_price
        if floor > 0:
            # No new position under the floor; one already held stays and can be sold.
            low = usable & (prices < floor) & ~(self._pos[active] > 0)
            st.counters["low_price_names"] += int(low.sum()) if count else 0
            usable &= ~low
        return np.where(usable, prices, np.nan), usable

    def _decide(self, day: int, on: date) -> dict[str, Any]:
        st = self.state
        started = time.perf_counter()
        self._sync()
        active, symbols = self._universe(day)
        prices, usable = self._prices(day, active)
        held = self._pos[active] > 0
        target = np.where(usable, self.index.weights(day)[active], 0.0)
        total = float(target.sum())
        if not len(active) or total <= 0:
            # No index yet, or no member has a price: there is nothing to aim at.
            st.counters["decisions_skipped"] += 1
            self._clock("prepare", started)
            return {}
        target = target / total
        st.counters["decisions"] += 1
        st.counters["held_outside_index"] += int((held & usable & (target == 0)).sum())
        book = export_lots(st.ledger, symbols, on)
        self._clock("export", started)

        started = time.perf_counter()
        risk = self._risk(day, symbols)
        self._clock("risk", started)

        started = time.perf_counter()
        cash = float(st.cash)
        trades = self.optimizer.propose(
            book=book, risk=risk, target=target, prices=prices, cash=cash
        )
        self._clock("propose", started)
        status = trades.status.value
        st.statuses[status] = st.statuses.get(status, 0) + 1
        if trades.status is not SolveStatus.OK:
            reason = trades.reason or "no reason given"
            st.reasons[reason] = st.reasons.get(reason, 0) + 1
        if self.cfg.fill_lag:
            if st.pending is not None:
                st.counters["orders_replaced"] += 1
            st.pending = _Order(
                day=day,
                symbols=symbols,
                lot_id=book.lot_id.copy(),
                lot_shares=book.shares.copy(),
                sells=np.asarray(trades.sells, dtype=np.float64).copy(),
                buys=np.asarray(trades.buys, dtype=np.float64).copy(),
                blocked=book.buy_blocked.copy(),
                status=trades.status,
                reason=trades.reason,
                predicted_te=float(trades.predicted_te),
                predicted_tax=float(trades.predicted_tax),
            )
            return {}
        return self._book(day, on, book, risk, target, prices, usable, trades)

    def _span(self) -> tuple[np.ndarray, np.ndarray]:
        """Each security's first and last day with a close (-1: none in the panel)."""
        if self._priced_span is None:
            has = np.isfinite(self.market.close) & (self.market.close > 0)
            first = np.where(has.any(axis=0), has.argmax(axis=0), -1)
            last = np.where(has.any(axis=0), len(has) - 1 - has[::-1].argmax(axis=0), -1)
            self._priced_span = (first, last)
        return self._priced_span

    def _count_filled(self, day: int) -> None:
        """Forecast rows the risk store made up for this decision, by cause.

        The store is asked for every security of the panel, so most stand-ins
        are for securities with no price on the forecast day, which no
        decision can trade; only ``while_priced`` rows can reach a trade list.
        """
        counters = self.state.counters
        counters["risk_rows_filled"] += int(getattr(self.risk, "last_filled", 0))
        made_up = getattr(self.risk, "last_filled_sids", ())
        if not made_up:
            return
        first, last = self._span()
        at = max(day - int(getattr(self.risk, "lag", 0)), 0)
        column = {v: self.col[k] for k, v in self.sid.items()}
        for sid in made_up:
            j = column[int(sid)]
            if first[j] < 0:
                cause = "never_priced"
            elif at < first[j]:
                cause = "not_yet_priced"
            elif at > last[j]:
                cause = "after_last_price"
            else:
                cause = "while_priced"
            counters[f"risk_rows_filled_{cause}"] += 1

    def _risk(self, day: int, symbols: tuple[str, ...], count: bool = True) -> Any:
        st = self.state
        try:
            raw = self.risk.risk(day)
        except LookupError as err:
            raise BacktestError(
                f"{self.market.dates[day]}: the risk source has no forecast: {err}"
            ) from err
        risk, uncovered = align_risk(raw, symbols)
        st.counters["uncovered_names"] += uncovered
        if count:
            self._count_filled(day)
        st.counters["risk_first_day"] += bool(getattr(self.risk, "last_first_day", False))
        if raw.as_of > self.market.dates[day]:
            raise BacktestError(
                f"{self.market.dates[day]}: the risk forecast is dated {raw.as_of}, "
                "after the decision it is used for"
            )
        return risk

    def _fill(self, day: int, on: date) -> dict[str, Any]:
        """Book the trade list decided ``fill_lag`` days ago at today's closes.

        The list is restated first. A sale is the same fraction of its lot,
        so a split in between changes nothing; a lot that no longer exists
        (its security left in between) is dropped. A purchase is the same
        number of shares, multiplied by any split ratio in between; one in a
        security that has no price today, has left, may not be traded today
        or has become a wash-sale purchase since the decision is dropped.
        Purchases are then scaled down to what today's cash and the sale
        proceeds at today's prices pay for. Flows and tax settle on their own
        day before the fill, as on any day.
        """
        st = self.state
        order = st.pending
        assert order is not None
        st.pending = None
        started = time.perf_counter()
        self._sync()
        active, symbols = self._universe(day)
        prices, usable = self._prices(day, active, count=False)
        target = np.where(usable, self.index.weights(day)[active], 0.0)
        total = float(target.sum())
        target = target / total if total > 0 else target
        book = export_lots(st.ledger, symbols, on)
        risk = self._risk(day, symbols, count=False)
        price = np.where(usable, prices, 0.0)
        dropped = 0
        where = {int(lot): j for j, lot in enumerate(book.lot_id)}
        sells = np.zeros(book.n_lots)
        for k in np.flatnonzero(order.sells > 0):
            j = where.get(int(order.lot_id[k]))
            if j is None or not usable[book.stock[j]]:
                dropped += 1
                continue
            had = float(order.lot_shares[k])
            if order.sells[k] >= had * (1 - WHOLE_LOT_TOLERANCE):
                sells[j] = book.shares[j]
            else:
                sells[j] = np.floor(order.sells[k] / had * book.shares[j] * _GRID) / _GRID
        factor: dict[str, float] = {}
        for t in range(order.day + 1, day + 1):
            for a in self.market.actions(t):
                if a.do in ("restate", "neutralise"):
                    factor[a.symbol] = factor.get(a.symbol, 1.0) * float(a.ratio or 1.0)
        column = {s: k for k, s in enumerate(symbols)}
        buys = np.zeros(len(symbols))
        for k in np.flatnonzero(order.buys > 0):
            s = order.symbols[k]
            j = column.get(s)
            if j is None or not usable[j] or (book.buy_blocked[j] and not order.blocked[k]):
                dropped += 1
                continue
            buys[j] = np.floor(order.buys[k] * factor.get(s, 1.0) * _GRID) / _GRID
        st.counters["order_lines_dropped"] += dropped
        rate = float(self.rate)
        proceeds = float((sells * price[book.stock]).sum()) * (1.0 - rate)
        spend = float(buys @ price) * (1.0 + rate)
        budget = max(float(st.cash), 0.0) + proceeds
        budget -= 1e-9 * (abs(budget) + spend) + 1e-9
        if spend > budget:
            st.counters["orders_scaled_down"] += 1
            scale = budget / spend if budget > 0 else 0.0
            buys = np.floor(buys * scale * _GRID) / _GRID
        trades = TradeList(
            on=on,
            buys=buys,
            sells=sells,
            predicted_tax=order.predicted_tax,
            predicted_te=order.predicted_te,
            status=order.status,
            reason=order.reason,
        )
        self._clock("fill", started)
        return self._book(day, on, book, risk, target, prices, usable, trades)

    def _book(
        self,
        day: int,
        on: date,
        book: LotBook,
        risk: Any,
        target: Floats,
        prices: Floats,
        usable: np.ndarray,
        trades: TradeList,
    ) -> dict[str, Any]:
        """Book a trade list at ``prices`` and check what the ledger did with it."""
        st = self.state
        started = time.perf_counter()
        symbols = book.symbols
        active = self._universe(day)[0]
        st.mirror.catch_up(st.ledger, on)  # what today's corporate actions realized
        seen = st.ledger.n_realizations
        try:
            plan = plan_trades(book, trades, prices, self.rate)
            # With cash below zero a trade list may raise cash but not spend it.
            change = apply_trades(
                st.ledger, book, trades, prices, cash=max(st.cash, ZERO), cost_rate=self.rate
            )
        except (ValueError, LedgerError) as err:
            raise BacktestError(f"{on}: the trade list could not be booked: {err}") from err
        if change != plan.change:
            raise ConservationError(
                f"{on}: cash from trading: the ledger moved {change}, the trade list "
                f"implies {plan.change}"
            )
        st.cash += change
        st.cost_paid += plan.cost
        st.proceeds += plan.change + plan.cost
        booked = st.ledger.realizations_since(seen)
        st.mirror.extend(booked, on)
        sold = {r.lot_id: r.qty for r in booked}
        asked = {lot: q for chosen in plan.picks.values() for lot, q in chosen}
        if sold != asked or len(booked) != len(asked):
            lot = next(iter(sold.keys() ^ asked.keys()), None) or next(
                k for k in asked if sold[k] != asked[k]
            )
            raise ConservationError(
                f"{on}: sale of lot {lot}: the ledger sold {sold.get(lot, ZERO)} shares, "
                f"the trade list implies {asked.get(lot, ZERO)}"
            )
        expect = st.expect
        for k, chosen in plan.picks.items():
            s = symbols[k]
            left = expect.get(s, ZERO) - sum((q for _, q in chosen), ZERO)
            if left:
                expect[s] = left
            else:
                expect.pop(s, None)
        for k, q in plan.buys.items():
            expect[symbols[k]] = expect.get(symbols[k], ZERO) + q
        rate = float(self.rate)
        trade_id = len(st.trades)
        for k, chosen in plan.picks.items():
            p = float(plan.price[k])
            for lot, q in chosen:
                shares = float(q)
                st.trades.append(
                    (trade_id, on, self.sid[symbols[k]], lot, -shares, p, shares * p * rate)
                )
                trade_id += 1
        for k, q in plan.buys.items():
            p, shares = float(plan.price[k]), float(q)
            st.trades.append(
                (trade_id, on, self.sid[symbols[k]], None, shares, p, shares * p * rate)
            )
            trade_id += 1
        st_rate, lt_rate = self.tax.short_term, self.tax.long_term
        booked_tax = float(
            sum((r.recognized * (lt_rate if r.long_term else st_rate) for r in booked), ZERO)
        )
        self._sync()
        # A held name with no price today is carried at its mark, as in the account's value.
        marks = np.where(usable, prices, np.nan_to_num(st.mark[active]))
        holding = self._pos[active] * marks
        value = float(holding.sum()) + float(st.cash)
        te = risk.tracking_error(holding / value, target) if value > 0 else 0.0
        self._clock("booking", started)
        return {
            "status": trades.status.value,
            "forecast_te": te,
            "predicted_te": float(trades.predicted_te),
            "predicted_tax": float(trades.predicted_tax),
            "booked_tax": booked_tax,
            "cost": float(plan.fees),
            "traded": float(plan.traded),
            "lots": book.n_lots,
        }

    # ------------------------------------------------------------------ checks

    def _sync(self) -> None:
        """Bring the per-security view of the ledger up to date, using its change stamps."""
        ledger = self.state.ledger
        if ledger.version == self._synced:
            return
        qty, stamp = self._qty, self._stamp
        n = 0
        for symbol, changed, rewritten, lots in ledger.held():
            n += 1
            known = stamp.get(symbol)
            if known is not None and known[0] == changed:
                continue
            if known is not None and rewritten <= known[0]:
                # Lots were only added at the end since the last look: read those.
                fresh = lots[known[2] :]
                shares = qty[symbol] + sum((lot.qty for lot in fresh), ZERO)
                basis = known[1] + sum((lot.basis for lot in fresh), ZERO)
            else:
                shares = sum((lot.qty for lot in lots), ZERO)
                basis = sum((lot.basis for lot in lots), ZERO)
            self._basis += basis - (known[1] if known is not None else ZERO)
            stamp[symbol] = (changed, basis, len(lots))
            qty[symbol] = shares
            try:
                self._pos[self.col[symbol]] = float(shares)
            except KeyError:
                raise BacktestError(
                    f"the ledger holds {symbol}, which the market does not carry"
                ) from None
        if n != len(qty):
            live = {symbol for symbol, _, _, _ in ledger.held()}
            for symbol in [s for s in qty if s not in live]:
                self._basis -= stamp.pop(symbol)[1]
                del qty[symbol]
                self._pos[self.col[symbol]] = 0.0
        self._synced = ledger.version

    def _refresh(self, on: date) -> None:
        """Read what the ledger has realized since the last look."""
        self.state.mirror.catch_up(self.state.ledger, on)

    def _flow_basis(self) -> Fraction:
        """What the open lots must carry, from the engine's flows and the realizations."""
        st = self.state
        return st.cost_paid - st.capital_returned + st.mirror.disallowed - st.mirror.basis

    def _check_value(self, day: int, on: date, priced: np.ndarray, mark_before: Floats) -> None:
        """Yesterday's holdings at the market's total returns must give today's value.

        Checked after the day's actions and marks, before flows and trades. A
        position whose security had never had a price cannot be explained by a
        return; its change in value is taken as it is and counted.
        """
        st = self.state
        total = self.market.total_return[day]
        predicted = st.cash_before + float(st.holding @ (1.0 + total))
        marks = np.nan_to_num(st.mark)
        new = ~st.seen & (st.held_before > 0)
        if new.any():
            predicted += float((self._pos * marks - st.holding)[new].sum())
            st.counters["first_marks"] += int((new & priced & ~np.isfinite(mark_before)).sum())
        actual = float(self._pos @ marks) + float(st.cash)
        tolerance = self.cfg.value_tolerance * max(abs(actual), abs(predicted)) + 1e-6
        if abs(actual - predicted) > tolerance:
            moved = self._pos * marks - st.holding * (1.0 + total)
            worst = int(np.argmax(np.abs(moved)))
            raise ConservationError(
                f"{on}: value does not reconcile: the account is worth {actual!r}, "
                f"yesterday's holdings at today's returns give {predicted!r} "
                f"(largest difference in {self.symbols[worst]}: {moved[worst]!r})"
            )

    def _check_exact(self, on: date) -> None:
        """Cash, shares and basis: the engine's flows against the ledger, exactly."""
        st = self.state
        ledger = st.ledger
        flows = (
            ledger.proceeds_received
            + ledger.capital_returned
            + ledger.income_received
            - ledger.cost_paid
        )
        expected = self.cfg.initial_cash + st.flows_in - st.taxes_paid + flows
        if st.cash != expected:
            raise ConservationError(
                f"{on}: cash does not reconcile: the engine has {st.cash}, the ledger's "
                f"flows give {expected}"
            )
        if self._qty != st.expect:
            for symbol in sorted(self._qty.keys() | st.expect.keys()):
                have, want = self._qty.get(symbol, ZERO), st.expect.get(symbol, ZERO)
                if have != want:
                    raise ConservationError(
                        f"{on}: shares of {symbol} do not reconcile: the ledger holds "
                        f"{have}, the engine's flows give {want}"
                    )
        if ledger.cost_paid != st.cost_paid or ledger.capital_returned != st.capital_returned:
            raise ConservationError(
                f"{on}: money into basis does not reconcile: the ledger has cost "
                f"{ledger.cost_paid} and capital returned {ledger.capital_returned}, the "
                f"engine {st.cost_paid} and {st.capital_returned}"
            )
        self._refresh(on)
        # Tax is computed from the realization records, cash from the ledger's
        # totals: the two must be the same money.
        if not ledger.proceeds_received == st.mirror.proceeds == st.proceeds:
            raise ConservationError(
                f"{on}: proceeds do not reconcile: the ledger received "
                f"{ledger.proceeds_received}, its realizations record {st.mirror.proceeds}, "
                f"the engine's flows give {st.proceeds}"
            )
        if self._basis != self._flow_basis():
            # A purchase can disallow a loss booked earlier, which moves basis
            # into the new lot. Read the open wash-sale windows again; if the
            # figures still differ, something is lost.
            st.mirror.reread(ledger)
            if self._basis != self._flow_basis():
                raise ConservationError(
                    f"{on}: basis does not reconcile: open lots carry {self._basis}, the "
                    f"engine's flows give {self._flow_basis()}"
                )

    def _check_years(self, rows: list[YearTax], reals: list[Any], last: date) -> None:
        """Each year's tax inputs against the realization and dividend records, read afresh.

        A year settled while a wash-sale window was still open (counted) may
        have changed since and is left out.
        """
        st = self.state
        sums: dict[int, list[Fraction]] = {}
        for r in reals:
            s = sums.setdefault(r.sold.year, [ZERO, ZERO, ZERO, ZERO])
            s[1 if r.long_term else 0] += r.proceeds - r.basis + r.disallowed
            s[2] += r.disallowed
        for i in st.ledger.income:
            sums.setdefault(i.on.year, [ZERO, ZERO, ZERO, ZERO])[3] += i.amount
        for y in rows:
            if y.year in st.early_years:
                continue
            have = (y.short_term, y.long_term, y.disallowed, y.dividends)
            want = tuple(sums.get(y.year, [ZERO, ZERO, ZERO, ZERO]))
            if have != want:
                raise ConservationError(
                    f"{last}: tax inputs for {y.year} do not reconcile: the tax was "
                    f"computed on {have} (short, long, disallowed, dividends), the "
                    f"ledger's records give {want}"
                )
        if {y.year for y in rows} != set(range(self.market.dates[self.first].year, last.year + 1)):
            raise ConservationError(f"{last}: the tax years of the run are not each there once")

    def _deep_check(self, on: date) -> None:
        """The same reconciliation without the change stamps: every lot is read."""
        st = self.state
        ledger = st.ledger
        for symbol in sorted(set(ledger.symbols()) | st.expect.keys()):
            have, want = ledger.position(symbol), st.expect.get(symbol, ZERO)
            if have != want:
                raise ConservationError(
                    f"{on}: shares of {symbol} do not reconcile: the ledger holds "
                    f"{have}, the engine's flows give {want}"
                )
        self._refresh(on)
        reals = ledger.realizations
        basis = sum((r.basis for r in reals), ZERO)
        disallowed = sum((r.disallowed for r in reals), ZERO)
        if (basis, disallowed) != (st.mirror.basis, st.mirror.disallowed):
            raise ConservationError(
                f"{on}: realized basis and disallowed losses differ: the ledger has "
                f"{(basis, disallowed)}, the engine {(st.mirror.basis, st.mirror.disallowed)}"
            )
        expected = st.cost_paid - st.capital_returned + disallowed - basis
        if ledger.basis() != expected:
            raise ConservationError(
                f"{on}: basis does not reconcile: open lots carry {ledger.basis()}, the "
                f"engine's flows give {expected}"
            )

    # ----------------------------------------------------------------- outputs

    def _snapshot(self, on: date) -> None:
        for lot in self.state.ledger.lots():
            self.state.snapshots.append(
                (
                    on,
                    lot.id,
                    self.sid[lot.symbol],
                    lot.origin,
                    float(lot.qty),
                    float(lot.basis),
                    lot.acquired,
                    lot.holding_start,
                    float(lot.wash_adj),
                    lot.is_replacement,
                    lot.wash_eligible,
                )
            )

    def _finish(self) -> Result:
        started = time.perf_counter()
        st = self.state
        ledger = st.ledger
        last = self.market.dates[self.last]
        self._deep_check(last)
        rid = self.run_id
        window = self.cfg.wash_window_days

        def frame(table: Any, rows: list[tuple[Any, ...]]) -> pl.DataFrame:
            schema = table.schema()
            names = [c for c in schema if c != "run_id"]
            body = pl.DataFrame(rows, schema={c: schema[c] for c in names}, orient="row")
            out: pl.DataFrame = table.conform(
                body.with_columns(pl.lit(rid, pl.String).alias("run_id"))
            )
            return out

        reals = ledger.realizations
        realization = frame(
            REALIZATION,
            [
                (
                    r.id,
                    st.booked_sid.get(r.id, self.sid[r.symbol]),
                    r.lot_id,
                    r.origin,
                    r.kind.value,
                    r.sold,
                    float(r.qty),
                    float(r.proceeds),
                    float(r.basis),
                    r.acquired,
                    r.holding_start,
                    r.long_term,
                    float(r.wash_qty),
                    float(r.disallowed),
                    (last - r.sold).days > window,
                )
                for r in reals
            ],
        )
        income = frame(
            DIVIDEND_INCOME,
            [
                (
                    i.id,
                    st.income_sid.get(i.id, self.sid[i.symbol]),
                    i.on,
                    float(i.shares),
                    float(i.amount),
                )
                for i in ledger.income
            ],
        )
        # Years the run ended before settling: what is owed on them as things stand.
        owed = self._year_rows(last.year)
        tax_rows = [*st.tax_years, *owed]
        self._check_years(tax_rows, reals, last)
        if st.pending is not None:
            st.counters["orders_unfilled"] += 1
        tax_year = frame(
            TAX_YEAR,
            [
                (
                    y.year,
                    float(y.short_term),
                    float(y.long_term),
                    float(y.disallowed),
                    float(y.dividends),
                    float(y.carry_in_short),
                    float(y.carry_in_long),
                    float(y.tax),
                    float(y.carry_out_short),
                    float(y.carry_out_long),
                    float(y.carry_out_short + y.carry_out_long) if y is tax_rows[-1] else 0.0,
                    y.settled,
                    y.from_account,
                )
                for y in tax_rows
            ],
        )
        tables = {
            "trade": frame(TRADE, st.trades),
            "lot_snapshot": frame(LOT_SNAPSHOT, st.snapshots),
            "realization": realization,
            "dividend_income": income,
            "daily": frame(DAILY, st.daily),
            "tax_year": tax_year,
        }
        summary = self._summary(tables["daily"], reals, owed, last)
        self._clock("finish", started)
        return Result(
            run_id=rid,
            tables=tables,
            summary=summary,
            counters=dict(st.counters),
            statuses=dict(sorted(st.statuses.items())),
            reasons=dict(sorted(st.reasons.items())),
            seconds={k: round(v, 4) for k, v in sorted(st.seconds.items())},
            resumed_at=list(st.resumed_at),
            ledger=ledger,
            flagged=[
                {
                    "date": d.isoformat(),
                    "sid": sid,
                    "treatment": "day neutralised" if do == "neutralise" else "not paid",
                    "cash": cash,
                    "held": held,
                    "index_member": member,
                }
                for d, sid, do, cash, held, member in st.flagged
            ],
            cashed_out=[
                {"date": d.isoformat(), "sid": sid, "other_sid": other, "shares": n, "value": v}
                for d, sid, other, n, v in st.cashed_out
            ],
            suspect_prices=[
                {"date": d.isoformat(), "sid": sid, "held": held, "index_member": member}
                for d, sid, held, member in st.suspect_prices
            ],
            factors_restated=[
                {"date": d.isoformat(), "sid": sid, "factor": f, "shares_before": n}
                for d, sid, f, n in st.factors_restated
            ],
            checkpoint_note=self.checkpoint_note,
        )

    def _summary(
        self, daily: pl.DataFrame, reals: list[Any], owed: list[YearTax], last: date
    ) -> dict[str, Any]:
        """Headline numbers. USD unless a name says otherwise.

        Three end values, in words:

        - ``value``: stocks at the last marks plus cash. Tax already settled
          from the account is out of it; tax owed and not settled is not.
        - ``value_after_tax_due``: ``value`` less the tax owed on what has been
          realized. Nothing more is sold: the hold-forever value.
        - ``liquidation_value``: every lot sold at the last marks, trading
          cost and the tax on all of it paid: what could be withdrawn.
        """
        st = self.state
        value = float(daily["value"][-1])
        due = sum((y.tax for y in owed), ZERO) + st.taxes_outside
        marks = {
            s: frac(float(st.mark[self.col[s]]))
            for s in st.ledger.symbols()
            if np.isfinite(st.mark[self.col[s]])
        }
        proceeds, short, long = liquidation(st.ledger.lots(), marks, last, self.rate)
        results = {y.year: (y.short_term, y.long_term, y.disallowed) for y in owed}
        s, lg, d = results.get(last.year, (ZERO, ZERO, ZERO))
        results[last.year] = (s + short, lg + long, d)
        sold = chain(
            self.tax,
            range(st.next_tax_year, last.year + 1),
            results,
            st.dividends,
            st.carry_short,
            st.carry_long,
        )
        liquidation_tax = sum((y.tax for y in sold), ZERO) + st.taxes_outside
        ret = daily["ret"].to_numpy()
        index_ret = daily["index_ret"].to_numpy()
        diff = ret - index_ret
        years = max(len(ret) - 1, 1) / 252.0
        growth = float(np.prod(1.0 + ret))
        index_growth = float(np.prod(1.0 + index_ret))
        te = daily["forecast_te"].drop_nulls()
        gains = sum((r.recognized for r in reals if r.recognized > 0), ZERO)
        losses = sum((-r.recognized for r in reals if r.recognized < 0), ZERO)
        mean_value = float(daily["value"].mean() or 0.0)  # type: ignore[arg-type]
        traded = float(daily["traded"].sum())
        carry = owed[-1] if owed else None
        return {
            "first_day": self.market.dates[self.first].isoformat(),
            "last_day": last.isoformat(),
            "days": len(ret),
            "value": value,
            "cash": float(st.cash),
            "flows_in": float(st.flows_in),
            "value_after_tax_due": value - float(due),
            "liquidation_value": float(st.cash + proceeds - liquidation_tax),
            "liquidation_tax": float(liquidation_tax),
            "tax_due": float(due),
            "taxes_paid": float(st.taxes_paid),
            "taxes_outside": float(st.taxes_outside),
            "growth": growth,
            "index_growth": index_growth,
            "tracking_difference": growth - index_growth,
            "tracking_difference_annual": growth ** (1 / years) - index_growth ** (1 / years),
            "tracking_error_realized": float(np.std(diff[1:]) * np.sqrt(252.0))
            if len(diff) > 2
            else 0.0,
            "forecast_te_mean": float(te.mean()) if len(te) else 0.0,  # type: ignore[arg-type]
            # The figure realized tracking error is to be compared with: variances
            # average over time, volatilities do not.
            "forecast_te_rms": float(np.sqrt((te.to_numpy() ** 2).mean())) if len(te) else 0.0,
            "turnover_annual": traded / mean_value / years if mean_value > 0 else 0.0,
            "costs": float(daily["cost"].sum()),
            "gains_recognized": float(gains),
            "losses_recognized": float(losses),
            "disallowed": float(st.mirror.disallowed),
            "dividends": float(sum(st.dividends.values(), ZERO)),
            "carry_short": float(carry.carry_out_short) if carry else float(st.carry_short),
            "carry_long": float(carry.carry_out_long) if carry else float(st.carry_long),
            # Loss carried out of the run, and what would be left of it after selling
            # everything. Neither is given a value in any figure above.
            "carry_left": float(carry.carry_out_short + carry.carry_out_long)
            if carry
            else float(st.carry_short + st.carry_long),
            "carry_left_after_liquidation": float(
                sold[-1].carry_out_short + sold[-1].carry_out_long
            )
            if sold
            else 0.0,
            "trades": len(st.trades),
            "realizations": len(reals),
            "open_lots": len(st.ledger.lots()),
            "names": int(daily["names"][-1]),
        }
