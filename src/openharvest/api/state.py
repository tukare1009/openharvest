"""A run's account at the close of one of its days, rebuilt exactly.

A finished run keeps tables, not its ledger, and the tables are floats. The
compute endpoints need the exact book (lots, wash-sale windows, identity
groups), so the account is **replayed**: the run's own spec is run again
through the backtest engine up to the day asked for. The engine is
deterministic, and the result is not taken on trust: the replayed value and
cash must equal the run's ``daily`` row for that day, or the account is
refused.

Replaying is a walk through the run's days, so a :class:`Replayer` keeps the
engine's state at regular days along the way, in memory. Another day of the
same run then starts from the nearest state before it rather than from day
one.

Between starts, an account that has been built is kept in a cache folder as
plain arrays and JSON: never a pickle, because loading a pickle runs whatever
the file says and a cache folder is only as trustworthy as whoever can write
to it. A cache file is used only if its header names this run's content, its
inputs, the day and this code's version, its arrays match the checksum in the
header, and the account it describes passes the same comparison with the
run's tables. A file that fails any check is ignored and rebuilt.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import pickle
import threading
import time
import zlib
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import date
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ..backtest import strategies
from ..backtest.engine import Engine, State
from ..backtest.market import align_risk, sids
from ..backtest.panels import Sources
from ..backtest.spec import RunSpec
from ..data.atomic import write_bytes
from ..interfaces import Bools, FactorRisk, Floats, Ints, LotBook
from ..ledger import Ledger
from ..lotbook import export_lots
from .errors import ApiError

MAGIC = b"openharvest-api-account-2\n"
# Part of every cache key: raise it when what an account file holds changes.
FORMAT = 2
# Trading days between the states a replay keeps, and how many states of days
# that were asked for are kept besides.
MARK_EVERY = 63
MARKS_ASKED = 8
# A state is also kept whenever this many seconds of replaying have passed
# since the last one, so that a large account, whose days are slow to step,
# is never far from one.
MARK_SECONDS = 0.3
EPOCH = date(1970, 1, 1).toordinal()
# The replayed value may differ from the run's by this fraction (floats summed
# in another order) plus a cent.
VALUE_TOLERANCE = 1e-9


def epoch_day(d: date) -> int:
    """Days since 1970-01-01, the form dates take in columnar payloads."""
    return d.toordinal() - EPOCH


@dataclass(frozen=True)
class Account:
    """One run's account after everything booked on ``on``.

    Per-stock arrays are aligned to ``symbols``: the index members that day
    plus everything held, in the market's order, exactly the universe the
    engine hands a strategy. ``book`` and ``risk`` are aligned to it too.
    """

    run_id: str
    spec: RunSpec
    day: int  # index into the market's days
    on: date
    ledger: Ledger | None  # the exact book; None when the account was read from the cache
    cash: float  # USD; negative when a withdrawal or tax was not covered
    symbols: tuple[str, ...]
    sid: Ints
    book: LotBook
    risk: FactorRisk
    target: Floats  # index weights over the names that can be traded; sums to one, or all zero
    prices: Floats  # today's close; NaN where the name cannot be traded today
    mark: Floats  # last usable close, today's included; NaN if there has never been one
    stale: Bools  # no close today: carried at an earlier mark
    halted: Bools  # has a close but may not be traded today
    value: float  # USD: stocks at the mark plus cash
    how: str  # "replayed" or "cache"
    seconds: float  # what building it cost
    # Per lot of ``book``, from the ledger's own records.
    acquired: Ints  # epoch day
    holding_start: Ints  # epoch day
    wash_adj: Floats  # USD of disallowed loss carried in the basis
    blocked_until: Ints  # per stock: epoch day a purchase stops being a wash sale; -1 if free

    @property
    def position(self) -> Floats:
        return self.book.position()

    @property
    def weights(self) -> Floats:
        """Weight of each stock in the account's value, at the marks."""
        held = self.position * np.nan_to_num(self.mark)
        out: Floats = held / self.value if self.value > 0 else np.zeros_like(held)
        return out


Progress = Callable[[int, int], None]


class Replayer:
    """One run's engine, replayed to any of its days, with states kept along the way.

    The states are held as bytes made and read inside this process only; they
    never touch the disk. ``state_at`` is serialized: one replay of a run at a
    time.
    """

    def __init__(self, spec: RunSpec, sources: Sources, run_id: str) -> None:
        self.spec, self.sources, self.run_id = spec, sources, run_id
        self._lock = threading.Lock()
        self._marks: dict[int, bytes] = {}  # after a regular day
        self._asked: OrderedDict[int, bytes] = OrderedDict()  # after a day that was asked for
        self.replayed_days = 0  # days stepped by the last call

    def _engine(self, on: date) -> Engine:
        spec = self.spec
        # A flow scheduled after ``on`` has not happened yet; the engine refuses
        # one dated outside the run, so the shortened run does not carry it.
        flows = tuple(f for f in spec.run.flows if f.on <= on)
        cfg = replace(spec.run, end=on, checkpoint_every=0, flows=flows)
        optimizer = strategies.make(
            spec.strategy, tax=spec.tax, cost_rate=cfg.cost_rate, min_trade=cfg.min_trade
        )
        s = self.sources
        return Engine(s.market, s.index, s.risk, optimizer, spec.tax, cfg, run_id=self.run_id)

    @staticmethod
    def _frozen(engine: Engine) -> bytes:
        st = engine.state
        # The run's tables are already on disk; only the book is carried.
        st.daily, st.trades, st.snapshots = [], [], []
        raw = pickle.dumps((st, engine.optimizer), protocol=pickle.HIGHEST_PROTOCOL)
        return zlib.compress(raw, 1)

    def state_at(self, day: int, progress: Progress | None = None) -> State:
        """The engine's state after market day ``day``.

        Ending a run early changes nothing before the end: decision days,
        flows and tax days are fixed by the calendar, so the state on a day
        is the same in the shortened run as in the whole one. The comparison
        with the run's own tables afterwards is what holds this to account.
        """
        with self._lock:
            engine = self._engine(self.sources.market.dates[day])
            held = {**self._marks, **self._asked}
            before = [d for d in held if d <= day]
            if before:
                start = max(before)
                # Bytes this process wrote to its own memory a moment ago.
                engine.state, engine.optimizer = pickle.loads(zlib.decompress(held[start]))
                engine._attach()
            st = engine.state
            first, self.replayed_days = st.day, day + 1 - st.day
            since = time.perf_counter()
            while st.day <= day:
                d = st.day
                engine._step(d)
                st.day = d + 1
                regular = (d - engine.first + 1) % MARK_EVERY == 0
                if (regular or time.perf_counter() - since > MARK_SECONDS) and d not in self._marks:
                    self._marks[d] = self._frozen(engine)
                    since = time.perf_counter()
                if progress is not None:
                    progress(d - first + 1, day + 1 - first)
            # The day asked for is kept too, unless a kept state is right behind it.
            if day not in self._marks and time.perf_counter() - since > MARK_SECONDS / 2:
                self._asked[day] = self._frozen(engine)
                self._asked.move_to_end(day)
                while len(self._asked) > MARKS_ASKED:
                    self._asked.popitem(last=False)
            st.daily, st.trades, st.snapshots = [], [], []
            return st


def code_version() -> str:
    return f"{version('openharvest')}+account{FORMAT}"


def cache_key(run_id: str, digest: str, inputs: str, on: date) -> dict[str, str]:
    """What a cache file must say about itself to be used."""
    return {
        "run_id": run_id,
        "run": digest,
        "inputs": inputs,
        "on": on.isoformat(),
        "code": code_version(),
    }


_ARRAYS = (
    "sid",
    "target",
    "prices",
    "mark",
    "stale",
    "halted",
    "acquired",
    "holding_start",
    "wash_adj",
    "blocked_until",
)
_BOOK_ARRAYS = (
    "lot_id",
    "stock",
    "shares",
    "basis",
    "long_term",
    "days_to_long_term",
    "age_days",
    "origin",
    "is_replacement",
    "wash_eligible",
    "buy_blocked",
    "recent_purchases",
    "group",
)
_RISK_ARRAYS = ("exposures", "factor_cov", "specific_var")


def save(path: Path, account: Account, key: dict[str, str]) -> None:
    """Write ``account`` as a JSON header and an archive of plain arrays."""
    arrays = {name: getattr(account, name) for name in _ARRAYS}
    arrays.update({f"book.{name}": getattr(account.book, name) for name in _BOOK_ARRAYS})
    arrays.update({f"risk.{name}": getattr(account.risk, name) for name in _RISK_ARRAYS})
    packed = io.BytesIO()
    np.savez(packed, allow_pickle=False, **arrays)
    body = packed.getvalue()
    header = {
        "key": key,
        "sha256": hashlib.sha256(body).hexdigest(),
        "day": account.day,
        "cash": account.cash,
        "value": account.value,
        "symbols": list(account.symbols),
        "book": {
            "on": account.book.on.isoformat(),
            "ledger_version": account.book.ledger_version,
            "wash_window_days": account.book.wash_window_days,
            "exact_shares": [f"{q.numerator}/{q.denominator}" for q in account.book.exact_shares],
        },
        "risk": {"as_of": account.risk.as_of.isoformat(), "factors": list(account.risk.factors)},
    }
    head = json.dumps(header, sort_keys=True).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    write_bytes(path, MAGIC + len(head).to_bytes(8, "big") + head + body)


def load(path: Path, key: dict[str, str], spec: RunSpec, started: float) -> Account | None:
    """The cached account, or None if the file is missing, damaged or for something else.

    Nothing in the file is acted on before it has been checked: the header is
    JSON, the arrays are read only after they match the header's checksum,
    and they are read with pickled objects refused.
    """
    try:
        raw = path.read_bytes()
        n = len(MAGIC)
        if raw[:n] != MAGIC:
            return None
        size = int.from_bytes(raw[n : n + 8], "big")
        header = json.loads(raw[n + 8 : n + 8 + size])
        body = raw[n + 8 + size :]
        if header.get("key") != key or hashlib.sha256(body).hexdigest() != header.get("sha256"):
            return None
        with np.load(io.BytesIO(body), allow_pickle=False) as packed:
            a = {name: packed[name] for name in packed.files}
        symbols = tuple(str(s) for s in header["symbols"])
        b, r = header["book"], header["risk"]
        on = date.fromisoformat(key["on"])
        book = LotBook(
            on=date.fromisoformat(b["on"]),
            ledger_version=int(b["ledger_version"]),
            symbols=symbols,
            exact_shares=tuple(Fraction(str(q)) for q in b["exact_shares"]),
            wash_window_days=int(b["wash_window_days"]),
            **{name: a[f"book.{name}"] for name in _BOOK_ARRAYS},
        )
        risk = FactorRisk(
            as_of=date.fromisoformat(r["as_of"]),
            symbols=symbols,
            factors=tuple(str(f) for f in r["factors"]),
            **{name: a[f"risk.{name}"] for name in _RISK_ARRAYS},
        )
        fields: dict[str, Any] = {name: a[name] for name in _ARRAYS}
        if any(len(fields[name]) != len(symbols) for name in _ARRAYS[:6] + ("blocked_until",)):
            return None
        return Account(
            run_id=key["run_id"],
            spec=spec,
            day=int(header["day"]),
            on=on,
            ledger=None,
            cash=float(header["cash"]),
            symbols=symbols,
            book=book,
            risk=risk,
            value=float(header["value"]),
            how="cache",
            seconds=time.perf_counter() - started,
            **fields,
        )
    except Exception:  # anything unexpected in a cache file is the same as no file
        return None


def day_index(sources: Sources, daily: pl.DataFrame, on: date | None) -> tuple[int, date]:
    """The market day index of ``on`` (the run's last day when None), checked to be in the run."""
    first, last = daily["date"][0], daily["date"][-1]
    if on is None:
        on = last
    if not first <= on <= last:
        raise ApiError(
            400,
            "day_outside_run",
            f"{on} is outside the run, which covers {first} to {last}.",
            "Choose a day inside the run.",
        )
    dates = sources.market.dates
    lo, hi = 0, len(dates)
    while lo < hi:
        mid = (lo + hi) // 2
        if dates[mid] < on:
            lo = mid + 1
        else:
            hi = mid
    if lo >= len(dates) or dates[lo] != on:
        # ``first <= on <= last`` and both ends are trading days, so 0 < lo < len(dates).
        near = [str(dates[lo - 1]), str(dates[lo])]
        raise ApiError(
            400,
            "not_a_trading_day",
            f"{on} is not a trading day of the run's market.",
            f"Choose a trading day. The nearest are {' and '.join(near)}.",
        )
    return lo, on


def agree(run_id: str, on: date, value: float, cash: float, daily: pl.DataFrame) -> None:
    """Refuse an account whose value or cash is not what the run recorded for ``on``."""
    row = daily.filter(pl.col("date") == on)
    if len(row) != 1:
        raise ApiError(
            409, "replay_mismatch", f"The run has no daily row for {on}.", "Check the run folder."
        )
    want_value, want_cash = float(row["value"][0]), float(row["cash"][0])
    if (
        abs(value - want_value) > VALUE_TOLERANCE * max(abs(value), abs(want_value)) + 0.01
        or abs(cash - want_cash) > 0.01
    ):
        raise ApiError(
            409,
            "replay_mismatch",
            f"Replaying {run_id} to {on} gives value {value:,.2f} and cash {cash:,.2f}; the "
            f"run recorded {want_value:,.2f} and {want_cash:,.2f}.",
            "The run was produced by other code or inputs than this server has. Run it again "
            "with this version (python -m openharvest.backtest run --manifest ...).",
        )


def assemble(
    state: State,
    spec: RunSpec,
    sources: Sources,
    day: int,
    run_id: str,
    daily: pl.DataFrame,
    *,
    how: str,
    seconds: float,
) -> Account:
    """Turn an engine state into the arrays the endpoints read, and check it against the run."""
    market, index = sources.market, sources.index
    on = market.dates[day]
    all_symbols = tuple(market.symbols)
    col = {s: i for i, s in enumerate(all_symbols)}
    ledger = state.ledger
    pos = np.zeros(len(all_symbols))
    for symbol, _, _, lots in ledger.held():
        pos[col[symbol]] = float(sum(lot.qty for lot in lots))
    weights = index.weights(day)
    active = np.flatnonzero((weights > 0) | (pos > 0))
    symbols = tuple(all_symbols[i] for i in active)
    close = market.close[day, active].astype(np.float64)
    priced = np.isfinite(close) & (close > 0)
    blocked = np.asarray(market.blocked(day), dtype=np.int64)
    halted = priced & np.isin(active, blocked)
    usable = priced & ~halted
    target = np.where(usable, weights[active], 0.0)
    total = float(target.sum())
    target = target / total if total > 0 else target
    mark = state.mark[active].astype(np.float64)
    cash = float(state.cash)
    value = float(pos[active] @ np.nan_to_num(mark)) + cash

    agree(run_id, on, value, cash, daily)

    book = export_lots(ledger, symbols, on)
    risk, _ = align_risk(sources.risk.risk(day), symbols)
    by_id = {lot.id: lot for lot in ledger.lots()}
    lots = [by_id[int(i)] for i in book.lot_id]
    until = np.full(len(symbols), -1, dtype=np.int64)
    for i in np.flatnonzero(book.buy_blocked):
        d = ledger.buy_blocked_until(symbols[int(i)], on)
        if d is not None:
            until[i] = epoch_day(d)
    return Account(
        run_id=run_id,
        spec=spec,
        day=day,
        on=on,
        ledger=ledger,
        cash=cash,
        symbols=symbols,
        sid=np.array(sids(symbols), dtype=np.int64),
        book=book,
        risk=risk,
        target=target,
        prices=np.where(usable, close, np.nan),
        mark=mark,
        stale=~priced,
        halted=halted,
        value=value,
        how=how,
        seconds=seconds,
        acquired=np.array([epoch_day(lot.acquired) for lot in lots], dtype=np.int64),
        holding_start=np.array([epoch_day(lot.holding_start) for lot in lots], dtype=np.int64),
        wash_adj=np.array([float(lot.wash_adj) for lot in lots], dtype=np.float64),
        blocked_until=until,
    )


def build(
    replayer: Replayer,
    daily: pl.DataFrame,
    on: date | None,
    key: Callable[[date], dict[str, str]],
    cache: Path | None,
    progress: Progress | None = None,
) -> Account:
    """The account after ``on``: from the cache if it passes every check, else replayed."""
    started = time.perf_counter()
    spec, sources, run_id = replayer.spec, replayer.sources, replayer.run_id
    day, on = day_index(sources, daily, on)
    path = cache / run_id / f"{on.isoformat()}.account" if cache is not None else None
    if path is not None:
        cached = load(path, key(on), spec, started)
        if cached is not None and cached.day == day:
            # A cache file that does not reproduce the run is not used.
            with contextlib.suppress(ApiError):
                held = float(cached.position @ np.nan_to_num(cached.mark))
                if abs(held + cached.cash - cached.value) > 0.01:
                    raise ApiError(409, "replay_mismatch", "", "")
                agree(run_id, on, cached.value, cached.cash, daily)
                return cached
    try:
        state = replayer.state_at(day, progress)
    except ApiError:
        raise
    except Exception as err:
        raise ApiError(
            409,
            "replay_failed",
            f"Replaying {run_id} to {on} stopped: {type(err).__name__}: {err}",
            "Check that the run's inputs are still available, then run it again.",
        ) from err
    account = assemble(state, spec, sources, day, run_id, daily, how="replayed", seconds=0.0)
    if path is not None:
        # The cache is a convenience; the account is good without it.
        with contextlib.suppress(OSError):
            save(path, account, key(on))
    return replace(account, seconds=time.perf_counter() - started)


def private_folder(path: Path) -> Path | None:
    """``path`` made as a folder only this user can use, or None if it cannot be trusted.

    On POSIX the folder must belong to this user and be closed to everyone
    else. On Windows a folder under the user's profile inherits an access
    list that already says so.
    """
    try:
        path.mkdir(parents=True, exist_ok=True, mode=0o700)
        if os.name == "posix":
            info = path.stat()
            if info.st_uid != getattr(os, "getuid", lambda: info.st_uid)():
                return None
            if info.st_mode & 0o077:
                path.chmod(0o700)
    except OSError:
        return None
    return path


def user_cache_root() -> Path:
    """This user's own cache folder for the API, by the platform's convention."""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA")
        root = Path(base) if base else Path.home() / "AppData" / "Local"
        return root / "openharvest" / "api-cache"
    base = os.environ.get("XDG_CACHE_HOME")
    return (Path(base) if base else Path.home() / ".cache") / "openharvest" / "api"
