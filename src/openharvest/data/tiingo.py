"""Tiingo end-of-day client with a persistent request and byte budget.

The free tier allows 50 requests an hour, 1,000 a day and 2 GB of bandwidth
(assumed monthly). Bandwidth binds first, so every request asks for CSV with
only the columns needed, and everything sent or received is written to a
ledger on disk *before and after* each call. A rerun reads the ledger, so no
sequence of runs, crashes or restarts can exceed the budget.

A refusal (HTTP 429, or an error text where prices should be) stops the run
and starts a cool-off that later runs respect. Nothing is retried on refusal.

Raw responses are kept exactly as received (gzip-compressed on disk) and never
replaced. Parsed tables follow the contracts in ``openharvest.schemas``.
"""

from __future__ import annotations

import gzip
import io
import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from fractions import Fraction
from pathlib import Path
from typing import Any

import polars as pl

from ..schemas import CORPORATE_ACTION, PRICE_DAILY
from . import http
from .store import atomic_open, read_json, write_json

API = "https://api.tiingo.com/tiingo/daily"
SOURCE = "tiingo"
PRICE_COLUMNS = ("date", "open", "high", "low", "close", "volume", "divCash", "splitFactor")
DEFAULT_START = date(2000, 1, 1)
EPOCH = date(1970, 1, 1)
ACTION_CODES = {
    "split": 0,
    "cash_dividend": 1,
    "delisting": 2,
    # Kinds the vendor never sends; rows of these kinds come from filings.
    "merger_cash": 3,
    "merger_stock": 4,
    "spin_off": 5,
    "worthless": 6,
    "return_of_capital": 7,
    "stock_dividend": 8,
    "ticker_change": 9,
}


class BudgetExhausted(RuntimeError):
    """The next request would exceed a limit. Not an error: stop and resume later."""


class SymbolAllowanceUsed(BudgetExhausted):
    """The month's allowance of distinct symbols is used: no new symbol may be
    asked for until ``resumes``. Symbols already served this month still may."""

    def __init__(self, resumes: datetime) -> None:
        super().__init__(
            f"monthly symbol allowance used; new symbols resume on {resumes:%Y-%m-%d} UTC"
        )
        self.resumes = resumes


class Refused(RuntimeError):
    """The vendor refused the request (rate or allocation limit, or bad key)."""


@dataclass(frozen=True)
class Budget:
    """Limits the ledger enforces. Defaults sit under the free tier's caps and
    leave room for the nightly ticker-list snapshot (about 25 MB a month)."""

    per_hour: int = 40
    per_day: int = 900
    bytes_per_30d: int = 1_800_000_000
    cooloff_minutes: int = 60  # after a refusal; doubles with each one in a row, up to a day
    unfinished_bytes: int = 2_000_000  # charged for a request that never recorded its result

    @staticmethod
    def load(path: Path) -> Budget:
        if not path.exists():
            return Budget()
        raw = read_json(path)
        if not isinstance(raw, dict):
            raise ValueError(f"{path}: expected an object")
        unknown = set(raw) - set(Budget.__dataclass_fields__)
        if unknown:
            raise ValueError(f"{path}: unknown budget fields {sorted(unknown)}")
        return Budget(**{k: int(v) for k, v in raw.items()})

    def save(self, path: Path) -> None:
        write_json(path, asdict(self))


@dataclass(frozen=True)
class Usage:
    requests_hour: int
    requests_day: int
    bytes_30d: int
    requests_total: int
    bytes_total: int
    refused_until: datetime | None
    # Set after the vendor's "500 symbol look up for this month" refusal: the
    # first day of the next calendar month (UTC), when new symbols may be asked
    # for again. That the vendor counts by calendar month is to verify.
    symbols_until: datetime | None = None


@dataclass
class Entry:
    """One request and, once it has finished, its result."""

    id: int
    at: datetime
    kind: str
    symbol: str
    done: bool = False
    status: int = 0
    wire_bytes: int = 0
    body_bytes: int = 0
    outcome: str = "unfinished"
    detail: str = ""

    def charged(self, unfinished_bytes: int) -> int:
        return max(self.wire_bytes, self.body_bytes) if self.done else unfinished_bytes


class Ledger:
    """Append-only record of every request, at ``<folder>/ledger.jsonl``.

    Two lines per request: ``request`` before it is sent and ``result`` after.
    A request with no result (the process died in between) still counts as a
    request and is charged ``unfinished_bytes``. Bytes are the decoded body
    size, the larger of the two sizes known, because which one the vendor
    meters is not verified.

    A final line cut short by a crash is replaced with a request record of
    kind ``torn``, so it is counted. An unreadable line anywhere else means
    the file was edited, and loading refuses rather than guess.

    One writer at a time: the job that sends requests holds the pipeline lock
    (``lock.exclusive``) for its whole run. As a second defence a writer reads
    whatever another process appended before it checks the budget or takes an
    id, so two ledgers on one file cannot each spend the same allowance.
    ``read_only=True`` (status and reports) never writes: a torn last line is
    counted in memory and left for the next writer to repair.
    """

    def __init__(
        self,
        folder: Path,
        budget: Budget | None = None,
        *,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        read_only: bool = False,
    ) -> None:
        self.path = folder / "ledger.jsonl"
        self.budget = budget if budget is not None else Budget.load(folder / "budget.json")
        self.now = now
        self.read_only = read_only
        self.entries: dict[int, Entry] = {}
        self._offset = 0  # bytes of the file already applied
        if self.path.exists():
            self._load()

    def _load(self) -> None:
        raw = self.path.read_bytes()
        lines = raw.split(b"\n")
        torn = lines.pop() if lines and lines[-1].strip() else None
        for n, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                self._apply(json.loads(line))
            except (ValueError, KeyError, TypeError) as err:
                raise ValueError(f"{self.path}:{n}: unreadable ledger line") from err
        self._offset = len(raw)
        if torn is not None:
            try:
                self._apply(json.loads(torn))
                repaired = raw + b"\n"
            except (ValueError, KeyError, TypeError):
                stamp = datetime.fromtimestamp(self.path.stat().st_mtime, UTC)
                event = self._request_event(self._next_id(), stamp, "torn", "")
                self._apply(event)
                kept = raw[: len(raw) - len(torn)]
                repaired = kept + (json.dumps(event, sort_keys=True) + "\n").encode("utf-8")
            if self.read_only:
                return  # a run may be appending right now; never rewrite under it
            with atomic_open(self.path) as handle:
                handle.write(repaired)
            self._offset = len(repaired)

    def _catch_up(self) -> None:
        """Apply complete lines another writer appended since the last read."""
        if not self.path.exists():
            return
        size = self.path.stat().st_size
        if size <= self._offset:
            return
        with open(self.path, "rb") as handle:
            handle.seek(self._offset)
            fresh = handle.read(size - self._offset)
        whole, _, _ = fresh.rpartition(b"\n")
        if not whole and not fresh.endswith(b"\n"):
            return
        for line in whole.split(b"\n"):
            if line.strip():
                self._apply(json.loads(line))
        self._offset += len(whole) + 1

    def _next_id(self) -> int:
        return max(self.entries, default=-1) + 1

    @staticmethod
    def _request_event(request_id: int, at: datetime, kind: str, symbol: str) -> dict[str, object]:
        return {
            "event": "request",
            "id": request_id,
            "at": at.isoformat(timespec="seconds"),
            "kind": kind,
            "symbol": symbol,
        }

    def _apply(self, event: dict[str, Any]) -> None:
        request_id = int(event["id"])
        if event["event"] == "request":
            self.entries[request_id] = Entry(
                request_id,
                datetime.fromisoformat(event["at"]),
                str(event["kind"]),
                str(event["symbol"]),
            )
        elif event["event"] == "result":
            entry = self.entries[request_id]
            entry.done = True
            entry.status = int(event["status"])
            entry.wire_bytes = int(event["wire_bytes"])
            entry.body_bytes = int(event["body_bytes"])
            entry.outcome = str(event["outcome"])
            entry.detail = str(event.get("detail", ""))
        else:
            raise ValueError(f"unknown event {event['event']!r}")

    def _append(self, event: dict[str, object]) -> None:
        if self.read_only:
            raise RuntimeError("this ledger was opened read-only")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = (json.dumps(event, sort_keys=True) + "\n").encode("utf-8")
        with open(self.path, "ab") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
        self._offset += len(line)
        self._apply(event)

    def usage(self) -> Usage:
        now = self.now()
        hour = day = bytes_30d = bytes_total = streak = 0
        last_refusal: datetime | None = None
        symbols_until: datetime | None = None
        for entry in sorted(self.entries.values(), key=lambda e: e.id):
            size = entry.charged(self.budget.unfinished_bytes)
            bytes_total += size
            hour += entry.at > now - timedelta(hours=1)
            day += entry.at > now - timedelta(days=1)
            if entry.at > now - timedelta(days=30):
                bytes_30d += size
            if entry.outcome == "refused" and is_symbol_allowance(entry.detail):
                # Not a rate limit: asking again in an hour, or in a day, gets
                # the same answer until the month turns. No cool-off; new
                # symbols wait for the first of the next month instead.
                resumes = next_month(entry.at)
                if resumes > now:
                    symbols_until = resumes
            elif entry.outcome == "refused":
                streak += 1
                last_refusal = entry.at
            elif entry.done:
                streak = 0
        until = None
        if last_refusal is not None and streak:
            minutes = min(24 * 60, self.budget.cooloff_minutes * 2 ** (streak - 1))
            until = last_refusal + timedelta(minutes=minutes)
            if until <= now:
                until = None
        return Usage(hour, day, bytes_30d, len(self.entries), bytes_total, until, symbols_until)

    def served_this_month(self) -> set[str]:
        """Symbols the vendor has sent prices for since the month began (UTC).
        A name lookup does not count: it is not known to hold the symbol's place."""
        start = self.now().replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        return {
            e.symbol
            for e in self.entries.values()
            if e.outcome == "ok" and e.kind in CSV_KINDS and e.at >= start
        }

    def check(self, expected_bytes: int, symbol: str | None = None) -> None:
        """Raise ``BudgetExhausted`` if one more request of this size is not
        allowed; ``SymbolAllowanceUsed`` if it is for a ``symbol`` not yet
        served this month and the month's symbol allowance is used."""
        use, cap = self.usage(), self.budget
        if (
            use.symbols_until is not None
            and symbol is not None
            and symbol not in self.served_this_month()
        ):
            raise SymbolAllowanceUsed(use.symbols_until)
        if use.refused_until is not None:
            raise BudgetExhausted(
                f"cooling off after a refusal until {use.refused_until:%Y-%m-%d %H:%M} UTC"
            )
        if use.requests_hour >= cap.per_hour:
            raise BudgetExhausted(f"hourly limit reached ({use.requests_hour} of {cap.per_hour})")
        if use.requests_day >= cap.per_day:
            raise BudgetExhausted(f"daily limit reached ({use.requests_day} of {cap.per_day})")
        if use.bytes_30d + expected_bytes > cap.bytes_per_30d:
            raise BudgetExhausted(
                f"30-day byte limit reached ({use.bytes_30d:,} of {cap.bytes_per_30d:,})"
            )

    def open_request(self, kind: str, symbol: str, expected_bytes: int) -> int:
        """Check the budget and record that a request is about to be sent."""
        if self.read_only:
            raise RuntimeError("this ledger was opened read-only")
        self._catch_up()
        self.check(expected_bytes, symbol)
        request_id = self._next_id()
        self._append(self._request_event(request_id, self.now(), kind, symbol))
        return request_id

    def close_request(
        self,
        request_id: int,
        *,
        status: int,
        wire_bytes: int,
        body_bytes: int,
        outcome: str,
        detail: str = "",
    ) -> None:
        self._catch_up()
        self._append(
            {
                "event": "result",
                "id": request_id,
                "status": status,
                "wire_bytes": wire_bytes,
                "body_bytes": body_bytes,
                "outcome": outcome,
                "detail": detail[:200],
            }
        )

    def outcomes(self, kind: str) -> dict[str, list[str]]:
        """Every recorded outcome per symbol for one kind of request, oldest first."""
        out: dict[str, list[str]] = {}
        for entry in sorted(self.entries.values(), key=lambda e: e.id):
            if entry.kind == kind:
                out.setdefault(entry.symbol, []).append(entry.outcome)
        return out

    def ok_sizes(self, kind: str) -> list[tuple[int, int]]:
        """``(wire bytes, decoded bytes)`` of each successful response of one kind."""
        return [
            (e.wire_bytes, e.body_bytes)
            for e in self.entries.values()
            if e.kind == kind and e.outcome == "ok"
        ]


SYMBOL_ALLOWANCE_WORDS = "symbol look up for this month"


def is_symbol_allowance(detail: str) -> bool:
    """The vendor's refusal of a symbol beyond the month's distinct-symbol
    allowance ("You have run over your 500 symbol look up for this month")."""
    return SYMBOL_ALLOWANCE_WORDS in detail.lower()


def next_month(at: datetime) -> datetime:
    first = at.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    return (first + timedelta(days=32)).replace(day=1)


REFUSAL_WORDS = ("allocation", "limit", "run over", "exceeded", "too many")
CSV_KINDS = ("prices", "update")


def _is_error_note(doc: object) -> str | None:
    """The text of a bare ``{"detail": "..."}`` object, the vendor's way of
    saying no; None for anything else."""
    if isinstance(doc, dict) and set(doc) == {"detail"}:
        return str(doc["detail"])
    return None


def classify(status: int, body: bytes, *, expect_csv: bool) -> tuple[str, str]:
    """``(outcome, detail)`` for a response: ok, refused, not_found, auth or bad.

    Tiingo reports an exhausted allowance as HTTP 429, or as a short error
    text (sometimes with status 200) where the data should be. Both are
    refusals. A response that *is* the data asked for is never searched for
    refusal words: a company description may say "limited" or "exceeded".
    Data means a price file that starts with its header row, or a JSON object
    with a ``ticker`` key.
    """
    head = body[:400].decode("utf-8", "replace").strip()
    low = head.lower()
    if status == 429:
        return "refused", head
    doc: object = None
    if low.startswith(("{", "[")):
        try:
            doc = json.loads(body)
        except ValueError:
            doc = None
    if status == 200:
        if expect_csv and low.startswith("date,"):
            return "ok", ""
        if not expect_csv and isinstance(doc, dict) and "ticker" in doc:
            return "ok", ""
    # Not data. What kind of no is it?
    note = _is_error_note(doc)
    said = (note if note is not None else head).lower()
    if any(word in said for word in REFUSAL_WORDS):
        return "refused", head
    if status in (401, 403):
        return "auth", head
    if status == 404 or "not found" in said:
        return "not_found", head
    if status != 200:
        return "bad", f"HTTP {status}: {head}"
    kind = "a price file" if expect_csv else "a JSON object with a ticker"
    return "bad", f"not {kind}: {head[:120]}"


def raw_path(folder: Path, kind: str, symbol: str, day: date) -> Path:
    """Where a raw response is kept. The ``t_`` prefix keeps tickers such as
    CON, PRN, AUX and NUL from colliding with reserved Windows file names."""
    ext = "csv.gz" if kind in CSV_KINDS else "json.gz"
    return folder / "raw" / kind / f"t_{symbol}.{day.isoformat()}.{ext}"


def all_raw(folder: Path, kind: str, symbol: str) -> list[Path]:
    """Every stored response of one kind for a symbol, oldest first."""
    found = sorted((folder / "raw" / kind).glob(f"t_{symbol}.*.gz"))
    return [p for p in found if p.name.split(".")[0] == f"t_{symbol}"]


def raw_index(folder: Path, kind: str) -> dict[str, list[Path]]:
    """Every stored response of one kind, by symbol, oldest first: one listing
    of the folder. Asking per symbol lists it once for each, which at twelve
    thousand files took minutes."""
    out: dict[str, list[Path]] = {}
    root = folder / "raw" / kind
    if root.exists():
        for path in sorted(root.glob("t_*.gz")):
            out.setdefault(path.name.split(".")[0][2:], []).append(path)
    return out


def latest_raw(folder: Path, kind: str, symbol: str) -> Path | None:
    found = all_raw(folder, kind, symbol)
    return found[-1] if found else None


@dataclass
class Client:
    """Fetches prices and metadata through the ledger. One instance per run."""

    folder: Path
    token: str
    ledger: Ledger
    transport: http.Transport = http.urllib_transport
    throttle: http.Throttle | None = None
    today: Callable[[], date] = lambda: datetime.now(UTC).date()
    expected_price_bytes: int = 400_000
    expected_meta_bytes: int = 2_000
    expected_update_bytes: int = 4_000

    def _call(self, kind: str, symbol: str, url: str, expected: int) -> bytes:
        """One request, recorded in the ledger. Returns the body when it is good.

        Raises ``BudgetExhausted`` before sending if the budget does not allow
        it, ``Refused`` on a refusal or a rejected key, ``LookupError`` when
        the symbol is unknown, ``ValueError`` on any other bad response.
        """
        headers = {
            "Authorization": f"Token {self.token}",
            "Accept-Encoding": "gzip",
            "User-Agent": "openharvest/0.1",
        }
        if self.throttle:
            self.throttle.wait()
        request_id = self.ledger.open_request(kind, symbol, expected)
        try:
            # One try only: a retry is a second paid request, so the next run does it.
            reply = http.get(
                url, headers, policy=http.RetryPolicy(attempts=1), transport=self.transport
            )
        except http.NETWORK_ERRORS as err:
            self.ledger.close_request(
                request_id, status=0, wire_bytes=0, body_bytes=0, outcome="error", detail=str(err)
            )
            raise
        outcome, detail = classify(reply.status, reply.body, expect_csv=kind in CSV_KINDS)
        self.ledger.close_request(
            request_id,
            status=reply.status,
            wire_bytes=reply.wire_bytes,
            body_bytes=len(reply.body),
            outcome=outcome,
            detail=detail,
        )
        if outcome == "ok":
            path = raw_path(self.folder, kind, symbol, self.today())
            if not path.exists():
                with atomic_open(path, overwrite=False) as handle:
                    handle.write(gzip.compress(reply.body, mtime=0))
            return reply.body
        if outcome in ("refused", "auth"):
            raise Refused(f"{symbol}: {detail}")
        if outcome == "not_found":
            raise LookupError(f"{symbol}: {detail}")
        raise ValueError(f"{symbol}: {detail}")

    def prices_csv(self, symbol: str, start: date = DEFAULT_START) -> bytes:
        url = (
            f"{API}/{symbol}/prices?startDate={start.isoformat()}&format=csv"
            f"&columns={','.join(PRICE_COLUMNS)}"
        )
        return self._call("prices", symbol, url, self.expected_price_bytes)

    def update_csv(self, symbol: str, start: date) -> bytes:
        """Days from ``start`` on, for a history already stored: a small
        request, kept as its own raw file beside the full one."""
        url = (
            f"{API}/{symbol}/prices?startDate={start.isoformat()}&format=csv"
            f"&columns={','.join(PRICE_COLUMNS)}"
        )
        return self._call("update", symbol, url, self.expected_update_bytes)

    def meta(self, symbol: str) -> dict[str, object]:
        body = self._call("meta", symbol, f"{API}/{symbol}", self.expected_meta_bytes)
        parsed = json.loads(body)
        if not isinstance(parsed, dict):
            raise ValueError(f"{symbol}: metadata is not an object")
        return parsed


def read_raw(path: Path) -> bytes:
    return gzip.decompress(path.read_bytes())


RAW_SCHEMA = {
    "date": pl.String(),
    "open": pl.Float64(),
    "high": pl.Float64(),
    "low": pl.Float64(),
    "close": pl.Float64(),
    "volume": pl.Float64(),
    "divCash": pl.Float64(),
    "splitFactor": pl.Float64(),
}


@dataclass(frozen=True)
class Parsed:
    prices: pl.DataFrame  # PRICE_DAILY contract
    actions: pl.DataFrame  # CORPORATE_ACTION contract
    quarantined: pl.DataFrame  # raw rows that broke a price rule, with a ``reason``


def action_id(sid: int, ex_date: date, kind: str) -> int:
    """A stable id: the same event always gets the same id, on every rebuild.

    One vendor row can hold at most one split and one cash amount per day, so
    (security, day, kind) is unique within this source.
    """
    return sid * 1_000_000 + (ex_date - EPOCH).days * 10 + ACTION_CODES[kind]


# A cash amount above this share of the previous close is not an ordinary
# dividend: a spin-off or merger payment the vendor wrote as cash, a return of
# capital, or a large special dividend. Stored, but under its own source.
SUSPECT_DISTRIBUTION = 0.10
SUSPECT_SOURCE = f"{SOURCE}:suspect_distribution"


# The vendor's split column also carries the price-adjustment factor of a
# spin-off or a distribution in kind (1.281 for a parent after a spin-off).
# Such a factor makes the adjusted price series continuous but no share was
# issued: the share count does not change. A factor is taken as a real split
# or stock dividend only when it is a ratio companies actually declare.
FACTOR_SOURCE = f"{SOURCE}:adjustment_factor"
STOCK_DIVIDEND_PERCENTS = (2, 3, 4, 5, 10, 15, 20, 25, 50)


def is_split_ratio(ratio: float) -> bool:
    """Whether a vendor split factor is a ratio a split or stock dividend has.

    True for a whole number or one over a whole number (4-for-1, 1-for-10), a
    ratio of whole numbers up to 12 (3-for-2, 2-for-5), and a stock dividend
    of 2, 3, 4, 5, 10, 15, 20, 25 or 50 percent. Anything else (1.281, 1.046,
    0.9535) is the adjustment factor of a spin-off or distribution.
    """
    if ratio <= 0:
        return False
    for value in (ratio, 1.0 / ratio):
        if round(value) >= 1 and abs(value - round(value)) <= 1e-6 * value:
            return True
    small = Fraction(ratio).limit_denominator(12)
    if small.numerator <= 12 and abs(float(small) - ratio) <= 1e-5 * ratio:
        return True
    percent = (ratio - 1.0) * 100.0
    return any(abs(percent - p) <= 1e-4 for p in STOCK_DIVIDEND_PERCENTS)


def parse_prices(body: bytes, sid: int, *, prior_close: float | None = None) -> Parsed:
    """Turn one raw price file into contract tables.

    ``prior_close`` is the close of the day before the file's first row, when
    the file continues a stored history.

    Splits and cash dividends become events on their ex-date. A split factor
    is new shares per old share (4.0 for a 4-for-1; 0.1 for a 1-for-10 reverse
    split). Rows that cannot be a real quote (no close, a close of zero or
    less, a close outside the day's range) are quarantined with a reason, never
    dropped silently and never repaired. An open, high or low of zero is
    stored as missing; that is how the vendor writes "no value" for thin
    over-the-counter days. A split factor of zero or less, or a negative
    cash amount, is quarantined the same way: no event is made from it.

    A split factor that is not a split ratio (``is_split_ratio``) keeps the
    kind ``split``, so prices adjust and a holder's value carries through as
    before, but under the source ``FACTOR_SOURCE``: share counts are not
    restated for it.

    A cash amount larger than ``SUSPECT_DISTRIBUTION`` of the previous close
    is stored with source ``SUSPECT_SOURCE``. The lot ledger must not treat
    such a row as a plain dividend until someone has said what it was.
    """
    frame = pl.read_csv(io.BytesIO(body), schema_overrides=RAW_SCHEMA)
    missing = [c for c in RAW_SCHEMA if c not in frame.columns]
    if missing:
        raise ValueError(f"price file lacks columns {missing}")
    frame = frame.select(
        pl.col("date").str.slice(0, 10).str.to_date("%Y-%m-%d"),
        *(pl.col(c) for c in RAW_SCHEMA if c != "date"),
    )
    if frame.get_column("date").is_duplicated().any():
        raise ValueError("price file repeats a date")
    frame = frame.sort("date")
    for name in ("open", "high", "low"):
        frame = frame.with_columns(
            pl.when(pl.col(name) > 0).then(pl.col(name)).otherwise(None).alias(name)
        )
    frame = frame.with_columns(
        pl.when(pl.col("volume") >= 0).then(pl.col("volume")).otherwise(None).alias("volume")
    )
    reason = (
        pl.when(pl.col("close").is_null() | ~pl.col("close").is_finite())
        .then(pl.lit("no close"))
        .when(pl.col("close") <= 0)
        .then(pl.lit("close not positive"))
        .when(pl.col("high") < pl.col("low"))
        .then(pl.lit("high below low"))
        .when((pl.col("close") > pl.col("high")) | (pl.col("close") < pl.col("low")))
        .then(pl.lit("close outside the day's range"))
        .when(pl.col("splitFactor") <= 0)
        .then(pl.lit("split factor not positive"))
        .when(pl.col("divCash") < 0)
        .then(pl.lit("cash amount negative"))
        .otherwise(None)
        .alias("reason")
    )
    usable_close = pl.when(pl.col("close") > 0).then(pl.col("close"))
    frame = frame.with_columns(
        reason, usable_close.shift(1, fill_value=prior_close).forward_fill().alias("before")
    )
    bad = (
        frame.filter(pl.col("reason").is_not_null())
        .drop("before")
        .with_columns(pl.lit(sid, pl.Int32).alias("sid"))
    )
    good = frame.filter(pl.col("reason").is_null())
    prices = PRICE_DAILY.conform(
        good.select(
            pl.lit(sid, pl.Int32).alias("sid"),
            "date",
            pl.lit(SOURCE).alias("source"),
            "open",
            "high",
            "low",
            "close",
            "volume",
        )
    )
    # Events are taken from every row, quarantined or not: a split is real even
    # if that day's quote is unusable.
    splits = frame.filter(
        pl.col("splitFactor").is_not_null()
        & (pl.col("splitFactor") != 1.0)
        & (pl.col("splitFactor") > 0)
    ).select(
        "date",
        pl.lit("split").alias("kind"),
        pl.col("splitFactor").alias("ratio"),
        pl.lit(None, pl.Float64).alias("cash"),
        pl.when(pl.col("splitFactor").map_elements(is_split_ratio, return_dtype=pl.Boolean))
        .then(pl.lit(SOURCE))
        .otherwise(pl.lit(FACTOR_SOURCE))
        .alias("source"),
    )
    large = (pl.col("divCash") > SUSPECT_DISTRIBUTION * pl.col("before")).fill_null(False)
    dividends = frame.filter(pl.col("divCash").is_not_null() & (pl.col("divCash") > 0)).select(
        "date",
        pl.lit("cash_dividend").alias("kind"),
        pl.lit(None, pl.Float64).alias("ratio"),
        pl.col("divCash").alias("cash"),
        pl.when(large).then(pl.lit(SUSPECT_SOURCE)).otherwise(pl.lit(SOURCE)).alias("source"),
    )
    events = pl.concat([splits, dividends])
    ids = [
        action_id(sid, d, k)
        for d, k in zip(events["date"].to_list(), events["kind"].to_list(), strict=True)
    ]
    actions = CORPORATE_ACTION.conform(
        events.select(
            pl.Series("action_id", ids, pl.Int64),
            pl.lit(sid, pl.Int32).alias("sid"),
            pl.col("date").alias("ex_date"),
            pl.lit(None, pl.Date).alias("pay_date"),
            "kind",
            "ratio",
            "cash",
            pl.lit(None, pl.Int32).alias("other_sid"),
            pl.lit(None, pl.Float64).alias("basis_fraction"),
            pl.lit(None, pl.Float64).alias("other_price"),
            "source",
        )
    )
    return Parsed(prices, actions, bad)
