"""The price backfill: a resumable job that fetches a bounded slice per run.

    uv run python -m openharvest.data.backfill plan --top 30     # what comes next
    uv run python -m openharvest.data.backfill run --max-requests 40
    uv run python -m openharvest.data.backfill status

Order of work. Companies are ranked by the public float they reported on
their annual reports (``dei:EntityPublicFloat``): within each fiscal year the
largest is rank 1, and a company's priority is its best rank in any year. So
every company that was ever large, dead ones included, comes before one that
never was. That is the order in which a top-500 index needs them.

What a run does for each symbol, within the request and byte budget kept by
``tiingo.Ledger``:

1. If the symbol's link to the company rests on ticker evidence alone, ask the
   vendor for the symbol's name first (a tiny request) and compare it with the
   company's names. A mismatch ends there: another company's prices are worse
   than none.
2. Fetch the price history, keep the raw file, and check that its dates are
   the ones the vendor's ticker list promised. If not (a reused ticker served
   its newer owner), the file is kept but never used.

Each symbol's outcome is appended to ``tiingo/symbols.jsonl``; a rerun skips
what is finished. After a run the master is rebuilt (so confirmed names take
effect) and the price tables are compacted.

When nothing is left to fetch for the first time, a run spends its slice on
keeping listed symbols current: the one checked longest ago is asked for the
days after its last stored one (a few hundred bytes), stalest first.

The job is meant to be started every hour by a scheduler and left alone. It
holds the pipeline lock for the whole run, so a second copy, or a table build
started by hand, leaves at once; and it leaves at once, before reading
anything large, when the request budget is spent. Both exits return 0 with
one line in ``reports/runs.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from .._env import require
from ..schemas import CORPORATE_ACTION, PRICE_DAILY
from . import http, tiingo
from .lock import LockHeld, exclusive
from .master import CompanyLinks, cik_of, vendor_name_fits
from .paths import Layout, load_secrets
from .store import read_json, write_json, write_parquet, write_table, write_text
from .tradingdays import next_trading_day

# A name mismatch is logged but not final: it is re-judged from the stored
# vendor name on every run, at no cost, so a better name rule takes effect.
TERMINAL = ("ok", "not_found", "wrong_security")
MAX_ERRORS_PER_SYMBOL = 3
PRICED_TYPES = ("common", "adr")
MAX_CANDIDATES_PER_SECURITY = 2
# A listed symbol is asked for new days once it has gone this long unchecked.
REFRESH_AFTER_DAYS = 7
# Bump when ``tiingo.parse_prices`` or the stitching changes what a raw file
# turns into: every stored security is then rebuilt, not carried over.
PARSER_VERSION = 2


@dataclass(frozen=True)
class Task:
    sid: int
    symbol: str
    vendor_start: date
    vendor_end: date
    status: str  # ticker_map status
    live: bool  # the vendor's list shows prices up to its own last day
    rank: int  # second-best public-float rank of its years; large number when unknown
    tier: int = 2  # 0: in some year's 500 largest; 1: in some year's 1,000; 2: the rest


MAX_PLAUSIBLE_FLOAT = 1e13  # USD
ASSET_MULTIPLE = 300.0  # float above this many times total assets is taken as misreported
SCALE_ERROR = 100.0  # a float this many times the company's median is taken as misreported


def clean_floats(fundamentals: pl.DataFrame) -> pl.DataFrame:
    """Reported public float per company and year, for ranking only.

    Filings sometimes state the float a thousand times too large (thousands
    entered as units), often for several years running. A value more than 100
    times the company's own median, or more than 300 times its median total
    assets, is divided by 1,000. The stored facts are not changed; this is a view.
    Returns ``cik``, ``year``, ``value``, ``suspect``.
    """
    cik = (pl.col("sid") // 100).cast(pl.Int64).alias("cik")
    assets = (
        fundamentals.filter((pl.col("concept") == "Assets") & (pl.col("value") > 0))
        .with_columns(cik)
        .group_by("cik")
        .agg(pl.col("value").median().alias("assets"))
    )
    floats = (
        fundamentals.filter((pl.col("concept") == "PublicFloat") & (pl.col("value") > 0))
        .with_columns(cik, pl.col("period_end").dt.year().alias("year"))
        .group_by("cik", "year")
        .agg(pl.col("value").min())
        .join(assets, on="cik", how="left")
        .with_columns(pl.col("value").median().over("cik").alias("typical"))
        .with_columns(
            (
                (pl.col("value") > SCALE_ERROR * pl.col("typical"))
                | (pl.col("value") > ASSET_MULTIPLE * pl.col("assets")).fill_null(False)
            ).alias("suspect")
        )
        .with_columns(
            pl.when(pl.col("suspect"))
            .then(pl.col("value") / 1000)
            .otherwise(pl.col("value"))
            .alias("value")
        )
    )
    # A value still out of line after the correction is dropped, not ranked.
    return floats.filter(
        (pl.col("value") < MAX_PLAUSIBLE_FLOAT)
        & (pl.col("value") <= ASSET_MULTIPLE * pl.col("assets")).fill_null(True)
    ).select("cik", "year", "value", "suspect")


def float_ranks(fundamentals: pl.DataFrame) -> pl.DataFrame:
    """Per company: ``cik``, ``rank``, ``years``, ``best``, ``best_year``.

    Within each year companies are ranked by public float, largest first. A
    company's ``rank`` is its second-best yearly rank when it has two or more
    years, else its only one, so one freak year cannot put it at the front.
    ``best`` is its best yearly rank from ``INDEX_FROM`` on and ``best_year``
    the latest year it held it: what decides whether an index of the largest
    companies ever needed it.
    """
    ranked = clean_floats(fundamentals).with_columns(
        pl.col("value").rank("ordinal", descending=True).over("year").cast(pl.Int64).alias("r")
    )
    counted = pl.col("year") >= INDEX_FROM
    best = pl.col("r").filter(counted).min()
    return ranked.group_by("cik").agg(
        pl.col("r").sort().head(2).last().alias("rank"),
        pl.len().cast(pl.Int64).alias("years"),
        best.alias("best"),
        pl.col("year")
        .filter(counted & (pl.col("r") == best))
        .max()
        .cast(pl.Int64)
        .alias("best_year"),
    )


INDEX_FROM = 2009  # the first year an index is built for
TIERS = (500, 1000)  # in any year's largest 500; in any year's largest 1,000


def tier_of(best: int | None) -> int:
    if best is None:
        return len(TIERS)
    return next((n for n, size in enumerate(TIERS) if best <= size), len(TIERS))


def plan(
    ticker_map: pl.DataFrame,
    security: pl.DataFrame,
    fundamentals: pl.DataFrame,
    *,
    first_ciks: tuple[int, ...] = (),
) -> list[Task]:
    """Every symbol worth fetching, most useful first.

    Order: every symbol of a company that was among the 500 largest by public
    float in any year from ``INDEX_FROM`` (best yearly rank first, the more
    recent year first on a tie), then those among the 1,000 largest in the
    same order, then the rest by second-best yearly rank.

    Left out: securities that are not common shares or depositary shares,
    symbols the vendor has no row for, rows hidden behind a later owner of the
    symbol (the API would serve the wrong company), rejected links, a row whose
    whole date range another row of the same security already covers (the
    vendor files some histories under both the old and the new ticker), and all
    but the two longest unconfirmed bankruptcy-symbol candidates of a company.
    """
    ranks = float_ranks(fundamentals)
    unknown = 10**9
    frame = (
        ticker_map.filter(
            pl.col("symbol").is_not_null() & ~pl.col("shadowed") & (pl.col("status") != "rejected")
        )
        .join(security.select("sid", "security_type"), on="sid", how="inner")
        .filter(pl.col("security_type").is_in(PRICED_TYPES))
        .with_columns((pl.col("sid") // 100).cast(pl.Int64).alias("cik"))
        .join(ranks, on="cik", how="left")
        .with_columns(pl.col("rank").fill_null(unknown), pl.col("years").fill_null(0))
    )
    first = {cik: i for i, cik in enumerate(first_ciks)}
    list_end = ticker_map["vendor_end"].max()
    live_from = list_end - timedelta(days=10) if isinstance(list_end, date) else date.max
    tasks = [
        (
            first.get(row["cik"], len(first)),
            Task(
                row["sid"],
                row["symbol"],
                row["vendor_start"],
                row["vendor_end"],
                row["status"],
                row["vendor_end"] >= live_from,
                row["rank"],
                tier_of(row["best"]),
            ),
            (row["best"], -(row["best_year"] or 0))
            if tier_of(row["best"]) < len(TIERS)
            else (row["rank"], -row["years"]),
        )
        for row in frame.iter_rows(named=True)
    ]
    tasks.sort(key=lambda t: (t[0], t[1].tier, t[2], t[1].sid, t[1].vendor_end, t[1].symbol))
    by_sid: dict[int, list[Task]] = {}
    for _, task, _ in tasks:
        by_sid.setdefault(task.sid, []).append(task)
    seen: set[tuple[int, str]] = set()
    out = []
    for _, task, _ in tasks:
        if (task.sid, task.symbol) in seen:
            continue
        seen.add((task.sid, task.symbol))
        mine = by_sid[task.sid]
        if any(
            o is not task
            and o.status != "candidate"
            and o.vendor_start <= task.vendor_start
            and o.vendor_end >= task.vendor_end
            and (o.vendor_start, o.vendor_end) != (task.vendor_start, task.vendor_end)
            for o in mine
        ):
            continue
        if task.status == "candidate":
            longest = sorted(
                (o for o in mine if o.status == "candidate"),
                key=lambda o: (o.vendor_start - o.vendor_end, o.symbol),
            )[:MAX_CANDIDATES_PER_SECURITY]
            if task not in longest:
                continue
        out.append(task)
    return out


class SymbolLog:
    """Append-only outcome log, ``tiingo/symbols.jsonl``: one line per attempt.

    A last line cut short by a crash is ignored when reading and cut off
    before the next line is added. An unreadable line anywhere else means the
    file was edited, and loading refuses rather than guess.
    """

    def __init__(self, folder: Path) -> None:
        self.path = folder / "symbols.jsonl"
        self.records: list[dict[str, Any]] = []
        self._by_pair: dict[tuple[int, str], list[dict[str, Any]]] = {}
        self._cut_to: int | None = None  # set when the file ends in a torn line
        self._needs_newline = False
        if not self.path.exists():
            return
        raw = self.path.read_bytes()
        lines = raw.split(b"\n")
        tail = lines.pop()
        for n, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                self._remember(self._record(line))
            except (ValueError, KeyError, TypeError) as err:
                raise ValueError(f"{self.path}:{n}: unreadable outcome line") from err
        if tail.strip():
            try:
                self._remember(self._record(tail))
                self._needs_newline = True  # whole; only the line end is missing
            except (ValueError, KeyError, TypeError):
                self._cut_to = len(raw) - len(tail)

    @staticmethod
    def _record(line: bytes) -> dict[str, Any]:
        record = json.loads(line)
        if not isinstance(record, dict):
            raise TypeError("not an object")
        for key in ("sid", "symbol", "outcome"):
            record[key]  # noqa: B018 - a KeyError here means a line that is not ours
        return record

    def _remember(self, record: dict[str, Any]) -> None:
        self.records.append(record)
        self._by_pair.setdefault((record["sid"], record["symbol"]), []).append(record)

    def add(self, record: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self._cut_to is not None:
            with open(self.path, "r+b") as handle:
                handle.truncate(self._cut_to)
            self._cut_to = None
        with open(self.path, "a", encoding="utf-8", newline="\n") as handle:
            if self._needs_newline:
                handle.write("\n")
                self._needs_newline = False
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self._remember(record)

    def of(self, sid: int, symbol: str) -> list[dict[str, Any]]:
        return self._by_pair.get((sid, symbol), [])

    def has(self, sid: int, symbol: str, outcome: str) -> bool:
        return any(r["outcome"] == outcome for r in self.of(sid, symbol))

    def finished(self, sid: int, symbol: str) -> bool:
        mine = self.of(sid, symbol)
        if any(r["outcome"] in TERMINAL for r in mine):
            return True
        return sum(r["outcome"] == "error" for r in mine) >= MAX_ERRORS_PER_SYMBOL

    def latest_outcomes(self) -> dict[str, int]:
        """How many (security, symbol) pairs stand at each first-fetch outcome now."""
        counts: dict[str, int] = {}
        for mine in self._by_pair.values():
            first_fetch = [r["outcome"] for r in mine if r["outcome"] != "update"]
            if first_fetch:
                counts[first_fetch[-1]] = counts.get(first_fetch[-1], 0) + 1
        return dict(sorted(counts.items()))

    def ok(self) -> list[dict[str, Any]]:
        """The successful first fetches, one per (sid, symbol), the latest kept."""
        out: dict[tuple[int, str], dict[str, Any]] = {}
        for record in self.records:
            if record["outcome"] == "ok":
                out[(record["sid"], record["symbol"])] = record
        return list(out.values())

    def last_day(self, sid: int, symbol: str) -> date | None:
        """The last day of prices stored for a symbol, updates included."""
        days = [
            date.fromisoformat(r["last"])
            for r in self.of(sid, symbol)
            if r["outcome"] in ("ok", "update") and r.get("last")
        ]
        return max(days, default=None)

    def last_checked(self, sid: int, symbol: str) -> datetime | None:
        """When the vendor was last asked for this symbol's prices."""
        times = [
            datetime.fromisoformat(r["at"])
            for r in self.of(sid, symbol)
            if r["outcome"] in ("ok", "update")
        ]
        return max(times, default=None)


def dates_match(task: Task, first: date, last: date, start: date) -> bool:
    """Whether a returned history is the one the vendor's list describes.

    A reused ticker returns its newest owner, whose dates differ. The history
    must begin within 10 days of the listed start (or of the requested start,
    when the listing is older) and end within 10 days of the listed end; a
    still-listed symbol may of course run past the day the list was taken.
    """
    slack = timedelta(days=10)
    want_first = max(task.vendor_start, start)
    if abs(first - want_first) > slack:
        return False
    if last < task.vendor_end - slack:
        return False
    return task.live or last <= task.vendor_end + slack


def stale_first(tasks: list[Task], log: SymbolLog, now: datetime) -> list[tuple[Task, date]]:
    """Listed symbols with a stored history that have not been checked for
    ``REFRESH_AFTER_DAYS``, with their last stored day; longest unchecked first."""
    due = []
    for task in tasks:
        if not task.live or not log.has(task.sid, task.symbol, "ok"):
            continue
        checked, last = log.last_checked(task.sid, task.symbol), log.last_day(task.sid, task.symbol)
        if checked is None or last is None:
            continue
        if now - checked >= timedelta(days=REFRESH_AFTER_DAYS):
            due.append((checked, task.rank, task.symbol, task, last))
    return [(task, last) for _, _, _, task, last in sorted(due, key=lambda d: d[:3])]


def load_names(folder: Path) -> dict[str, str]:
    path = folder / "meta_names.json"
    if not path.exists():
        return {}
    raw = read_json(path)
    assert isinstance(raw, dict)
    return {str(k): str(v) for k, v in raw.items()}


def company_names(
    companies: pl.DataFrame, links: CompanyLinks | None = None
) -> dict[int, list[str]]:
    """Every name each company has filed under, keyed by the CIK its security
    ids are numbered under. A company that changed CIK has the names of all
    its CIKs."""
    own = {
        row["cik"]: [row["name"], *(f["name"] for f in json.loads(row["former_names"]))]
        for row in companies.iter_rows(named=True)
    }
    if links is None:
        return own
    out = dict(own)
    for cik, *_ in links.items():
        home = links.home(cik)
        out[home] = [name for member in links.members(home) for name in own.get(member, [])]
    return out


def run(
    layout: Layout,
    client: tiingo.Client,
    tasks: list[Task],
    names_by_cik: dict[int, list[str]],
    *,
    max_requests: int,
    start: date = tiingo.DEFAULT_START,
    say: Callable[[str], None] = print,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> dict[str, Any]:
    """Work through ``tasks`` until the slice, the budget or the list runs out,
    then spend what is left of the slice on updating listed symbols."""
    log = SymbolLog(layout.tiingo)
    names = load_names(layout.tiingo)
    counts: dict[str, int] = {}
    requests_before = client.ledger.usage().requests_total
    stopped = "nothing left to fetch"
    errors_in_a_row = 0

    def spent() -> int:
        return client.ledger.usage().requests_total - requests_before

    def note(task: Task, outcome: str, **extra: Any) -> None:
        counts[outcome] = counts.get(outcome, 0) + 1
        log.add(
            {
                "sid": task.sid,
                "symbol": task.symbol,
                "at": now().isoformat(timespec="seconds"),
                "outcome": outcome,
                **extra,
            }
        )
        say(f"{task.symbol:<8} sid {task.sid:<10} {outcome} {extra if extra else ''}")

    for task in tasks:
        if log.finished(task.sid, task.symbol):
            continue
        if spent() >= max_requests:
            stopped = f"slice of {max_requests} requests used"
            break
        try:
            if task.status != "confirmed":
                if task.symbol not in names:
                    meta = client.meta(task.symbol)
                    names[task.symbol] = str(meta.get("name") or "")
                    write_json(layout.tiingo / "meta_names.json", names)
                if not vendor_name_fits(
                    names[task.symbol], task.symbol, names_by_cik.get(cik_of(task.sid), [])
                ):
                    if not log.has(task.sid, task.symbol, "name_mismatch"):
                        note(task, "name_mismatch", vendor_name=names[task.symbol])
                    continue
                if spent() >= max_requests:
                    stopped = f"slice of {max_requests} requests used"
                    break
            body = client.prices_csv(task.symbol, start)
            parsed = tiingo.parse_prices(body, task.sid)
        except tiingo.BudgetExhausted as err:
            stopped = f"budget: {err}"
            break
        except tiingo.Refused as err:
            stopped = f"refused by the vendor: {err}"
            break
        except LookupError:
            note(task, "not_found")
            continue
        except (ValueError, OSError) as err:
            note(task, "error", detail=str(err)[:200])
            errors_in_a_row += 1
            if errors_in_a_row >= 3:
                stopped = "three errors in a row"
                break
            continue
        errors_in_a_row = 0
        if parsed.prices.is_empty():
            note(task, "error", detail="no usable rows")
            continue
        first, last = parsed.prices["date"].min(), parsed.prices["date"].max()
        assert isinstance(first, date) and isinstance(last, date)
        outcome = "ok" if dates_match(task, first, last, start) else "wrong_security"
        note(
            task,
            outcome,
            rows=parsed.prices.height,
            first=first.isoformat(),
            last=last.isoformat(),
            bytes=len(body),
            quarantined=parsed.quarantined.height,
        )
    if stopped == "nothing left to fetch":
        stopped = "nothing left to fetch or update"
        for task, last in stale_first(tasks, log, now()):
            if spent() >= max_requests:
                stopped = f"slice of {max_requests} requests used"
                break
            try:
                body = client.update_csv(task.symbol, last + timedelta(days=1))
                fresh = tiingo.parse_prices(body, task.sid).prices
            except tiingo.BudgetExhausted as err:
                stopped = f"budget: {err}"
                break
            except tiingo.Refused as err:
                stopped = f"refused by the vendor: {err}"
                break
            except (LookupError, ValueError, OSError) as err:
                # Not final: the stored history stands and the symbol is asked again
                # after the usual wait. A symbol that has left the vendor shows up
                # in the report's staleness count.
                note(task, "update", rows=0, last=last.isoformat(), detail=str(err)[:200])
                continue
            newest = fresh["date"].max() if fresh.height else last
            assert isinstance(newest, date)
            note(task, "update", rows=fresh.height, last=max(newest, last).isoformat())
    usage = client.ledger.usage()
    return {
        "stopped": stopped,
        "requests_this_run": spent(),
        "outcomes": counts,
        "requests_last_hour": usage.requests_hour,
        "requests_last_day": usage.requests_day,
        "bytes_last_30d": usage.bytes_30d,
    }


# --- compaction: raw files -> contract tables ---------------------------------------


def current_prices_dir(layout: Layout) -> Path | None:
    pointer = layout.prices / "CURRENT"
    if not pointer.exists():
        return None
    return layout.prices / pointer.read_text(encoding="utf-8").strip()


def actions_path(layout: Layout) -> Path | None:
    """``corporate_action`` of the current version: built with the prices and
    switched with them, so the two always belong together."""
    folder = current_prices_dir(layout)
    return folder / "corporate_action.parquet" if folder is not None else None


def quarantine_path(layout: Layout) -> Path | None:
    folder = current_prices_dir(layout)
    return folder / "quarantine.parquet" if folder is not None else None


def load_actions(layout: Layout) -> pl.DataFrame:
    path = actions_path(layout)
    if path is None or not path.exists():
        return CORPORATE_ACTION.empty()
    return CORPORATE_ACTION.validate(pl.read_parquet(path))


def load_prices(layout: Layout) -> pl.DataFrame:
    """The whole ``price_daily`` table in contract order, validated. Empty if
    nothing is built.

    This reads, sorts and checks every row. On a panel of full-backfill size
    that costs seconds and gigabytes (measured numbers are in ``docs/agent/data.md``);
    code that needs a few columns or a date range should use ``scan_prices``.
    """
    folder = current_prices_dir(layout)
    if folder is None:
        return PRICE_DAILY.empty()
    parts = sorted(folder.glob("year=*.parquet"))
    if not parts:
        return PRICE_DAILY.empty()
    return PRICE_DAILY.validate(
        pl.concat([pl.read_parquet(p) for p in parts]).sort(PRICE_DAILY.order)
    )


def scan_prices(layout: Layout) -> pl.LazyFrame:
    """The stored ``price_daily`` files as a lazy frame: the fast way in.

    Rows are ordered by (sid, date) within each year file, not across years,
    and are not validated again (each year file was, against the contract,
    when written). Select the columns and filter the dates needed before
    collecting.
    """
    folder = current_prices_dir(layout)
    if folder is None or not any(folder.glob("year=*.parquet")):
        return PRICE_DAILY.empty().lazy()
    return pl.scan_parquet(str(folder / "year=*.parquet"))


def stitch(pieces: list[tuple[date, pl.DataFrame]]) -> tuple[pl.DataFrame, int]:
    """Join one security's price histories from several symbols.

    Where two symbols cover the same day (a ticker change the vendor filed both
    ways), the symbol whose history ends later wins. Returns the joined table
    and the number of overlapping days dropped.
    """
    ordered = [frame for _, frame in sorted(pieces, key=lambda p: p[0], reverse=True)]
    joined = pl.concat(ordered).unique(
        subset=["sid", "date", "source"], keep="first", maintain_order=True
    )
    return joined, sum(f.height for f in ordered) - joined.height


LAST_SCHEMA: dict[str, pl.DataType] = {
    "sid": pl.Int32(),
    "last_date": pl.Date(),
    "last_close": pl.Float64(),
}


RawIndex = tuple[dict[str, list[Path]], dict[str, list[Path]]]  # full histories, updates


def raw_index(layout: Layout) -> RawIndex:
    return tiingo.raw_index(layout.tiingo, "prices"), tiingo.raw_index(layout.tiingo, "update")


def raw_files(layout: Layout, symbol: str, index: RawIndex | None = None) -> list[Path]:
    """A symbol's stored responses: its full history, then every update."""
    if index is not None:
        fulls, updates = index[0].get(symbol, []), index[1].get(symbol, [])
    else:
        fulls = tiingo.all_raw(layout.tiingo, "prices", symbol)
        updates = tiingo.all_raw(layout.tiingo, "update", symbol)
    if not fulls:
        raise FileNotFoundError(f"raw price file for {symbol} is missing")
    return [fulls[-1], *updates]


def symbol_tables(
    layout: Layout, symbol: str, sid: int, index: RawIndex | None = None
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Prices, events and quarantined rows of one symbol: its full history and
    every later update, a newer file winning a day both hold."""
    prices, actions, bad = [], [], []
    prior: float | None = None
    for path in raw_files(layout, symbol, index):
        parsed = tiingo.parse_prices(tiingo.read_raw(path), sid, prior_close=prior)
        if parsed.prices.height:
            prior = parsed.prices["close"][-1]
        prices.append(parsed.prices)
        actions.append(parsed.actions)
        bad.append(parsed.quarantined)
    prices.reverse()
    actions.reverse()
    bad.reverse()
    return (
        pl.concat(prices)
        .unique(subset=["sid", "date", "source"], keep="first", maintain_order=True)
        .sort("date"),
        pl.concat(actions).unique(subset=["action_id"], keep="first", maintain_order=True),
        pl.concat(bad)
        .unique(subset=["date"], keep="first", maintain_order=True)
        .with_columns(pl.lit(symbol).alias("symbol")),
    )


def compact(layout: Layout, *, batch: int = 250, full: bool = False) -> dict[str, object]:
    """Rebuild ``price_daily`` and ``corporate_action`` from the stored raw files.

    Pure function of the raw files, the outcome log and the security master,
    so it can be re-run at any time. Everything goes into a fresh version
    folder: one price file per year, the events, the quarantined rows and a
    manifest. The pointer file ``CURRENT`` is switched to it last, in one
    rename, so a reader sees the old tables or the new ones, never a mixture
    and never prices from one build with events from another. The version
    before is kept until the next build, for a reader that had already opened
    it.

    Memory does not grow with the number of securities: they are read in
    batches written straight to per-year part files, and the year files are
    then put together one at a time. A security whose raw files, id and parser
    are the same as in the current version is copied from it instead of being
    parsed again (``full=True`` parses everything).
    """
    log = SymbolLog(layout.tiingo)
    security_path = layout.master / "security.parquet"
    security = pl.read_parquet(security_path) if security_path.exists() else None
    map_path = layout.master / "ticker_map.parquet"
    current: dict[tuple[int, str], int] = {}
    if map_path.exists():
        usable = pl.read_parquet(map_path).filter(
            pl.col("status").is_in(["confirmed", "provisional"]) & ~pl.col("shadowed")
        )
        current = {(cik_of(r["sid"]), r["symbol"]): r["sid"] for r in usable.iter_rows(named=True)}
    symbols_of: dict[int, list[tuple[str, date]]] = {}
    unlinked = 0
    records = log.ok()
    for record in records:
        # The id is looked up afresh: confirming a name can move a symbol to a
        # separate security (cancelled shares), and a rejected link drops out.
        sid = current.get((cik_of(record["sid"]), record["symbol"])) if current else record["sid"]
        if sid is None:
            unlinked += 1
            continue
        last_day = log.last_day(record["sid"], record["symbol"])
        assert last_day is not None
        symbols_of.setdefault(sid, []).append((record["symbol"], last_day))
    index = raw_index(layout)
    wanted = {
        sid: [
            path.name for symbol, _ in sorted(symbols) for path in raw_files(layout, symbol, index)
        ]
        for sid, symbols in symbols_of.items()
    }

    previous = current_prices_dir(layout)
    carried: set[int] = set()
    if previous is not None and not full and (previous / "manifest.json").exists():
        manifest = read_json(previous / "manifest.json")
        assert isinstance(manifest, dict)
        if manifest.get("parser") == PARSER_VERSION:
            before = manifest.get("securities") or {}
            carried = {sid for sid, names in wanted.items() if before.get(str(sid)) == names}
    keep = pl.Series("sid", sorted(carried), pl.Int32)

    version = f"v-{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
    target = layout.prices / version
    work = target / ".work"
    work.mkdir(parents=True, exist_ok=True)
    actions: list[pl.DataFrame] = []
    quarantined: list[pl.DataFrame] = []
    lasts: list[pl.DataFrame] = []
    overlap = rows_written = delistings = 0
    try:
        if carried and previous is not None:
            actions.append(
                pl.read_parquet(previous / "corporate_action.parquet").filter(
                    pl.col("sid").is_in(keep.implode())
                    & ~pl.col("source").str.starts_with("derived:")
                )
            )
            old_bad = pl.read_parquet(previous / "quarantine.parquet")
            if old_bad.width:
                quarantined.append(old_bad.filter(pl.col("sid").is_in(keep.implode())))
            lasts.append(
                pl.read_parquet(previous / "last.parquet").filter(
                    pl.col("sid").is_in(keep.implode())
                )
            )
        todo = sorted(sid for sid in wanted if sid not in carried)
        for at in range(0, len(todo), batch):
            frames = []
            for sid in todo[at : at + batch]:
                pieces: list[tuple[date, pl.DataFrame]] = []
                events: list[tuple[date, str, pl.DataFrame]] = []
                for symbol, last_day in symbols_of[sid]:
                    prices, acts, bad = symbol_tables(layout, symbol, sid, index)
                    pieces.append((last_day, prices))
                    events.append((last_day, symbol, acts))
                    if bad.height:
                        quarantined.append(bad)
                joined, dropped = stitch(pieces)
                overlap += dropped
                frames.append(joined)
                # Two symbols of one security can both report an event: the
                # symbol whose history ends later is believed, as for prices.
                events.sort(key=lambda e: (e[0], e[1]), reverse=True)
                actions.append(
                    pl.concat([e[2] for e in events]).unique(
                        subset=["action_id"], keep="first", maintain_order=True
                    )
                )
            chunk = PRICE_DAILY.conform(pl.concat(frames))
            lasts.append(
                chunk.group_by("sid")
                .agg(
                    pl.col("date").max().alias("last_date"),
                    pl.col("close").sort_by("date").last().alias("last_close"),
                )
                .select(pl.col(name).cast(kind) for name, kind in LAST_SCHEMA.items())
            )
            by_year = chunk.with_columns(pl.col("date").dt.year().alias("year"))
            for (year,), part in by_year.partition_by(
                "year", as_dict=True, include_key=False
            ).items():
                folder = work / f"year={year}"
                folder.mkdir(exist_ok=True)
                part.write_parquet(folder / f"part-{at:07d}.parquet", compression="zstd")
        years = {int(p.name[5:]) for p in work.glob("year=*")}
        if carried and previous is not None:
            years |= {int(p.stem[5:]) for p in previous.glob("year=*.parquet")}
        for year in sorted(years):
            parts = [pl.read_parquet(p) for p in sorted((work / f"year={year}").glob("*.parquet"))]
            old = previous / f"year={year}.parquet" if previous is not None else None
            if carried and old is not None and old.exists():
                parts.append(
                    pl.scan_parquet(old).filter(pl.col("sid").is_in(keep.implode())).collect()
                )
            table = PRICE_DAILY.conform(pl.concat(parts)) if parts else PRICE_DAILY.empty()
            if table.height:
                write_parquet(target / f"year={year}.parquet", table)
                rows_written += table.height
        shutil.rmtree(work, ignore_errors=True)

        # Events: the vendor's splits and dividends, plus one delisting per priced
        # security that has left the market, valued at its last close.
        events_table = (
            pl.concat([CORPORATE_ACTION.conform(a) for a in actions])
            if actions
            else CORPORATE_ACTION.empty()
        )
        last = pl.concat(lasts) if lasts else pl.DataFrame(schema=LAST_SCHEMA)
        if security is not None and last.height:
            gone = last.join(
                security.filter(pl.col("delisted").is_not_null()).select("sid", "delisted"),
                on="sid",
            ).filter((pl.col("delisted") - pl.col("last_date")).dt.total_days().abs() <= 10)
            rows = [
                {
                    "action_id": tiingo.action_id(
                        r["sid"], next_trading_day(r["last_date"]), "delisting"
                    ),
                    "sid": r["sid"],
                    "ex_date": next_trading_day(r["last_date"]),
                    "pay_date": None,
                    "kind": "delisting",
                    "ratio": None,
                    "cash": r["last_close"],
                    "other_sid": None,
                    "basis_fraction": None,
                    "other_price": None,
                    "source": "derived:last_close",
                }
                for r in gone.iter_rows(named=True)
            ]
            delistings = len(rows)
            if rows:
                events_table = pl.concat(
                    [events_table, pl.DataFrame(rows, schema=CORPORATE_ACTION.schema())]
                )
        events_table = write_table(
            target / "corporate_action.parquet", CORPORATE_ACTION, events_table
        )
        bad_rows = pl.concat(quarantined) if quarantined else pl.DataFrame()
        write_parquet(target / "quarantine.parquet", bad_rows)
        write_parquet(target / "last.parquet", last.sort("sid"))
        write_json(
            target / "manifest.json",
            {
                "parser": PARSER_VERSION,
                "securities": {str(sid): names for sid, names in sorted(wanted.items())},
            },
        )
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise
    write_text(layout.prices / "CURRENT", version + "\n")  # the switch
    keep_folders = {version, previous.name if previous is not None else version}
    for old_version in layout.prices.glob("v-*"):
        if old_version.name not in keep_folders:
            shutil.rmtree(old_version, ignore_errors=True)
    # Where the first version of this code kept them, outside any version.
    (layout.actions / "corporate_action.parquet").unlink(missing_ok=True)
    (layout.prices / "quarantine.parquet").unlink(missing_ok=True)
    return {
        "price_rows": rows_written,
        "priced_securities": len(wanted),
        "securities_parsed": len(wanted) - len(carried),
        "securities_carried_over": len(carried),
        "symbols": len(records),
        "overlap_days_dropped": overlap,
        "actions": events_table.height,
        "suspect_distributions": events_table.filter(
            pl.col("source") == tiingo.SUSPECT_SOURCE
        ).height,
        "delistings_derived": delistings,
        "price_rows_quarantined": bad_rows.height,
        "fetched_symbols_no_longer_linked": unlinked,
    }


# --- command line -----------------------------------------------------------------


def load_plan(layout: Layout, first_ciks: tuple[int, ...] = ()) -> list[Task]:
    # Ranking needs two concepts and four columns of a table of millions of rows.
    facts = (
        pl.scan_parquet(layout.fundamentals / "fundamental_pit.parquet")
        .filter(pl.col("concept").is_in(["PublicFloat", "Assets"]))
        .select("sid", "concept", "period_end", "value")
        .collect()
    )
    return plan(
        pl.read_parquet(layout.master / "ticker_map.parquet"),
        pl.read_parquet(layout.master / "security.parquet", columns=["sid", "security_type"]),
        facts,
        first_ciks=first_ciks,
    )


def status(layout: Layout) -> dict[str, object]:
    """Where the backfill stands. Reads only; safe while a run is going."""
    ledger = tiingo.Ledger(layout.tiingo, read_only=True)
    sizes = [b for _, b in ledger.ok_sizes("prices")]
    log = SymbolLog(layout.tiingo)
    progress: dict[str, dict[str, int]] = {}
    if (layout.master / "ticker_map.parquet").exists() and (
        layout.fundamentals / "fundamental_pit.parquet"
    ).exists():
        tasks = load_plan(layout)
        names = [*(f"top{size}" for size in TIERS), "all"]
        for n, name in enumerate(names):
            mine = [t for t in tasks if t.tier <= n]  # top1000 includes top500
            done = sum(log.finished(t.sid, t.symbol) for t in mine)
            progress[name] = {"symbols": len(mine), "fetched": done, "remaining": len(mine) - done}
    return {
        "usage": {k: str(v) for k, v in vars(ledger.usage()).items()},
        "budget": vars(ledger.budget),
        "progress": progress,
        "outcomes": log.latest_outcomes(),
        "mean_bytes_per_price_file": round(sum(sizes) / len(sizes)) if sizes else None,
    }


def run_once(
    layout: Layout,
    *,
    max_requests: int,
    first_ciks: tuple[int, ...] = (),
    transport: http.Transport = http.urllib_transport,
) -> int:
    """One scheduled run, start to finish. Returns 0 unless it crashes:
    "another copy is running" and "the budget is spent" are normal ends, each
    leaving one line in the run log and touching nothing else."""
    from . import build

    started = time.perf_counter()
    try:
        with exclusive(build.pipeline_lock(layout), "backfill run"):
            ledger = tiingo.Ledger(layout.tiingo)
            try:
                ledger.check(0)
            except tiingo.BudgetExhausted as err:
                build.record_run(layout, "backfill", started, {"stopped": f"budget: {err}"})
                return 0
            load_secrets()
            client = tiingo.Client(
                layout.tiingo,
                require("TIINGO_API_KEY"),
                ledger,
                transport=transport,
                throttle=http.Throttle(1.0),
            )
            links = CompanyLinks.load(layout.master / "company_links.json")
            names = company_names(pl.read_parquet(layout.sec_cache / "companies.parquet"), links)
            result = run(
                layout, client, load_plan(layout, first_ciks), names, max_requests=max_requests
            )
            build.record_run(layout, "backfill", started, result)
            if not result["outcomes"]:
                return 0  # nothing new on disk: the tables are already current
            for step in ("master", "prices"):
                step_started = time.perf_counter()
                build.record_run(layout, step, step_started, build.STEPS[step](layout))
    except LockHeld as held:
        build.record_run(layout, "backfill", started, {"stopped": f"not started: {held}"})
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resumable price backfill.")
    parser.add_argument("command", choices=["plan", "run", "status"])
    parser.add_argument("--max-requests", type=int, default=40, help="requests in this run")
    parser.add_argument("--top", type=int, default=30, help="rows to show for plan")
    parser.add_argument("--ciks", default="", help="comma-separated company ids to fetch first")
    args = parser.parse_args(argv)
    layout = Layout()
    first = tuple(int(c) for c in args.ciks.split(",") if c.strip())
    if args.command == "status":
        print(json.dumps(status(layout), indent=1))
        return 0
    if args.command == "run":
        return run_once(layout, max_requests=args.max_requests, first_ciks=first)
    tasks = load_plan(layout, first)
    log = SymbolLog(layout.tiingo)
    todo = [t for t in tasks if not log.finished(t.sid, t.symbol)]
    print(f"{len(todo):,} symbols to fetch of {len(tasks):,} planned")
    for task in todo[: args.top]:
        print(
            f"{task.symbol:<8} sid {task.sid:<10} rank {task.rank:<6} {task.status:<11} "
            f"{task.vendor_start} to {task.vendor_end}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
