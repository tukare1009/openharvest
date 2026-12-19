"""Point-in-time fundamentals (``fundamental_pit``) from EDGAR ``companyfacts.zip``.

Every reported value is kept with the time the SEC accepted the filing it
came from, so a query "as of day t" can never see a number before it was
public. The archive gives only a filing *date* per fact; the acceptance time
comes from the filing list in ``submissions.zip``, joined on the accession
number.

What is stored:

- One row per (security, concept, period, filing) **when the value is new**:
  the first report of a period, and every later filing that reports a
  different value for it (a restatement). A later filing that repeats the
  value already known adds nothing to any as-of query and is not stored.
- Concepts are the small set a fundamental risk model needs. Each maps to an
  ordered list of XBRL tags; within one filing the first tag present wins.
  ``CONCEPTS`` is the full mapping and ``docs/data.md`` explains the choices.
- Company-level facts attach to the company's primary security
  (``master.primary_sid``). A company that changed CIK keeps one security:
  facts filed under each CIK go to it for the days that CIK was the listed
  company (``master.CompanyLinks``), each with its own acceptance time.
- ``accepted_estimated`` marks a row whose acceptance time is not the SEC's
  own: the filing is missing from the filing list, or carries a placeholder
  time. Such a row counts as public on the next trading day.

The archive is read one company at a time and reduced in chunks that go
straight to disk, so peak memory does not grow with the archive.
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, time
from pathlib import Path
from typing import Any

import polars as pl

from ..schemas import FUNDAMENTAL_PIT
from . import sec
from .filings import placeholder_time
from .master import SID_SLOTS, CompanyLinks
from .paths import Layout
from .store import write_json, write_parquet, write_table
from .tradingdays import is_trading_day, next_trading_day


@dataclass(frozen=True)
class Concept:
    name: str
    unit: str  # preferred unit; another is taken only when this one is absent
    tags: tuple[tuple[str, str], ...]  # (taxonomy, tag), highest priority first


CONCEPTS: tuple[Concept, ...] = (
    # Shares. The cover-page count is dated a few days before the filing and is
    # the freshest; the balance-sheet count is dated at the period end.
    Concept(
        "SharesOutstanding",
        "shares",
        (
            ("dei", "EntityCommonStockSharesOutstanding"),
            ("us-gaap", "CommonStockSharesOutstanding"),
        ),
    ),
    Concept(
        "SharesWeightedBasic",
        "shares",
        (("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic"),),
    ),
    Concept("PublicFloat", "USD", (("dei", "EntityPublicFloat"),)),
    Concept(
        "Equity",
        "USD",
        (
            ("us-gaap", "StockholdersEquity"),
            ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
        ),
    ),
    Concept(
        "NetIncome",
        "USD",
        (
            ("us-gaap", "NetIncomeLoss"),
            ("us-gaap", "ProfitLoss"),
            ("us-gaap", "NetIncomeLossAvailableToCommonStockholdersBasic"),
        ),
    ),
    Concept(
        "Revenue",
        "USD",
        (
            ("us-gaap", "Revenues"),
            ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"),
            ("us-gaap", "RevenueFromContractWithCustomerIncludingAssessedTax"),
            ("us-gaap", "SalesRevenueNet"),
            ("us-gaap", "SalesRevenueGoodsNet"),
            ("us-gaap", "SalesRevenueServicesNet"),
        ),
    ),
    Concept("OperatingIncome", "USD", (("us-gaap", "OperatingIncomeLoss"),)),
    Concept("Assets", "USD", (("us-gaap", "Assets"),)),
    Concept("Liabilities", "USD", (("us-gaap", "Liabilities"),)),
    Concept(
        "LongTermDebt",
        "USD",
        (
            ("us-gaap", "LongTermDebt"),
            ("us-gaap", "LongTermDebtNoncurrent"),
            ("us-gaap", "LongTermDebtAndCapitalLeaseObligations"),
        ),
    ),
    Concept(
        "DebtCurrent",
        "USD",
        (
            ("us-gaap", "DebtCurrent"),
            ("us-gaap", "LongTermDebtCurrent"),
            ("us-gaap", "ShortTermBorrowings"),
        ),
    ),
    Concept(
        "Cash",
        "USD",
        (
            ("us-gaap", "CashAndCashEquivalentsAtCarryingValue"),
            ("us-gaap", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"),
            ("us-gaap", "Cash"),
        ),
    ),
    Concept(
        "DividendsPaid",
        "USD",
        (
            ("us-gaap", "PaymentsOfDividendsCommonStock"),
            ("us-gaap", "PaymentsOfDividends"),
            ("us-gaap", "DividendsCommonStockCash"),
        ),
    ),
    Concept(
        "DividendsPerShare",
        "USD/shares",
        (
            ("us-gaap", "CommonStockDividendsPerShareDeclared"),
            ("us-gaap", "CommonStockDividendsPerShareCashPaid"),
        ),
    ),
    Concept(
        "OperatingCashFlow",
        "USD",
        (
            ("us-gaap", "NetCashProvidedByUsedInOperatingActivities"),
            ("us-gaap", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"),
        ),
    ),
)

RAW_SCHEMA: dict[str, pl.DataType] = {
    "cik": pl.Int64(),
    "concept": pl.String(),
    "priority": pl.Int8(),
    "start": pl.String(),
    "end": pl.String(),
    "value": pl.Float64(),
    "unit": pl.String(),
    "accession": pl.String(),
    "form": pl.String(),
    "filed": pl.String(),
}


def company_rows(cik: int, doc: dict[str, Any]) -> Iterator[tuple[Any, ...]]:
    """Raw fact rows of one company's ``companyfacts`` JSON, for ``CONCEPTS`` only."""
    facts = doc.get("facts") or {}
    for concept in CONCEPTS:
        for priority, (taxonomy, tag) in enumerate(concept.tags):
            units = ((facts.get(taxonomy) or {}).get(tag) or {}).get("units") or {}
            if not units:
                continue
            unit = (
                concept.unit if concept.unit in units else max(units, key=lambda u: len(units[u]))
            )
            for fact in units[unit]:
                value = fact.get("val")
                if value is None or not fact.get("end") or not fact.get("accn"):
                    continue
                yield (
                    cik,
                    concept.name,
                    priority,
                    fact.get("start"),
                    fact["end"],
                    float(value),
                    unit,
                    fact["accn"],
                    fact.get("form") or "",
                    fact.get("filed") or "",
                )


def available_dates(pairs: pl.DataFrame) -> pl.DataFrame:
    """Map each distinct ``(day, late)`` to the first trading day the value was
    public before the close: ``day`` itself if it is a trading day and the
    filing was not late, else the next trading day."""
    out = [
        day if (not late and is_trading_day(day)) else next_trading_day(day)
        for day, late in zip(pairs["day"].to_list(), pairs["late"].to_list(), strict=True)
    ]
    return pairs.with_columns(pl.Series("available", out, pl.Date))


@dataclass
class Reduced:
    table: pl.DataFrame  # contract columns plus ``cik``; not yet filtered to known securities
    quarantine: pl.DataFrame
    stats: dict[str, int]


PERIODS_SCHEMA: dict[str, pl.DataType] = {
    "cik": pl.Int64(),
    "link_sid": pl.Int64(),
    "not_before": pl.Date(),
    "not_after": pl.Date(),
}


def periods_frame(links: CompanyLinks | None) -> pl.DataFrame:
    return pl.DataFrame(links.periods() if links else [], schema=PERIODS_SCHEMA, orient="row")


def reduce(
    raw: pl.DataFrame, filings: pl.DataFrame, periods: pl.DataFrame | None = None
) -> Reduced:
    """Turn raw fact rows into point-in-time rows. Pure; used per chunk of
    companies (every CIK of one security must be in the same chunk).

    ``filings`` needs ``cik``, ``accession`` and ``accepted`` (UTC).
    ``periods`` (``periods_frame``) says which security a CIK that was
    replaced, or that replaced another, reports for and over which days.
    """
    stats = dict.fromkeys(
        (
            "raw_facts",
            "accepted_time_missing",
            "accepted_time_placeholder",
            "duplicate_tags_dropped",
            "repeats_dropped",
            "quarantined",
            "outside_company_period",
        ),
        0,
    )
    stats["raw_facts"] = raw.height
    frame = raw.with_columns(
        pl.col("end").str.to_date("%Y-%m-%d", strict=False).alias("period_end"),
        pl.col("start").str.to_date("%Y-%m-%d", strict=False).alias("start_date"),
        pl.col("filed").str.to_date("%Y-%m-%d", strict=False).alias("filed_date"),
    ).with_columns(pl.coalesce("start_date", "period_end").alias("period_start"))
    frame = frame.join(
        filings.select("cik", "accession", "accepted").unique(subset=["cik", "accession"]),
        on=["cik", "accession"],
        how="left",
    )
    # A fact whose filing is not in the filing list gets the last second of its
    # filing date in New York: it then counts as public on the next trading day.
    estimated = (
        pl.col("filed_date")
        .cast(pl.Datetime("us"))
        .dt.replace_time_zone("America/New_York")
        .dt.offset_by("1d")
        .dt.offset_by("-1s")
        .dt.convert_time_zone("UTC")
    )
    missing = pl.col("accepted").is_null()
    stats["accepted_time_missing"] = frame.filter(missing).height
    frame = frame.with_columns(
        missing.alias("estimated"),
        pl.when(missing).then(estimated).otherwise(pl.col("accepted")).alias("accepted"),
    )
    local = pl.col("accepted").dt.convert_time_zone("America/New_York")
    frame = frame.with_columns(placeholder_time(pl.col("accepted")).alias("placeholder"))
    stats["accepted_time_placeholder"] = frame.filter(
        pl.col("placeholder") & ~pl.col("estimated")
    ).height
    frame = frame.with_columns(
        local.dt.date().alias("day"),
        (pl.col("estimated") | pl.col("placeholder") | (local.dt.time() >= time(16, 0))).alias(
            "late"
        ),
    )
    pairs = frame.select("day", "late").unique().drop_nulls()
    frame = frame.join(available_dates(pairs), on=["day", "late"], how="left")
    frame = frame.join(
        periods if periods is not None else periods_frame(None), on="cik", how="left"
    ).with_columns(pl.coalesce("link_sid", pl.col("cik") * SID_SLOTS).alias("sid"))
    # A CIK that was replaced often files on as a subsidiary; from the day the
    # new company reports, those filings are not the listed company's.
    inside = (pl.col("not_before").is_null() | (pl.col("day") >= pl.col("not_before"))) & (
        pl.col("not_after").is_null() | (pl.col("day") < pl.col("not_after"))
    )
    stats["outside_company_period"] = frame.filter(~inside).height
    frame = frame.filter(inside | pl.col("day").is_null())

    reason = (
        pl.when(pl.col("period_end").is_null() | pl.col("accepted").is_null())
        .then(pl.lit("unreadable date"))
        .when(~pl.col("value").is_finite())
        .then(pl.lit("value not finite"))
        .when(pl.col("period_start") > pl.col("period_end"))
        .then(pl.lit("period starts after it ends"))
        .when(pl.col("available") <= pl.col("period_end"))
        .then(pl.lit("filed before the period ended"))
        .otherwise(None)
        .alias("reason")
    )
    frame = frame.with_columns(reason)
    quarantine = frame.filter(pl.col("reason").is_not_null()).select(
        "cik", "concept", "start", "end", "value", "unit", "accession", "form", "filed", "reason"
    )
    stats["quarantined"] = quarantine.height
    good = frame.filter(pl.col("reason").is_null())

    period = ["sid", "concept", "period_start", "period_end"]
    best = good.sort("priority").unique(subset=[*period, "accession"], keep="first")
    stats["duplicate_tags_dropped"] = good.height - best.height
    ordered = best.sort([*period, "accepted", "accession"])
    changed = ordered.filter(
        (pl.col("value") != pl.col("value").shift(1).over(period)).fill_null(True)
    )
    stats["repeats_dropped"] = ordered.height - changed.height
    table = changed.select(
        "sid",
        "cik",
        "concept",
        "period_start",
        "period_end",
        "accepted",
        "accession",
        "available",
        "value",
        "unit",
        "form",
        (pl.col("estimated") | pl.col("placeholder")).alias("accepted_estimated"),
    )
    return Reduced(table, quarantine, stats)


def as_of(table: pl.DataFrame, day: date) -> pl.DataFrame:
    """The latest value of each (security, concept, period) public by the close
    of ``day``. Rows that became available later are invisible."""
    key = ["sid", "concept", "period_start", "period_end"]
    return (
        table.filter(pl.col("available") <= day)
        .sort([*key, "accepted", "accession"])
        .unique(subset=key, keep="last", maintain_order=True)
    )


def build(layout: Layout, *, chunk: int = 300) -> dict[str, object]:
    """Build ``fundamental_pit`` from the bulk archive. Returns run statistics.

    Each chunk of companies is reduced, validated against the contract and
    written to its own part file; the parts are then streamed into the final
    file. Nothing larger than one chunk is ever held in memory. Chunks arrive
    in rising company order, which is checked, so validated parts in sequence
    make a validated whole.
    """
    archive_path = layout.sec_bulk / "companyfacts.zip"
    filings = pl.read_parquet(
        layout.sec_cache / "filings.parquet", columns=["cik", "accession", "accepted"]
    )
    security = pl.read_parquet(layout.master / "security.parquet", columns=["sid"])
    known = security["sid"]
    links = CompanyLinks.load(layout.master / "company_links.json")
    periods = periods_frame(links)
    out_dir = layout.fundamentals
    for leftover in out_dir.glob(".parts-*"):  # a build that was killed; builds hold the lock
        shutil.rmtree(leftover, ignore_errors=True)
    work = out_dir / f".parts-{uuid.uuid4().hex[:8]}"
    work.mkdir(parents=True)
    part_files: list[Path] = []
    quarantines: list[pl.DataFrame] = []
    totals: dict[str, int] = {}
    counts = {"companies": 0, "unknown_companies": 0, "unknown_rows": 0, "rows": 0}
    sids_seen = 0
    last_sid = -1

    def flush(rows: list[tuple[Any, ...]], ciks: list[int]) -> None:
        nonlocal last_sid, sids_seen
        if not rows:
            return
        raw = pl.DataFrame(rows, schema=RAW_SCHEMA, orient="row")
        done = reduce(raw, filings.filter(pl.col("cik").is_in(ciks)), periods)
        for name, count in done.stats.items():
            totals[name] = totals.get(name, 0) + count
        table = done.table.with_columns(pl.col("sid").cast(pl.Int32))
        keep = table.filter(pl.col("sid").is_in(known.implode()))
        counts["unknown_rows"] += table.height - keep.height
        counts["unknown_companies"] += table.filter(~pl.col("sid").is_in(known.implode()))[
            "cik"
        ].n_unique()
        quarantines.append(done.quarantine)
        if keep.is_empty():
            return
        part = FUNDAMENTAL_PIT.conform(keep.select([c.name for c in FUNDAMENTAL_PIT.columns]))
        low = part["sid"].min()
        assert isinstance(low, int)
        if low <= last_sid:
            raise ValueError("fundamentals chunks are not in security order; cannot stream")
        high = part["sid"].max()
        assert isinstance(high, int)
        last_sid = high
        sids_seen += part["sid"].n_unique()
        counts["rows"] += part.height
        path = work / f"part-{len(part_files):05d}.parquet"
        part.write_parquet(path, compression="zstd", statistics=True)
        part_files.append(path)

    try:
        rows: list[tuple[Any, ...]] = []
        ciks: list[int] = []
        with zipfile.ZipFile(archive_path) as archive:
            # In order of the security the facts go to, so that every CIK of one
            # security lands in one chunk and the parts come out in sid order.
            members = sorted(
                (links.home(cik), cik, name)
                for name in archive.namelist()
                if (cik := sec.member_cik(name)) is not None
            )
            previous_home = -1
            for home, cik, name in members:
                if len(ciks) >= chunk and home != previous_home:
                    flush(rows, ciks)
                    rows, ciks = [], []
                rows.extend(company_rows(cik, json.loads(archive.read(name))))
                ciks.append(cik)
                previous_home = home
                counts["companies"] += 1
        flush(rows, ciks)
        final = out_dir / "fundamental_pit.parquet"
        if part_files:
            staged = work / "fundamental_pit.parquet"
            pl.scan_parquet(part_files).sink_parquet(
                staged, compression="zstd", statistics=True, maintain_order=True
            )
            written = pl.scan_parquet(staged).select(pl.len()).collect().item()
            if written != counts["rows"]:
                raise ValueError(f"wrote {written} rows, expected {counts['rows']}")
            os.replace(staged, final)
        else:
            write_table(final, FUNDAMENTAL_PIT, FUNDAMENTAL_PIT.empty())
    finally:
        shutil.rmtree(work, ignore_errors=True)
    quarantine = pl.concat(quarantines) if quarantines else pl.DataFrame()
    write_parquet(out_dir / "quarantine.parquet", quarantine)
    stats: dict[str, object] = {
        "companies_read": counts["companies"],
        "rows": counts["rows"],
        "securities": sids_seen,
        "companies_without_security": counts["unknown_companies"],
        "rows_without_security": counts["unknown_rows"],
        **totals,
    }
    write_json(out_dir / "stats.json", stats)
    return stats
