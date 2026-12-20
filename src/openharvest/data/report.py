"""The data quality report: generated from what is on disk, never hand-written.

    uv run python -m openharvest.data.report

Writes ``data/reports/quality.json`` and ``data/reports/quality.md``. Every
number is computed here from the tables; a section whose input does not exist
yet says so instead of showing zeros. The command exits non-zero if any table
breaks its contract.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from ..schemas import (
    ACTION_PROVENANCE,
    CORPORATE_ACTION,
    FUNDAMENTAL_PIT,
    PRICE_DAILY,
    SECURITY,
    SHARE_COUNT,
    TICKER_HISTORY,
    ContractError,
    Table,
)
from . import curated, moves, reconcile, shares, tiingo
from .backfill import (
    REFRESH_AFTER_DAYS,
    SymbolLog,
    actions_path,
    clean_floats,
    current_prices_dir,
    load_actions,
    load_plan,
    load_provenance,
    quarantine_path,
    scan_prices,
)
from .paths import Layout
from .store import read_json, write_json, write_text
from .tradingdays import is_trading_day, next_trading_day

FIRST_YEAR = 2009
TOP_SIZES = (500, 1000)
STALE_RUN = 5  # this many trading days in a row with an unchanged close and no volume


def validate_file(table: Table, path: Path, *, batch: int = 1_000_000) -> dict[str, Any]:
    """Validate a stored table against its contract in bounded memory.

    Each batch of rows is validated on its own, and the last key of one batch
    must sort before the first key of the next, which together prove the
    whole file sorted and free of duplicate keys. Only tables whose sort order
    starts with their key columns can be checked this way; the others are small
    and are loaded whole.
    """
    if not path.exists():
        return {"present": False}
    rows = pl.scan_parquet(path).select(pl.len()).collect().item()
    streamable = set(table.key) >= set(table.order)
    try:
        if not streamable or rows <= batch:
            table.validate(pl.read_parquet(path))
        else:
            previous: tuple[Any, ...] | None = None
            for offset in range(0, rows, batch):
                part = pl.scan_parquet(path).slice(offset, batch).collect()
                table.validate(part)
                first = part.select(table.order).row(0)
                if previous is not None and not previous < first:
                    raise ContractError(
                        f"{table.name}: not sorted or duplicate key at row {offset}"
                    )
                previous = part.select(table.order).row(-1)
    except ContractError as err:
        return {"present": True, "rows": rows, "valid": False, "error": str(err)[:300]}
    return {"present": True, "rows": rows, "valid": True}


def years(first: int = FIRST_YEAR) -> list[int]:
    return list(range(first, datetime.now(UTC).year + 1))


def master_section(layout: Layout) -> dict[str, Any]:
    security = pl.read_parquet(layout.master / "security.parquet")
    ticker_map = pl.read_parquet(layout.master / "ticker_map.parquet")
    history = pl.read_parquet(layout.master / "ticker_history.parquet")
    gone = security.filter(pl.col("delisted").is_not_null())
    by_year = (
        gone.with_columns(pl.col("delisted").dt.year().alias("year"))
        .group_by("year")
        .agg(
            pl.len().alias("left_the_market"),
            pl.col("listed").is_not_null().sum().alias("with_a_ticker_and_price_dates"),
        )
        .sort("year")
        .filter(pl.col("year") >= FIRST_YEAR)
    )
    in_history = set(history["sid"].to_list())
    live = security.filter(pl.col("delisted").is_null())
    return {
        "securities": security.height,
        "companies": security["cik"].n_unique(),
        "listed_now": live.height,
        "left_the_market": gone.height,
        "left_with_no_ticker_found": gone.filter(~pl.col("sid").is_in(list(in_history))).height,
        "by_type": dict(security.group_by("security_type").len().sort("security_type").iter_rows()),
        "delist_reason": {
            str(k): v
            for k, v in gone.group_by("delist_reason").len().sort("delist_reason").iter_rows()
        },
        "ticker_intervals": history.height,
        "tickers_used_by_more_than_one_security": history.group_by("ticker")
        .agg(pl.col("sid").n_unique().alias("n"))
        .filter(pl.col("n") > 1)
        .height,
        "ticker_links": [
            {"method": m, "status": s, "hidden_by_reuse": h, "count": n}
            for m, s, h, n in ticker_map.group_by("method", "status", "shadowed")
            .len()
            .sort("method", "status", "shadowed")
            .iter_rows()
        ],
        "listed_tickers_with_no_vendor_row": ticker_map.filter(
            (pl.col("method") == "snapshot") & pl.col("symbol").is_null()
        ).height,
        "left_by_year": by_year.to_dicts(),
        "build_stats": json.loads((layout.master / "stats.json").read_text(encoding="utf-8")),
        "successor_candidates": pl.read_parquet(
            layout.master / "successor_candidates.parquet"
        ).height,
    }


def fundamentals_section(layout: Layout) -> dict[str, Any]:
    path = layout.fundamentals / "fundamental_pit.parquet"
    scan = pl.scan_parquet(path)
    coverage = (
        scan.with_columns(pl.col("period_end").dt.year().alias("year"))
        .filter(pl.col("year") >= FIRST_YEAR)
        .group_by("year", "concept")
        .agg(pl.col("sid").n_unique().alias("securities"))
        .collect()
        .pivot(on="concept", index="year", values="securities")
        .sort("year")
        .fill_null(0)
    )
    restated = (
        scan.group_by("sid", "concept", "period_start", "period_end")
        .agg(pl.len().alias("n"))
        .filter(pl.col("n") > 1)
        .select(pl.len())
        .collect()
        .item()
    )
    lag = (
        scan.filter(pl.col("form").is_in(["10-K", "10-Q"]) & (pl.col("concept") == "Assets"))
        .select((pl.col("available") - pl.col("period_end")).dt.total_days().alias("lag"))
        .select(
            pl.col("lag").median().alias("median"),
            pl.col("lag").quantile(0.05).alias("p05"),
            pl.col("lag").quantile(0.95).alias("p95"),
        )
        .collect()
        .to_dicts()[0]
    )
    must_be_positive = ["SharesOutstanding", "SharesWeightedBasic", "PublicFloat", "Assets"]
    not_positive = dict(
        scan.filter(pl.col("concept").is_in(must_be_positive) & (pl.col("value") <= 0))
        .group_by("concept")
        .len()
        .sort("concept")
        .collect()
        .iter_rows()
    )
    quarantine_path = layout.fundamentals / "quarantine.parquet"
    quarantine = pl.read_parquet(quarantine_path) if quarantine_path.exists() else pl.DataFrame()
    reasons = (
        dict(quarantine.group_by("reason").len().sort("reason").iter_rows())
        if quarantine.height
        else {}
    )
    floats = clean_floats(scan.filter(pl.col("concept").is_in(["PublicFloat", "Assets"])).collect())
    return {
        "coverage_by_period_year": coverage.to_dicts(),
        "periods_with_a_restatement": restated,
        "days_from_period_end_to_available_assets": lag,
        "values_not_positive_where_they_should_be": not_positive,
        "point_in_time_quarantine": reasons,
        "public_float_values_taken_as_misreported": floats.filter(pl.col("suspect")).height,
        "build_stats": json.loads((layout.fundamentals / "stats.json").read_text(encoding="utf-8")),
    }


def trading_days(first: date, last: date) -> Iterator[date]:
    day = first
    while day <= last:
        if is_trading_day(day):
            yield day
        day += timedelta(days=1)


# Per-security passes (a sort by security and day) are done on this many rows
# at a time: the full panel sorted at once took over 6 GB.
ROWS_PER_PASS = 4_000_000


def by_security_group(prices: pl.LazyFrame, rows: int) -> Iterator[pl.LazyFrame]:
    """The price rows in slices that each hold whole securities."""
    groups = max(1, -(-rows // ROWS_PER_PASS))
    if groups == 1:
        yield prices
        return
    for k in range(groups):
        yield prices.filter(pl.col("sid") % groups == k)


def price_section(layout: Layout, prices: pl.LazyFrame) -> dict[str, Any]:
    """Counts over the price table, each computed by a scan of the columns it
    needs, so the whole table is never held at once."""
    rows = prices.select(pl.len()).collect().item()
    if not rows:
        return {"present": False}
    by_year = (
        prices.group_by(pl.col("date").dt.year().alias("year"))
        .agg(pl.col("sid").n_unique().alias("securities"), pl.len().alias("rows"))
        .sort("year")
        .collect()
    )
    spans = (
        prices.group_by("sid")
        .agg(
            pl.col("date").min().alias("first"),
            pl.col("date").max().alias("last"),
            pl.len().alias("rows"),
        )
        .collect()
    )
    # Trading days a security should have between its first and last day: the
    # difference of the two days' positions in the calendar.
    days = list(trading_days(spans["first"].min(), spans["last"].max()))  # type: ignore[arg-type]
    calendar = pl.DataFrame(
        {"date": days, "n": range(len(days))}, schema={"date": pl.Date(), "n": pl.Int64()}
    )
    gaps = (
        spans.join(calendar.rename({"date": "first", "n": "n_first"}), on="first", how="left")
        .join(calendar.rename({"date": "last", "n": "n_last"}), on="last", how="left")
        .with_columns((pl.col("n_last") - pl.col("n_first") + 1 - pl.col("rows")).alias("gap"))
        # A first or last day that is not a trading day has no position: count it.
        .with_columns(pl.col("gap").fill_null(-1).alias("missing_days"))
        .filter(pl.col("missing_days") != 0)
        .sort("missing_days", descending=True)
    )
    flat = (pl.col("close") == pl.col("close").shift(1).over("sid")) & (
        pl.col("volume").fill_null(0) == 0
    )
    run_id = (~flat).cum_sum().over("sid")
    stale = pl.concat(
        [
            part.select("sid", "date", "close", "volume")
            .sort("sid", "date")
            .with_columns(flat.alias("flat"), run_id.alias("run"))
            .filter(pl.col("flat"))
            .group_by("sid", "run")
            .agg(pl.len().alias("days"), pl.col("date").min().alias("from"))
            .filter(pl.col("days") >= STALE_RUN)
            .collect()
            for part in by_security_group(prices, rows)
        ]
    )
    counts = prices.select(
        (pl.col("volume") == 0).sum().alias("zero_volume"),
        pl.col("open").is_null().sum().alias("no_open"),
    ).collect()
    bad_path = quarantine_path(layout)
    quarantine = (
        pl.read_parquet(bad_path) if bad_path is not None and bad_path.exists() else pl.DataFrame()
    )
    return {
        "present": True,
        "rows": rows,
        "securities": spans.height,
        "first_day": str(spans["first"].min()),
        "last_day": str(spans["last"].max()),
        "by_year": by_year.to_dicts(),
        "securities_with_missing_trading_days": gaps.height,
        "missing_trading_days": int(gaps.filter(pl.col("missing_days") > 0)["missing_days"].sum()),
        "worst_gaps": gaps.head(10).select("sid", "first", "last", "missing_days").to_dicts(),
        "stale_runs": stale.height,
        "stale_days": int(stale["days"].sum()) if stale.height else 0,
        "securities_with_a_stale_run": stale["sid"].n_unique() if stale.height else 0,
        "zero_volume_days": int(counts["zero_volume"][0]),
        "rows_without_open_high_low": int(counts["no_open"][0]),
        "rows_quarantined": dict(quarantine.group_by("reason").len().iter_rows())
        if quarantine.height
        else {},
        **freshness(layout),
    }


def freshness(layout: Layout) -> dict[str, Any]:
    """How far behind the stored prices of listed symbols are.

    A listed symbol is stale when its last stored day is more than
    ``backfill.REFRESH_AFTER_DAYS`` before the last day of the vendor's own
    list. The backfill updates the stalest first once nothing is left to
    fetch for the first time.
    """
    try:
        tasks = load_plan(layout)
    except FileNotFoundError:
        return {}
    log = SymbolLog(layout.tiingo)
    newest = max((t.vendor_end for t in tasks), default=None)
    behind: list[int] = []
    for task in tasks:
        last = log.last_day(task.sid, task.symbol)
        if (
            task.live
            and last is not None
            and newest is not None
            and log.has(task.sid, task.symbol, "ok")
        ):
            behind.append((newest - last).days)
    return {
        "listed_symbols_stored": len(behind),
        "listed_symbols_stale": sum(d > REFRESH_AFTER_DAYS for d in behind),
        "listed_symbols_days_behind_max": max(behind, default=0),
        "vendor_list_last_day": str(newest) if newest else None,
    }


def universe_section(layout: Layout, prices: pl.LazyFrame) -> dict[str, Any]:
    """How much of each year's largest companies (by reported public float) has
    prices: the coverage a top-500 index needs, dead companies included."""
    fundamentals = (
        pl.scan_parquet(layout.fundamentals / "fundamental_pit.parquet")
        .filter(pl.col("concept").is_in(["PublicFloat", "Assets"]))
        .collect()
    )
    floats = clean_floats(fundamentals).with_columns(
        pl.col("value").rank("ordinal", descending=True).over("year").alias("rank")
    )
    # A company is keyed by the CIK its security ids are numbered under.
    security = pl.read_parquet(layout.master / "security.parquet").with_columns(
        (pl.col("sid") // 100).cast(pl.Int64).alias("cik")
    )
    ticker_map = pl.read_parquet(layout.master / "ticker_map.parquet").with_columns(
        (pl.col("sid") // 100).cast(pl.Int64).alias("cik")
    )
    reachable = set(
        ticker_map.filter(
            pl.col("symbol").is_not_null()
            & ~pl.col("shadowed")
            & pl.col("status").is_in(["confirmed", "provisional"])
        )["cik"].to_list()
    )
    hidden = set(ticker_map.filter(pl.col("shadowed"))["cik"].to_list()) - reachable
    candidates = (
        set(ticker_map.filter(pl.col("status") == "candidate")["cik"].to_list()) - reachable
    )
    listed_now = set(security.filter(pl.col("delisted").is_null())["cik"].to_list())
    priced = (
        prices.select(
            (pl.col("sid") // 100).cast(pl.Int64).alias("cik"),
            pl.col("date").dt.year().alias("year"),
        )
        .unique()
        .collect()
    )
    priced_pairs = set(priced.iter_rows())
    rows = []
    for year in years():
        line: dict[str, Any] = {"year": year}
        for size in TOP_SIZES:
            top = floats.filter((pl.col("year") == year) & (pl.col("rank") <= size))[
                "cik"
            ].to_list()
            if not top:
                continue
            line[f"top{size}"] = len(top)
            line[f"top{size}_gone_since"] = sum(c not in listed_now for c in top)
            line[f"top{size}_priced"] = sum((c, year) in priced_pairs for c in top)
            line[f"top{size}_reachable"] = sum(c in reachable for c in top)
            line[f"top{size}_hidden_by_ticker_reuse"] = sum(c in hidden for c in top)
            line[f"top{size}_candidate_only"] = sum(c in candidates for c in top)
            line[f"top{size}_no_ticker_found"] = sum(
                c not in reachable and c not in hidden and c not in candidates for c in top
            )
        rows.append(line)
    return {"by_year": rows}


def tiingo_section(layout: Layout) -> dict[str, Any]:
    if not (layout.tiingo / "ledger.jsonl").exists():
        return {"present": False}
    ledger = tiingo.Ledger(layout.tiingo, read_only=True)
    usage = ledger.usage()
    sizes = sorted(b for _, b in ledger.ok_sizes("prices"))
    metas = [b for _, b in ledger.ok_sizes("meta")]
    outcomes = SymbolLog(layout.tiingo).latest_outcomes()
    kinds: dict[str, int] = {}
    for entry in ledger.entries.values():
        kinds[f"{entry.kind}:{entry.outcome}"] = kinds.get(f"{entry.kind}:{entry.outcome}", 0) + 1
    return {
        "present": True,
        "requests_total": usage.requests_total,
        "bytes_total": usage.bytes_total,
        "requests_by_kind_and_outcome": dict(sorted(kinds.items())),
        "price_files": len(sizes),
        "bytes_per_price_file_mean": round(sum(sizes) / len(sizes)) if sizes else None,
        "bytes_per_price_file_median": sizes[len(sizes) // 2] if sizes else None,
        "bytes_per_price_file_max": sizes[-1] if sizes else None,
        "bytes_per_name_lookup_mean": round(sum(metas) / len(metas)) if metas else None,
        "symbol_outcomes": outcomes,
        "budget": vars(ledger.budget),
    }


def timings(layout: Layout) -> dict[str, Any]:
    path = layout.reports / "runs.jsonl"
    latest: dict[str, Any] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            latest[record["step"]] = {
                k: record[k] for k in ("at", "seconds", "peak_rss_mb", "code") if k in record
            }
    return latest


LARGE_DISTRIBUTION = 0.10  # a "cash dividend" above this share of the prior close


def action_section(layout: Layout, prices: pl.LazyFrame) -> dict[str, Any]:
    """Counts of corporate actions, and cash dividends too large to be ordinary.

    The price vendor reports spin-offs and share distributions as cash
    dividends (Alphabet's 2014 class C shares arrive as a dividend of 568 a
    share). They are stored under the source ``tiingo:suspect_distribution``;
    this recomputes the test from the tables, as a check on that marking.
    """
    path = actions_path(layout)
    if path is None or not path.exists():
        return {"present": False}
    actions = pl.read_parquet(path)
    dividends = actions.filter(pl.col("kind") == "cash_dividend")
    rows = prices.select(pl.len()).collect().item()
    prior = pl.concat(
        [
            part.select("sid", "date", "close")
            .sort("sid", "date")
            .select(
                "sid",
                pl.col("date").alias("ex_date"),
                pl.col("close").shift(1).over("sid").alias("prior_close"),
            )
            .join(dividends.select("sid", "ex_date").lazy(), on=["sid", "ex_date"], how="semi")
            .collect()
            for part in by_security_group(prices, rows)
        ]
    )
    large = (
        dividends.join(prior, on=["sid", "ex_date"], how="left")
        .with_columns((pl.col("cash") / pl.col("prior_close")).alias("share_of_price"))
        .filter(pl.col("share_of_price") > LARGE_DISTRIBUTION)
        .sort("share_of_price", descending=True)
    )
    return {
        "present": True,
        "by_kind": dict(actions.group_by("kind").len().sort("kind").iter_rows()),
        "by_source": dict(actions.group_by("source").len().sort("source").iter_rows()),
        "suspect_distributions_marked": actions.filter(
            pl.col("source") == tiingo.SUSPECT_SOURCE
        ).height,
        "large_cash_dividends": large.height,
        "securities_with_a_large_cash_dividend": large["sid"].n_unique() if large.height else 0,
        "largest": large.head(15)
        .select("sid", "ex_date", "cash", "prior_close", "share_of_price")
        .to_dicts(),
    }


def share_section(layout: Layout) -> dict[str, Any]:
    """Share counts per security: coverage of the largest issuers by year,
    before (company-level rows of ``fundamental_pit``) and after, and the
    plausibility flags by the year a count became public."""
    table = shares.load(layout)
    if table.is_empty():
        return {"present": False}
    counts = (
        pl.scan_parquet(layout.fundamentals / "fundamental_pit.parquet")
        .filter(pl.col("concept").is_in(["SharesOutstanding", "PublicFloat"]))
        .select("sid", "concept", "period_end", "available", "value")
        .collect()
    )
    actions = load_actions(layout)
    by_year, missing = shares.coverage(
        table,
        pl.read_parquet(layout.master / "security.parquet"),
        counts.filter(pl.col("concept") == "PublicFloat"),
        shares.split_rows(actions),
        before=counts.filter((pl.col("concept") == "SharesOutstanding") & (pl.col("value") > 0)),
    )
    year = pl.col("available").dt.year().alias("year")
    flags = (
        table.group_by(year)
        .agg(
            pl.len().alias("counts"),
            (pl.col("flag") == "unit_corrected").sum().alias("unit_corrected"),
            (pl.col("flag") == "held").sum().alias("held"),
            ((pl.col("flag") == "held") & (pl.col("final_flag") == "accepted"))
            .sum()
            .alias("held_then_accepted"),
            ((pl.col("flag") == "held") & (pl.col("final_flag") == "rejected"))
            .sum()
            .alias("held_then_rejected"),
            ((pl.col("flag") == "accepted") & (pl.col("final_flag") == "rejected"))
            .sum()
            .alias("first_count_rejected"),
        )
        .sort("year")
    )
    stats_path = layout.shares / "stats.json"
    ambiguous = layout.shares / "ambiguous.parquet"
    return {
        "present": True,
        "build": read_json(stats_path) if stats_path.exists() else {},
        "by_source": dict(table.group_by("source").len().sort("source").iter_rows()),
        "coverage_by_year": by_year.to_dicts(),
        "largest_without_a_count": missing.filter(pl.col("year") == missing["year"].max())
        .sort("float", descending=True)
        .head(25)
        .select("sid", "float")
        .to_dicts()
        if missing.height
        else [],
        "flags_by_year": flags.to_dicts(),
        "securities_listed_as_ambiguous": pl.read_parquet(ambiguous).height
        if ambiguous.exists()
        else 0,
    }


def event_section(layout: Layout, prices: pl.LazyFrame) -> dict[str, Any]:
    """Decisions from filings, exits, and the price moves no action explains."""
    path = actions_path(layout)
    if path is None or not path.exists():
        return {"present": False}
    actions = load_actions(layout)
    notes = load_provenance(layout)
    book = curated.Curation.load(layout.curated)
    entries = {
        name: {
            "entries": len(rows),
            "verified": sum(1 for r in rows if r.get("verified")),
            "to_verify": sum(1 for r in rows if not r.get("verified")),
        }
        for name, rows in book.entries.items()
    }
    found = moves.unexplained(prices, actions)
    index = layout.sec_cache / "filings.parquet"
    if index.exists():
        found = moves.name_events(
            found, pl.read_parquet(index, columns=["cik", "form", "filed", "items", "accession"])
        )
    else:
        found = found.with_columns(pl.lit(None, pl.String).alias("event"))
    cause_by_year = (
        found.group_by(pl.col("date").dt.year().alias("year"), "cause")
        .len()
        .pivot(on="cause", index="year", values="len")
        .fill_null(0)
        .sort("year")
    )
    # Securities whose prices stop before the store does, and how each ended.
    last = pl.read_parquet(path.parent / "last.parquet")
    ended = last.filter(pl.col("last_date") < pl.col("last_date").max() - pl.duration(days=10))
    exits = actions.filter(pl.col("kind").is_in(curated.TERMINAL_KINDS)).join(
        notes.select("action_id", "verified"), on="action_id", how="left"
    )
    how = (
        pl.when(pl.col("kind").is_null())
        .then(pl.lit("no exit row"))
        .when(pl.col("source") == "derived:last_close")
        .then(pl.lit("last close, not read"))
        .when(pl.col("verified").fill_null(False))
        .then(pl.lit("from a filing"))
        .otherwise(pl.lit("from a filing, to verify"))
        .alias("how")
    )
    table = shares.load(layout)
    counted = ended.join(exits.select("sid", "kind", "source", "verified"), on="sid", how="left")
    counted = counted.with_columns(how, pl.col("last_date").dt.year().alias("year"))
    values = []
    splits = shares.split_rows(actions)
    for day in counted["last_date"].unique().to_list():
        on = shares.counts_on(
            table.filter(pl.col("sid").is_in(counted["sid"].implode())), day, splits
        )
        values.append(on.select("sid", "value_shares", pl.lit(day).alias("last_date")))
    worth = pl.concat(values) if values else None
    if worth is not None:
        counted = counted.join(worth, on=["sid", "last_date"], how="left").with_columns(
            (pl.col("last_close") * pl.col("value_shares")).alias("value")
        )
    else:
        counted = counted.with_columns(pl.lit(None, pl.Float64).alias("value"))
    total = float(counted.select(pl.col("value").sum()).item() or 0.0)
    by_how = (
        counted.group_by("how")
        .agg(pl.len().alias("securities"), pl.col("value").sum().alias("last_value"))
        .with_columns(
            (pl.col("last_value") / total if total else pl.lit(None)).alias("share_of_value")
        )
        .sort("how")
    )
    ended_by_year = (
        counted.group_by("year", "how")
        .len()
        .pivot(on="how", index="year", values="len")
        .fill_null(0)
        .sort("year")
    )
    return {
        "present": True,
        "curated": entries,
        "actions_with_provenance": notes.height,
        "provenance_verified": int(notes["verified"].sum()) if notes.height else 0,
        "exits_by_kind_and_source": [
            {"kind": k, "source": s, "rows": n}
            for k, s, n in exits.group_by("kind", "source").len().sort("kind", "source").iter_rows()
        ],
        "ended_securities": counted.height,
        "ended_by_how": by_how.to_dicts(),
        "ended_by_year": ended_by_year.to_dicts(),
        "ended_without_a_share_count": counted.filter(pl.col("value").is_null()).height,
        "suspect_price_rows": prices.filter(pl.col("source") == curated.SUSPECT_PRICE)
        .select(pl.len())
        .collect()
        .item(),
        "distributions_by_source": dict(
            actions.filter(pl.col("kind").is_in(["cash_dividend", "return_of_capital"]))
            .group_by("source")
            .len()
            .sort("source")
            .iter_rows()
        ),
        "unexplained_moves": found.height,
        "unexplained_moves_securities": found["sid"].n_unique() if found.height else 0,
        "unexplained_moves_by_cause": moves.by_cause(found),
        "unexplained_moves_by_year": cause_by_year.to_dicts(),
        "traded_moves": found.filter(pl.col("cause").str.starts_with("traded"))
        .select("sid", "date", "previous", "close", pl.col("move").round(3), "cause", "event")
        .to_dicts(),
    }


MERGER_BAND = (0.95, 1.05)  # what a stock merger pays against the target's last close
VALUE_BAND = (0.5, 25.0)  # market value against the public float the company reported
SURVIVOR_YEARS = (2010, 2015, 2020)
CHECK_TOP = 1500


def exit_checks(layout: Layout, prices: pl.LazyFrame, actions: pl.DataFrame) -> dict[str, Any]:
    """Three checks on the exits, each of which should read zero.

    ``date``: an exit takes effect on the trading day after the last day the
    shares traded (the last row with volume that is not flagged). ``acquirer``:
    the security a stock merger pays out in was a listed security, on that
    day, of the company the filing names. ``value``: what a stock merger pays
    (``ratio`` times the acquirer's close on the target's last day, plus
    cash) is within ``MERGER_BAND`` of the target's last close; only deals
    whose acquirer has prices can be checked, and the others are listed.
    """
    exits = actions.filter(pl.col("kind").is_in(curated.TERMINAL_KINDS))
    real = prices.filter(
        (pl.col("volume").fill_null(0) > 0) & (pl.col("source") != curated.SUSPECT_PRICE)
    )
    last = (
        real.filter(pl.col("sid").is_in(exits["sid"].implode()))
        .group_by("sid")
        .agg(pl.col("date").max().alias("last_traded"), pl.col("close").sort_by("date").last())
        .collect()
    )
    dated = exits.join(last, on="sid", how="left").with_columns(
        pl.col("last_traded").map_elements(next_trading_day, return_dtype=pl.Date).alias("expected")
    )
    off = dated.filter(pl.col("expected").ne_missing(pl.col("ex_date")))
    security = pl.read_parquet(layout.master / "security.parquet")
    book = {int(e["sid"]): e for e in curated.Curation.load(layout.curated).entries["terminal"]}
    alive = {
        r["sid"]: (r["listed"], r["delisted"])
        for r in security.select("sid", "listed", "delisted").iter_rows(named=True)
    }
    wrong, unpriced, deals = [], [], []
    priced = set(prices.select("sid").unique().collect()["sid"].to_list())
    stock = dated.filter(pl.col("kind") == "merger_stock")
    for row in stock.iter_rows(named=True):
        other, day = row["other_sid"], row["ex_date"]
        listed, delisted = alive.get(other, (None, date.min))
        named = (book.get(row["sid"]) or {}).get("acquirer")
        fits = (
            other in alive
            and (listed is None or listed <= day)
            and (delisted is None or delisted >= day)
        )
        if not (fits and named):
            wrong.append({"sid": row["sid"], "other_sid": other, "ex_date": day, "named": named})
        if other not in priced:
            unpriced.append({"sid": row["sid"], "other_sid": other, "acquirer": named})
            continue
        theirs = (
            prices.filter((pl.col("sid") == other) & (pl.col("date") <= row["last_traded"]))
            .sort("date")
            .select("close")
            .last()
            .collect()
        )
        if theirs.is_empty() or row["close"] is None:
            continue
        paid = row["ratio"] * theirs["close"][0] + (row["cash"] or 0.0)
        deals.append(
            {
                "sid": row["sid"],
                "ex_date": day,
                "last_close": row["close"],
                "paid": round(paid, 4),
                "paid_over_close": round(paid / row["close"], 4),
            }
        )
    outside = [d for d in deals if not MERGER_BAND[0] <= d["paid_over_close"] <= MERGER_BAND[1]]
    return {
        "exits": exits.height,
        "exits_whose_date_disagrees_with_the_last_traded_day": off.height,
        "date_disagreements": off.select("sid", "kind", "ex_date", "last_traded").to_dicts(),
        "stock_mergers": stock.height,
        "wrong_or_unnamed_acquirer": len(wrong),
        "acquirer_failures": wrong,
        "stock_mergers_with_an_unpriced_acquirer": unpriced,
        "stock_mergers_valued": deals,
        "stock_mergers_outside_the_band": len(outside),
    }


def survivorship(
    layout: Layout, prices: pl.LazyFrame, floats: pl.DataFrame
) -> list[dict[str, Any]]:
    """Of the 500 largest issuers by public float in each of ``SURVIVOR_YEARS``:
    how many have a security in the master, how many have prices, how many
    have ended since, and how many of those have prices. A backtest started
    in a year where ``ended_priced`` is far below ``ended_since`` holds mostly
    the companies that survived."""
    security = pl.read_parquet(layout.master / "security.parquet").with_columns(
        (pl.col("sid") // 100).cast(pl.Int64).alias("cik")
    )
    common = security.filter(pl.col("security_type").is_in(["common", "adr"]))
    known = set(security["cik"].to_list())
    ended = dict(
        common.group_by("cik")
        .agg(
            pl.col("delisted").max().alias("end"),
            pl.col("delisted").is_not_null().all().alias("gone"),
        )
        .select("cik", pl.when(pl.col("gone")).then(pl.col("end")).alias("end"))
        .iter_rows()
    )
    priced = set(
        prices.select((pl.col("sid") // 100).cast(pl.Int64).alias("cik"))
        .unique()
        .collect()["cik"]
        .to_list()
    )
    rows = []
    for year in SURVIVOR_YEARS:
        day = date(year, 6, 30)
        top = floats.filter((pl.col("year") == year) & (pl.col("rank") <= 500))["cik"].to_list()
        # Issuers with any security listed on the day (not one that listed
        # later or had already gone: those floats belong to an earlier filer
        # or are misreported).
        then = set(
            security.filter(
                (pl.col("listed") <= day)
                & (pl.col("delisted").is_null() | (pl.col("delisted") > day))
            )["cik"].to_list()
        )
        held = [c for c in top if c in then]
        since = [c for c in held if ended.get(c) is not None and ended[c] > day]
        rows.append(
            {
                "year": year,
                "top500": len(top),
                "with_a_security": sum(c in known for c in top),
                "listed_that_day": len(held),
                "priced": sum(c in priced for c in held),
                "ended_since": len(since),
                "ended_priced": sum(c in priced for c in since),
            }
        )
    return rows


def value_check(
    layout: Layout, prices: pl.LazyFrame, floats: pl.DataFrame, actions: pl.DataFrame
) -> dict[str, Any]:
    """Market value against reported public float for the priced issuers among
    the ``CHECK_TOP`` largest of each year, at 30 June. Value is each priced
    security's close times its ``company_shares``, summed over the issuer. A
    ratio outside ``VALUE_BAND`` is a wrong count, a wrong float or a wrong
    price, and is listed; a count is "covered" only if it passes this."""
    table = shares.load(layout)
    splits = shares.split_rows(actions)
    by_year, listed = [], []
    for year in years():
        day = date(year, 6, 30)
        top = floats.filter((pl.col("year") == year) & (pl.col("rank") <= CHECK_TOP))
        if top.is_empty():
            continue
        close = (
            prices.filter(pl.col("date").is_between(day - timedelta(days=7), day))
            .filter(pl.col("source") != curated.SUSPECT_PRICE)
            .group_by("sid")
            .agg(pl.col("close").sort_by("date").last())
            .collect()
        )
        counts = shares.counts_on(table, day, splits)
        worth = (
            close.join(counts.select("sid", "company_shares", "basis"), on="sid", how="left")
            .with_columns((pl.col("sid") // 100).cast(pl.Int64).alias("cik"))
            .group_by("cik")
            .agg(
                (pl.col("close") * pl.col("company_shares")).sum().alias("value"),
                pl.col("company_shares").is_null().any().alias("no_count"),
                (pl.col("basis") == "ads").any().alias("ads"),
            )
        )
        both = top.select("cik", "float").join(worth, on="cik", how="inner")
        usable = both.filter(~pl.col("no_count") & ~pl.col("ads").fill_null(False))
        ratio = usable.with_columns((pl.col("value") / pl.col("float")).alias("value_over_float"))
        out = ratio.filter(~pl.col("value_over_float").is_between(*VALUE_BAND))
        by_year.append(
            {
                "year": year,
                "priced": both.height,
                "no_count": int(both["no_count"].sum()),
                "depositary": int(both.filter(~pl.col("no_count"))["ads"].fill_null(False).sum()),
                "checked": ratio.height,
                "outside_band": out.height,
                "median_value_over_float": ratio.select(
                    pl.col("value_over_float").median().round(3)
                ).item(),
            }
        )
        listed += (
            out.with_columns(pl.lit(year).alias("year"))
            .select("year", "cik", "float", "value", pl.col("value_over_float").round(3))
            .to_dicts()
        )
    return {"by_year": by_year, "outside_band": listed}


def checks_section(layout: Layout, prices: pl.LazyFrame) -> dict[str, Any]:
    """Invariants a consumer relies on, generated from the store."""
    path = actions_path(layout)
    if path is None or not path.exists():
        return {"present": False}
    actions = load_actions(layout)
    fundamentals = (
        pl.scan_parquet(layout.fundamentals / "fundamental_pit.parquet")
        .filter(pl.col("concept").is_in(["PublicFloat", "Assets"]))
        .collect()
    )
    floats = clean_floats(fundamentals).with_columns(
        pl.col("value").rank("ordinal", descending=True).over("year").alias("rank"),
        pl.col("value").alias("float"),
    )
    security = pl.read_parquet(layout.master / "security.parquet")
    latest = floats.filter(pl.col("year") == floats["year"].max()).filter(
        pl.col("rank") <= CHECK_TOP
    )
    types = (
        security.filter(pl.col("delisted").is_null())
        .with_columns((pl.col("sid") // 100).cast(pl.Int64).alias("cik"))
        .join(latest.select("cik"), on="cik", how="semi")
        .group_by("security_type")
        .len()
        .sort("security_type")
    )
    factors = actions.filter(pl.col("source").str.ends_with("adjustment_factor")).sort(
        "ex_date", "sid"
    )
    out: dict[str, Any] = {
        "present": True,
        "exits": exit_checks(layout, prices, actions),
        "survivorship": survivorship(layout, prices, floats),
        "listed_security_types_of_the_largest": dict(types.iter_rows()),
        "vendor_factors_that_are_not_splits": factors.select("sid", "ex_date", "ratio").to_dicts(),
    }
    if shares.share_count_path(layout).exists():
        out["market_value_against_float"] = value_check(layout, prices, floats, actions)
        table = shares.load(layout)
        held = table.filter((pl.col("flag") == "held") & (pl.col("final_flag") == "accepted"))
        lag = (pl.col("final_from") - pl.col("available")).dt.total_days()
        out["held_counts"] = {
            "held_then_accepted": held.height,
            "days_held_median": held.select(lag.median()).item(),
            "days_held_p90": held.select(lag.quantile(0.9)).item(),
            "days_held_max": held.select(lag.max()).item(),
        }
    return out


def build(layout: Layout) -> dict[str, Any]:
    prices_dir = current_prices_dir(layout)
    contracts: dict[str, Any] = {
        "security": validate_file(SECURITY, layout.master / "security.parquet"),
        "ticker_history": validate_file(TICKER_HISTORY, layout.master / "ticker_history.parquet"),
        "fundamental_pit": validate_file(
            FUNDAMENTAL_PIT, layout.fundamentals / "fundamental_pit.parquet"
        ),
        "corporate_action": validate_file(CORPORATE_ACTION, prices_dir / "corporate_action.parquet")
        if prices_dir is not None
        else {"present": False},
        "action_provenance": validate_file(
            ACTION_PROVENANCE, prices_dir / "action_provenance.parquet"
        )
        if prices_dir is not None
        else {"present": False},
    }
    if shares.share_count_path(layout).exists():  # built by its own step, after the others
        contracts["share_count"] = validate_file(SHARE_COUNT, shares.share_count_path(layout))
    # One file per year, each validated on its own. The key includes the date,
    # so a key cannot repeat across files: valid parts make a valid table.
    parts = sorted(prices_dir.glob("year=*.parquet")) if prices_dir is not None else []
    checked = [validate_file(PRICE_DAILY, part) for part in parts]
    broken = [c for c in checked if not c.get("valid")]
    prices = scan_prices(layout)
    if broken:
        prices = PRICE_DAILY.empty().lazy()
        contracts["price_daily"] = {"present": True, "valid": False, "error": broken[0]["error"]}
    else:
        contracts["price_daily"] = {
            "present": prices_dir is not None,
            "rows": sum(c["rows"] for c in checked),
            "valid": True,
        }
    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "contracts": contracts,
    }
    have_master = contracts["security"].get("present", False)
    have_fundamentals = contracts["fundamental_pit"].get("present", False)
    report["master"] = master_section(layout) if have_master else {"present": False}
    report["fundamentals"] = (
        fundamentals_section(layout) if have_fundamentals else {"present": False}
    )
    report["prices"] = price_section(layout, prices)
    report["actions"] = action_section(layout, prices)
    report["events"] = event_section(layout, prices)
    report["checks"] = (
        checks_section(layout, prices) if have_master and have_fundamentals else {"present": False}
    )
    report["shares"] = (
        share_section(layout) if have_master and have_fundamentals else {"present": False}
    )
    report["universe"] = (
        universe_section(layout, prices)
        if have_master and have_fundamentals
        else {"present": False}
    )
    report["reconciliation"] = reconcile.run(layout) if have_master else {"present": False}
    report["tiingo"] = tiingo_section(layout)
    report["timings"] = timings(layout)
    return report


def table(rows: list[dict[str, Any]], columns: list[str] | None = None) -> str:
    if not rows:
        return "_none_\n"
    columns = columns or list(rows[0])

    def cell(value: Any) -> str:
        if isinstance(value, float):
            return f"{value:,.4g}"
        if isinstance(value, int) and not isinstance(value, bool):
            return f"{value:,}" if abs(value) >= 10_000 else str(value)
        return "" if value is None else str(value)

    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(cell(r.get(c)) for c in columns) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def pairs(mapping: dict[str, Any]) -> str:
    return table(
        [{"item": k, "value": v} for k, v in mapping.items() if not isinstance(v, list | dict)]
    )


def to_markdown(report: dict[str, Any]) -> str:
    out = [
        "# Data quality report",
        "",
        f"Generated {report['generated_at']} by `python -m openharvest.data.report`. "
        "Do not edit: rerun the command.",
        "",
        "## Contract validation",
        "",
        table(
            [{"table": name, **result} for name, result in report["contracts"].items()],
            ["table", "present", "rows", "valid", "error"],
        ),
    ]
    master = report["master"]
    if master.get("securities"):
        out += [
            "## Security master",
            "",
            pairs(master),
            "Links from ticker evidence:",
            "",
            table(master["ticker_links"]),
            "Securities that left the market, by year:",
            "",
            table(master["left_by_year"]),
            "By type: " + json.dumps(master["by_type"]),
            "",
            "Why they left: " + json.dumps(master["delist_reason"]),
            "",
        ]
    fundamentals = report["fundamentals"]
    if fundamentals.get("coverage_by_period_year"):
        out += [
            "## Fundamentals",
            "",
            "Securities with a value, by the year the period ended:",
            "",
            table(fundamentals["coverage_by_period_year"]),
            pairs(fundamentals),
            "Point-in-time quarantine (rows kept out, with the reason): "
            + json.dumps(fundamentals["point_in_time_quarantine"]),
            "",
            "Build: " + json.dumps(fundamentals["build_stats"]),
            "",
        ]
    prices = report["prices"]
    if prices.get("present"):
        out += [
            "## Prices",
            "",
            pairs(prices),
            "By year:",
            "",
            table(prices["by_year"]),
            "Largest gaps:",
            "",
            table(prices["worst_gaps"]),
        ]
    else:
        out += ["## Prices", "", "No prices built yet.", ""]
    actions = report.get("actions", {})
    if actions.get("present"):
        out += [
            "## Corporate actions",
            "",
            f"By kind: {json.dumps(actions['by_kind'])}. By source: "
            f"{json.dumps(actions['by_source'])}.",
            "",
            f"Cash dividends above {LARGE_DISTRIBUTION:.0%} of the prior close: "
            f"{actions['large_cash_dividends']} in "
            f"{actions['securities_with_a_large_cash_dividend']} securities. Most are "
            "spin-offs or share distributions that the vendor reports as cash; they are "
            "stored as given.",
            "",
            table(actions["largest"]),
        ]
    events = report.get("events", {})
    if events.get("present"):
        out += [
            "## Decisions from filings, exits and unexplained moves",
            "",
            "Curated entries (`data/curated`): "
            + json.dumps(events["curated"])
            + f". Action rows with provenance: {events['actions_with_provenance']} "
            f"({events['provenance_verified']} verified against the filing).",
            "",
            "Exit rows: " + json.dumps(events["exits_by_kind_and_source"]),
            "",
            f"Securities whose prices end before the store does: {events['ended_securities']} "
            f"({events['ended_without_a_share_count']} with no share count at the end, so "
            "no value). `last_value` is the last close times the shares then in force.",
            "",
            table(events["ended_by_how"]),
            table(events["ended_by_year"]),
            f"Closes flagged `suspect_price`: {events['suspect_price_rows']}. Distributions by "
            "source: " + json.dumps(events["distributions_by_source"]) + ".",
            "",
            f"Daily moves outside {moves.BAND} that no action explains: "
            f"{events['unexplained_moves']} in {events['unexplained_moves_securities']} "
            "securities. By cause (rules in `data/moves.py`): "
            + json.dumps(events["unexplained_moves_by_cause"]),
            "",
            table(events["unexplained_moves_by_year"]),
            "Moves on a day with volume and no recorded action. None is taken as real on "
            "that ground: each is named by the issuer's own 8-K filed around the day, or "
            "listed as having no event found.",
            "",
            table(events["traded_moves"]),
        ]
    checks = report.get("checks", {})
    if checks.get("present"):
        exits = checks["exits"]
        out += [
            "## Invariants",
            "",
            "Each count below should read zero.",
            "",
            f"- Exits whose date is not the trading day after the last traded day: "
            f"{exits['exits_whose_date_disagrees_with_the_last_traded_day']} of {exits['exits']}. "
            + json.dumps(exits["date_disagreements"], default=str),
            f"- Stock mergers whose `other_sid` was not a listed security of the named "
            f"acquirer on the day: {exits['wrong_or_unnamed_acquirer']} of "
            f"{exits['stock_mergers']}. " + json.dumps(exits["acquirer_failures"], default=str),
            f"- Stock mergers paying outside {MERGER_BAND} of the target's last close: "
            f"{exits['stock_mergers_outside_the_band']} of {len(exits['stock_mergers_valued'])} "
            "that can be valued.",
            "",
            table(exits["stock_mergers_valued"]),
            "Stock mergers that cannot be valued because the acquirer has no prices "
            "(fetch these first): " + json.dumps(exits["stock_mergers_with_an_unpriced_acquirer"]),
            "",
        ]
        built = report.get("shares", {}).get("build", {})
        if built:
            out += [
                "Share counts: " + json.dumps(built.get("invariants", {})) + ". Issuers with a "
                "class counted twice on each check day: "
                + json.dumps(built.get("double_counts", {}))
                + ". Securities whose count on a day changes when everything filed after that "
                "day is removed (look-ahead): "
                + json.dumps(built.get("truncation_differences", "not run"))
                + ".",
                "",
                "Issuers whose classes together exceed the company count by more than the "
                "band (a check from outside the rule; what remains should be issuers whose "
                "cover page counts one class, and `near_twice` is where a missed total would "
                "show): "
                + json.dumps(built.get("classes_over_the_company_count", "not run"))
                + ".",
                "",
            ]
        if "market_value_against_float" in checks:
            worth = checks["market_value_against_float"]
            out += [
                f"Market value against reported public float, priced issuers among the "
                f"{CHECK_TOP} largest, 30 June of each year; outside {VALUE_BAND} is listed.",
                "",
                table(worth["by_year"]),
                table(worth["outside_band"]),
                "Counts held when they became public and accepted later: "
                + json.dumps(checks["held_counts"]),
                "",
            ]
        out += [
            "## Survivorship",
            "",
            "Of the 500 largest issuers by public float in each year. A backtest started "
            "before `ended_priced` is close to `ended_since` is survivor-biased: it holds "
            "the companies that are still listed and few of those that were bought, failed "
            "or went private.",
            "",
            table(checks["survivorship"]),
            "Listed security types of the largest issuers today: "
            + json.dumps(checks["listed_security_types_of_the_largest"]),
            "",
            "Vendor adjustment factors that are not split ratios (they restate no share "
            "count): " + json.dumps(checks["vendor_factors_that_are_not_splits"], default=str),
            "",
        ]
    counted = report.get("shares", {})
    if counted.get("present"):
        out += [
            "## Share counts per security",
            "",
            "Rows by source: " + json.dumps(counted["by_source"]) + ". Securities listed as "
            f"ambiguous: {counted['securities_listed_as_ambiguous']}.",
            "",
            "Coverage at each 30 June of the common securities of the largest issuers by "
            "public float. `own`: the security's own class count is in force; `any`: that "
            "or the company total; `before`: any company-level count had been filed "
            "(the old reader); `before_fresh`: one no older than 550 days.",
            "",
            table(counted["coverage_by_year"]),
            "Largest without a count in the latest year: "
            + json.dumps(counted["largest_without_a_count"]),
            "",
            "Flags by the year a count became public:",
            "",
            table(counted["flags_by_year"]),
        ]
    universe = report["universe"]
    if universe.get("by_year"):
        out += [
            "## Coverage of the largest companies",
            "",
            "Companies ranked by reported public float in each year. `priced` has prices "
            "in that year; `reachable` has a usable vendor symbol; `hidden_by_ticker_reuse` "
            "has a symbol the vendor now serves for a later company.",
            "",
            table(universe["by_year"]),
        ]
    recon = report["reconciliation"]
    if recon.get("second_source"):
        out += [
            "## Reconciliation",
            "",
            pairs(recon),
            "Float check: " + json.dumps(recon.get("float_check", {}), default=str),
            "",
        ]
    feed = report["tiingo"]
    if feed.get("present"):
        out += [
            "## Price vendor usage",
            "",
            pairs(feed),
            "Requests: " + json.dumps(feed["requests_by_kind_and_outcome"]),
            "",
            "Symbol outcomes: " + json.dumps(feed["symbol_outcomes"]),
            "",
        ]
    out += [
        "## Latest build timings",
        "",
        table([{"step": k, **v} for k, v in report["timings"].items()]),
    ]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Write the data quality report.").parse_args(argv)
    layout = Layout()
    report = build(layout)
    write_json(layout.reports / "quality.json", json.loads(json.dumps(report, default=str)))
    write_text(layout.reports / "quality.md", to_markdown(report))
    bad = [n for n, r in report["contracts"].items() if r.get("present") and not r.get("valid")]
    print(f"wrote {layout.reports / 'quality.md'}")
    for name, result in report["contracts"].items():
        print(f"  {name:<18} {result}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
