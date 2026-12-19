"""A second opinion on prices, and the reconciliation that compares the two.

    uv run python -m openharvest.data.reconcile fetch --max 25   # second source, listed names only
    uv run python -m openharvest.data.reconcile run              # compare and write the report

Two independent checks, because no free second source covers dead companies:

1. **Yahoo's chart data, listed names only.** Personal-use terms: it is used
   as a cross-check, kept under ``data/`` and never redistributed or published
   row by row. It has no history for most delisted tickers, and the few it
   does answer for are usually a later owner of the ticker, so it is never
   asked about a security that has left the market. Its prices are
   split-adjusted; they are un-adjusted with its own split events before
   comparing, so a split one source has and the other lacks shows up as a
   large disagreement, not as noise.
2. **Reported public float, every priced name, dead ones included.** A
   company's annual report states the market value of shares held by
   non-affiliates on a named day. Price times shares outstanding on that day
   must be of the same size. This is coarse (affiliates' shares are excluded
   from the float) but it is independent of any price vendor and catches the
   errors that matter most for dead names: the wrong company's prices, or a
   missed split.

Nothing here picks a winner. Disagreements are counted and listed.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

import polars as pl

from ..schemas import CORPORATE_ACTION, PRICE_DAILY
from . import http
from .atomic import atomic_open, write_json
from .backfill import load_actions, scan_prices
from .paths import Layout
from .store import write_parquet
from .tiingo import EPOCH, raw_path
from .tradingdays import NEW_YORK

YAHOO = "yahoo"
YAHOO_URL = (
    "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    "?period1={start}&period2={end}&interval=1d&events=div%2Csplits"
)
USER_AGENT = "openharvest-research/0.1 (personal research; cross-check only)"
CLOSE_TOLERANCE = 0.005  # closes further apart than 0.5% disagree
CLOSE_GROSS = 0.05  # further apart than 5%: a different security or a missed event
RATIO_TOLERANCE = 1e-4  # the vendor stores a 7-for-1 split as 7.000007
CASH_TOLERANCE = 0.01
# float / (price x shares) outside this band is flagged. The low side is wide on
# purpose: a controlled company honestly reports a float far below its market value.
FLOAT_BAND = (0.05, 1.6)


class SecondSourceRefused(RuntimeError):
    """The second source refused; stop asking."""


def parse_yahoo(body: bytes, sid: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Yahoo chart JSON -> (``price_daily``, ``corporate_action``) with raw prices.

    Yahoo's quotes and dividends are adjusted for later splits. They are
    multiplied back by the product of every split after the day (a split on
    day d applies to days before d).
    """
    doc = json.loads(body)
    error = (doc.get("chart") or {}).get("error")
    results = (doc.get("chart") or {}).get("result")
    if error or not results:
        raise ValueError(f"no chart data: {error}")
    result = results[0]
    stamps = result.get("timestamp") or []
    quote = result["indicators"]["quote"][0]
    days = [datetime.fromtimestamp(t, NEW_YORK).date() for t in stamps]
    events = result.get("events") or {}
    splits = sorted(
        (datetime.fromtimestamp(s["date"], NEW_YORK).date(), s["numerator"] / s["denominator"])
        for s in (events.get("splits") or {}).values()
        if s.get("denominator")
    )

    def factor_after(day: date) -> float:
        out = 1.0
        for when, ratio in splits:
            if when > day:
                out *= ratio
        return out

    rows = []
    for i, day in enumerate(days):
        close = quote["close"][i]
        if close is None or close <= 0:
            continue
        f = factor_after(day)

        def raw(name: str, i: int = i, f: float = f) -> float | None:
            value = quote[name][i]
            return None if value is None or value <= 0 else value * f

        volume = quote["volume"][i]
        low, high = raw("low"), raw("high")
        value = close * f
        if low is not None and high is not None and not (low <= value <= high):
            low = high = None  # rounding in the source; keep the close, drop the range
        rows.append(
            (sid, day, YAHOO, raw("open"), high, low, value, None if volume is None else volume / f)
        )
    frame = pl.DataFrame(rows, schema=PRICE_DAILY.schema(), orient="row")
    prices = PRICE_DAILY.conform(frame.unique(subset=["sid", "date", "source"], keep="last"))
    actions: list[dict[str, Any]] = []
    for when, ratio in splits:
        actions.append({"ex_date": when, "kind": "split", "ratio": ratio, "cash": None})
    for d in (events.get("dividends") or {}).values():
        when = datetime.fromtimestamp(d["date"], NEW_YORK).date()
        if d.get("amount") and d["amount"] > 0:
            actions.append(
                {
                    "ex_date": when,
                    "kind": "cash_dividend",
                    "ratio": None,
                    "cash": d["amount"] * factor_after(when),
                }
            )
    table = pl.DataFrame(
        [
            {
                "action_id": sid * 1_000_000
                + (a["ex_date"] - EPOCH).days * 10
                + (0 if a["kind"] == "split" else 1),
                "sid": sid,
                "pay_date": None,
                "other_sid": None,
                "basis_fraction": None,
                "other_price": None,
                "source": YAHOO,
                **a,
            }
            for a in actions
        ],
        schema=CORPORATE_ACTION.schema(),
    )
    return prices, CORPORATE_ACTION.conform(table.unique(subset=["action_id"]))


def fetch_yahoo(
    layout: Layout,
    wanted: list[tuple[int, str]],
    *,
    limit: int,
    transport: http.Transport = http.urllib_transport,
    throttle: http.Throttle | None = None,
    today: date | None = None,
) -> dict[str, int]:
    """Fetch chart data for ``(sid, ticker)`` pairs not yet stored, at most
    ``limit`` requests, one every two seconds. A refusal stops the run."""
    throttle = throttle or http.Throttle(2.0)
    today = today or datetime.now(UTC).date()
    folder = layout.second_source / YAHOO
    counts = {"fetched": 0, "already_stored": 0, "failed": 0}
    index_path = folder / "index.json"
    index: dict[str, int] = json.loads(index_path.read_text("utf-8")) if index_path.exists() else {}
    for sid, ticker in wanted:
        if ticker in index:
            counts["already_stored"] += 1
            continue
        if counts["fetched"] + counts["failed"] >= limit:
            break
        throttle.wait()
        url = YAHOO_URL.format(
            symbol=ticker, start=946684800, end=int(datetime.now(UTC).timestamp())
        )
        reply = http.get(
            url,
            {"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"},
            policy=http.RetryPolicy(attempts=2),
            transport=transport,
        )
        if reply.status in (401, 403, 429):
            raise SecondSourceRefused(f"HTTP {reply.status} for {ticker}")
        if reply.status != 200:
            counts["failed"] += 1
            continue
        path = raw_path(folder, "chart", ticker, today)
        if not path.exists():
            with atomic_open(path, overwrite=False) as handle:
                handle.write(gzip.compress(reply.body, mtime=0))
        index[ticker] = sid
        write_json(index_path, index)
        counts["fetched"] += 1
    return counts


def load_yahoo(layout: Layout) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]:
    """Parse every stored chart file. Returns prices, actions and unreadable tickers."""
    folder = layout.second_source / YAHOO
    index_path = folder / "index.json"
    if not index_path.exists():
        return PRICE_DAILY.empty(), CORPORATE_ACTION.empty(), []
    index: dict[str, int] = json.loads(index_path.read_text("utf-8"))
    prices, actions, bad = [], [], []
    for ticker, sid in sorted(index.items()):
        files = sorted((folder / "raw" / "chart").glob(f"t_{ticker}.*.gz"))
        files = [f for f in files if f.name.split(".")[0] == f"t_{ticker}"]
        if not files:
            bad.append(ticker)
            continue
        try:
            p, a = parse_yahoo(gzip.decompress(files[-1].read_bytes()), sid)
        except (ValueError, KeyError, TypeError):
            bad.append(ticker)
            continue
        prices.append(p)
        actions.append(a)
    return (
        PRICE_DAILY.conform(pl.concat(prices)) if prices else PRICE_DAILY.empty(),
        CORPORATE_ACTION.conform(pl.concat(actions)) if actions else CORPORATE_ACTION.empty(),
        bad,
    )


@dataclass
class Reconciliation:
    summary: dict[str, Any]
    by_security: pl.DataFrame
    close_breaks: pl.DataFrame  # days where the closes disagree
    event_breaks: pl.DataFrame  # splits and dividends only one source has, or that differ


def reconcile(
    prices_a: pl.DataFrame,
    prices_b: pl.DataFrame,
    actions_a: pl.DataFrame,
    actions_b: pl.DataFrame,
    *,
    tolerance: float = CLOSE_TOLERANCE,
    gross: float = CLOSE_GROSS,
) -> Reconciliation:
    """Compare two sources over the securities and days both cover.

    Closes are compared day by day within each security's common date range.
    Splits must match on the ex-date with the same ratio; dividends on the
    ex-date with cash within 1%. Each mismatch is listed with both values.
    """
    common = prices_a.select("sid").unique().join(prices_b.select("sid").unique(), on="sid")
    a = prices_a.join(common, on="sid").select("sid", "date", pl.col("close").alias("close_a"))
    b = prices_b.join(common, on="sid").select("sid", "date", pl.col("close").alias("close_b"))
    span = (
        a.group_by("sid")
        .agg(pl.col("date").min().alias("a0"), pl.col("date").max().alias("a1"))
        .join(
            b.group_by("sid").agg(
                pl.col("date").min().alias("b0"), pl.col("date").max().alias("b1")
            ),
            on="sid",
        )
        .select(
            "sid",
            pl.max_horizontal("a0", "b0").alias("from"),
            pl.min_horizontal("a1", "b1").alias("to"),
        )
    )
    both = (
        a.join(b, on=["sid", "date"], how="full", coalesce=True)
        .join(span, on="sid")
        .filter((pl.col("date") >= pl.col("from")) & (pl.col("date") <= pl.col("to")))
        .with_columns(((pl.col("close_a") / pl.col("close_b")) - 1).abs().alias("gap"))
    )
    matched = both.filter(pl.col("gap").is_not_null())
    per = both.group_by("sid").agg(
        pl.col("gap").is_not_null().sum().alias("days_compared"),
        (pl.col("gap") > tolerance).sum().alias("days_disagree"),
        (pl.col("gap") > gross).sum().alias("days_gross"),
        pl.col("close_b").is_null().sum().alias("days_only_a"),
        pl.col("close_a").is_null().sum().alias("days_only_b"),
        pl.col("gap").max().alias("worst_gap"),
    )
    close_breaks = matched.filter(pl.col("gap") > tolerance).select(
        "sid", "date", "close_a", "close_b", "gap"
    )

    def events(frame: pl.DataFrame, kind: str, value: str, side: str) -> pl.DataFrame:
        return (
            frame.join(common, on="sid")
            .join(span, on="sid")
            .filter(
                (pl.col("kind") == kind)
                & (pl.col("ex_date") >= pl.col("from"))
                & (pl.col("ex_date") <= pl.col("to"))
            )
            .select("sid", "ex_date", pl.col(value).alias(f"value_{side}"))
        )

    breaks = []
    counts: dict[str, int] = {}
    for kind, value, tol in (
        ("split", "ratio", RATIO_TOLERANCE),
        ("cash_dividend", "cash", CASH_TOLERANCE),
    ):
        ea, eb = events(actions_a, kind, value, "a"), events(actions_b, kind, value, "b")
        joined = ea.join(eb, on=["sid", "ex_date"], how="full", coalesce=True)
        differ = (
            pl.col("value_a").is_null()
            | pl.col("value_b").is_null()
            | (((pl.col("value_a") / pl.col("value_b")) - 1).abs() > tol)
        )
        counts[f"{kind}_events"] = joined.height
        bad = joined.filter(differ).with_columns(pl.lit(kind).alias("kind"))
        counts[f"{kind}_disagree"] = bad.height
        counts[f"{kind}_only_a"] = bad.filter(pl.col("value_b").is_null()).height
        counts[f"{kind}_only_b"] = bad.filter(pl.col("value_a").is_null()).height
        breaks.append(bad.select("sid", "ex_date", "kind", "value_a", "value_b"))
    compared = int(per["days_compared"].sum()) if per.height else 0
    disagree = int(per["days_disagree"].sum()) if per.height else 0
    gross_days = int(per["days_gross"].sum()) if per.height else 0
    summary: dict[str, Any] = {
        "securities_compared": per.height,
        "days_compared": compared,
        "close_tolerance": tolerance,
        "close_gross_band": gross,
        "days_disagree": disagree,
        "days_disagree_rate": disagree / compared if compared else None,
        "days_gross": gross_days,
        "days_gross_rate": gross_days / compared if compared else None,
        "days_only_a": int(per["days_only_a"].sum()) if per.height else 0,
        "days_only_b": int(per["days_only_b"].sum()) if per.height else 0,
        "securities_with_a_gross_day": per.filter(pl.col("days_gross") > 0).height,
        **counts,
    }
    return Reconciliation(
        summary, per.sort("sid"), close_breaks.sort("sid", "date"), pl.concat(breaks)
    )


def float_check(
    prices: pl.DataFrame, fundamentals: pl.DataFrame, *, band: tuple[float, float] = FLOAT_BAND
) -> tuple[dict[str, Any], pl.DataFrame]:
    """Compare each reported public float with price times shares on its date.

    For each ``PublicFloat`` fact: the close on or just before its date (within
    7 days) times the latest ``SharesOutstanding`` reported for a date within
    a year before it. The ratio float / (price x shares) should be a little
    under one. Outside ``band`` it is flagged. Share classes are not summed, so
    a multi-class company can be flagged for that reason alone.
    """
    key = ["sid", "period_end"]
    floats = (
        fundamentals.filter((pl.col("concept") == "PublicFloat") & (pl.col("value") > 0))
        .sort([*key, "accepted"])
        .unique(subset=key, keep="first", maintain_order=True)
        .select("sid", pl.col("period_end").alias("date"), pl.col("value").alias("float"))
        .sort("date")
    )
    shares = (
        fundamentals.filter((pl.col("concept") == "SharesOutstanding") & (pl.col("value") > 0))
        .sort([*key, "accepted"])
        .unique(subset=key, keep="last", maintain_order=True)
        .select("sid", pl.col("period_end").alias("date"), pl.col("value").alias("shares"))
        .sort("date")
    )
    close = prices.select("sid", "date", "close").sort("date")
    joined = (
        floats.join_asof(
            close, on="date", by="sid", strategy="backward", tolerance="7d", check_sortedness=False
        )
        .join_asof(
            shares,
            on="date",
            by="sid",
            strategy="nearest",
            tolerance="270d",
            check_sortedness=False,  # all three frames are sorted by date just above
        )
        .filter(pl.col("close").is_not_null() & pl.col("shares").is_not_null())
        .with_columns((pl.col("float") / (pl.col("close") * pl.col("shares"))).alias("ratio"))
        .with_columns(((pl.col("ratio") < band[0]) | (pl.col("ratio") > band[1])).alias("flagged"))
    )
    summary = {
        "float_facts_checked": joined.height,
        "securities_checked": joined["sid"].n_unique() if joined.height else 0,
        "band": list(band),
        "flagged": joined.filter(pl.col("flagged")).height,
        "securities_flagged": joined.filter(pl.col("flagged"))["sid"].n_unique()
        if joined.height
        else 0,
        "median_ratio": joined["ratio"].median() if joined.height else None,
    }
    return summary, joined.sort("sid", "date")


def run(layout: Layout) -> dict[str, Any]:
    """Reconcile what is on disk and write the results under ``data/reports``."""
    actions = load_actions(layout)
    second, second_actions, unreadable = load_yahoo(layout)
    # Only the securities the second source has are read from the price table.
    compared = second["sid"].unique()
    primary = PRICE_DAILY.conform(
        scan_prices(layout).filter(pl.col("sid").is_in(compared.implode())).collect()
    )
    result = reconcile(primary, second, actions, second_actions)
    out = layout.reports / "reconciliation"
    write_parquet(out / "by_security.parquet", result.by_security)
    write_parquet(out / "close_breaks.parquet", result.close_breaks)
    write_parquet(out / "event_breaks.parquet", result.event_breaks)
    fundamentals_path = layout.fundamentals / "fundamental_pit.parquet"
    float_summary: dict[str, Any] = {}
    closes = scan_prices(layout).select("sid", "date", "close").collect()
    if fundamentals_path.exists() and closes.height:
        facts = (
            pl.scan_parquet(fundamentals_path)
            .filter(pl.col("concept").is_in(["PublicFloat", "SharesOutstanding"]))
            .select("sid", "concept", "period_end", "accepted", "value")
            .collect()
        )
        float_summary, detail = float_check(closes, facts)
        write_parquet(out / "float_check.parquet", detail)
    summary = {
        "second_source": YAHOO,
        "second_source_unreadable": unreadable,
        **result.summary,
        "float_check": float_summary,
    }
    write_json(out / "summary.json", summary)
    return summary


def listed_pairs(layout: Layout) -> list[tuple[int, str]]:
    """``(sid, ticker)`` for priced securities still listed, by sid."""
    primary = scan_prices(layout).select("sid").unique().collect()
    security = pl.read_parquet(layout.master / "security.parquet")
    history = pl.read_parquet(layout.master / "ticker_history.parquet")
    live = (
        security.filter(pl.col("delisted").is_null())
        .join(primary, on="sid")
        .join(history.filter(pl.col("end").is_null()), on="sid")
        .sort("sid")
    )
    return [(row["sid"], row["ticker"]) for row in live.iter_rows(named=True)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Second price source and reconciliation.")
    parser.add_argument("command", choices=["fetch", "run"])
    parser.add_argument("--max", type=int, default=25, help="requests to the second source")
    args = parser.parse_args(argv)
    layout = Layout()
    if args.command == "fetch":
        print(json.dumps(fetch_yahoo(layout, listed_pairs(layout), limit=args.max)))
        return 0
    print(json.dumps(run(layout), indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
