"""Invented contract tables for the risk tests, and a slow reference reader.

Nothing here is real data. ``write_tables`` lays out a small data root the way
the data stream does (security master, versioned prices with a ``CURRENT``
pointer, corporate actions, point-in-time fundamentals, share counts), so the real-data path
of the risk model is tested end to end without any download.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from openharvest.data import fundamentals
from openharvest.data import shares as share_data
from openharvest.data.paths import Layout
from openharvest.schemas import (
    CORPORATE_ACTION,
    FUNDAMENTAL_PIT,
    PRICE_DAILY,
    SECURITY,
    SHARE_COUNT,
)
from openharvest.synthetic import business_days

SICS = (2834, 3674, 1311, 4911, 6021, 2080, 5311, 3711, 7372, 4011)
SPLIT_SID = 100100  # splits two for one half-way through
LATE_SID = 100200  # lists late
GONE_SID = 100300  # delists early


def _next_weekday(day: date) -> date:
    while day.weekday() >= 5:
        day += timedelta(days=1)
    return day


def fact_rows(
    sid: int,
    rng: np.random.Generator,
    first_year: int,
    last_year: int,
    split: tuple[date, float] | None = None,
) -> list[dict]:
    """Quarterly and annual filings for one company, with a few restatements.

    ``split`` (day, ratio): share counts for periods ending on or after the
    day are on the new basis, as a filer reports them."""
    rows: list[dict] = []
    count = 0
    shares = float(rng.integers(50, 500)) * 1e6
    equity = float(rng.uniform(1, 20)) * 1e9
    assets = equity * float(rng.uniform(1.5, 4))

    def add(concept, start, end, filed, value, unit="USD", form="10-Q"):
        nonlocal count
        count += 1
        accepted = datetime.combine(filed, time(15, 0), tzinfo=UTC)  # 10:00 or 11:00 New York
        rows.append(
            {
                "sid": sid,
                "concept": concept,
                "period_start": start,
                "period_end": end,
                "accepted": accepted,
                "accession": f"{sid:010d}-{filed:%y}-{count:06d}",
                "available": filed,
                "value": float(value),
                "unit": unit,
                "form": form,
                "accepted_estimated": False,
            }
        )

    for year in range(first_year, last_year + 1):
        start = date(year, 1, 1)
        ytd = {"NetIncome": 0.0, "Revenue": 0.0, "OperatingIncome": 0.0}
        for q, end in enumerate(
            (date(year, 3, 31), date(year, 6, 30), date(year, 9, 30), date(year, 12, 31)), 1
        ):
            annual = q == 4
            filed = _next_weekday(end + timedelta(days=int(rng.integers(60, 80) if annual else 35)))
            form = "10-K" if annual else "10-Q"
            equity *= float(rng.uniform(0.97, 1.06))
            assets *= float(rng.uniform(0.98, 1.05))
            shares *= float(rng.uniform(0.99, 1.01))
            basis = split[1] if split is not None and end >= split[0] else 1.0
            add("SharesOutstanding", end, end, filed, round(shares * basis), "shares", form)
            if rng.random() > 0.05:
                add("Equity", end, end, filed, equity, form=form)
            add("Assets", end, end, filed, assets, form=form)
            q_start = date(year, 3 * q - 2, 1)
            for concept, scale in (
                ("NetIncome", 0.03),
                ("Revenue", 0.25),
                ("OperatingIncome", 0.04),
            ):
                value = equity * scale * float(rng.uniform(0.5, 1.5))
                ytd[concept] += value
                if concept == "OperatingIncome" and sid % 700 == 0:
                    continue  # a company that never reports operating income
                if not annual and q > 1:
                    add(concept, q_start, end, filed, value, form=form)
                add(concept, start, end, filed, ytd[concept], form=form)
                # Next year's filing often repeats this period as a comparative,
                # restated and with its start moved by a few days.
                if not annual and rng.random() < 0.3:
                    again = _next_weekday(filed + timedelta(days=365))
                    moved = start + timedelta(days=int(rng.integers(1, 4)))
                    add(concept, moved, end, again, ytd[concept] * 0.98, form=form)
                # Now and then a later filing restates the year-to-date value.
                if rng.random() < 0.08:
                    later = _next_weekday(filed + timedelta(days=int(rng.integers(20, 300))))
                    add(concept, start, end, later, ytd[concept] * 1.07, form=form + "/A")
    return rows


def share_rows(rows: list[dict]) -> pl.DataFrame:
    """``share_count`` rows from the fields that matter to a test: ``sid``,
    ``period_end``, ``available``, ``value``, and any of the others."""
    base = dict(
        class_id="all", listed=True, role="economic", source="companyfacts", flag="accepted",
        factor=None, final_flag=None, final_from=None, reason="test",
    )  # fmt: skip
    out = []
    for at, given in enumerate(rows):
        row = {**base, **given}
        day = row["available"]
        row.setdefault("accepted", datetime.combine(day, time(15, 0), tzinfo=UTC))
        row.setdefault("accession", f"{row['sid']:010d}-{at:06d}")
        row.setdefault("shares", row["value"])
        row.setdefault("basis_date", row["period_end"])
        out.append(row)
    if not out:
        return SHARE_COUNT.empty()
    return SHARE_COUNT.conform(pl.DataFrame(out, schema_overrides=SHARE_COUNT.schema()))


def counts_from_facts(facts: pl.DataFrame) -> pl.DataFrame:
    """The ``share_count`` table the data layer would build from plain company
    counts: every filing accepted as filed, on the share basis of its period end."""
    filed = facts.filter(pl.col("concept") == "SharesOutstanding").sort("sid", "available")
    return share_rows(
        [
            {
                "sid": r["sid"], "period_end": r["period_end"], "available": r["available"],
                "accepted": r["accepted"], "accession": r["accession"], "value": r["value"],
            }
            for r in filed.iter_rows(named=True)
        ]
    )  # fmt: skip


def write_tables(
    root: Path,
    *,
    n_stocks: int = 36,
    n_days: int = 700,
    seed: int = 0,
    start: date = date(2015, 1, 2),
    extra_facts: list[dict] | None = None,
) -> Layout:
    """Write a small, complete data root under ``root`` and return its layout."""
    rng = np.random.default_rng(seed)
    layout = Layout(root)
    days = business_days(start, n_days)
    sids = [100000 + 100 * i for i in range(n_stocks)]
    security = pl.DataFrame(
        {
            "sid": sids,
            "cik": [s // 100 for s in sids],
            "share_class": [None] * n_stocks,
            "name": [f"Company {s}" for s in sids],
            "security_type": ["common"] * (n_stocks - 1) + ["etf"],
            "sic": [SICS[i % len(SICS)] if i != 7 else None for i in range(n_stocks)],
            "exchange": ["NYSE"] * n_stocks,
            "listed": [None] * n_stocks,
            "delisted": [None] * n_stocks,
            "delist_reason": [None] * n_stocks,
        },
        schema=SECURITY.schema(),
    )
    layout.master.mkdir(parents=True)
    SECURITY.conform(security).write_parquet(layout.master / "security.parquet")

    market = rng.normal(0.0003, 0.01, n_days)
    price_rows, action_rows, fact_list = [], [], []
    action_id = 0
    for i, sid in enumerate(sids):
        beta = float(rng.uniform(0.5, 1.5))
        steps = beta * market + rng.normal(0, 0.015, n_days)
        close = float(rng.uniform(20, 200)) * np.exp(np.cumsum(steps))
        first, last = 0, n_days
        if sid == LATE_SID:
            first = n_days // 3
        if sid == GONE_SID:
            last = (2 * n_days) // 3
        split = None
        if sid == SPLIT_SID:
            cut = n_days // 2
            split = (days[cut], 2.0)
            close[cut:] = close[cut:] / 2.0
            action_id += 1
            action_rows.append((action_id, sid, days[cut], "split", 2.0, None, "tiingo"))
        for t in range(first, last):
            price_rows.append((sid, days[t], "tiingo", round(float(close[t]), 4), 1e6 + 1e4 * i))
            if i % 3 == 0 and t % 63 == 40:
                action_id += 1
                cash = round(float(close[t]) * 0.006, 4)
                action_rows.append((action_id, sid, days[t], "cash_dividend", None, cash, "tiingo"))
        if i == 4:  # a distribution the source could not tell from a dividend
            action_id += 1
            action_rows.append(
                (action_id, sid, days[100], "cash_dividend", None, 30.0,
                 "tiingo:suspect_distribution")
            )  # fmt: skip
        if i != 9:  # one company with no fundamentals at all
            fact_list += fact_rows(sid, rng, start.year - 2, days[-1].year, split)
    fact_list += extra_facts or []

    prices = pl.DataFrame(
        price_rows, schema=["sid", "date", "source", "close", "volume"], orient="row"
    ).with_columns(
        pl.lit(None, dtype=pl.Float64).alias("open"),
        pl.lit(None, dtype=pl.Float64).alias("high"),
        pl.lit(None, dtype=pl.Float64).alias("low"),
    )
    version = layout.prices / "v-test"
    version.mkdir(parents=True)
    for year in sorted({d.year for d in days}):
        part = prices.filter(pl.col("date").dt.year() == year)
        PRICE_DAILY.conform(part).write_parquet(version / f"year={year}.parquet")
    (layout.prices / "CURRENT").write_text("v-test\n", encoding="utf-8")
    actions = pl.DataFrame(
        action_rows,
        schema=["action_id", "sid", "ex_date", "kind", "ratio", "cash", "source"],
        orient="row",
    ).with_columns(
        pl.lit(None, dtype=pl.Date).alias("pay_date"),
        pl.lit(None, dtype=pl.Int32).alias("other_sid"),
        pl.lit(None, dtype=pl.Float64).alias("basis_fraction"),
        pl.lit(None, dtype=pl.Float64).alias("other_price"),
    )
    CORPORATE_ACTION.conform(actions).write_parquet(version / "corporate_action.parquet")
    layout.fundamentals.mkdir(parents=True)
    facts = pl.DataFrame(fact_list, schema=FUNDAMENTAL_PIT.schema())
    FUNDAMENTAL_PIT.conform(facts).write_parquet(layout.fundamentals / "fundamental_pit.parquet")
    layout.shares.mkdir(parents=True)
    counts_from_facts(facts).write_parquet(share_data.share_count_path(layout))
    return layout


# --- the slow reference -------------------------------------------------------------


def reference_instant(table: pl.DataFrame, sid: int, concept: str, day: date, max_age: int):
    """The balance value in force for ``sid`` at the close of ``day``, straight
    from ``fundamentals.as_of``. Returns (value, period_end) or None."""
    snap = fundamentals.as_of(table, day).filter(
        (pl.col("sid") == sid)
        & (pl.col("concept") == concept)
        & (pl.col("period_start") == pl.col("period_end"))
    )
    if snap.is_empty():
        return None
    row = snap.sort("period_end").row(-1, named=True)
    if (day - row["period_end"]).days > max_age:
        return None
    return row["value"], row["period_end"]


def reference_ttm(table: pl.DataFrame, sid: int, concept: str, day: date, max_age: int):
    """The trailing-year value in force at the close of ``day``, by the rule in
    ``realdata.ttm_events``, written as plain loops over ``fundamentals.as_of``."""
    snap = fundamentals.as_of(table, day).filter(
        (pl.col("sid") == sid) & (pl.col("concept") == concept)
    )
    known = {
        (r["period_start"], r["period_end"]): (r["value"], r["available"])
        for r in snap.iter_rows(named=True)
    }
    best = None  # ((period_end, is_annual, filed, period_start), value)
    for (start, end), (value, filed) in known.items():
        span = (end - start).days + 1
        got = None
        if 350 <= span <= 380:
            got = ((end, 1, filed, start), value)
        elif 75 <= span <= 290:
            ways = []
            for (ys, ye), (year, year_at) in known.items():
                gap = (start - ye).days
                if not (350 <= (ye - ys).days + 1 <= 380 and -2 <= gap <= 4):
                    continue
                for (ps, pe), (prior, prior_at) in known.items():
                    back = (end - pe).days
                    p_span = (pe - ps).days + 1
                    if 75 <= p_span <= 290 and 355 <= back <= 375 and abs(span - p_span) <= 10:
                        # Closest in dates; ties to the latest filed, then the later start.
                        order = (
                            abs(gap - 1), abs(back - 365), -year_at.toordinal(),
                            -prior_at.toordinal(), -ys.toordinal(), -ps.toordinal(),
                            -ye.toordinal(), -pe.toordinal(),
                        )  # fmt: skip
                        ways.append((order, year + value - prior))
            if ways:
                got = ((end, 0, filed, start), min(ways)[1])
        if got is not None and (best is None or got[0] > best[0]):
            best = got
    if best is None or (day - best[0][0]).days > max_age:
        return None
    return best[1], best[0][0]
