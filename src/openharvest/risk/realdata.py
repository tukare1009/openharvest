"""A :class:`Panel` from the contract tables: prices, actions, point-in-time fundamentals.

Point-in-time rules, each tested:

- A price or action enters on its own day. Row ``t`` uses closes up to ``t``.
- A fundamental value enters on its ``available`` date, never earlier. What a
  row sees is exactly ``fundamentals.as_of(table, day)``; the fast path here
  (events sorted by availability, carried forward) is tested against that
  reference.
- Share counts are the data layer's: ``share_count`` read through
  ``data.shares.counts_on``, whose flags, split basis and choice between class
  and company counts are decided from what was public on the day.
  :func:`share_panel` asks it for every day of the panel in one call and is
  tested against it day by day. All of an issuer's rows are read, however
  old, so the answer on a day is the same whether the panel starts in 2008
  or last year.
- A close the data layer marks ``suspect_price`` forms no return, to it or
  from it, and neither does a close under ``MIN_RETURN_CLOSE``. The security
  stays covered on a suspect day at its last good close.
- ``security.sic`` and ``security.security_type`` are today's values, not
  as-of values (the master has no history for them). Sectors therefore carry
  a small look-ahead: a company that changed its industry code is classified
  by its last code throughout. This is stated in ``docs/risk-model.md`` and
  cannot be fixed from the data at hand.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import polars as pl
from numpy.typing import NDArray

from ..data import shares as share_data
from ..data.backfill import load_actions, scan_prices
from ..data.master import SID_SLOTS
from ..data.paths import Layout
from ..schemas import SECURITY
from .panel import Panel
from .stats import Bools, Floats, Ints

# Sectors from SIC codes. The grouping is this project's own, made from the
# public SIC major groups so that each sector has enough large companies to
# estimate a factor; it is not GICS and not any vendor's scheme. First match
# wins, so the narrow ranges come before the broad ones.
SECTOR_RULES: tuple[tuple[str, tuple[tuple[int, int], ...]], ...] = (
    ("health", ((2830, 2836), (3840, 3851), (8000, 8099), (8731, 8734))),
    ("technology", ((3570, 3579), (3660, 3679), (3810, 3829), (7370, 7379))),
    ("energy", ((1200, 1399), (2900, 2999))),
    ("telecom_media", ((2700, 2799), (4800, 4899), (7800, 7841))),
    ("utilities", ((4900, 4999),)),
    ("real_estate", ((6500, 6599), (6798, 6798))),
    ("financials", ((6000, 6499), (6700, 6799))),
    ("materials", ((1000, 1099), (1400, 1499), (2400, 2499), (2600, 2699), (2800, 2899),
                   (3200, 3399))),
    ("staples", ((100, 999), (2000, 2199), (5140, 5159), (5400, 5499), (5912, 5912))),
    ("consumer", ((2200, 2399), (2500, 2599), (3000, 3199), (3630, 3659), (3710, 3716),
                  (3900, 3999), (5000, 5999), (7000, 7299), (7500, 7999), (8100, 8699),
                  (8800, 8999))),
    ("industrials", ((1500, 1799), (3400, 3899), (4000, 4799), (7300, 7399), (8700, 8799))),
)  # fmt: skip
SECTOR_NAMES = (*(name for name, _ in SECTOR_RULES), "unclassified")

RAW_DESCRIPTORS = (
    "book_to_price",
    "earnings_yield",
    "leverage",
    "growth",
    "profitability",
    "dividend_yield",
    "liquidity",
)
INSTANTS = ("Equity", "Assets")
FLOWS = ("NetIncome", "Revenue", "OperatingIncome")
MAX_AGE_DAYS = 460  # a balance or trailing-year value older than this is missing
SUSPECT_PRICE = "suspect_price"  # a close the data layer does not stand behind
MIN_RETURN_CLOSE = 0.10  # no return is formed from a close under this (a cent is 10% of it)
MAX_CAP = share_data.MAX_WORTH  # a market value above this is a count on the wrong scale
# ... and so is one that is among the day's CAP_CHECK_RANK largest while the
# security trades less than MIN_TURNOVER of it a day (the median of close times
# volume over the last TURNOVER_WINDOW days, today included, with at least
# TURNOVER_MIN_DAYS of them known). A company that large turns over a few
# thousandths of itself a day; a count a thousand times too big leaves the
# volume where it was. Checked only on days with at least CAP_CHECK_MIN market
# values. The measured margins are in docs/risk-model.md.
CAP_CHECK_RANK = 50
MIN_TURNOVER = 5e-5
TURNOVER_WINDOW = 63
TURNOVER_MIN_DAYS = 21
CAP_CHECK_MIN = 100
EXPLAINING_CASH = 0.25  # a distribution of this share of the prior close explains a jump
# A price factor and a cash amount on one day within this of each other are one distribution.
SAME_DISTRIBUTION = 0.1
YIELD_WINDOW = 252
LIQUIDITY_WINDOW = 63
TAIL_CALENDAR_DAYS = 430  # what a one-day update reloads: over 252 trading days plus slack
FUND_LOOKBACK_DAYS = 3 * 366  # facts whose period ended earlier cannot matter


def sector_of(sic: int | None) -> str:
    if sic is not None:
        for name, ranges in SECTOR_RULES:
            if any(lo <= sic <= hi for lo, hi in ranges):
                return name
    return "unclassified"


def _days(values: Sequence[date]) -> Ints:
    return np.array([d.toordinal() for d in values], dtype=np.int64)


def _ordinal(col: str) -> pl.Expr:
    """A date column as a day count comparable with ``date.toordinal()``."""
    return pl.col(col).cast(pl.Int32).cast(pl.Int64) + date(1970, 1, 1).toordinal()


def latest_versions(facts: pl.DataFrame) -> pl.DataFrame:
    """One row per (security, period, availability day): the last filing that day."""
    key = ["sid", "period_start", "period_end", "available"]
    return facts.sort([*key, "accepted", "accession"]).unique(
        subset=key, keep="last", maintain_order=True
    )


def instant_events(facts: pl.DataFrame) -> pl.DataFrame:
    """Events (sid, available, period_end, value) for a balance-sheet concept.

    As of any day the value in force is that of the latest period known, in
    its latest version. An event row is every availability day on which that
    answer could change.
    """
    v = latest_versions(facts.filter(pl.col("period_start") == pl.col("period_end")))
    return (
        v.sort(["sid", "available", "period_end"], maintain_order=True)
        .with_columns(pl.col("period_end").cum_max().over("sid").alias("newest"))
        .filter(pl.col("period_end") == pl.col("newest"))
        .unique(subset=["sid", "available"], keep="last", maintain_order=True)
        .select("sid", "available", "period_end", "value")
    )


@dataclass(frozen=True)
class SharePanel:
    """Share counts in force at each close, (days, stocks), from ``share_count``.

    ``value``: the security's own shares (``value_shares``: its class count, or
    the company total when the issuer's classes could not be told apart);
    NaN where no count is in force and for a security quoted as depositary
    shares. ``company``: ``company_shares``, the security's class plus the
    classes it carries that have no security of their own. ``counted``: the
    period end of the newest row used, as an ordinal. ``basis``: an index into
    ``SHARE_BASIS``.
    """

    value: Floats
    company: Floats
    counted: Floats
    basis: NDArray[np.int8]
    points: int  # (issuer, day) pairs at which the reader was evaluated
    rows: int  # rows of the table handed to it, after each was copied to its days


SHARE_BASIS = ("none", "class", "company", "ads")
_SHARE_COLUMNS = (
    "sid",
    "class_id",
    "listed",
    "role",
    "period_end",
    "accession",
    "available",
    "shares",
    "basis_date",
    "flag",
    "final_flag",
    "final_from",
)
_EPOCH = date(1970, 1, 1).toordinal()


def share_panel(
    table: pl.DataFrame,
    splits: pl.DataFrame,
    dates: Sequence[date],
    sids: Ints,
    *,
    max_age_days: int | None = share_data.MAX_AGE_DAYS,
) -> SharePanel:
    """``shares.counts_on(table, day, splits)`` for every day of ``dates`` at once.

    The reader of record is ``data.shares.counts_on``; calling it once per day
    costs about 15 ms a day (68 s for the stored panel), so this builds the
    same answers from one call. Two facts make that exact:

    - *An issuer's answer changes only on a known set of days*: when one of
      its rows becomes public, when a later filing settles a row
      (``final_from``), when a count passes its age limit or a class passes
      the limit after which it no longer has to be reported, and on a split's
      ex-date. Between those days the answer is carried.
    - *The reader only compares dates with the day asked for and with each
      other*, and decides issuer by issuer (the securities sharing
      ``sid // SID_SLOTS``). So an issuer's rows can be copied once per
      change day, each copy moved in time so that its change day lands on one
      common day and given an issuer number of its own, and the reader asked
      about that one day.

    A row is left out of the copies for days on which it can no longer
    matter: from the day a later row of the same class is public that is
    usable for good, sorts after it and describes a period at least as late.
    The reader would never pick the earlier row from then on. Tests compare
    this with ``counts_on`` day by day on invented tables, and the validation
    run does the same on sampled days of the stored table.

    Nothing looks ahead that the reader does not: a row is copied only to
    days on or after its ``available``.
    """
    t_n, n = len(dates), len(sids)
    value = np.full((t_n, n), np.nan)
    company = np.full((t_n, n), np.nan)
    counted = np.full((t_n, n), np.nan)
    basis = np.zeros((t_n, n), dtype=np.int8)
    empty = SharePanel(value, company, counted, basis, 0, 0)
    if not t_n or not n or table.is_empty():
        return empty
    grid = _days(dates)
    slots = SID_SLOTS
    col_home = (sids // slots).astype(np.int64)
    if (np.diff(sids) <= 0).any():
        raise ValueError("security ids must ascend")
    home = (pl.col("sid") // slots).cast(pl.Int64)
    tab = (
        table.select(_SHARE_COLUMNS)
        .with_columns(home.alias("home"))
        .filter(
            pl.col("home").is_in(np.unique(col_home).tolist()) & (pl.col("available") <= dates[-1])
        )
    )
    if tab.is_empty():
        return empty
    # From which day a row can no longer matter (null: never).
    usable_from = pl.max_horizontal(
        "available", pl.col("final_from").fill_null(pl.col("available"))
    )
    for_good = pl.col("flag").is_in(share_data.USABLE) & pl.col("final_flag").is_null()
    later = (
        tab.filter(for_good)
        .select(
            "home",
            "class_id",
            pl.col("available").alias("next_at"),
            pl.col("period_end").alias("next_end"),
        )
        .sort("next_at")
    )
    tab = (
        tab.with_columns(usable_from.alias("u"))
        .sort("u")
        .join_asof(
            later,
            left_on="u",
            right_on="next_at",
            by=["home", "class_id"],
            strategy="forward",
            allow_exact_matches=False,
            check_sortedness=False,
        )
        .with_columns(
            pl.when(pl.col("next_end") >= pl.col("period_end"))
            .then(pl.col("next_at"))
            .otherwise(None)
            .alias("gone")
        )
        .drop("u", "next_at", "next_end")
    )
    # The days on which an issuer's answer can change.
    changes = [
        tab.select("home", pl.col("available").alias("day")),
        tab.filter(pl.col("final_from").is_not_null()).select(
            "home", pl.col("final_from").alias("day")
        ),
        tab.select("home", pl.lit(dates[0], dtype=pl.Date).alias("day")).unique(),
    ]
    if max_age_days is not None:
        for limit in (max_age_days, share_data.REPORTED_DAYS):
            passed = pl.col("period_end") + pl.duration(days=limit + 1)
            changes.append(
                tab.filter(pl.col("gone").is_null() | (pl.col("gone") > passed)).select(
                    "home", passed.cast(pl.Date).alias("day")
                )
            )
    sp = (
        splits.select("sid", "ex_date", "ratio")
        .with_columns(home.alias("home"))
        .filter(
            pl.col("home").is_in(tab["home"].unique().implode()) & (pl.col("ex_date") <= dates[-1])
        )
    )
    changes.append(sp.select("home", pl.col("ex_date").alias("day")))
    days = pl.concat(changes)
    rows = np.searchsorted(grid, days.select(_ordinal("day")).to_series().to_numpy())
    points = (
        days.select("home", pl.Series("row", rows))
        .filter(pl.col("row") < t_n)
        .unique()
        .sort("home", "row")
    )
    ev_home = points["home"].to_numpy()
    ev_row = points["row"].to_numpy().astype(np.int64)
    k_n = len(ev_home)
    homes = np.unique(ev_home)
    key = np.searchsorted(homes, ev_home) * (t_n + 1) + ev_row  # ascending

    def copies(of_home: Ints, lo_row: Ints, hi_row: Ints) -> tuple[Ints, Ints]:
        """For each item, the points of its issuer with ``lo_row <= row < hi_row``:
        (item index, point index), one pair per copy."""
        h = np.searchsorted(homes, of_home) * (t_n + 1)
        start = np.searchsorted(key, h + lo_row)
        stop = np.maximum(np.searchsorted(key, h + hi_row), start)
        count = stop - start
        item = np.repeat(np.arange(len(of_home)), count)
        first = np.repeat(start - (np.cumsum(count) - count), count)
        return item, np.arange(int(count.sum())) + first

    avail_row = np.searchsorted(grid, tab.select(_ordinal("available")).to_series().to_numpy())
    gone = tab.select(_ordinal("gone")).to_series()
    gone_row = np.where(
        gone.is_null().to_numpy(), t_n, np.searchsorted(grid, gone.fill_null(0).to_numpy())
    )
    item, point = copies(tab["home"].to_numpy(), avail_row, gone_row)
    anchor = grid[-1]
    shift = pl.Series("shift", (anchor - grid[ev_row[point]]).astype(np.int32))
    moved = [
        ((pl.col(c).cast(pl.Int32) + pl.col("shift")).cast(pl.Date)).alias(c)
        for c in ("period_end", "available", "basis_date", "final_from")
    ]
    pseudo = (pl.Series("point", point) + 1) * slots
    copied = (
        tab[item]
        .with_columns(shift, pseudo.alias("issuer"))
        .with_columns(*moved, (pl.col("issuer") + pl.col("sid") % slots).alias("sid"))
        .select(_SHARE_COLUMNS)
    )
    # A split matters to a point from its ex-date on.
    ex_row = np.searchsorted(grid, sp.select(_ordinal("ex_date")).to_series().to_numpy())
    s_item, s_point = copies(sp["home"].to_numpy(), ex_row, np.full(len(sp), t_n))
    s_shift = pl.Series("shift", (anchor - grid[ev_row[s_point]]).astype(np.int32))
    copied_splits = (
        sp[s_item]
        .with_columns(s_shift, ((pl.Series("point", s_point) + 1) * slots).alias("issuer"))
        .with_columns(
            (pl.col("ex_date").cast(pl.Int32) + pl.col("shift")).cast(pl.Date).alias("ex_date"),
            (pl.col("issuer") + pl.col("sid") % slots).alias("sid"),
        )
        .select("sid", "ex_date", "ratio")
    )
    got = share_data.counts_on(copied, dates[-1], copied_splits, max_age_days=max_age_days)
    # Every point is an event for each column of its issuer, count or no count.
    lo = np.searchsorted(col_home, ev_home, side="left")
    hi = np.searchsorted(col_home, ev_home, side="right")
    width = hi - lo
    at_row = np.repeat(ev_row, width)
    at_col = np.arange(int(width.sum())) + np.repeat(lo - (np.cumsum(width) - width), width)
    event = np.zeros((t_n, n), dtype=bool)
    event[at_row, at_col] = True
    if not got.is_empty():
        g_point = (got["sid"].to_numpy() // slots - 1).astype(np.int64)
        g_sid = ev_home[g_point] * slots + got["sid"].to_numpy() % slots
        c = np.searchsorted(sids, g_sid)
        ok = (c < n) & (sids[np.minimum(c, n - 1)] == g_sid)
        r, c, g_point = ev_row[g_point][ok], c[ok], g_point[ok]
        own = got["value_shares"].fill_null(np.nan).to_numpy()[ok]
        value[r, c] = np.where(own > 0, own, np.nan)
        whole = got["company_shares"].fill_null(np.nan).to_numpy()[ok]
        company[r, c] = np.where(whole > 0, whole, np.nan)
        ended = got.select(_ordinal("period_end")).to_series().to_numpy()[ok]
        counted[r, c] = ended - (anchor - grid[ev_row[g_point]])
        code = {name: i for i, name in enumerate(SHARE_BASIS)}
        basis[r, c] = np.array([code[b] for b in got["basis"].to_list()], dtype=np.int8)[ok]
    idx = np.where(event, np.arange(t_n)[:, None], -1)
    np.maximum.accumulate(idx, axis=0, out=idx)
    seen = idx >= 0
    idx = np.maximum(idx, 0)
    cols = np.arange(n)[None, :]
    return SharePanel(
        value=np.where(seen, value[idx, cols], np.nan),
        company=np.where(seen, company[idx, cols], np.nan),
        counted=np.where(seen, counted[idx, cols], np.nan),
        basis=np.where(seen, basis[idx, cols], 0).astype(np.int8),
        points=k_n,
        rows=len(copied),
    )


def ttm_events(facts: pl.DataFrame) -> pl.DataFrame:
    """Events (sid, available, period_end, value) of a trailing-twelve-month flow.

    A period of 350 to 380 days is a year and is used as reported. A shorter
    period (75 to 290 days) that starts where a reported year ended is a
    year-to-date value and gives
    ``year + year-to-date - the same year-to-date one year before``,
    each piece in the latest version available on the event day. If more than
    one earlier period fits, the closest in dates among those already
    available is used, so a filing that arrives later cannot change an
    earlier day's answer. As of any day the value in force belongs to the
    latest period end for which a value can be computed; an annual value wins
    over a derived one for the same period end.

    Filers restate comparatives with period boundaries moved by a few days, so
    two periods can end on one day and two earlier periods can fit equally
    well. Every such tie goes to the version filed most recently as of the
    day, then to the later period start, so the answer never depends on row
    order. At most one event is returned per security and day.
    """
    v = latest_versions(facts).with_columns(
        ((pl.col("period_end") - pl.col("period_start")).dt.total_days() + 1).alias("span")
    )
    ver = v.select("sid", "period_start", "period_end", "available", "value")
    annual = v.filter(pl.col("span").is_between(350, 380))
    part = v.filter(pl.col("span").is_between(75, 290))
    ident = ["sid", "period_start", "period_end"]
    periods = part.select(*ident, "span").unique()
    year_p = annual.select(
        "sid", pl.col("period_start").alias("y_start"), pl.col("period_end").alias("y_end")
    ).unique()
    part_p = periods.select(
        "sid",
        pl.col("period_start").alias("p_start"),
        pl.col("period_end").alias("p_end"),
        pl.col("span").alias("p_span"),
    )
    gap = (pl.col("period_start") - pl.col("y_end")).dt.total_days()
    back = (pl.col("period_end") - pl.col("p_end")).dt.total_days()
    linked = (
        periods.join(year_p, on="sid")
        .filter(gap.is_between(-2, 4))
        .join(part_p, on="sid")
        .filter(back.is_between(355, 375) & ((pl.col("span") - pl.col("p_span")).abs() <= 10))
        .with_columns((gap - 1).abs().alias("off_year"), (back - 365).abs().alias("off_prior"))
        .select(*ident, "y_start", "y_end", "p_start", "p_end", "off_year", "off_prior")
    )
    # Every day on which any piece of any way of computing a period got a new
    # version; every way is evaluated on every such day of its period.
    pieces = (("period_start", "period_end"), ("y_start", "y_end"), ("p_start", "p_end"))
    days = pl.concat(
        [
            linked.join(
                ver.select(
                    "sid",
                    pl.col("period_start").alias(a),
                    pl.col("period_end").alias(b),
                    "available",
                ),
                on=["sid", a, b],
            ).select(*ident, "available")
            for a, b in pieces
        ]
    ).unique()
    out = linked.join(days, on=ident).sort("available")
    for (a, b), name in zip(pieces, ("cur", "year", "prior"), strict=True):
        right = ver.select(
            "sid",
            pl.col("period_start").alias(a),
            pl.col("period_end").alias(b),
            "available",
            pl.col("value").alias(name),
            pl.col("available").alias(f"{name}_at"),
        ).sort("available")
        out = out.join_asof(
            right, on="available", by=["sid", a, b], strategy="backward", check_sortedness=False
        )
    derived = (
        out.drop_nulls(["cur", "year", "prior"])
        .sort(
            [
                *ident,
                "available",
                "off_year",
                "off_prior",
                "year_at",
                "prior_at",
                "y_start",
                "p_start",
                "y_end",
                "p_end",
            ],
            descending=[False] * 6 + [True] * 6,
        )  # fmt: skip
        .unique(subset=[*ident, "available"], keep="first", maintain_order=True)
        .select(
            "sid",
            "available",
            "period_start",
            "period_end",
            (pl.col("year") + pl.col("cur") - pl.col("prior")).alias("value"),
            pl.lit(0, dtype=pl.Int64).alias("annual"),
            pl.col("cur_at").alias("fresh"),
        )
    )
    direct = annual.select(
        "sid",
        "available",
        "period_start",
        "period_end",
        "value",
        pl.lit(1, dtype=pl.Int64).alias("annual"),
        pl.col("available").alias("fresh"),
    )
    rank = _ordinal("period_end") * 2 + pl.col("annual")
    return (
        pl.concat([derived, direct])
        .with_columns(rank.alias("rank"))
        .sort(["sid", "available", "rank", "fresh", "period_start"])
        .with_columns(pl.col("rank").cum_max().over("sid").alias("best"))
        .filter(pl.col("rank") == pl.col("best"))
        .unique(subset=["sid", "available"], keep="last", maintain_order=True)
        .select("sid", "available", "period_end", "value")
    )


def carry_forward(
    events: pl.DataFrame, dates: Sequence[date], sids: Ints, max_age: int
) -> tuple[Floats, Floats]:
    """Events as (days, stocks) arrays: the value in force at each close and the
    period end it describes (as an ordinal; NaN where nothing is in force).

    An event takes effect on the first grid day on or after its ``available``
    date. A value whose period ended more than ``max_age`` days ago is dropped.
    """
    t_n, n = len(dates), len(sids)
    value = np.full((t_n, n), np.nan)
    ended = np.full((t_n, n), np.nan)
    if events.is_empty() or not t_n:
        return value, ended
    grid = _days(dates)
    pos = {int(s): i for i, s in enumerate(sids.tolist())}
    ev = events.filter(pl.col("sid").is_in(list(pos))).sort(
        ["sid", "available"], maintain_order=True
    )
    col = np.array([pos[int(s)] for s in ev["sid"].to_list()], dtype=np.int64)
    row = np.searchsorted(grid, ev.select(_ordinal("available")).to_series().to_numpy())
    val = ev["value"].to_numpy()
    end = ev.select(_ordinal("period_end")).to_series().to_numpy().astype(np.float64)
    # Rows are in availability order per stock. Of several events that land on
    # one grid day (filings over a weekend), the last is the one in force.
    cell = row * n + col
    last = np.ones(len(cell), dtype=bool)
    last[:-1] = cell[1:] != cell[:-1]
    keep = (row < t_n) & last
    value[row[keep], col[keep]] = val[keep]
    ended[row[keep], col[keep]] = end[keep]
    have = np.isfinite(ended)
    idx = np.where(have, np.arange(t_n)[:, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    cols = np.arange(n)[None, :]
    value, ended = value[idx, cols], ended[idx, cols]
    stale = (grid[:, None] - ended) > max_age
    value[stale] = np.nan
    ended[stale] = np.nan
    return value, ended


def _rolling_sum(x: Floats, window: int) -> Floats:
    """Sum of the last ``window`` rows; rows with fewer behind them use what there is."""
    cs = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
    lo = np.maximum(np.arange(x.shape[0]) + 1 - window, 0)
    out: Floats = cs[1:] - cs[lo]
    return out


@dataclass(frozen=True)
class Inputs:
    """The contract tables a panel is built from, already loaded."""

    security: pl.DataFrame
    # sid, date, close, volume, suspect: one row per security and day.
    prices: pl.DataFrame
    actions: pl.DataFrame
    fundamentals: pl.DataFrame
    # ``share_count`` rows of every issuer with a priced security, however old.
    share_count: pl.DataFrame


def untraded_giants(cap: Floats, traded: Floats) -> Bools:
    """Market values too large for how little the security trades.

    ``cap`` and ``traded`` (dollars traded that day) are (days, securities).
    True where the market value is among the day's ``CAP_CHECK_RANK`` largest
    and the median of ``traded`` over the trailing ``TURNOVER_WINDOW`` days,
    that day included, is under ``MIN_TURNOVER`` of it. Nothing after the day
    is read. A security with fewer than ``TURNOVER_MIN_DAYS`` known volumes in
    the window is not judged, and nor is a day with fewer than
    ``CAP_CHECK_MIN`` market values: among a few dozen stocks every one is
    "among the largest" and a thinly traded small company would be refused.
    """
    t_n, n = cap.shape
    out = np.zeros((t_n, n), dtype=bool)
    if not t_n or n < CAP_CHECK_MIN:
        return out
    ranked = np.where(np.isfinite(cap), cap, 0.0)
    enough = (ranked > 0).sum(axis=1) >= CAP_CHECK_MIN
    bar = np.partition(ranked, n - CAP_CHECK_RANK, axis=1)[:, n - CAP_CHECK_RANK]
    large = (ranked >= bar[:, None]) & (ranked > 0) & enough[:, None]
    cols = np.flatnonzero(large.any(axis=0))
    if not len(cols):
        return out
    pad = np.full((TURNOVER_WINDOW - 1, n), np.nan)
    step = 64
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)  # windows with no volume at all
        for k in range(0, len(cols), step):
            pick = cols[k : k + step]
            rows = np.flatnonzero(large[:, pick].any(axis=1))
            lo, hi = int(rows[0]), int(rows[-1]) + 1
            series = np.concatenate([pad[:, pick], traded[:, pick]])[lo : hi + TURNOVER_WINDOW - 1]
            windows = np.lib.stride_tricks.sliding_window_view(series, TURNOVER_WINDOW, axis=0)
            known = np.isfinite(windows).sum(axis=-1) >= TURNOVER_MIN_DAYS
            typical = np.nanmedian(windows, axis=-1)
            thin = known & (typical < MIN_TURNOVER * cap[lo:hi, pick])
            out[lo:hi, pick] = thin & large[lo:hi, pick]
    return out


def one_price_per_day(rows: pl.DataFrame) -> pl.DataFrame:
    """One row per security and day from rows that may come from several sources.

    A row whose source ends in ``suspect_price`` loses to any row that does
    not; among equals the first source in name order is taken. ``suspect`` is
    true where the row kept is a suspect one: that close is not to be used.
    """
    suspect = pl.col("source").str.ends_with(SUSPECT_PRICE)
    return (
        rows.with_columns(suspect.alias("suspect"))
        .sort(["sid", "date", "suspect", "source"])
        .unique(subset=["sid", "date"], keep="first", maintain_order=True)
        .drop("source")
    )


def load_inputs(
    layout: Layout, start: date, end: date | None = None, sids: Sequence[int] | None = None
) -> Inputs:
    """Read what a panel from ``start`` needs. Prices only through ``scan_prices``."""
    security = SECURITY.validate(pl.read_parquet(layout.master / "security.parquet"))
    whole = scan_prices(layout)
    if end is not None:
        whole = whole.filter(pl.col("date") <= end)
    if sids is not None:
        whole = whole.filter(pl.col("sid").is_in(list(sids)))
    prices = one_price_per_day(
        whole.filter(pl.col("date") >= start)
        .select("sid", "date", "source", "close", "volume")
        .collect()
    )
    have = prices["sid"].unique().to_list()
    actions = load_actions(layout).filter(pl.col("sid").is_in(have))
    # Facts attach to an issuer's primary security: read them for every
    # security of the issuers priced, so a second class can use them.
    ciks = security.filter(pl.col("sid").is_in(have))["cik"].unique()
    kin = security.filter(pl.col("cik").is_in(ciks.implode()))["sid"].to_list()
    fund = pl.scan_parquet(layout.fundamentals / "fundamental_pit.parquet").filter(
        pl.col("sid").is_in(sorted(set(kin) | set(have)))
        & pl.col("concept").is_in([*INSTANTS, *FLOWS])
        & (pl.col("unit") == "USD")
        & (pl.col("period_end") >= start - timedelta(days=FUND_LOOKBACK_DAYS))
    )
    homes = sorted({int(s) // SID_SLOTS for s in have})
    counts = share_data.load(layout).filter((pl.col("sid") // SID_SLOTS).is_in(homes))
    if end is not None:
        fund = fund.filter(pl.col("available") <= end)
        counts = counts.filter(pl.col("available") <= end)
    return Inputs(security, prices, actions, fund.collect(), counts)


def build_panel(
    inputs: Inputs,
    *,
    types: tuple[str, ...] = ("common",),
    extra_sids: Sequence[int] = (),
    raw_dtype: type[np.floating] = np.float32,
) -> tuple[Panel, dict[str, object]]:
    """The panel over every day in ``inputs.prices`` and every security of ``types``.

    Returns, caps and prices are float64. The raw descriptors are float32 by
    default: they are ranked and standardized before use, and at 8,000 stocks
    over fifteen years each one is 240 MB as float64. Intermediate arrays are
    freed as they are used up.

    Market value. ``cap`` is the security's own: its close times
    ``value_shares`` (its class count; the company total for an issuer whose
    classes could not be told apart, ``basis = company``). ``size_cap`` is
    the company's: the sum over the issuer's priced securities, of any type,
    of close times ``company_shares``. Size and the two ratios to market
    value (book to price, earnings yield) use the company's; weights use the
    security's. A security quoted as depositary shares (``basis = ads``) has
    no ``value_shares``: no market value is formed and it is covered by the
    ``no_cap`` rule.

    ``extra_sids`` adds columns with no data (a state may still hold securities
    that have stopped trading). Returns the panel and counts for the report.
    """
    sec = inputs.security.filter(pl.col("security_type").is_in(types))
    prices = inputs.prices
    dates: list[date] = (
        prices.join(sec.select("sid"), on="sid", how="semi")["date"].unique().sort().to_list()
    )
    kept = set(prices.join(sec.select("sid"), on="sid", how="semi")["sid"].unique().to_list())
    kept |= {int(s) for s in extra_sids}
    # Every priced security is laid out, so that a company's value can be
    # summed over its classes; the panel keeps the columns of ``types``.
    all_list = sorted(set(prices["sid"].unique().to_list()) | kept)
    all_sids = np.array(all_list, dtype=np.int64)
    keep = np.array([s in kept for s in all_list], dtype=bool)
    t_n, n_all = len(dates), len(all_list)
    grid = _days(dates)
    pos = {s: i for i, s in enumerate(all_list)}
    prices = prices.filter(pl.col("date").is_in(dates)) if t_n else prices.clear()

    def scatter(frame: pl.DataFrame, day_col: str, value_col: str, fill: float) -> Floats:
        out = np.full((t_n, n_all), fill)
        if frame.is_empty() or not t_n:
            return out
        rows = np.searchsorted(grid, frame.select(_ordinal(day_col)).to_series().to_numpy())
        cols = np.array([pos[int(s)] for s in frame["sid"].to_list()], dtype=np.int64)
        ok = rows < t_n
        np.add.at(out, (rows[ok], cols[ok]), frame[value_col].to_numpy()[ok] - fill)
        return out

    quote = np.full((t_n, n_all), np.nan)  # the close as stored
    volume = np.full((t_n, n_all), np.nan)
    suspect = np.zeros((t_n, n_all), dtype=bool)
    if t_n:
        r = np.searchsorted(grid, prices.select(_ordinal("date")).to_series().to_numpy())
        c = np.array([pos[int(s)] for s in prices["sid"].to_list()], dtype=np.int64)
        quote[r, c] = prices["close"].to_numpy()
        volume[r, c] = prices["volume"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        suspect[r, c] = prices["suspect"].to_numpy()
    # ``good``: closes a return may be formed from. ``close``: what the
    # security is carried at, which on a suspect day is its last good close.
    good = np.where(suspect, np.nan, quote)
    last = np.where(np.isfinite(good), np.arange(t_n)[:, None], -1)
    if t_n:
        np.maximum.accumulate(last, axis=0, out=last)
    prior = np.where(last >= 0, good[np.maximum(last, 0), np.arange(n_all)[None, :]], np.nan)
    close = np.where(suspect, prior, quote)
    volume[suspect] = np.nan
    dollars = good * volume  # traded that day, at the close
    del quote, last, prior

    acts = inputs.actions.filter(pl.col("sid").is_in(all_list))
    first_day = dates[0] if dates else date.max
    restated = acts.filter(pl.col("kind").is_in(["split", "stock_dividend"])).select(
        "sid", "ex_date", "source", pl.col("ratio").log().alias("log_ratio")
    )
    in_grid = restated.filter(pl.col("ex_date") >= first_day)
    # Every factor the vendor applied moved the close, so returns use them all,
    # read as the backtester reads them (``backtest.market.resolve``): a real
    # split, and a vendor factor under 1, multiply the shares held; a vendor
    # factor f above 1 is value that left, worth ``1 - 1/f`` of the last close
    # per share then held.
    vendor = pl.col("source").str.ends_with("adjustment_factor")
    left_rows = in_grid.filter(vendor & (pl.col("log_ratio") > 0)).with_columns(
        (1.0 - (-pl.col("log_ratio")).exp()).alias("share")
    )
    log_ratio = scatter(in_grid, "ex_date", "log_ratio", 0.0)
    left_share = scatter(left_rows, "ex_date", "share", 0.0)  # of the last close, per old share
    log_held = log_ratio - scatter(left_rows, "ex_date", "log_ratio", 0.0)
    real_log = scatter(in_grid.filter(~vendor), "ex_date", "log_ratio", 0.0)
    # Share counts and per-share amounts are restated by real splits only.
    true_splits = share_data.split_rows(acts)
    logs = true_splits.with_columns(pl.col("ratio").log().alias("log_ratio"))
    before = (
        logs.filter(pl.col("ex_date") < first_day).group_by("sid").agg(pl.col("log_ratio").sum())
    )
    base = np.zeros(n_all)
    for s, v in zip(before["sid"].to_list(), before["log_ratio"].to_list(), strict=True):
        base[pos[int(s)]] = v
    split_only = scatter(logs.filter(pl.col("ex_date") >= first_day), "ex_date", "log_ratio", 0.0)
    cum_split = base[None, :] + np.cumsum(split_only, axis=0)  # log of shares per original share
    del split_only
    cash = acts.filter(
        pl.col("kind").is_in(["cash_dividend", "return_of_capital"])
        & (pl.col("ex_date") >= first_day)
    )
    paid = scatter(cash.select("sid", "ex_date", "cash"), "ex_date", "cash", 0.0)
    # A distribution the price source reported as a dividend but that looks
    # like a spin-off is part of the return, not of the dividend yield.
    ordinary = cash.filter(
        (pl.col("kind") == "cash_dividend") & ~pl.col("source").str.contains("suspect")
    )
    dividend = scatter(ordinary.select("sid", "ex_date", "cash"), "ex_date", "cash", 0.0)

    ret = np.full((t_n, n_all), np.nan)
    explained = log_ratio != 0.0
    twice = np.zeros((t_n, n_all), dtype=bool)
    by_suspect = by_low = 0
    with np.errstate(invalid="ignore", divide="ignore"):
        if t_n > 1:
            # The vendor writes some spin-offs as a price factor and as cash on
            # the same day. The factor already carries the value that left.
            # Both per share held after the day's real splits, as cash is stated.
            left = good[:-1] * np.exp(-real_log[1:]) * left_share[1:]
            twice[1:] = (
                (left_share[1:] > 0)
                & (paid[1:] > 0)
                & (np.abs(paid[1:] / left - 1.0) <= SAME_DISTRIBUTION)
            )
            paid[twice] = 0.0
            dividend[twice] = 0.0
            # Cash on a split's ex-date is per share as it trades that day,
            # after the split: a holder of one old share gets it on every
            # share the split left him with.
            held = np.exp(log_held[1:])
            ret[1:] = held * (good[1:] + paid[1:]) / good[:-1] + left_share[1:] - 1.0
            was = held * (close[1:] + paid[1:]) / close[:-1] + left_share[1:] - 1.0
            by_suspect = int((np.isfinite(was) & (suspect[1:] | suspect[:-1])).sum())
            low = good[:-1] < MIN_RETURN_CLOSE
            by_low = int((np.isfinite(ret[1:]) & low).sum())
            ret[1:][low] = np.nan
            explained[1:] |= held * dividend[1:] >= EXPLAINING_CASH * good[:-1]
            del was, low, left, held
    ret[~np.isfinite(ret)] = np.nan
    # A distribution the data layer could not vouch for: the day's return is
    # not used at all (the model holds it out and counts it).
    flagged_rows = cash.filter(pl.col("source").str.contains("suspect"))
    flagged = scatter(flagged_rows.select("sid", "ex_date", "cash"), "ex_date", "cash", 0.0) != 0.0
    del paid, log_ratio, log_held, real_log, left_share, good

    sh = share_panel(inputs.share_count, true_splits, dates, all_sids)
    cap = close * sh.value
    cap[~(np.isfinite(cap) & (cap > 0))] = np.nan
    # Last resort against a count on the wrong scale (a filing in thousands
    # read as units): the data layer's own bound, then :func:`untraded_giants`.
    over = (cap > MAX_CAP) | untraded_giants(cap, dollars)
    cap[over] = np.nan
    # The company's value: every priced class at its own price.
    part = close * sh.company
    part[~(np.isfinite(part) & (part > 0)) | over] = 0.0
    home = all_sids // SID_SLOTS
    starts = np.flatnonzero(np.concatenate([[True], home[1:] != home[:-1]]))
    if n_all and t_n:
        group = np.cumsum(np.concatenate([[0], (home[1:] != home[:-1]).astype(np.int64)]))
        size_cap = np.add.reduceat(part, starts, axis=1)[:, group]
    else:
        size_cap = np.zeros((t_n, n_all))
    size_cap = np.where(np.isfinite(cap) & (size_cap > 0), size_cap, cap)
    del part
    shares = sh.value
    traded = np.isfinite(close)
    basis_days = {
        name: int((traded & (sh.basis == i))[:, keep].sum()) for i, name in enumerate(SHARE_BASIS)
    }

    # The panel's own columns from here on.
    sid_list = [s for s, k in zip(all_list, keep, strict=True) if k]
    sids = all_sids[keep]
    n = len(sid_list)
    close, volume, ret, cap, size_cap, shares = (
        np.ascontiguousarray(x[:, keep]) for x in (close, volume, ret, cap, size_cap, shares)
    )
    explained, flagged, traded, suspect = (
        np.ascontiguousarray(x[:, keep]) for x in (explained, flagged, traded, suspect)
    )
    dividend, cum_split = dividend[:, keep], cum_split[:, keep]
    over_n, twice_n = int(over[:, keep].sum()), int(twice[:, keep].sum())
    over_sids = all_sids[keep][over[:, keep].any(axis=0)].astype(int).tolist()
    over_spans = []
    for j in np.flatnonzero(keep & over.any(axis=0)):
        rows = np.flatnonzero(over[:, j])
        for run in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1):
            over_spans.append(
                {
                    "sid": int(all_sids[j]),
                    "first": dates[int(run[0])].isoformat(),
                    "last": dates[int(run[-1])].isoformat(),
                    "days": len(run),
                }
            )
    del over, twice

    # A second class of an issuer has no facts of its own: it reads the
    # issuer's, which sit on one security of the same company id.
    fund = inputs.fundamentals
    owner = dict(
        zip(inputs.security["sid"].to_list(), inputs.security["cik"].to_list(), strict=True)
    )
    with_facts: dict[int, list[int]] = {}
    for s in fund["sid"].unique().to_list():
        with_facts.setdefault(owner.get(int(s), -1), []).append(int(s))
    borrowed: dict[int, int] = {}
    for s in sid_list:
        source = with_facts.get(owner.get(s, -2), [])
        if s not in source and len(source) == 1:
            borrowed[s] = source[0]
    if borrowed:
        lent = pl.DataFrame(
            {"sid": list(borrowed.values()), "to": list(borrowed.keys())},
            schema={"sid": fund.schema["sid"], "to": fund.schema["sid"]},
        )
        fund = pl.concat(
            [
                fund,
                fund.join(lent, on="sid").with_columns(pl.col("to").alias("sid")).drop("to"),
            ]
        )
    usd = {name: fund.filter(pl.col("concept") == name) for name in (*INSTANTS, *FLOWS)}
    raw: dict[str, NDArray[np.floating]] = {}

    def keep_raw(name: str, a: Floats) -> None:
        a[~np.isfinite(a) | ~np.isfinite(cap)] = np.nan
        raw[name] = np.ascontiguousarray(a, dtype=raw_dtype)

    with np.errstate(invalid="ignore", divide="ignore"):
        equity, _ = carry_forward(instant_events(usd["Equity"]), dates, sids, MAX_AGE_DAYS)
        keep_raw("book_to_price", equity / size_cap)
        assets, _ = carry_forward(instant_events(usd["Assets"]), dates, sids, MAX_AGE_DAYS)
        keep_raw("leverage", np.where(assets > 0, 1.0 - equity / assets, np.nan))
        del equity
        income, _ = carry_forward(ttm_events(usd["NetIncome"]), dates, sids, MAX_AGE_DAYS)
        keep_raw("earnings_yield", income / size_cap)
        revenue, _ = carry_forward(ttm_events(usd["Revenue"]), dates, sids, MAX_AGE_DAYS)
        # Growth compares the trailing year with the one a year (252 trading
        # days) earlier.
        year_ago = np.full((t_n, n), np.nan)
        if t_n > YIELD_WINDOW:
            year_ago[YIELD_WINDOW:] = revenue[:-YIELD_WINDOW]
        keep_raw("growth", np.where(year_ago > 0, revenue / year_ago - 1.0, np.nan))
        del revenue, year_ago
        operating, _ = carry_forward(ttm_events(usd["OperatingIncome"]), dates, sids, MAX_AGE_DAYS)
        profit = np.where(np.isfinite(operating), operating, income)
        keep_raw("profitability", np.where(assets > 0, profit / assets, np.nan))
        del operating, income, profit, assets
        # Dividends of the last year, each restated to today's share basis.
        per_base = _rolling_sum(dividend * np.exp(cum_split), YIELD_WINDOW) * np.exp(-cum_split)
        seen = _rolling_sum(traded.astype(np.float64), YIELD_WINDOW)
        whole = (np.arange(t_n) >= YIELD_WINDOW - 1)[:, None]
        keep_raw("dividend_yield", np.where(whole & (seen >= 200), per_base / close, np.nan))
        del per_base, seen, dividend, cum_split
        turn = np.where(np.isfinite(volume) & (shares > 0), volume / shares, np.nan)
        del volume, shares
        got = np.isfinite(turn)
        days_got = _rolling_sum(got.astype(np.float64), LIQUIDITY_WINDOW)
        mean = _rolling_sum(np.where(got, turn, 0.0), LIQUIDITY_WINDOW) / days_got
        del turn, got
        whole_l = (np.arange(t_n) >= LIQUIDITY_WINDOW - 1)[:, None]
        keep_raw(
            "liquidity", np.where((days_got >= 42) & whole_l & (mean > 0), np.log(mean), np.nan)
        )
        del mean, days_got

    sic = dict(zip(sec["sid"].to_list(), sec["sic"].to_list(), strict=True))
    sector = np.array([SECTOR_NAMES.index(sector_of(sic.get(s))) for s in sid_list], dtype=np.int64)
    panel = Panel(
        dates=dates,
        sids=sids,
        ret=ret,
        cap=cap,
        sector=sector,
        sector_names=SECTOR_NAMES,
        raw={name: raw[name] for name in RAW_DESCRIPTORS},
        priced=traded,
        price=close,
        explained=explained,
        flagged=flagged,
        # Every cap is from a count in date: the reader drops older ones.
        cap_flag=np.zeros((t_n, n), dtype=np.uint8),
        size_cap=size_cap,
    )
    no_cap = traded & ~np.isfinite(cap)
    never = traded.any(axis=0) & ~np.isfinite(cap).any(axis=0)
    stats: dict[str, object] = {
        "days": t_n,
        "securities": n,
        "priced_stock_days": int(traded.sum()),
        "priced_without_cap": int(no_cap.sum()),
        "securities_never_with_cap": sids[never].astype(int).tolist(),
        "cap_from_carried_count": 0,
        "returns_flagged_by_data_layer": int((flagged & np.isfinite(ret)).sum()),
        "unclassified_sector": int((sector == len(SECTOR_NAMES) - 1).sum()),
        "share_reader": {
            "points": sh.points,
            "rows_copied": sh.rows,
            "rows": len(inputs.share_count),
        },
        "priced_stock_days_by_share_basis": basis_days,
        "caps_refused": over_n,
        "securities_refused": over_sids,
        "caps_refused_spans": over_spans,
        "suspect_price_closes": int(suspect.sum()),
        "returns_not_formed_suspect_price": by_suspect,
        "returns_not_formed_low_close": by_low,
        "distributions_stated_twice": twice_n,
        "securities_on_another_class_facts": len(borrowed),
    }
    return panel, stats


def coverage_by_year(panel: Panel) -> list[dict[str, object]]:
    """Per calendar year: securities, stock-days with a cap, and the share of
    those stock-days on which each raw descriptor is missing."""
    years = np.array([d.year for d in panel.dates])
    out: list[dict[str, object]] = []
    for year in sorted(set(years.tolist())):
        rows = years == year
        cap_ok = np.isfinite(panel.cap[rows])
        total = int(cap_ok.sum())
        line: dict[str, object] = {
            "year": int(year),
            "securities_with_cap": int(cap_ok.any(axis=0).sum()),
            "securities_with_return": int(np.isfinite(panel.ret[rows]).any(axis=0).sum()),
            "stock_days": total,
        }
        for name, a in panel.raw.items():
            miss = int((cap_ok & ~np.isfinite(a[rows])).sum())
            line[f"missing_{name}"] = miss / total if total else float("nan")
        out.append(line)
    return out
