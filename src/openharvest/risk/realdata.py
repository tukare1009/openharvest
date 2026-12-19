"""A :class:`Panel` from the contract tables: prices, actions, point-in-time fundamentals.

Point-in-time rules, each tested:

- A price or action enters on its own day. Row ``t`` uses closes up to ``t``.
- A fundamental value enters on its ``available`` date, never earlier. What a
  row sees is exactly ``fundamentals.as_of(table, day)``; the fast path here
  (events sorted by availability, carried forward) is tested against that
  reference.
- Share counts go through :func:`share_events`: each filed count is put on a
  common split basis (which splits it already reflects is decided from its
  filing day and its period end), checked for continuity against the last
  accepted count, and carried to the day it is used through every later
  split. All of a company's counts are read, however old, so the answer on a
  day is the same whether the panel starts in 2008 or last year.
- ``security.sic`` and ``security.security_type`` are today's values, not
  as-of values (the master has no history for them). Sectors therefore carry
  a small look-ahead: a company that changed its industry code is classified
  by its last code throughout. This is stated in ``docs/risk-model.md`` and
  cannot be fixed from the data at hand.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import polars as pl
from numpy.typing import NDArray

from ..data.backfill import load_actions, scan_prices
from ..data.paths import Layout
from ..schemas import SECURITY
from .panel import Panel
from .stats import Floats, Ints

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
MAX_SHARE_AGE_DAYS = 550  # an older count is still used, and flagged as carried
SHARE_JUMP = 1.5  # a count this far from the last accepted one waits for confirmation
UNIT_STEPS = (1e3, 1e-3, 1e6, 1e-6)  # counts filed in thousands or millions, or the reverse
EXPLAINING_CASH = 0.25  # a distribution of this share of the prior close explains a jump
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


def share_events(
    facts: pl.DataFrame, splits: pl.DataFrame, *, factor: float = SHARE_JUMP
) -> tuple[pl.DataFrame, dict[str, int], pl.DataFrame]:
    """Share-count events on a common split basis, screened for continuity.

    ``facts`` are ``SharesOutstanding`` rows; ``splits`` has ``sid``,
    ``ex_date`` and ``log_ratio``. Returns events (sid, available, period_end,
    value) whose value is the count divided by every split up to the basis it
    was stated on (multiply by the splits up to a day to get that day's
    count), the counts for the report, and the filings not accepted.

    *Which splits a filed count already reflects.* With ``period_end`` the day
    the count describes and ``available`` the day the filing can be used:

    - split on or before ``period_end``: reflected (the count was taken after it);
    - split after ``available``: not reflected (it had not happened);
    - split after ``period_end`` but on or before ``available``: either. A
      balance-sheet count is restated for it, a cover-page count often is not.
      The reading closer to the last accepted count is taken; with no earlier
      count, restated.

    *Continuity.* Counts are taken in the order they became available. A count
    within ``factor`` of the last accepted one (on the common basis) is
    accepted. One that is not, but is within ``factor`` after multiplying by
    one of ``UNIT_STEPS``, is a unit error and is accepted corrected, however
    often it recurs (a true change of a thousand times with no split does not
    happen; a filer repeating a unit mistake for several quarters does).
    Anything else waits: the last accepted count stays in force, and the new
    level is accepted only when the next filing is within ``factor`` of it. A company's
    first count has nothing to be checked against and is accepted, but it has
    no standing until a second filing agrees with it: if the second differs,
    the second replaces it (counted), and so on until two in a row agree.

    Known limits, both counted in the report. A true jump in the count (a
    re-organisation, a large merger) is used one filing late. And when a
    company's earliest count is itself a unit error, later counts are scaled
    to it: only prices or other fundamentals could tell, and that check
    belongs with the data.

    Nothing here looks ahead: what is in force on a day depends only on
    filings available by then and splits that had happened by then.
    """
    ev = instant_events(facts).filter(pl.col("value") > 0).sort(["sid", "available"])
    by_sid: dict[int, tuple[Ints, Floats]] = {}
    sp = splits.sort(["sid", "ex_date"])
    if not sp.is_empty():
        ex_all = sp.select(_ordinal("ex_date")).to_series().to_numpy()
        lr_all = sp["log_ratio"].to_numpy()
        sid_all = sp["sid"].to_numpy()
        cut = np.flatnonzero(np.diff(sid_all)) + 1
        starts = np.concatenate([[0], cut])
        by_sid = {
            int(sid_all[i]): (ex, np.concatenate([[0.0], np.cumsum(lr)]))
            for i, ex, lr in zip(starts, np.split(ex_all, cut), np.split(lr_all, cut), strict=True)
        }
    sid_col = ev["sid"].to_list()
    avail = ev.select(_ordinal("available")).to_series().to_numpy()
    ended = ev.select(_ordinal("period_end")).to_series().to_numpy()
    value = ev["value"].to_numpy()
    bound = float(np.log(factor))
    keep = np.zeros(len(sid_col), dtype=bool)
    out = np.full(len(sid_col), np.nan)
    reason: list[tuple[int, str]] = []
    counts = dict.fromkeys(
        (
            "filings",
            "accepted",
            "unit_corrected",
            "waiting",
            "confirmed_by_next",
            "replaced_unconfirmed",
            "either_basis",
        ),
        0,
    )
    last_sid, accepted, pending, settled = None, np.nan, np.nan, False
    none = (np.empty(0, dtype=np.int64), np.zeros(1))
    for i, sid in enumerate(sid_col):
        if sid != last_sid:
            last_sid, accepted, pending, settled = sid, np.nan, np.nan, False
        ex, cum = by_sid.get(int(sid), none)
        at_end = cum[np.searchsorted(ex, ended[i], side="right")]
        at_avail = cum[np.searchsorted(ex, avail[i], side="right")]
        logv = float(np.log(value[i]))
        v = logv - at_avail  # every split up to the filing is in the count
        if at_avail != at_end:
            counts["either_basis"] += 1
            other = logv - at_end
            if np.isfinite(accepted) and abs(other - accepted) < abs(v - accepted):
                v = other
        counts["filings"] += 1
        if not np.isfinite(accepted):
            settled = False
        elif abs(v - accepted) <= bound:
            settled = True
        elif (fix := [u for u in UNIT_STEPS if abs(v + np.log(u) - accepted) <= bound]) != []:
            v += float(np.log(fix[0]))
            counts["unit_corrected"] += 1
            reason.append((i, f"unit error, taken as x{fix[0]:g}"))
        elif not settled:
            # One filing against one filing: the later one stands.
            counts["replaced_unconfirmed"] += 1
            reason.append((i, f"replaces an unconfirmed count x{np.exp(accepted - v):.4g} away"))
        elif np.isfinite(pending) and abs(v - pending) <= bound:
            counts["confirmed_by_next"] += 1
            reason.append((i, "confirms the count that was waiting"))
        else:
            pending = v
            counts["waiting"] += 1
            reason.append((i, f"waits: x{np.exp(v - accepted):.4g} from the last accepted count"))
            continue
        accepted, pending = v, np.nan
        keep[i], out[i] = True, np.exp(v)
        counts["accepted"] += 1
    events = ev.with_columns(pl.Series("value", out)).filter(pl.Series(keep))
    rows = [i for i, _ in reason]
    held = ev[rows].with_columns(pl.Series("outcome", [r for _, r in reason], dtype=pl.String))
    return events.select("sid", "available", "period_end", "value"), counts, held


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
    prices: pl.DataFrame  # sid, date, close, volume (one row per security and day)
    actions: pl.DataFrame
    fundamentals: pl.DataFrame


def load_inputs(
    layout: Layout, start: date, end: date | None = None, sids: Sequence[int] | None = None
) -> Inputs:
    """Read what a panel from ``start`` needs. Prices only through ``scan_prices``."""
    security = SECURITY.validate(pl.read_parquet(layout.master / "security.parquet"))
    scan = scan_prices(layout).filter(pl.col("date") >= start)
    if end is not None:
        scan = scan.filter(pl.col("date") <= end)
    if sids is not None:
        scan = scan.filter(pl.col("sid").is_in(list(sids)))
    prices = (
        scan.select("sid", "date", "source", "close", "volume")
        .collect()
        .sort(["sid", "date", "source"])
        .unique(subset=["sid", "date"], keep="first", maintain_order=True)
        .drop("source")
    )
    have = prices["sid"].unique().to_list()
    actions = load_actions(layout).filter(pl.col("sid").is_in(have))
    concepts = ["SharesOutstanding", *INSTANTS, *FLOWS]
    fund = pl.scan_parquet(layout.fundamentals / "fundamental_pit.parquet").filter(
        pl.col("sid").is_in(have)
        & pl.col("concept").is_in(concepts)
        & pl.col("unit").is_in(["USD", "shares"])
        # Share counts are screened in sequence, so all of them are read.
        & (
            (pl.col("period_end") >= start - timedelta(days=FUND_LOOKBACK_DAYS))
            | (pl.col("concept") == "SharesOutstanding")
        )
    )
    if end is not None:
        fund = fund.filter(pl.col("available") <= end)
    return Inputs(security, prices, actions, fund.collect())


def build_panel(
    inputs: Inputs,
    *,
    types: tuple[str, ...] = ("common",),
    extra_sids: Sequence[int] = (),
    raw_dtype: type[np.floating] = np.float32,
) -> tuple[Panel, dict[str, object]]:
    """The panel over every day and security in ``inputs.prices``.

    Returns, caps and prices are float64. The raw descriptors are float32 by
    default: they are ranked and standardized before use, and at 8,000 stocks
    over fifteen years each one is 240 MB as float64. Intermediate arrays are
    freed as they are used up.

    ``extra_sids`` adds columns with no data (a state may still hold securities
    that have stopped trading). Returns the panel and counts for the report.
    """
    sec = inputs.security.filter(pl.col("security_type").is_in(types))
    prices = inputs.prices.join(sec.select("sid"), on="sid", how="semi")
    dates: list[date] = prices["date"].unique().sort().to_list()
    sid_list = sorted(set(prices["sid"].unique().to_list()) | {int(s) for s in extra_sids})
    sids = np.array(sid_list, dtype=np.int64)
    t_n, n = len(dates), len(sids)
    grid = _days(dates)
    pos = {s: i for i, s in enumerate(sid_list)}

    def scatter(frame: pl.DataFrame, day_col: str, value_col: str, fill: float) -> Floats:
        out = np.full((t_n, n), fill)
        if frame.is_empty() or not t_n:
            return out
        rows = np.searchsorted(grid, frame.select(_ordinal(day_col)).to_series().to_numpy())
        cols = np.array([pos[int(s)] for s in frame["sid"].to_list()], dtype=np.int64)
        ok = rows < t_n
        np.add.at(out, (rows[ok], cols[ok]), frame[value_col].to_numpy()[ok] - fill)
        return out

    close = np.full((t_n, n), np.nan)
    volume = np.full((t_n, n), np.nan)
    if t_n:
        r = np.searchsorted(grid, prices.select(_ordinal("date")).to_series().to_numpy())
        c = np.array([pos[int(s)] for s in prices["sid"].to_list()], dtype=np.int64)
        close[r, c] = prices["close"].to_numpy()
        volume[r, c] = prices["volume"].cast(pl.Float64).fill_null(np.nan).to_numpy()

    acts = inputs.actions.filter(pl.col("sid").is_in(sid_list))
    first_day = dates[0] if dates else date.max
    splits = acts.filter(pl.col("kind").is_in(["split", "stock_dividend"])).select(
        "sid", "ex_date", pl.col("ratio").log().alias("log_ratio")
    )
    in_grid = splits.filter(pl.col("ex_date") >= first_day)
    log_ratio = scatter(in_grid, "ex_date", "log_ratio", 0.0)
    before = (
        splits.filter(pl.col("ex_date") < first_day).group_by("sid").agg(pl.col("log_ratio").sum())
    )
    base = np.zeros(n)
    for s, v in zip(before["sid"].to_list(), before["log_ratio"].to_list(), strict=True):
        base[pos[int(s)]] = v
    cum_split = base[None, :] + np.cumsum(log_ratio, axis=0)  # log of shares per original share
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

    ret = np.full((t_n, n), np.nan)
    explained = log_ratio != 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        if t_n > 1:
            ret[1:] = (close[1:] * np.exp(log_ratio[1:]) + paid[1:]) / close[:-1] - 1.0
            explained[1:] |= dividend[1:] >= EXPLAINING_CASH * close[:-1]
    ret[~np.isfinite(ret)] = np.nan
    # A distribution the data layer could not vouch for: the day's return is
    # not used at all (the model holds it out and counts it).
    suspect = cash.filter(pl.col("source").str.contains("suspect"))
    flagged = scatter(suspect.select("sid", "ex_date", "cash"), "ex_date", "cash", 0.0) != 0.0
    del paid, log_ratio

    fund = inputs.fundamentals
    by_concept = {
        name: fund.filter(pl.col("concept") == name)
        for name in ("SharesOutstanding", *INSTANTS, *FLOWS)
    }
    sh, share_counts, share_held = share_events(
        by_concept["SharesOutstanding"].filter(pl.col("unit") == "shares"), splits
    )
    base_shares, counted = carry_forward(sh, dates, sids, 10**9)
    shares = base_shares * np.exp(cum_split)
    del base_shares
    cap = close * shares
    cap[~(np.isfinite(cap) & (cap > 0))] = np.nan
    with np.errstate(invalid="ignore"):
        cap_flag = ((grid[:, None] - counted) > MAX_SHARE_AGE_DAYS) & np.isfinite(cap)
    del counted
    traded = np.isfinite(close)

    usd = {k: v.filter(pl.col("unit") == "USD") for k, v in by_concept.items()}
    raw: dict[str, NDArray[np.floating]] = {}

    def keep(name: str, a: Floats) -> None:
        a[~np.isfinite(a) | ~np.isfinite(cap)] = np.nan
        raw[name] = np.ascontiguousarray(a, dtype=raw_dtype)

    with np.errstate(invalid="ignore", divide="ignore"):
        equity, _ = carry_forward(instant_events(usd["Equity"]), dates, sids, MAX_AGE_DAYS)
        keep("book_to_price", equity / cap)
        assets, _ = carry_forward(instant_events(usd["Assets"]), dates, sids, MAX_AGE_DAYS)
        keep("leverage", np.where(assets > 0, 1.0 - equity / assets, np.nan))
        del equity
        income, _ = carry_forward(ttm_events(usd["NetIncome"]), dates, sids, MAX_AGE_DAYS)
        keep("earnings_yield", income / cap)
        revenue, _ = carry_forward(ttm_events(usd["Revenue"]), dates, sids, MAX_AGE_DAYS)
        # Growth compares the trailing year with the one a year (252 trading
        # days) earlier.
        year_ago = np.full((t_n, n), np.nan)
        if t_n > YIELD_WINDOW:
            year_ago[YIELD_WINDOW:] = revenue[:-YIELD_WINDOW]
        keep("growth", np.where(year_ago > 0, revenue / year_ago - 1.0, np.nan))
        del revenue, year_ago
        operating, _ = carry_forward(ttm_events(usd["OperatingIncome"]), dates, sids, MAX_AGE_DAYS)
        profit = np.where(np.isfinite(operating), operating, income)
        keep("profitability", np.where(assets > 0, profit / assets, np.nan))
        del operating, income, profit, assets
        # Dividends of the last year, each restated to today's share basis.
        per_base = _rolling_sum(dividend * np.exp(cum_split), YIELD_WINDOW) * np.exp(-cum_split)
        seen = _rolling_sum(traded.astype(np.float64), YIELD_WINDOW)
        whole = (np.arange(t_n) >= YIELD_WINDOW - 1)[:, None]
        keep("dividend_yield", np.where(whole & (seen >= 200), per_base / close, np.nan))
        del per_base, seen, dividend, cum_split
        turn = np.where(np.isfinite(volume) & (shares > 0), volume / shares, np.nan)
        del volume, shares
        got = np.isfinite(turn)
        days_got = _rolling_sum(got.astype(np.float64), LIQUIDITY_WINDOW)
        mean = _rolling_sum(np.where(got, turn, 0.0), LIQUIDITY_WINDOW) / days_got
        del turn, got
        whole_l = (np.arange(t_n) >= LIQUIDITY_WINDOW - 1)[:, None]
        keep("liquidity", np.where((days_got >= 42) & whole_l & (mean > 0), np.log(mean), np.nan))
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
        cap_flag=cap_flag.astype(np.uint8),
    )
    no_cap = traded & ~np.isfinite(cap)
    # Stock-days on which a newer count was on file but waiting to be confirmed.
    waited = 0
    waits = share_held.filter(pl.col("outcome").str.starts_with("waits"))
    for sid_w, day_w in zip(waits["sid"].to_list(), waits["available"].to_list(), strict=True):
        if int(sid_w) not in pos:
            continue
        later = sh.filter((pl.col("sid") == sid_w) & (pl.col("available") > day_w))["available"]
        stop = later.min() if len(later) else date.max
        lo, hi = np.searchsorted(grid, [day_w.toordinal(), stop.toordinal()])  # type: ignore[union-attr]
        waited += int(traded[lo:hi, pos[int(sid_w)]].sum())
    stats: dict[str, object] = {
        "days": t_n,
        "securities": n,
        "priced_stock_days": int(traded.sum()),
        "priced_without_cap": int(no_cap.sum()),
        "securities_never_with_cap": sids[traded.any(axis=0) & ~np.isfinite(cap).any(axis=0)]
        .astype(int)
        .tolist(),
        "cap_from_carried_count": int(cap_flag.sum()),
        "returns_flagged_by_data_layer": int((flagged & np.isfinite(ret)).sum()),
        "unclassified_sector": int((sector == len(SECTOR_NAMES) - 1).sum()),
        "share_counts": share_counts,
        "stock_days_on_a_count_awaiting_confirmation": waited,
        "share_counts_not_accepted": share_held.filter(pl.col("sid").is_in(sid_list)),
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
