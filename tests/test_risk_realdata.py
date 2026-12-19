"""The real-data path of the risk model, on invented contract tables.

The fast event tables are checked against a slow reference that asks
``fundamentals.as_of`` for one day at a time, restatements included.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta

import numpy as np
import polars as pl
import pytest

from openharvest.risk import realdata
from openharvest.risk.fundamental import FundamentalParams, fit
from openharvest.risk.realdata import (
    MAX_AGE_DAYS,
    build_panel,
    carry_forward,
    coverage_by_year,
    instant_events,
    load_inputs,
    sector_of,
    share_events,
    ttm_events,
)
from openharvest.schemas import FUNDAMENTAL_PIT
from tests.risk_fixtures import (
    GONE_SID,
    LATE_SID,
    SPLIT_SID,
    reference_instant,
    reference_ttm,
    write_tables,
)

START = date(2015, 1, 2)


@pytest.fixture(scope="module")
def layout(tmp_path_factory):
    return write_tables(tmp_path_factory.mktemp("risk_data"))


@pytest.fixture(scope="module")
def built(layout):
    inputs = load_inputs(layout, START)
    panel, stats = build_panel(inputs)
    return inputs, panel, stats


@pytest.mark.slow
def test_fundamentals_in_force_match_the_slow_point_in_time_reference(layout, built):
    inputs, panel, _ = built
    table = pl.read_parquet(layout.fundamentals / "fundamental_pit.parquet")
    sids = panel.sids[:12]
    days = panel.dates[5::37]
    grids = {}
    for concept in ("Equity", "Assets"):
        facts = inputs.fundamentals.filter(pl.col("concept") == concept)
        grids[concept] = carry_forward(instant_events(facts), panel.dates, panel.sids, MAX_AGE_DAYS)
    for concept in ("NetIncome", "Revenue"):
        facts = inputs.fundamentals.filter(pl.col("concept") == concept)
        grids[concept] = carry_forward(ttm_events(facts), panel.dates, panel.sids, MAX_AGE_DAYS)
    checked = restated = 0
    for concept, (value, ended) in grids.items():
        ref = reference_instant if concept in ("Equity", "Assets") else reference_ttm
        for day in days:
            t = panel.dates.index(day)
            for j, sid in enumerate(sids.tolist()):
                want = ref(table, sid, concept, day, MAX_AGE_DAYS)
                if want is None:
                    assert np.isnan(value[t, j]), (concept, day, sid)
                    continue
                assert value[t, j] == pytest.approx(want[0], rel=1e-12), (concept, day, sid)
                assert ended[t, j] == want[1].toordinal()
                checked += 1
    amended = table.filter(pl.col("form").str.ends_with("/A"))
    restated = amended.filter(pl.col("sid").is_in(sids.tolist())).height
    assert checked > 500 and restated > 3  # the comparison covered restated periods


def test_a_restatement_takes_effect_on_its_own_day_and_not_before(tmp_path):
    def fact(start, end, filed, value, n):
        return {
            "sid": 100000, "concept": "NetIncome", "period_start": start, "period_end": end,
            "accepted": datetime(filed.year, filed.month, filed.day, 15, tzinfo=UTC),
            "accession": f"0000001000-99-{n:06d}", "available": filed, "value": value,
            "unit": "USD", "form": "10-K", "accepted_estimated": False,
        }  # fmt: skip

    rows = [
        fact(date(2014, 1, 1), date(2014, 12, 31), date(2015, 2, 20), 100.0, 1),
        fact(date(2014, 1, 1), date(2014, 3, 31), date(2014, 5, 5), 20.0, 2),
        fact(date(2015, 1, 1), date(2015, 3, 31), date(2015, 5, 5), 30.0, 3),
        fact(date(2014, 1, 1), date(2014, 12, 31), date(2015, 8, 3), 90.0, 4),  # year restated
        fact(date(2015, 1, 1), date(2015, 12, 31), date(2016, 2, 19), 140.0, 5),
    ]
    facts = FUNDAMENTAL_PIT.conform(pl.DataFrame(rows, schema=FUNDAMENTAL_PIT.schema()))
    ev = ttm_events(facts)
    days = [date(2015, 2, 19), date(2015, 2, 20), date(2015, 5, 4), date(2015, 5, 5),
            date(2015, 7, 31), date(2015, 8, 3), date(2016, 2, 19)]  # fmt: skip
    value, _ = carry_forward(ev, days, np.array([100000]), MAX_AGE_DAYS)
    #                 none  year  year   +Q1-Q1  same   restated  new year
    assert np.array_equal(value[:, 0], [np.nan, 100, 100, 110, 110, 100, 140], equal_nan=True)
    for day, got in zip(days, value[:, 0], strict=True):
        want = reference_ttm(facts, 100000, "NetIncome", day, MAX_AGE_DAYS)
        assert (want is None and np.isnan(got)) or want[0] == got


def test_returns_include_dividends_and_are_unchanged_by_a_split(layout, built):
    inputs, panel, _ = built
    j = int(np.flatnonzero(panel.sids == SPLIT_SID)[0])
    cut = panel.n_days // 2
    prices = inputs.prices.filter(pl.col("sid") == SPLIT_SID).sort("date")
    close = prices["close"].to_numpy()
    assert close[cut] / close[cut - 1] < 0.6  # the stored closes halve
    assert abs(panel.ret[cut, j]) < 0.08  # the return does not
    assert panel.ret[cut, j] == pytest.approx(2 * close[cut] / close[cut - 1] - 1)
    # Market cap is continuous through the split: shares double as the price halves,
    # though the share count on file is still the one reported before the split.
    assert panel.cap[cut, j] / panel.cap[cut - 1, j] == pytest.approx(1 + panel.ret[cut, j])
    # And it stays continuous when the first count on the new basis is filed:
    # that count is not doubled again. Counts drift by up to 1% a quarter.
    shares = panel.cap[:, j] / panel.price[:, j]
    step = shares[1:] / shares[:-1]
    assert step[cut - 1] == pytest.approx(2.0, rel=1e-12)
    rest = np.delete(step, cut - 1)
    assert (np.abs(rest - 1) < 0.011).all() and (rest != 1).sum() >= 8
    assert panel.explained[cut, j] and panel.explained.sum() == 1  # the split day, nothing else
    # A dividend day: the return is price change plus the cash.
    pay = inputs.actions.filter(pl.col("kind") == "cash_dividend").row(0, named=True)
    i = int(np.flatnonzero(panel.sids == pay["sid"])[0])
    t = panel.dates.index(pay["ex_date"])
    p = inputs.prices.filter(pl.col("sid") == pay["sid"]).sort("date")
    c = dict(zip(p["date"].to_list(), p["close"].to_list(), strict=True))
    want = (c[panel.dates[t]] + pay["cash"]) / c[panel.dates[t - 1]] - 1
    assert panel.ret[t, i] == pytest.approx(want)


def test_the_panel_keeps_only_common_stock_and_marks_what_is_missing(built):
    inputs, panel, stats = built
    etf = inputs.security.filter(pl.col("security_type") == "etf")["sid"].to_list()
    assert not set(etf) & set(panel.sids.tolist()) and panel.n_stocks == 35
    assert np.isnan(panel.ret[0]).all()
    late = int(np.flatnonzero(panel.sids == LATE_SID)[0])
    gone = int(np.flatnonzero(panel.sids == GONE_SID)[0])
    first = panel.n_days // 3
    assert np.isnan(panel.cap[:first, late]).all() and np.isfinite(panel.cap[first:, late]).all()
    assert np.isnan(panel.ret[first, late])  # no return on the first day
    assert np.isnan(panel.cap[-1, gone]) and np.isnan(panel.raw["book_to_price"][-1, gone])
    none = int(np.flatnonzero(panel.sids == 100900)[0])  # no fundamentals at all
    assert np.isnan(panel.cap[:, none]).all() and panel.priced[:, none].all()
    assert stats["securities_never_with_cap"] == [100900]
    assert panel.listed[:, none].all() and not panel.listed[-1, gone]
    assert all(a.dtype == np.float32 for a in panel.raw.values())
    assert panel.cap.dtype == panel.ret.dtype == panel.price.dtype == np.float64
    assert stats["priced_without_cap"] >= panel.n_days
    assert stats["unclassified_sector"] == 1  # the security with no SIC code
    for name in realdata.RAW_DESCRIPTORS:
        assert np.isfinite(panel.raw[name][-1]).sum() >= 25, name
    assert np.isnan(panel.raw["growth"][: realdata.YIELD_WINDOW]).all()
    by_year = coverage_by_year(panel)
    assert [r["year"] for r in by_year] == sorted({d.year for d in panel.dates})
    assert all(0.0 <= r["missing_book_to_price"] <= 1.0 for r in by_year)


def test_a_suspect_distribution_is_flagged_and_is_not_yield(built):
    inputs, panel, stats = built
    row = inputs.actions.filter(pl.col("source").str.contains("suspect")).row(0, named=True)
    j = int(np.flatnonzero(panel.sids == row["sid"])[0])
    t = panel.dates.index(row["ex_date"])
    assert panel.ret[t, j] > 0.1  # the 30 a share is in the return as stored
    assert panel.flagged[t, j] and panel.flagged.sum() == 1  # and the model will hold it out
    assert stats["returns_flagged_by_data_layer"] == 1
    out, _ = fit(panel.rows(t - 3, t + 2), FundamentalParams())
    assert out.held[3, j] and np.isnan(out.residual[3, j])
    y = panel.raw["dividend_yield"][realdata.YIELD_WINDOW + 5, j]
    assert np.isfinite(y) and y < 0.1


def test_exposures_on_a_day_do_not_depend_on_anything_filed_or_priced_later(layout, built):
    """Point in time, end to end: cut the tables at a day and rebuild."""
    _, panel, _ = built
    cut = panel.dates[520]
    early, _ = build_panel(load_inputs(layout, START, cut))
    assert early.dates == panel.dates[:521] and np.array_equal(early.sids, panel.sids)
    assert np.array_equal(early.ret, panel.ret[:521], equal_nan=True)
    assert np.array_equal(early.cap, panel.cap[:521], equal_nan=True)
    for name in realdata.RAW_DESCRIPTORS:
        assert np.array_equal(early.raw[name], panel.raw[name][:521], equal_nan=True), name


@pytest.mark.slow
def test_a_late_filing_cannot_change_an_earlier_day(tmp_path):
    late = {
        "sid": 100000, "concept": "Equity", "period_start": date(2015, 6, 30),
        "period_end": date(2015, 6, 30), "accepted": datetime(2016, 6, 1, 15, tzinfo=UTC),
        "accession": "0000001000-16-999999", "available": date(2016, 6, 1), "value": 1.0,
        "unit": "USD", "form": "10-Q/A", "accepted_estimated": False,
    }  # fmt: skip
    a, _ = build_panel(load_inputs(write_tables(tmp_path / "a", n_stocks=12, n_days=450), START))
    b, _ = build_panel(
        load_inputs(write_tables(tmp_path / "b", n_stocks=12, n_days=450, extra_facts=[late]),
                    START)
    )  # fmt: skip
    t = a.dates.index(next(d for d in a.dates if d >= date(2016, 6, 1)))
    assert np.array_equal(a.raw["book_to_price"][:t], b.raw["book_to_price"][:t], equal_nan=True)
    # An old period restated does not displace the newer balance already in force.
    assert np.array_equal(a.raw["book_to_price"], b.raw["book_to_price"], equal_nan=True)


def test_sector_map_covers_the_code_ranges():
    assert sector_of(None) == "unclassified" and sector_of(9995) == "unclassified"
    assert sector_of(2834) == "health" and sector_of(6021) == "financials"
    assert sector_of(1311) == "energy" and sector_of(4911) == "utilities"
    assert {sector_of(c) for c in range(100, 9000, 7)} <= set(realdata.SECTOR_NAMES)


def test_stale_values_expire():
    ev = pl.DataFrame({"sid": [1], "available": [date(2015, 2, 1)],
                       "period_end": [date(2014, 12, 31)], "value": [5.0]})  # fmt: skip
    days = [date(2015, 1, 30), date(2015, 2, 2), date(2016, 4, 4), date(2016, 4, 5)]
    value, _ = carry_forward(ev, days, np.array([1, 2]), 460)
    assert np.array_equal(value[:, 0], [np.nan, 5.0, 5.0, np.nan], equal_nan=True)
    assert np.isnan(value[:, 1]).all()
    assert (days[2] - date(2014, 12, 31)) == timedelta(days=460)


def test_growth_compares_the_trailing_year_with_the_one_a_year_before(built):
    inputs, panel, _ = built
    facts = inputs.fundamentals.filter((pl.col("concept") == "Revenue") & (pl.col("unit") == "USD"))
    revenue, _ = carry_forward(ttm_events(facts), panel.dates, panel.sids, MAX_AGE_DAYS)
    t = 650
    got = panel.raw["growth"][t]
    ok = np.isfinite(got)
    want = revenue[t] / revenue[t - realdata.YIELD_WINDOW] - 1.0
    assert ok.sum() >= 25 and np.allclose(got[ok], want[ok], rtol=1e-5)
    assert np.ptp(got[ok]) > 0.05 and realdata.YIELD_WINDOW == 252
    assert not np.allclose(revenue[t][ok], revenue[t - realdata.YIELD_WINDOW][ok], rtol=0.01)


def share_facts(rows: list[tuple[int, date, date, float]]) -> pl.DataFrame:
    """(sid, period_end, available, count) as SharesOutstanding facts."""
    return pl.DataFrame(
        [
            {
                "sid": sid, "concept": "SharesOutstanding", "period_start": end,
                "period_end": end, "accepted": datetime.combine(filed, time(15), tzinfo=UTC),
                "accession": f"{sid:010d}-{i:06d}", "available": filed, "value": float(value),
                "unit": "shares", "form": "10-Q", "accepted_estimated": False,
            }
            for i, (sid, end, filed, value) in enumerate(rows)
        ],
        schema=FUNDAMENTAL_PIT.schema(),
    )  # fmt: skip


SPLIT_DAY = date(2020, 6, 15)
TWO_FOR_ONE = pl.DataFrame({"sid": [1], "ex_date": [SPLIT_DAY], "log_ratio": [np.log(2.0)]})
BEFORE = (1, date(2020, 3, 31), date(2020, 4, 20), 100.0)  # a count well before the split


@pytest.mark.parametrize(
    ("what", "period_end", "available", "filed_count", "either"),
    [
        ("period end and filing both before the split: not in the count",
         date(2020, 5, 31), date(2020, 6, 10), 101.0, 0),
        ("split on or before the period end: in the count",
         date(2020, 6, 30), date(2020, 7, 20), 202.0, 0),
        ("split on the period end itself: in the count",
         SPLIT_DAY, date(2020, 7, 20), 202.0, 0),
        ("period ends before the split, filed after it, restated (the double-count case)",
         date(2020, 6, 10), date(2020, 6, 22), 202.0, 1),
        ("period ends before the split, filed after it, as it stood on the day",
         date(2020, 6, 10), date(2020, 6, 22), 101.0, 1),
        ("filed on the split day itself, restated",
         date(2020, 6, 10), SPLIT_DAY, 202.0, 1),
    ],
)  # fmt: skip
def test_which_splits_a_share_count_already_reflects(what, period_end, available, filed_count,
                                                     either):  # fmt: skip
    events, counts, _ = share_events(
        share_facts([BEFORE, (1, period_end, available, filed_count)]), TWO_FOR_ONE
    )
    # On the common basis the count is 101 either way: 101 shares before the
    # split, 202 after it, whichever of the two the filer wrote down.
    assert events["value"].to_list() == pytest.approx([100.0, 101.0]), what
    assert counts["either_basis"] == either and counts["waiting"] == 0, what
    days = [date(2020, 6, 12), SPLIT_DAY, date(2020, 8, 3)]
    base, _ = carry_forward(events, days, np.array([1]), 10**9)
    cum = np.array([0.0, np.log(2), np.log(2)])
    shares = base[:, 0] * np.exp(cum)
    known = 101.0 if available <= days[0] else 100.0
    assert shares[0] == pytest.approx(known), what
    assert shares[2] == pytest.approx(202.0), what  # never 404: the split is applied once


def test_a_first_count_filed_across_a_split_is_read_as_restated():
    events, counts, _ = share_events(
        share_facts([(1, date(2020, 6, 10), date(2020, 6, 22), 202.0)]), TWO_FOR_ONE
    )
    assert events["value"].to_list() == pytest.approx([101.0]) and counts["either_basis"] == 1


def test_share_counts_are_screened_for_continuity():
    quarter = [
        date(y, m, d) for y in (2019, 2020) for m, d in ((3, 31), (6, 30), (9, 30), (12, 31))
    ]
    filed = [d + timedelta(days=30) for d in quarter]
    one = [100.0, 101.0, 100_000.0, 102.0, 300.0, 310.0, 1000.0, 320.0]
    two = [5.0, 500.0, 510.0]
    three = [7e10, 7.1e7, 7.2e7]  # the first count itself is the unit error
    rows = [(1, e, f, v) for e, f, v in zip(quarter, filed, one, strict=True)]
    rows += [(2, e, f, v) for e, f, v in zip(quarter, filed, two, strict=False)]
    rows += [(3, e, f, v) for e, f, v in zip(quarter, filed, three, strict=False)]
    no_splits = pl.DataFrame(schema={"sid": pl.Int32, "ex_date": pl.Date, "log_ratio": pl.Float64})
    events, counts, held = share_events(share_facts(rows), no_splits)

    got = events.filter(pl.col("sid") == 1)
    #   accepted  accepted  filed in thousands  accepted  waits  confirmed  waits  back near 310
    assert got["value"].to_list() == pytest.approx([100.0, 101.0, 100.0, 102.0, 310.0, 320.0])
    assert got["available"].to_list() == [filed[i] for i in (0, 1, 2, 3, 5, 7)]
    # While 300 waits, 102 stays in force; it is never used before it is confirmed.
    days = [filed[4], filed[5] - timedelta(days=1), filed[5], filed[6], filed[7]]
    carried, _ = carry_forward(got, days, np.array([1]), 10**9)
    assert carried[:, 0].tolist() == pytest.approx([102.0, 102.0, 310.0, 310.0, 320.0])
    # A first count has no standing until a second agrees: 500 replaces 5.
    assert events.filter(pl.col("sid") == 2)["value"].to_list() == pytest.approx([5, 500, 510])
    # The stated limit: when the first count is the unit error, the rest follow it.
    assert events.filter(pl.col("sid") == 3)["value"].to_list() == pytest.approx(
        [7e10, 7.1e10, 7.2e10]
    )
    assert counts == {
        "filings": 14, "accepted": 12, "unit_corrected": 3, "waiting": 2,
        "confirmed_by_next": 1, "replaced_unconfirmed": 1, "either_basis": 0,
    }  # fmt: skip
    outcomes = held.sort("sid", "available")["outcome"].to_list()
    assert [o.split(":")[0].split(",")[0] for o in outcomes] == [
        "unit error", "waits", "confirms the count that was waiting", "waits",
        "replaces an unconfirmed count x0.01 away", "unit error", "unit error",
    ]  # fmt: skip

    # Point in time: what is in force on a day does not change when later filings arrive.
    for cut in range(1, 8):
        early, _, _ = share_events(share_facts([r for r in rows if r[2] <= filed[cut]]), no_splits)
        assert early.equals(events.filter(pl.col("available") <= filed[cut])), cut


def test_a_share_count_past_its_age_is_carried_and_marked(tmp_path):
    layout = write_tables(tmp_path / "data", n_stocks=6, n_days=300, start=date(2019, 1, 2))
    facts = pl.read_parquet(layout.fundamentals / "fundamental_pit.parquet")
    stale = facts.filter(
        ~((pl.col("sid") == 100000) & (pl.col("concept") == "SharesOutstanding")
          & (pl.col("period_end") > date(2017, 6, 30)))
    )  # fmt: skip
    stale.write_parquet(layout.fundamentals / "fundamental_pit.parquet")
    panel, stats = build_panel(load_inputs(layout, date(2019, 1, 2)))
    assert panel.cap_flag[:, 0].all() and np.isfinite(panel.cap[:, 0]).all()
    assert not panel.cap_flag[:, 1:].any() and stats["cap_from_carried_count"] == 300
    # Counts are read however old they are, so a panel that starts late sees the same.
    late, _ = build_panel(load_inputs(layout, panel.dates[200]))
    cols = np.searchsorted(panel.sids, late.sids)  # one stock has delisted by then
    assert np.array_equal(late.cap, panel.cap[200:][:, cols], equal_nan=True)
    assert late.cap_flag[:, 0].all()
