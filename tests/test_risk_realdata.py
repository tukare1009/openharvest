"""The real-data path of the risk model, on invented contract tables.

The fast event tables are checked against a slow reference that asks
``fundamentals.as_of`` for one day at a time, restatements included.
"""

from __future__ import annotations

import dataclasses
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from openharvest.data import shares
from openharvest.risk import realdata
from openharvest.risk.fundamental import FundamentalParams, fit
from openharvest.risk.realdata import (
    MAX_AGE_DAYS,
    SHARE_BASIS,
    Inputs,
    build_panel,
    carry_forward,
    coverage_by_year,
    instant_events,
    load_inputs,
    sector_of,
    share_panel,
    ttm_events,
)
from openharvest.schemas import FUNDAMENTAL_PIT
from tests.risk_fixtures import (
    GONE_SID,
    LATE_SID,
    SPLIT_SID,
    reference_instant,
    reference_ttm,
    share_rows,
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
    assert early.size_cap is not None and panel.size_cap is not None
    assert np.array_equal(early.size_cap, panel.size_cap[:521], equal_nan=True)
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


def issuer_counts(seed: int, first: date, span: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Invented counts of four issuers, made to reach every branch of the
    reader: company and class rows, classes with no security, a votes-only
    class, depositary shares, rows held and settled later, wrong units,
    counts that age out, gaps, and splits."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    splits: list[tuple[int, date, float]] = []
    for home in (5, 6, 7, 8):
        sids = [home * 100, home * 100 + 1][: 1 + int(rng.integers(0, 2))]
        kinds = [("all", sids[0], True, "economic")]
        if rng.random() < 0.7:
            kinds.append(("A", sids[0], True, "economic"))
            kinds.append(("B", sids[-1], len(sids) == 2, "economic"))
        if rng.random() < 0.3:
            kinds.append(("C", sids[0], False, "no_economic_interest"))
        if home == 8 and rng.random() < 0.5:
            kinds = [("all", sids[0], True, "ads_ordinary")]
        level = {k[0]: float(rng.integers(50, 900)) * 1e6 for k in kinds}
        level["all"] = sum(v for k, v in level.items() if k not in ("all", "C")) or level["all"]
        day = first - timedelta(days=int(rng.integers(0, 700)))
        while day < first + timedelta(days=span):
            end = day
            filed = end + timedelta(days=int(rng.integers(1, 80)))
            for class_id, sid, listed, role in kinds:
                if rng.random() < 0.25:
                    continue  # the class is missing from this filing
                value = level[class_id] * float(rng.choice([1.0, 1.0, 1.0, 1.02, 1e3, 1e-3, 3.0]))
                flag = str(rng.choice(["accepted"] * 6 + ["held", "rejected", "unit_corrected"]))
                final = None
                if rng.random() < 0.3:
                    final = str(rng.choice(["accepted", "rejected"]))
                rows.append(
                    {
                        "sid": sid, "class_id": class_id, "listed": listed, "role": role,
                        "period_end": end, "available": filed, "value": value,
                        "shares": value * (1e-3 if flag == "unit_corrected" else 1.0),
                        "factor": 1e-3 if flag == "unit_corrected" else None,
                        "basis_date": end if rng.random() < 0.7 else filed,
                        "flag": flag, "final_flag": final,
                        "final_from": None if final is None
                        else filed + timedelta(days=int(rng.integers(0, 200))),
                    }
                )  # fmt: skip
            day += timedelta(days=int(rng.choice([30, 91, 91, 91, 400, 700, 1300])))
        for sid in sids:
            if rng.random() < 0.6:
                at = first + timedelta(days=int(rng.integers(-300, span)))
                splits.append((sid, at, float(rng.choice([2.0, 0.1, 1.5]))))
    split_table = pl.DataFrame(
        splits, schema={"sid": pl.Int32, "ex_date": pl.Date, "ratio": pl.Float64}, orient="row"
    )
    return share_rows(rows), split_table


def assert_same_as_the_reader(table, splits, days, sids, max_age_days=shares.MAX_AGE_DAYS):
    built = share_panel(table, splits, days, sids, max_age_days=max_age_days)
    kinds = set()
    for t, day in enumerate(days):
        want = {
            r["sid"]: r
            for r in shares.counts_on(table, day, splits, max_age_days=max_age_days).iter_rows(
                named=True
            )
        }
        for n, sid in enumerate(sids.tolist()):
            row = want.get(sid)
            got = (built.value[t, n], built.company[t, n], SHARE_BASIS[built.basis[t, n]])
            if row is None:
                assert np.isnan(got[0]) and np.isnan(got[1]) and got[2] == "none", (day, sid)
                continue
            kinds.add(row["basis"])
            for have, column in ((got[0], "value_shares"), (got[1], "company_shares")):
                if row[column] is None or row[column] <= 0:  # no count: NaN in the panel
                    assert np.isnan(have), (day, sid, column)
                else:
                    assert have == pytest.approx(row[column], rel=1e-12), (day, sid, column)
            assert got[2] == row["basis"], (day, sid)
            assert built.counted[t, n] == row["period_end"].toordinal(), (day, sid)
    return built, kinds


@pytest.mark.parametrize(
    "seed", [0, pytest.param(1, marks=pytest.mark.slow), pytest.param(2, marks=pytest.mark.slow)]
)
def test_the_share_panel_is_the_data_layers_reader_on_every_day(seed):
    """``share_panel`` asks ``counts_on`` once for the whole panel; this asks it
    once a day and compares every security on every day."""
    first = date(2015, 1, 5)
    table, splits = issuer_counts(seed, first, 900)
    days = [first + timedelta(days=i) for i in range(0, 900, 3)]
    sids = np.array([500, 501, 600, 601, 700, 701, 800, 801, 900], dtype=np.int64)
    built, kinds = assert_same_as_the_reader(table, splits, days, sids)
    assert np.isfinite(built.value).any() and np.isnan(built.value).any()
    assert built.points < len(days) * 4  # far fewer evaluations than days x issuers
    assert_same_as_the_reader(table, splits, days[::7], sids, max_age_days=None)


@pytest.mark.slow
def test_the_share_panel_is_the_reader_over_many_invented_tables():
    first = date(2016, 3, 1)
    seen = set()
    for seed in range(10, 40):
        table, splits = issuer_counts(seed, first, 1200)
        days = [first + timedelta(days=i) for i in range(0, 1200, 5)]
        sids = np.array([500, 501, 600, 601, 700, 701, 800, 801], dtype=np.int64)
        seen |= assert_same_as_the_reader(table, splits, days, sids)[1]
    assert seen == {"class", "company", "ads"}


def test_share_counts_in_the_panel_do_not_depend_on_where_it_starts_or_ends():
    first = date(2015, 1, 5)
    table, splits = issuer_counts(0, first, 900)
    days = [first + timedelta(days=i) for i in range(0, 900, 2)]
    sids = np.array([500, 501, 600, 601, 700, 701, 800, 801], dtype=np.int64)
    whole = share_panel(table, splits, days, sids)
    late = share_panel(table, splits, days[200:], sids)
    assert np.array_equal(late.value, whole.value[200:], equal_nan=True)
    assert np.array_equal(late.company, whole.company[200:], equal_nan=True)
    # Adversarial: everything made public after a day is changed or removed,
    # and a later filing settles an earlier row. Nothing up to the day moves.
    cut = days[260]
    after = pl.col("available") > cut
    changed = pl.concat(
        [
            table.filter(~after).with_columns(
                pl.when(pl.col("final_from") > cut).then(None).otherwise(pl.col("final_flag"))
                .alias("final_flag"),
                pl.when(pl.col("final_from") > cut).then(None).otherwise(pl.col("final_from"))
                .alias("final_from"),
            ),
            table.filter(after).with_columns(pl.col("shares") * 1000.0).head(5),
        ]
    )  # fmt: skip
    assert table.filter(after).height > 5 and table.filter(pl.col("final_from") > cut).height
    early = share_panel(changed, splits.filter(pl.col("ex_date") <= cut), days, sids)
    assert np.array_equal(early.value[:261], whole.value[:261], equal_nan=True)
    assert np.array_equal(early.company[:261], whole.company[:261], equal_nan=True)
    assert np.array_equal(early.basis[:261], whole.basis[:261])
    assert not np.array_equal(early.value, whole.value, equal_nan=True)


def with_tables(inputs: Inputs, **frames: pl.DataFrame) -> Inputs:
    return dataclasses.replace(inputs, **frames)


def test_later_share_filings_cannot_change_an_earlier_market_value(built):
    """The adversarial check on the whole panel: every count made public after
    a day is multiplied by a thousand and an earlier one is rejected by a
    later filing. Caps, sizes and descriptors up to that day stay put."""
    inputs, panel, _ = built
    cut = panel.dates[400]
    counts = inputs.share_count
    victim = counts.filter(pl.col("available") <= cut).sort("available").tail(1)
    settled = pl.when((pl.col("accession") == victim["accession"][0]) | (pl.col("available") > cut))
    changed = counts.with_columns(
        pl.when(pl.col("available") > cut).then(pl.col("shares") * 1000.0)
        .otherwise(pl.col("shares")).alias("shares"),
        settled.then(pl.lit("rejected")).otherwise(pl.col("final_flag")).alias("final_flag"),
        settled.then(pl.lit(panel.dates[430])).otherwise(pl.col("final_from")).alias("final_from"),
    ).with_columns(
        pl.when(pl.col("final_from").is_not_null())
        .then(pl.max_horizontal("final_from", "available")).alias("final_from")
    )  # fmt: skip
    other, _ = build_panel(with_tables(inputs, share_count=changed))
    assert other.size_cap is not None and panel.size_cap is not None
    assert np.array_equal(other.cap[:401], panel.cap[:401], equal_nan=True)
    assert np.array_equal(other.size_cap[:401], panel.size_cap[:401], equal_nan=True)
    for name in realdata.RAW_DESCRIPTORS:
        assert np.array_equal(other.raw[name][:401], panel.raw[name][:401], equal_nan=True), name
    assert not np.array_equal(other.cap, panel.cap, equal_nan=True)


def test_market_value_is_the_securitys_and_size_is_the_companys(built):
    """Two classes of one company, a depositary share and a company count."""
    inputs, panel, _ = built
    day0, last = panel.dates[0], panel.dates[-1]
    filed, end = day0 - timedelta(days=40), day0 - timedelta(days=70)
    a, b, ads, both = 100000, 100001, 100400, 100500
    security = pl.concat(
        [
            inputs.security,
            inputs.security.filter(pl.col("sid") == a).with_columns(
                pl.lit(b, dtype=pl.Int32).alias("sid"), pl.lit("preferred").alias("security_type")
            ),
        ]
    )
    prices = pl.concat(
        [
            inputs.prices,
            inputs.prices.filter(pl.col("sid") == a).with_columns(
                pl.lit(b, dtype=pl.Int32).alias("sid"), pl.col("close") * 3.0
            ),
        ]
    )
    rows = [
        {"sid": a, "class_id": "A", "value": 4e8},
        {"sid": b, "class_id": "B", "value": 1e8},
        {"sid": a, "class_id": "C", "value": 5e7, "listed": False},  # no security of its own
        {"sid": a, "class_id": "all", "value": 5.5e8},
        {"sid": ads, "class_id": "all", "value": 9e8, "role": "ads_ordinary"},
        {"sid": both, "class_id": "all", "value": 7e8},
    ]
    counts = share_rows(
        [
            {**r, "period_end": end + timedelta(91 * k), "available": filed + timedelta(91 * k)}
            for r in rows
            for k in range((last - filed).days // 91 + 1)
        ]
    )  # fmt: skip
    kept = inputs.share_count.filter(~pl.col("sid").is_in([a, b, ads, both]))
    made, stats = build_panel(
        with_tables(inputs, security=security, prices=prices, share_count=pl.concat([kept, counts]))
    )
    assert made.size_cap is not None and np.array_equal(made.sids, panel.sids)  # B is not common
    col = {s: int(np.searchsorted(made.sids, s)) for s in (a, ads, both)}
    t = 300
    close = made.price[t, col[a]]
    # The security's value is its class; the class with no listing rides with it
    # in the company's value, and class B counts at its own price.
    assert made.cap[t, col[a]] == pytest.approx(close * 4e8)
    assert made.size_cap[t, col[a]] == pytest.approx(close * 4.5e8 + 3.0 * close * 1e8)
    assert made.raw["book_to_price"][t, col[a]] == pytest.approx(
        panel.raw["book_to_price"][t, col[a]] * panel.cap[t, col[a]] / made.size_cap[t, col[a]],
        rel=1e-5,
    )
    # Depositary shares: the count is of ordinary shares, so no market value.
    assert np.isnan(made.cap[:, col[ads]]).all() and made.priced[:, col[ads]].all()
    assert np.isnan(made.raw["book_to_price"][:, col[ads]]).all()
    # One security, one company count: both values are the same.
    assert made.cap[t, col[both]] == pytest.approx(made.price[t, col[both]] * 7e8)
    assert made.size_cap[t, col[both]] == made.cap[t, col[both]]
    days = stats["priced_stock_days_by_share_basis"]
    assert days["ads"] == len(made.dates) and days["class"] >= len(made.dates)


def test_a_share_count_past_its_age_gives_no_market_value(tmp_path):
    layout = write_tables(tmp_path / "data", n_stocks=6, n_days=300, start=date(2019, 1, 2))
    path = shares.share_count_path(layout)
    counts = pl.read_parquet(path)
    counts.filter(~((pl.col("sid") == 100000) & (pl.col("period_end") > date(2018, 3, 31)))) \
        .write_parquet(path)  # fmt: skip
    panel, stats = build_panel(load_inputs(layout, date(2019, 1, 2)))
    assert panel.cap_flag is not None and not panel.cap_flag.any()
    # In force for 550 days from the day it describes, then nothing: the data
    # layer's rule. The stock stays covered, by the no-cap rule.
    grid = [(d - date(2018, 3, 31)).days for d in panel.dates]
    assert np.array_equal(np.isfinite(panel.cap[:, 0]), np.array(grid) <= shares.MAX_AGE_DAYS)
    assert np.isfinite(panel.cap[:, 1:5][panel.priced[:, 1:5]]).all() and panel.priced[:, 0].all()
    assert stats["priced_without_cap"] >= sum(g > shares.MAX_AGE_DAYS for g in grid) > 100
    # Counts are read however old they are, so a panel that starts late sees the same.
    late, _ = build_panel(load_inputs(layout, panel.dates[200]))
    cols = np.searchsorted(panel.sids, late.sids)  # one stock has delisted by then
    assert np.array_equal(late.cap, panel.cap[200:][:, cols], equal_nan=True)


def test_a_market_value_on_the_wrong_scale_is_refused(tmp_path):
    """The last resort: a count a thousand times too large that the data layer
    let through (two filings in thousands confirm each other)."""
    start = date(2019, 1, 2)
    layout = write_tables(tmp_path / "data", n_stocks=130, n_days=140, start=start)
    path = shares.share_count_path(layout)
    counts = pl.read_parquet(path)
    wrong = (pl.col("sid") == 100500) & (pl.col("available") > date(2019, 3, 1))
    counts.with_columns(
        pl.when(wrong).then(pl.col("shares") * 1000.0).otherwise(pl.col("shares")).alias("shares")
    ).write_parquet(path)
    panel, stats = build_panel(load_inputs(layout, start))
    col = int(np.searchsorted(panel.sids, 100500))
    bad = np.isnan(panel.cap[:, col])
    assert bad.any() and not bad[:30].any() and bad[-1]
    assert stats["caps_refused"] == int(bad.sum())
    assert stats["securities_refused"] == [100500]
    (span,) = stats["caps_refused_spans"]
    first = int(np.flatnonzero(bad)[0])
    assert span == {
        "sid": 100500,
        "first": panel.dates[first].isoformat(),
        "last": panel.dates[-1].isoformat(),
        "days": int(bad.sum()),
    }
    none = int(np.searchsorted(panel.sids, 100900))  # the company with no filings at all
    rest = np.delete(np.arange(panel.n_stocks), [col, none])
    assert np.isfinite(panel.cap[:, rest][panel.priced[:, rest]]).all()


def test_one_close_per_day_and_a_suspect_one_only_when_there_is_no_other():
    day = date(2020, 1, 2)
    rows = pl.DataFrame(
        {
            "sid": [1, 1, 2, 3, 3, 4, 4],
            "date": [day] * 7,
            "source": ["tiingo:suspect_price", "tiingo", "tiingo:suspect_price", "b", "a",
                       "z:suspect_price", "a:suspect_price"],
            "close": [9.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "volume": [0] * 7,
        }
    )  # fmt: skip
    got = realdata.one_price_per_day(rows).sort("sid")
    assert got["close"].to_list() == [1.0, 2.0, 4.0, 6.0]
    assert got["suspect"].to_list() == [False, True, False, True]


def test_a_suspect_close_forms_no_return_and_the_stock_stays_covered(built):
    inputs, panel, base = built
    sid, t = int(panel.sids[2]), 300
    col, day = 2, panel.dates[t]
    spike = (pl.col("sid") == sid) & (pl.col("date") == day)
    prices = inputs.prices.with_columns(
        pl.when(spike).then(pl.col("close") * 14.75).otherwise(pl.col("close")).alias("close")
    )
    raw, _ = build_panel(with_tables(inputs, prices=prices))
    assert raw.ret[t, col] > 10 and raw.ret[t + 1, col] < -0.9  # what the model used to see
    flagged = prices.with_columns((spike | pl.col("suspect")).alias("suspect"))
    marked, stats = build_panel(with_tables(inputs, prices=flagged))
    assert np.isnan(marked.ret[t, col]) and np.isnan(marked.ret[t + 1, col])
    assert np.isfinite(marked.ret[t - 1, col]) and np.isfinite(marked.ret[t + 2, col])
    # Covered that day, at the last good close: the cap does not jump either.
    assert marked.priced[t, col] and marked.price[t, col] == panel.price[t - 1, col]
    assert marked.cap[t, col] == pytest.approx(panel.cap[t - 1, col], rel=0.02)
    assert stats["suspect_price_closes"] == 1 and stats["returns_not_formed_suspect_price"] == 2
    assert base["suspect_price_closes"] == 0
    others = np.delete(np.arange(panel.n_stocks), col)
    assert np.array_equal(marked.ret[:, others], panel.ret[:, others], equal_nan=True)


def test_no_return_is_formed_from_a_close_under_a_dime(built):
    inputs, panel, _ = built
    sid, t, col = int(panel.sids[3]), 250, 3
    days = [panel.dates[t], panel.dates[t + 1]]
    low = (pl.col("sid") == sid) & pl.col("date").is_in(days)
    prices = inputs.prices.with_columns(
        pl.when(low).then(pl.lit(0.04)).otherwise(pl.col("close")).alias("close")
    )
    made, stats = build_panel(with_tables(inputs, prices=prices))
    # Into the low close: formed (the fall is real). Out of it: not formed.
    assert made.ret[t, col] < -0.99
    assert np.isnan(made.ret[t + 1, col]) and np.isnan(made.ret[t + 2, col])
    assert np.isfinite(made.ret[t + 3, col]) and stats["returns_not_formed_low_close"] == 2


def test_the_size_style_reads_the_companys_value_and_the_weights_do_not(built):
    _, panel, _ = built
    assert panel.size_cap is not None
    part = panel.rows(0, 30)
    j = 5
    bigger = panel.size_cap.copy()
    bigger[:, j] *= 50.0  # a small class of a company fifty times its size
    base, _ = fit(part, FundamentalParams())
    other, _ = fit(part.with_arrays(size_cap=bigger[:30]), FundamentalParams())
    size = base.factors.index("size")
    t = 20
    assert other.exposures[t, j, size] > base.exposures[t, j, size] + 1.0
    assert other.exposures[t, j, size] == np.nanmax(other.exposures[t, :, size])
    # With no company value given, size is the security's own.
    plain, _ = fit(part.with_arrays(size_cap=None), FundamentalParams())
    assert np.array_equal(plain.exposures, base.exposures, equal_nan=True)


def test_the_validation_run_compares_the_panel_with_the_reader(built):
    from openharvest.risk.validate import share_reader_check

    inputs, panel, _ = built
    got = share_reader_check(inputs, panel, days=6)
    assert got["differing"] == 0 and got["days_compared"] == 8
    assert got["security_days_compared"] == 8 * panel.n_stocks


def _with_actions(inputs, rows):
    extra = pl.DataFrame(rows, schema=inputs.actions.schema)
    return with_tables(inputs, actions=pl.concat([inputs.actions, extra]))


def _action(inputs, sid, day, kind, **values):
    row = dict.fromkeys(inputs.actions.columns)
    row.update(sid=sid, ex_date=day, kind=kind, source="tiingo", **values)
    for name in ("available", "created"):
        if name in row and row[name] is None:
            row[name] = inputs.actions[name][0]
    return row


def _closes(inputs, sid, *days):
    p = inputs.prices.filter(pl.col("sid") == sid)
    c = dict(zip(p["date"].to_list(), p["close"].to_list(), strict=True))
    return [c[d] for d in days]


def test_cash_on_a_split_day_is_per_share_after_the_split(built):
    """One-for-four reverse split and 3.00 a share on one day. The cash is per
    share as it trades that day: a holder of four old shares has one new
    share and gets 3.00, not 12.00. By hand, with last close p0 and close p1:
    (p1 + 3) / (4 p0) - 1."""
    inputs, panel, _ = built
    col, t = 4, 200
    sid, day = int(panel.sids[col]), panel.dates[t]
    p0, p1 = _closes(inputs, sid, panel.dates[t - 1], day)
    made, _ = build_panel(
        _with_actions(
            inputs,
            [
                _action(inputs, sid, day, "split", ratio=0.25),
                _action(inputs, sid, day, "cash_dividend", cash=3.0),
            ],
        )
    )
    assert made.ret[t, col] == pytest.approx(0.25 * (p1 + 3.0) / p0 - 1.0, rel=1e-12)
    assert made.ret[t, col] != pytest.approx((0.25 * p1 + 3.0) / p0 - 1.0, rel=1e-3)
    assert made.explained[t, col]
    # With no split, a dividend of a quarter of the last close explains a jump.
    plain, _ = build_panel(
        _with_actions(inputs, [_action(inputs, sid, day, "cash_dividend", cash=0.26 * p0)])
    )
    assert plain.explained[t, col]
    under, _ = build_panel(
        _with_actions(inputs, [_action(inputs, sid, day, "cash_dividend", cash=0.24 * p0)])
    )
    assert not under.explained[t, col]


def test_a_vendor_price_factor_is_value_that_left_as_the_backtester_books_it(built):
    """Factor 1.25 with last close p0 and close p1: the holder keeps his share
    and is paid p0 (1 - 1/1.25). Return p1/p0 + 0.2 - 1, not 1.25 p1/p0 - 1."""
    inputs, panel, _ = built
    col, t = 4, 200
    sid, day = int(panel.sids[col]), panel.dates[t]
    p0, p1 = _closes(inputs, sid, panel.dates[t - 1], day)
    factor = _action(inputs, sid, day, "split", ratio=1.25) | {"source": "tiingo:adjustment_factor"}
    made, stats = build_panel(_with_actions(inputs, [factor]))
    assert made.ret[t, col] == pytest.approx(p1 / p0 + 0.2 - 1.0, rel=1e-12)
    assert stats["distributions_stated_twice"] == 0
    # No share count moves: the market value follows the price alone.
    assert made.cap[t, col] / made.cap[t - 1, col] == pytest.approx(p1 / p0, rel=0.011)
    # A factor under 1 multiplies the shares held, as the vendor's series does.
    less = _action(inputs, sid, day, "split", ratio=0.8) | {"source": "tiingo:adjustment_factor"}
    made, _ = build_panel(_with_actions(inputs, [less]))
    assert made.ret[t, col] == pytest.approx(0.8 * p1 / p0 - 1.0, rel=1e-12)


@pytest.mark.parametrize(("off", "twin"), [(0.0, True), (0.09, True), (-0.09, True), (0.11, False)])
def test_a_distribution_stated_as_a_factor_and_as_cash_counts_once(built, off, twin):
    """The band is 10% of what the factor paid, on either side."""
    inputs, panel, _ = built
    col, t = 4, 200
    sid, day = int(panel.sids[col]), panel.dates[t]
    p0, p1 = _closes(inputs, sid, panel.dates[t - 1], day)
    left = p0 * (1.0 - 1.0 / 1.25)
    factor = _action(inputs, sid, day, "split", ratio=1.25) | {"source": "tiingo:adjustment_factor"}
    cash = _action(inputs, sid, day, "cash_dividend", cash=left * (1.0 + off))
    made, stats = build_panel(_with_actions(inputs, [factor, cash]))
    once = p1 / p0 + 0.2 - 1.0
    if twin:
        assert made.ret[t, col] == pytest.approx(once, rel=1e-12)
        assert stats["distributions_stated_twice"] == 1
    else:
        assert made.ret[t, col] == pytest.approx(once + left * 1.11 / p0, rel=1e-12)
        assert stats["distributions_stated_twice"] == 0


def test_the_panels_returns_are_the_backtesters(layout, built):
    """Same rows, two readers: every return the risk panel forms is what the
    backtester says a holder earned, except a day the data layer flagged."""
    from openharvest.risk.validate import backtest_return_check

    _, panel, _ = built
    got = backtest_return_check(layout, panel)
    assert got["stock_days_compared"] == int(np.isfinite(panel.ret).sum()) > 5000
    assert got["differing_unexplained"] == 0
    assert (
        got["differing"]
        == got["differing_flagged_by_data_layer"]
        == int((panel.flagged & np.isfinite(panel.ret)).sum())
    )


def _giants(n=120, days=80, turnover=1e-3):
    """Caps 1, 2, ... n billion (column j has the (n - j)-th largest) and each
    security trading ``turnover`` of its cap a day."""
    cap = np.tile(np.arange(1.0, n + 1.0) * 1e9, (days, 1))
    return cap, cap * turnover


def test_a_large_market_value_that_barely_trades_is_refused_at_the_stated_bounds():
    from openharvest.risk.realdata import (
        CAP_CHECK_MIN,
        CAP_CHECK_RANK,
        MIN_TURNOVER,
        TURNOVER_MIN_DAYS,
        TURNOVER_WINDOW,
        untraded_giants,
    )

    assert (CAP_CHECK_RANK, MIN_TURNOVER) == (50, 5e-5)
    assert (TURNOVER_WINDOW, TURNOVER_MIN_DAYS, CAP_CHECK_MIN) == (63, 21, 100)
    cap, traded = _giants()
    n = cap.shape[1]
    assert not untraded_giants(cap, traded).any()
    # The threshold: just under it is refused, just over is not.
    fiftieth, next_one = n - 50, n - 51  # the 50th and 51st largest
    for scale, refused in ((0.99, True), (1.01, False)):
        thin = traded.copy()
        thin[:, [fiftieth, next_one]] = cap[:, [fiftieth, next_one]] * MIN_TURNOVER * scale
        got = untraded_giants(cap, thin)
        # The rank: the 50th largest is judged, the 51st is not.
        # (From the 21st day: before it there are too few volumes to judge by.)
        assert got[20:, fiftieth].all() == refused and not got[:, next_one].any(), scale
        assert not got[:20].any() and got.sum() == (cap.shape[0] - 20 if refused else 0)
    # The median of the last 63 days, the day itself included: 31 thin days of
    # 63 leave it where it was, the 32nd moves it. Nothing later is read.
    thin = traded.copy()
    thin[40:, n - 1] = 0.0
    got = untraded_giants(cap, thin)
    assert not got[: 40 + 31].any() and got[40 + 31 :, n - 1].all()
    assert got.sum() == cap.shape[0] - 71
    later = thin.copy()
    later[60:] = 0.0
    assert np.array_equal(untraded_giants(cap, later)[:60], got[:60])
    # Fewer than 21 known volumes in the window: not judged.
    few = np.full_like(traded, np.nan)
    few[:, : n - 1] = traded[:, : n - 1]
    few[10:, n - 1] = 0.0
    got = untraded_giants(cap, few)
    assert not got[: 10 + 20].any() and got[10 + 20 :, n - 1].all()
    # A day with fewer than 100 market values is not judged at all.
    small_cap, small_traded = _giants(n=CAP_CHECK_MIN - 1)
    small_traded[:, -1] = 0.0
    assert not untraded_giants(small_cap, small_traded).any()
    wide_cap, wide_traded = _giants(n=CAP_CHECK_MIN)
    wide_traded[:, -1] = 0.0
    assert untraded_giants(wide_cap, wide_traded)[20:, -1].all()
    missing = wide_cap.copy()
    missing[35, 0] = np.nan  # 99 values that day
    assert not untraded_giants(missing, wide_traded)[35].any()
    assert untraded_giants(missing, wide_traded)[34, -1]
