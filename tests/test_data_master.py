"""The security master: identity by company id, tickers as dated attributes.

Cases: a ticker reissued to a later security, a dead company found through its
filings, share classes, shares cancelled in a reorganisation, a ticker change.
"""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st

from openharvest.data import master
from openharvest.schemas import SECURITY, TICKER_HISTORY
from tests.data_fixtures import D, company, filing, inputs, listing, sec_map, vendor

# An acquired company whose ticker was reissued to a fund years later (the known
# failure case from the feasibility spike), and a live company.
OLDCO, NEWFUND, LIVECO = 790070, 1900000, 320000


def reused_ticker_inputs(**extra):
    return inputs(
        companies=[
            company(OLDCO, "ELECTRO MEMORY CORP", last_filed="2016-09-20"),
            company(
                NEWFUND, "Emerging Fund Trust", last_filed="2026-11-30", entity_type="investment"
            ),
            company(LIVECO, "Fruit Computers Inc.", last_filed="2026-11-01"),
        ],
        filings=[
            filing(OLDCO, "10-K", "2016-02-25", prefix="EMC"),
            filing(OLDCO, "10-Q", "2016-08-08", prefix="EMC"),
            filing(OLDCO, "8-K", "2016-09-07", items="2.01,3.01,5.01"),
            filing(OLDCO, "25-NSE", "2016-09-07"),
            filing(OLDCO, "15-12B", "2016-09-19"),
            filing(LIVECO, "10-K", "2026-11-01", prefix="FRUT"),
        ],
        sec_maps=[
            sec_map(
                "2026-12-17",
                (LIVECO, "Fruit Computers Inc.", "FRUT", "Nasdaq"),
                (NEWFUND, "Emerging Fund Trust", "EMC", "NYSE"),
            ),
            sec_map(
                "2026-12-18",
                (LIVECO, "Fruit Computers Inc.", "FRUT", "Nasdaq"),
                (NEWFUND, "Emerging Fund Trust", "EMC", "NYSE"),
            ),
        ],
        vendor_rows=[
            vendor("EMC", "1988-12-16", "2016-09-07"),
            vendor("EMC", "2023-05-15", kind="ETF"),
            vendor("FRUT", "1980-12-12"),
        ],
        listings=[
            listing("FRUT", "Fruit Computers Inc. - Common Stock"),
            listing("EMC", "Emerging Fund Trust ETF", etf=True, exchange="NYSE"),
        ],
        **extra,
    )


def test_a_reused_ticker_resolves_by_date_to_two_different_securities():
    built = master.build(reused_ticker_inputs(), master.Registry())
    SECURITY.validate(built.security)
    TICKER_HISTORY.validate(built.ticker_history)
    old, new = master.primary_sid(OLDCO), master.primary_sid(NEWFUND)
    assert master.lookup(built.ticker_history, "EMC", date(2010, 6, 1)) == old
    assert master.lookup(built.ticker_history, "EMC", date(2016, 9, 7)) == old
    assert master.lookup(built.ticker_history, "EMC", date(2016, 9, 8)) is None
    assert master.lookup(built.ticker_history, "EMC", date(2020, 1, 2)) is None
    assert master.lookup(built.ticker_history, "emc", date(2026, 12, 18)) == new
    assert master.lookup(built.ticker_history, "FRUT", date(1999, 1, 4)) == master.primary_sid(
        LIVECO
    )
    rows = {r["sid"]: r for r in built.security.iter_rows(named=True)}
    assert rows[old]["delisted"] == date(2016, 9, 7) and rows[old]["delist_reason"] == "acquired"
    assert rows[old]["listed"] == date(1988, 12, 16)
    assert rows[new]["security_type"] == "etf" and rows[new]["delisted"] is None


def test_the_old_owner_of_a_reused_ticker_is_marked_unreachable():
    built = master.build(reused_ticker_inputs(), master.Registry())
    links = built.ticker_map.filter(pl.col("sid") == master.primary_sid(OLDCO)).to_dicts()
    assert [(r["symbol"], r["method"], r["status"], r["shadowed"]) for r in links] == [
        ("EMC", "instance_prefix", "provisional", True)
    ]
    assert built.stats["dead_shadowed"] == 1


def test_a_later_owner_of_the_ticker_is_never_taken_for_the_dead_company():
    """Only the fund's row exists: its dates do not fit, so nothing is linked."""
    base = reused_ticker_inputs()
    base.vendor = [r for r in base.vendor if r.asset_type != "Stock" or r.symbol != "EMC"]
    built = master.build(base, master.Registry())
    old = master.primary_sid(OLDCO)
    assert built.ticker_history.filter(pl.col("sid") == old).is_empty()
    row = built.security.filter(pl.col("sid") == old).row(0, named=True)
    # No prices known: the delisting date falls back to the Form 25.
    assert row["listed"] is None and row["delisted"] == date(2016, 9, 7)
    assert built.stats["dead_unmapped"] == 1


BUSTCO = 1310000


def bankrupt_inputs(vendor_rows, vendor_names=None):
    return inputs(
        companies=[company(BUSTCO, "SHELF HOLDINGS CORP", last_filed="2019-04-18")],
        filings=[
            filing(BUSTCO, "10-K", "2018-03-23", prefix="SHLF"),
            filing(BUSTCO, "10-Q", "2018-09-13", prefix="SHLF"),
            filing(BUSTCO, "8-K", "2018-10-15", items="1.03,2.04"),
            filing(BUSTCO, "25-NSE", "2018-11-15"),
            filing(BUSTCO, "15-15D", "2019-04-18"),
        ],
        sec_maps=[sec_map("2026-12-18")],
        # An unrelated listed symbol, so the vendor list's last day is known.
        vendor_rows=[*vendor_rows, vendor("LIVE", "2000-01-03")],
        vendor_names=vendor_names,
    )


def test_a_dead_company_is_found_under_its_bankruptcy_symbol():
    built = master.build(
        bankrupt_inputs([vendor("SHLFQ", "2003-05-01", "2022-10-31", exchange="PINK")]),
        master.Registry(),
    )
    sid = master.primary_sid(BUSTCO)
    assert master.lookup(built.ticker_history, "SHLFQ", date(2012, 5, 1)) == sid
    row = built.security.row(0, named=True)
    assert row["delisted"] == date(2022, 10, 31) and row["delist_reason"] == "bankrupt"
    assert built.ticker_map["status"].to_list() == ["provisional"]


def test_a_vendor_name_confirms_or_rejects_a_link():
    rows = [vendor("SHLFQ", "2003-05-01", "2022-10-31")]
    confirmed = master.build(
        bankrupt_inputs(rows, {"SHLFQ": "Shelf Holdings Corp"}), master.Registry()
    )
    assert confirmed.ticker_map["status"].to_list() == ["confirmed"]
    rejected = master.build(
        bankrupt_inputs(rows, {"SHLFQ": "Shellfish Quarterly Inc"}), master.Registry()
    )
    assert rejected.ticker_map["status"].to_list() == ["rejected"]
    assert rejected.ticker_history.is_empty()  # another company's prices are worse than none
    assert rejected.security.row(0, named=True)["delisted"] == date(2018, 11, 15)


def test_a_loose_bankruptcy_symbol_is_only_a_candidate_until_named():
    """A three-letter ticker moves to an unpredictable five-letter Q symbol."""
    base = bankrupt_inputs([vendor("SHLRQ", "1996-02-29", "2020-05-24")])
    base.prefixes = base.prefixes.with_columns(pl.lit("SHL").alias("prefix"))
    built = master.build(base, master.Registry())
    assert built.ticker_map.select("symbol", "status").rows() == [("SHLRQ", "candidate")]
    assert built.ticker_history.is_empty()
    base.vendor_names = {"SHLRQ": "Shelf Holdings Corp"}
    assert master.build(base, master.Registry()).ticker_history.height == 1
    base.vendor_names = {"SHLRQ": "Shelf Holdings Corp 7% Preferred Series A"}
    assert master.build(base, master.Registry()).ticker_map["status"].to_list() == ["rejected"]


ALPHA = 1652000


def class_inputs(days):
    rows = (
        (ALPHA, "Alphabeta Inc.", "ALFL", "Nasdaq"),
        (ALPHA, "Alphabeta Inc.", "ALF", "Nasdaq"),
        (ALPHA, "Alphabeta Inc.", "ALF-PA", "Nasdaq"),
    )
    return inputs(
        companies=[company(ALPHA, "Alphabeta Inc.", last_filed="2026-10-30")],
        filings=[filing(ALPHA, "10-K", "2026-02-03", prefix="ALFL")],
        sec_maps=[sec_map(day, *rows) for day in days],
        vendor_rows=[vendor("ALFL", "2004-08-19"), vendor("ALF", "2014-03-27")],
        listings=[
            listing("ALFL", "Alphabeta Inc. - Class A Common Stock"),
            listing("ALF", "Alphabeta Inc. - Class C Capital Stock"),
            listing("ALF-PA", "Alphabeta Inc. - Depositary Shares, Series A Preferred Stock"),
        ],
    )


def test_share_classes_are_separate_securities_of_one_company():
    registry = master.Registry()
    built = master.build(class_inputs(["2026-12-18"]), registry)
    rows = built.security.sort("sid").to_dicts()
    assert [(r["sid"], r["share_class"], r["security_type"]) for r in rows] == [
        (ALPHA * 100, "A", "common"),
        (ALPHA * 100 + 1, "C", "common"),
        (ALPHA * 100 + 2, None, "preferred"),
    ]
    assert {r["cik"] for r in rows} == {ALPHA}
    assert master.lookup(built.ticker_history, "ALF", date(2015, 1, 2)) == ALPHA * 100 + 1
    assert master.lookup(built.ticker_history, "ALFL", date(2005, 1, 3)) == ALPHA * 100


def test_ids_never_change_between_builds(tmp_path):
    registry = master.Registry()
    first = master.build(class_inputs(["2026-12-17"]), registry)
    registry.save(tmp_path / "registry.json")
    reloaded = master.Registry.load(tmp_path / "registry.json")
    # A rebuild with more days, and with the SEC listing the classes in another order.
    later = class_inputs(["2026-12-17", "2026-12-18"])
    later.sec_maps[1] = sec_map("2026-12-18", *reversed(later.sec_maps[1].rows))
    second = master.build(later, reloaded)
    key = ["sid", "share_class", "security_type"]
    assert first.security.select(key).equals(second.security.select(key))
    assert len(reloaded) == 3


def test_a_ticker_change_seen_in_the_snapshots_keeps_the_security():
    base = inputs(
        companies=[company(LIVECO, "Fruit Computers Inc.", last_filed="2026-11-01")],
        filings=[filing(LIVECO, "10-K", "2026-11-01", prefix="FRUT")],
        sec_maps=[
            sec_map("2026-12-16", (LIVECO, "Fruit Computers Inc.", "FRUT", "Nasdaq")),
            sec_map("2026-12-17", (LIVECO, "Fruit Computers Inc.", "FRUT", "Nasdaq")),
            sec_map("2026-12-18", (LIVECO, "Fruit Computers Inc.", "PEAR", "Nasdaq")),
        ],
        vendor_rows=[vendor("PEAR", "1980-12-12")],
    )
    built = master.build(base, master.Registry())
    sid = master.primary_sid(LIVECO)
    assert built.security.height == 1
    assert master.lookup(built.ticker_history, "FRUT", date(2026, 12, 17)) == sid
    assert master.lookup(built.ticker_history, "FRUT", date(2026, 12, 18)) is None
    assert master.lookup(built.ticker_history, "PEAR", date(2026, 12, 18)) == sid


def test_a_ticker_that_leaves_the_snapshots_is_dated():
    base = inputs(
        companies=[company(LIVECO, "Fruit Computers Inc.", last_filed="2026-11-01")],
        filings=[],
        sec_maps=[
            sec_map("2026-12-16", (LIVECO, "Fruit Computers Inc.", "FRUT", "Nasdaq")),
            sec_map("2026-12-17", (LIVECO, "Fruit Computers Inc.", "FRUT", "Nasdaq")),
            sec_map("2026-12-18", (1, "Other Co", "OTHR", "NYSE")),
        ],
        vendor_rows=[],
    )
    built = master.build(base, master.Registry())
    row = built.security.filter(pl.col("cik") == LIVECO).row(0, named=True)
    assert row["delisted"] == date(2026, 12, 17) and row["delist_reason"] == "other"


REORG = 895000


def test_shares_cancelled_in_a_reorganisation_are_their_own_security():
    base = inputs(
        companies=[company(REORG, "DEEP DRILLING INC", last_filed="2026-11-01")],
        filings=[
            filing(REORG, "10-K", "2019-02-20", prefix="DEEP"),
            filing(REORG, "8-K", "2020-04-27", items="1.03"),
            filing(REORG, "10-K", "2021-03-01", prefix="DEEP"),
            filing(REORG, "10-K", "2026-02-20", prefix="DRIL"),
        ],
        sec_maps=[sec_map("2026-12-18", (REORG, "DEEP DRILLING INC", "DRIL", "NYSE"))],
        vendor_rows=[
            vendor("DEEPQ", "1995-10-11", "2021-04-23", exchange="PINK"),
            vendor("DRIL", "2021-04-26"),
        ],
    )
    built = master.build(base, master.Registry())
    SECURITY.validate(built.security)
    rows = built.security.sort("sid").to_dicts()
    assert [(r["sid"], r["share_class"], r["delisted"], r["delist_reason"]) for r in rows] == [
        (REORG * 100, None, None, None),
        (REORG * 100 + 1, "old", date(2021, 4, 23), "bankrupt"),
    ]
    assert master.lookup(built.ticker_history, "DEEPQ", date(2015, 3, 2)) == REORG * 100 + 1
    assert master.lookup(built.ticker_history, "DRIL", date(2022, 3, 2)) == REORG * 100
    assert built.stats["old_share_securities"] == 1


def test_shares_cancelled_under_a_symbol_the_new_shares_kept_are_split_off():
    """The vendor has one row for the old and the new shares (the symbol went
    on), so only a recorded cancellation can tell them apart."""

    def build(cancelled):
        base = inputs(
            companies=[company(REORG, "DEEP DRILLING INC", last_filed="2026-11-01")],
            filings=[
                filing(REORG, "10-K", "2019-02-20", prefix="DEEP"),
                filing(REORG, "8-K", "2020-06-29", items="1.03"),
                filing(REORG, "10-K", "2026-02-20", prefix="DEEP"),
            ],
            sec_maps=[sec_map("2026-12-18", (REORG, "DEEP DRILLING INC", "DEEP", "NYSE"))],
            vendor_rows=[vendor("DEEP", "1995-10-11")],
        )
        base.cancelled = cancelled
        registry = master.Registry()
        return master.build(base, registry), registry

    plain, _ = build([])
    assert plain.security["sid"].to_list() == [REORG * 100]
    built, registry = build([(REORG, "DEEP", date(2021, 2, 9), None)])
    SECURITY.validate(built.security)
    TICKER_HISTORY.validate(built.ticker_history)
    rows = built.security.sort("sid").to_dicts()
    # The id that was there is the new shares; the old shares get the next one.
    assert [(r["sid"], r["share_class"], r["listed"], r["delisted"]) for r in rows] == [
        (REORG * 100, None, date(2021, 2, 10), None),
        (REORG * 100 + 1, "old", date(1995, 10, 11), date(2021, 2, 9)),
    ]
    assert master.lookup(built.ticker_history, "DEEP", date(2021, 2, 9)) == REORG * 100 + 1
    assert master.lookup(built.ticker_history, "DEEP", date(2021, 2, 10)) == REORG * 100
    spans = built.ticker_map.sort("sid").select("sid", "vendor_start", "vendor_end", "method")
    assert spans.rows()[0][:2] == (REORG * 100, date(2021, 2, 10))
    assert spans.rows()[1] == (REORG * 100 + 1, date(1995, 10, 11), date(2021, 2, 9), "old_shares")
    # A second build with the same registry gives the same ids.
    before = len(registry)
    base = inputs(
        companies=[company(REORG, "DEEP DRILLING INC", last_filed="2026-11-01")],
        filings=[filing(REORG, "10-K", "2026-02-20", prefix="DEEP")],
        sec_maps=[sec_map("2026-12-18", (REORG, "DEEP DRILLING INC", "DEEP", "NYSE"))],
        vendor_rows=[vendor("DEEP", "1995-10-11")],
    )
    base.cancelled = [(REORG, "DEEP", date(2021, 2, 9), None)]
    again = master.build(base, registry)
    assert (
        len(registry) == before
        and again.security["sid"].to_list() == built.security["sid"].to_list()
    )


CARRIER, BUYER = 929000, 1492000


def test_a_symbol_handed_over_in_a_merger_gives_its_earlier_days_back():
    """The buyer took the target's symbol; the vendor files the target's whole
    history under it. The days before the merger are the target's."""

    def base():
        made = inputs(
            companies=[
                company(CARRIER, "NIGHT HAULAGE INC", last_filed="2017-09-20"),
                company(BUYER, "Night-Swiftly Holdings Inc.", last_filed="2026-11-01"),
            ],
            filings=[
                filing(CARRIER, "10-K", "2017-02-20", prefix="NHL"),
                filing(CARRIER, "8-K", "2017-09-11", items="2.01,3.01,5.01"),
                filing(CARRIER, "15-12B", "2017-09-19"),
                filing(BUYER, "10-K", "2017-02-20", prefix="SWFY"),
                filing(BUYER, "10-K", "2026-02-20", prefix="NHL"),
            ],
            sec_maps=[sec_map("2026-12-18", (BUYER, "Night-Swiftly Holdings Inc.", "NHL", "NYSE"))],
            vendor_rows=[vendor("NHL", "1994-10-25"), vendor("SWFY", "2010-12-16", "2017-09-08")],
        )
        return made

    registry = master.Registry()
    plain = master.build(base(), registry)
    target, buyer = CARRIER * 100, BUYER * 100
    assert master.lookup(plain.ticker_history, "NHL", date(2015, 3, 2)) == buyer  # the fault
    made = base()
    made.cancelled = [(BUYER, "NHL", date(2017, 9, 8), target)]
    built = master.build(made, registry)
    SECURITY.validate(built.security)
    TICKER_HISTORY.validate(built.ticker_history)
    assert built.security["sid"].sort().to_list() == plain.security["sid"].sort().to_list()
    assert master.lookup(built.ticker_history, "NHL", date(2015, 3, 2)) == target
    assert master.lookup(built.ticker_history, "NHL", date(2017, 9, 11)) == buyer
    rows = {r["sid"]: r for r in built.security.to_dicts()}
    assert (rows[target]["listed"], rows[target]["delisted"]) == (
        date(1994, 10, 25),
        date(2017, 9, 8),
    )
    assert rows[buyer]["listed"] == date(2010, 12, 16)
    spans = {
        (r["sid"], r["symbol"]): (r["vendor_start"], r["vendor_end"], r["method"])
        for r in built.ticker_map.to_dicts()
    }
    assert spans[(target, "NHL")] == (date(1994, 10, 25), date(2017, 9, 8), "earlier_holder")
    assert spans[(buyer, "NHL")][0] == date(2017, 9, 9)
    assert built.stats["symbol_days_returned_to_earlier_holder"] == 1


def test_security_types_from_names_and_ticker_shapes():
    kind = master.security_type
    assert kind("Visa Inc.", False, "V") == "common"  # a bare company name
    assert kind("Berkshire Hathaway Inc.", False, "BRK-B") == "common"
    assert kind("AT&T Inc. 5.350% Global Notes due 2066", False, "TBB") == "other"
    assert kind("Truist Financial Corporation Depositary Shares", False, "TFC-PI") == "preferred"
    assert kind("WaFd, Inc. - Depositary Shares", False, "WAFDP") == "preferred"
    assert kind("Baidu, Inc. - American Depositary Shares", False, "BIDU") == "adr"
    assert kind("Some Securities STRATS Trust", False, "GJS") == "other"
    assert kind(None, False, "QVCGP") == "preferred"
    # An over-the-counter line of an issuer whose shares are exchange listed.
    assert master.shown_type("common", False, True) == "other"
    assert master.shown_type("common", True, True) == "common"
    assert master.shown_type("common", False, False) == "common"
    assert master.shown_type("preferred", False, True) == "preferred"


GONE = 20500


def reissue_inputs(second_symbol: str, second_start: str):
    """A company that went bankrupt, came back under another symbol, then was bought."""
    return inputs(
        companies=[company(GONE, "BORDER TELECOM CORP", last_filed="2026-01-20")],
        filings=[
            filing(GONE, "10-K", "2020-03-01", prefix="BRDR"),
            filing(GONE, "8-K", "2020-04-15", items="1.03"),
            filing(GONE, "10-K", "2025-02-20", prefix=second_symbol[:4]),
            filing(GONE, "8-K", "2026-01-16", items="2.01,5.01"),
            filing(GONE, "25-NSE", "2026-01-16"),
        ],
        sec_maps=[sec_map("2026-12-18")],
        vendor_rows=[
            vendor("BRDR", "1990-03-26", "2020-04-23"),
            vendor(second_symbol, second_start, "2026-01-16"),
            vendor("LIVE", "2000-01-03"),
        ],
    )


def test_a_listing_that_returns_after_a_bankruptcy_gap_is_new_shares():
    built = master.build(reissue_inputs("BRFB", "2021-05-04"), master.Registry())
    rows = built.security.sort("sid").to_dicts()
    assert [
        (r["sid"], r["share_class"], r["listed"], r["delisted"], r["delist_reason"]) for r in rows
    ] == [
        (GONE * 100, None, date(2021, 5, 4), date(2026, 1, 16), "acquired"),
        (GONE * 100 + 1, "old", date(1990, 3, 26), date(2020, 4, 23), "bankrupt"),
    ]


def test_a_move_to_the_bankruptcy_symbol_is_the_same_shares():
    built = master.build(reissue_inputs("BRDRQ", "2020-04-24"), master.Registry())
    assert built.security.height == 1
    assert built.security.row(0, named=True)["listed"] == date(1990, 3, 26)
    assert master.lookup(built.ticker_history, "BRDR", date(2019, 1, 2)) == GONE * 100
    assert master.lookup(built.ticker_history, "BRDRQ", date(2024, 1, 2)) == GONE * 100


def test_an_earlier_ticker_with_no_bankruptcy_is_the_same_security():
    base = inputs(
        companies=[company(REORG, "DEEP DRILLING INC", last_filed="2026-11-01")],
        filings=[
            filing(REORG, "10-K", "2019-02-20", prefix="DEEP"),
            filing(REORG, "10-K", "2026-02-20", prefix="DRIL"),
        ],
        sec_maps=[sec_map("2026-12-18", (REORG, "DEEP DRILLING INC", "DRIL", "NYSE"))],
        vendor_rows=[vendor("DEEP", "1995-10-11", "2019-06-28"), vendor("DRIL", "2019-07-01")],
    )
    built = master.build(base, master.Registry())
    assert built.security.height == 1
    assert master.lookup(built.ticker_history, "DEEP", date(2010, 3, 2)) == REORG * 100
    assert built.security.row(0, named=True)["listed"] == date(1995, 10, 11)


def test_a_filer_that_never_had_a_ticker_gets_no_security():
    base = inputs(
        companies=[company(555, "Private Pipelines LLC", last_filed="2026-11-01")],
        filings=[filing(555, "10-K", "2026-03-01", prefix="PPL")],
        sec_maps=[sec_map("2026-12-18")],
        vendor_rows=[],
    )
    assert master.build(base, master.Registry()).security.is_empty()


def test_overlapping_claims_on_a_ticker_are_clipped_not_doubled():
    """Two vendor rows for one symbol with overlapping dates: one security per day."""
    base = reused_ticker_inputs()
    base.vendor = [
        vendor("EMC", "1988-12-16", "2016-09-07"),
        vendor("EMC", "2016-09-01", kind="ETF"),
        vendor("FRUT", "1980-12-12"),
    ]
    built = master.build(base, master.Registry())
    TICKER_HISTORY.validate(built.ticker_history)
    emc = built.ticker_history.filter(pl.col("ticker") == "EMC").sort("start")
    # The fund's history before the snapshots, then what the snapshots showed.
    assert emc["end"].to_list() == [date(2016, 8, 31), date(2026, 12, 16), None]
    assert emc["link"].to_list() == ["provisional", "confirmed", "snapshot"]
    assert built.stats["ticker_intervals_clipped"] == 1


@pytest.mark.parametrize(
    ("delisted", "bankruptcies", "control", "last_25", "last_15", "want"),
    [
        (D("2019-11-22"), [], [D("2019-11-20")], D("2019-11-20"), D("2019-12-13"), "acquired"),
        (D("2022-10-31"), [D("2018-10-15")], [], D("2018-11-15"), D("2019-04-18"), "other"),
        (D("2018-11-15"), [D("2018-10-15")], [D("2018-11-01")], D("2018-11-15"), None, "bankrupt"),
        (D("2015-06-30"), [], [], None, D("2015-07-10"), "voluntary"),
        (D("2015-06-30"), [], [D("2014-01-10")], D("2015-06-20"), None, "other"),
    ],
)
def test_delist_reason(delisted, bankruptcies, control, last_25, last_15, want):
    assert master.delist_reason(delisted, bankruptcies, control, last_25, last_15) == want


@pytest.mark.parametrize(
    ("name", "etf", "ticker", "want"),
    [
        ("Alphabeta Inc. - Class C Capital Stock", False, "ALF", "common"),
        ("Fund Trust ETF", True, "FND", "etf"),
        (
            "Bank Corp Depositary Shares, 6.000% Non-Cumulative Preferred Stock, Series GG",
            False,
            "BK-PB",
            "preferred",
        ),
        ("Tata Motors - American Depositary Shares", False, "TTM", "adr"),
        ("Spac Corp - Warrant", False, "SPCW", "warrant"),
        ("Spac Corp - Units", False, "SPCU", "unit"),
        ("Spac Corp - Rights", False, "SPCR", "other"),
        ("Insurer 5.10% Subordinated Debentures due 2059", False, "INSD", "other"),
        (None, False, "BK-PB", "preferred"),
        (None, False, "ABCDW", "warrant"),
        (None, False, "ABCDY", "adr"),
        (None, False, "ABC", "common"),
    ],
)
def test_security_type(name, etf, ticker, want):
    assert master.security_type(name, etf, ticker) == want


def test_symbols_are_normalised_to_one_style():
    assert master.sec_style("BRK.B") == "BRK-B"
    assert master.sec_style("BAC$B") == "BAC-PB"
    assert master.sec_style("BAC-P-B") == "BAC-PB"
    assert master.sec_style("aapl") == "AAPL"
    assert master.class_label("Alphabeta Inc. - Class C Capital Stock") == "C"
    assert master.class_label("Plain Common Stock") is None


@pytest.mark.parametrize(
    ("vendor_name", "company_names", "want"),
    [
        ("Celgene Corp", ["CELGENE CORP /DE/"], True),
        ("Tiffany & Company", ["TIFFANY & CO"], True),
        ("Bed Bath & Beyond Inc", ["20230930-DK-Butterfly-1, Inc.", "BED BATH & BEYOND INC"], True),
        ("Monument Circle Acquisition Corp - Class A", ["MONSANTO CO /NEW/"], False),
        ("SUNation Energy Inc", ["SUNEDISON, INC.", "MEMC ELECTRONIC MATERIALS INC"], False),
        ("First Republic Bank", ["First Horizon Corp"], False),
        ("", ["ANY CORP"], False),
        ("Mallinckrodt Plc - New", ["Keenova Therapeutics plc", "Mallinckrodt plc"], True),
        ("New Mallinckrodt Plc", ["Mallinckrodt plc"], False),
        # Found in review: a shared first word or two is not the same company.
        ("First Financial Corp", ["FIRST FINANCIAL BANCORP /OH/"], False),
        ("United States Steel Corp", ["United States Oil Fund, LP"], False),
        ("American Capital Agency Corp", ["AMERICAN CAPITAL, LTD"], False),
        ("National Western Life", ["National Bank Holdings"], False),
        ("Apple", ["Apple REIT Co"], False),
        # One company, two share classes: the class must agree when both name one.
        ("Liberty Media Corp Class A", ["Liberty Media Corp Class B"], False),
        ("Liberty Media Corp Class A", ["Liberty Media Corp"], True),
        ("Liberty Media Corp - Series C", ["LIBERTY MEDIA CORP /DE/ Series C"], True),
        # Names made of words that also describe securities.
        ("Unit Corp", ["UNIT CORP"], True),
        ("Preferred Apartment Communities Inc", ["Preferred Apartment Communities Inc"], True),
        ("Rights Co", ["Rights Co"], True),
    ],
)
def test_names_match(vendor_name, company_names, want):
    assert master.names_match(vendor_name, company_names) is want


def test_a_security_name_is_not_a_company_name():
    """The vendor names a preferred series or a warrant: never the common share."""
    fits = master.vendor_name_fits
    assert not fits("Shelf Holdings Corp 7% Preferred Series A", "SHLFP", ["Shelf Holdings Corp"])
    assert not fits("Warrant Holdings Units Inc", "X", ["Another Co"])
    assert fits("Unit Corp", "UNT", ["UNIT CORP"])


def test_a_renamed_ticker_is_a_second_key_of_the_same_id():
    registry = master.Registry()
    sid = registry.assign(7, "OLD")
    assert registry.alias(7, "NEW", sid) == sid
    assert registry.get(7, "OLD") == registry.get(7, "NEW") == sid
    assert len(registry) == 1 and registry.keys_of(7) == ["OLD", "NEW"]
    assert registry.assign(7, "OTHER") == sid + 1  # the next slot, not a reused one
    with pytest.raises(ValueError):
        registry.alias(7, "X", 999)  # another company's id


def test_registry_is_append_only_and_bounded():
    registry = master.Registry()
    assert registry.assign(7, "") == 700 and registry.assign(7, "B") == 701
    assert registry.assign(7, "") == 700 and registry.keys_of(7) == ["", "B"]
    with pytest.raises(ValueError):
        master.primary_sid(master.MAX_CIK + 1)
    with pytest.raises(ValueError):
        master.Registry([(7, "", 801)])
    for n in range(99):
        registry.assign(9, f"T:{n}")
    registry.assign(9, "one more")
    with pytest.raises(ValueError, match="more than"):
        registry.assign(9, "one too many")


@given(st.lists(st.tuples(st.integers(1, 50), st.sampled_from(["", "A", "B", "T:X"])), max_size=80))
def test_registry_ids_are_unique_stable_and_recover_the_company(pairs):
    registry = master.Registry()
    first = {pair: registry.assign(*pair) for pair in pairs}
    assert len(set(first.values())) == len(first)
    assert all(master.cik_of(sid) == cik for (cik, _), sid in first.items())
    assert {pair: registry.assign(*pair) for pair in pairs} == first


# --- what the review of the first version found ------------------------------


def assert_one_owner(built: master.Master) -> None:
    """Every ticker the SEC's map shows today belongs, today, to the security
    the map gave it to; and no vendor row is linked to two companies."""
    TICKER_HISTORY.validate(built.ticker_history)
    current = {
        r["ticker"]: r["sid"]
        for r in built.ticker_history.filter(pl.col("end").is_null()).iter_rows(named=True)
    }
    listed = set(built.security.filter(pl.col("delisted").is_null())["sid"])
    for row in built.ticker_map.filter(pl.col("method") == "snapshot").iter_rows(named=True):
        if row["sid"] in listed and row["ticker"] in current:
            assert current[row["ticker"]] == row["sid"], row
    for sid in listed:
        assert sid in current.values(), f"listed security {sid} has no ticker today"
    linked = built.ticker_map.filter(
        pl.col("status").is_in(["confirmed", "provisional"]) & pl.col("symbol").is_not_null()
    ).with_columns((pl.col("sid") // 100).alias("company"))
    shared = linked.group_by("symbol", "vendor_start").agg(pl.col("company").n_unique())
    assert shared.filter(pl.col("company") > 1).is_empty()


PARENT, SUBSIDIARY = 715000, 103000


def subsidiary_inputs():
    """A listed parent and its operating subsidiary, which files its own
    reports (it has public debt) and tags them with the parent's ticker."""
    return inputs(
        companies=[
            company(PARENT, "Old Dominion Energy Inc", last_filed="2026-11-01"),
            company(SUBSIDIARY, "Virginia Power & Light Co", last_filed="2026-11-01"),
        ],
        filings=[
            *(filing(PARENT, "10-K", f"{y}-02-25", prefix="ODE") for y in (2012, 2020, 2026)),
            *(filing(SUBSIDIARY, "10-K", f"{y}-02-25", prefix="ODE") for y in (2012, 2020, 2026)),
        ],
        sec_maps=[sec_map("2026-12-18", (PARENT, "Old Dominion Energy Inc", "ODE", "NYSE"))],
        vendor_rows=[vendor("ODE", "1984-10-03")],
    )


def test_a_subsidiary_that_still_files_never_takes_its_parents_ticker():
    registry, links = master.Registry(), master.CompanyLinks()
    built = master.build(subsidiary_inputs(), registry, links)
    assert_one_owner(built)
    parent = master.primary_sid(PARENT)
    assert built.security["sid"].to_list() == [parent]
    assert set(built.ticker_history["sid"]) == {parent}
    assert master.lookup(built.ticker_history, "ODE", date(2026, 12, 18)) == parent
    assert master.lookup(built.ticker_history, "ODE", date(1990, 1, 2)) == parent
    assert built.stats["live_rows_refused_to_other_companies"] >= 1
    # Recorded as a candidate, with the reason it was not joined to the parent.
    assert built.successor_candidates.select("old_cik", "new_cik", "applied").rows() == [
        (SUBSIDIARY, PARENT, False)
    ]
    assert len(links) == 0


def test_better_evidence_keeps_its_days():
    stats = {"ticker_intervals_clipped": 0, "ticker_intervals_dropped": 0}
    day = date.fromisoformat
    clean = master._resolve_intervals(
        [
            ("T", day("2000-01-03"), None, 2, "provisional"),
            ("T", day("1990-01-02"), day("2026-12-10"), 1, "confirmed"),
            ("T", day("2026-12-11"), None, 1, "snapshot"),
        ],
        stats,
    )
    assert clean == [
        ("T", day("1990-01-02"), day("2026-12-10"), 1, "confirmed"),
        ("T", day("2026-12-11"), None, 1, "snapshot"),
    ]
    assert stats["ticker_intervals_dropped"] == 1


TWIN = 500


def twin_inputs(*days: tuple[str, tuple[str, ...]], listings=()):
    return inputs(
        companies=[company(TWIN, "Twin Co", last_filed="2026-12-01")],
        filings=[filing(TWIN, "10-K", "2026-02-01")],
        sec_maps=[
            sec_map(day, *((TWIN, "Twin Co", t, "NYSE") for t in order)) for day, order in days
        ],
        vendor_rows=[],
        listings=listings,
    )


def test_the_order_of_the_secs_list_cannot_move_an_id():
    """Two tickers no exchange directory describes; the SEC swaps their order."""
    registry = master.Registry()
    first = master.build(twin_inputs(("2026-12-11", ("TWNA", "TWNB"))), registry)
    second = master.build(
        twin_inputs(("2026-12-11", ("TWNA", "TWNB")), ("2026-12-12", ("TWNB", "TWNA"))), registry
    )
    assert_one_owner(second)
    want = {"TWNA": TWIN * 100, "TWNB": TWIN * 100 + 1}
    for built in (first, second):
        assert dict(built.ticker_history.select("ticker", "sid").rows()) == want
    assert second.security["delisted"].to_list() == [None, None]
    assert second.ticker_history["end"].to_list() == [None, None]
    assert second.stats["ticker_intervals_clipped"] == second.stats["ticker_intervals_dropped"] == 0


def test_a_changed_description_cannot_move_an_id():
    """The exchange directory first says nothing, then calls the first ticker a preferred."""
    registry = master.Registry()
    days = (("2026-12-11", ("PRFA", "PRFB")),)
    before = master.build(twin_inputs(*days), registry)
    after = master.build(
        twin_inputs(
            *days,
            listings=[
                listing("PRFA", "Twin Co 6% Preferred Stock"),
                listing("PRFB", "Twin Co Common Stock"),
            ],
        ),
        registry,
    )
    key = ["ticker", "start", "end", "sid"]
    assert before.ticker_history.select(key).equals(after.ticker_history.select(key))
    assert dict(after.security.select("sid", "security_type").rows()) == {
        TWIN * 100: "preferred",
        TWIN * 100 + 1: "common",
    }


@given(st.lists(st.permutations(["TA", "TB", "TC", "TD"]), min_size=1, max_size=6), st.data())
def test_ids_are_stable_under_any_reordering_and_any_rebuild(orders, data):
    """Every day the SEC lists the tickers in some order; a build may happen
    after any day. The id of a ticker is the same in all of them."""
    registry = master.Registry()
    days = [(f"2026-12-{11 + n:02d}", tuple(order)) for n, order in enumerate(orders)]
    seen: dict[str, int] = {}
    for upto in sorted(data.draw(st.sets(st.integers(1, len(days)), min_size=1))):
        built = master.build(twin_inputs(*days[:upto]), registry)
        now = dict(built.ticker_history.select("ticker", "sid").rows())
        assert built.ticker_history.height == 4 and built.security["delisted"].null_count() == 4
        assert all(seen.setdefault(t, sid) == sid for t, sid in now.items())
    assert len(registry) == 4


def test_a_ticker_dropped_while_another_stays_is_not_a_rename():
    built = master.build(
        twin_inputs(("2026-12-11", ("TWNA", "TWNB")), ("2026-12-12", ("TWNA",))), master.Registry()
    )
    rows = dict(built.security.select("sid", "delisted").rows())
    assert rows == {TWIN * 100: None, TWIN * 100 + 1: date(2026, 12, 11)}


OLD_CO, HOLD_CO = 1001000, 1744000


def reorganised_inputs(
    *,
    notice: bool = True,
    old_name: str = "TWDC Enterprises 18 Corp",
    more_companies=(),
    more_filings=(),
):
    """A holding-company reorganisation in March 2019: the listed shares pass
    to a new filer, and the old one files on as a subsidiary."""
    return inputs(
        companies=[
            company(OLD_CO, old_name, last_filed="2026-02-12", first_filed="2001-01-10"),
            company(HOLD_CO, "Mouse Entertainment Co", last_filed="2026-11-20"),
            *more_companies,
        ],
        filings=[
            *(filing(OLD_CO, "10-K", f"{y}-11-21", prefix="MSE") for y in range(2009, 2019)),
            filing(OLD_CO, "10-Q", "2019-02-05", prefix="MSE"),
            filing(OLD_CO, "10-Q", "2019-05-08", prefix="MSE"),  # still files, as a subsidiary
            *([filing(HOLD_CO, "8-K12B", "2019-03-20")] if notice else []),
            filing(HOLD_CO, "10-Q", "2019-05-08", prefix="MSE"),
            *(filing(HOLD_CO, "10-K", f"{y}-11-20", prefix="MSE") for y in range(2019, 2027)),
            *more_filings,
        ],
        sec_maps=[sec_map("2026-12-18", (HOLD_CO, "Mouse Entertainment Co", "MSE", "NYSE"))],
        vendor_rows=[vendor("MSE", "1962-01-02")],
    )


def test_a_company_that_changed_cik_is_one_security(tmp_path):
    registry, links = master.Registry(), master.CompanyLinks()
    built = master.build(reorganised_inputs(), registry, links)
    assert_one_owner(built)
    sid = master.primary_sid(HOLD_CO)
    assert built.security["sid"].to_list() == [sid]
    assert built.security.row(0, named=True)["listed"] == date(1962, 1, 2)
    assert links.sid_for(OLD_CO) == links.sid_for(HOLD_CO) == sid
    assert links.items() == [(OLD_CO, sid, "MSE", date(2019, 5, 8), "before")]
    assert built.successor_candidates.select("old_cik", "new_cik", "applied").rows() == [
        (OLD_CO, HOLD_CO, True)
    ]
    assert built.stats["successor_links"] == built.stats["successor_links_new"] == 1
    # The link is kept on disk and applied again, even if the evidence is gone.
    links.save(tmp_path / "links.json")
    reloaded = master.CompanyLinks.load(tmp_path / "links.json")
    assert reloaded.items() == links.items()
    again = master.build(reorganised_inputs(notice=False), registry, reloaded)
    assert again.security["sid"].to_list() == [sid] and again.stats["successor_links_new"] == 0


def test_a_second_build_adds_no_link_the_first_refused():
    """Found on the real data: once the true predecessor was linked it stopped
    being a candidate, and an unrelated filer under the same ticker prefix was
    then the only one left and was linked too."""
    bystander = 1216000
    base = reorganised_inputs(
        more_companies=[company(bystander, "Mouse Finance Inc", last_filed="2021-01-15")],
        more_filings=[
            filing(bystander, "10-K", f"{y}-12-15", prefix="MSE") for y in range(2009, 2021)
        ],
    )
    registry, links = master.Registry(), master.CompanyLinks()
    first = master.build(base, registry, links)
    assert [cik for cik, *_ in links.items()] == [OLD_CO]
    second = master.build(base, registry, links)
    assert [cik for cik, *_ in links.items()] == [OLD_CO]
    assert second.security.equals(first.security)
    assert second.ticker_history.equals(first.ticker_history)
    applied = pl.col("applied")
    for built in (first, second):
        assert built.successor_candidates.filter(applied)["old_cik"].to_list() == [OLD_CO]


def test_a_cik_change_needs_the_same_name_or_a_successor_notice():
    """Same ticker, abutting dates, but nothing says it is the same company."""
    links = master.CompanyLinks()
    built = master.build(reorganised_inputs(notice=False), master.Registry(), links)
    assert_one_owner(built)
    assert len(links) == 0
    row = built.successor_candidates.row(0, named=True)
    assert not row["applied"] and row["reason"].startswith("names differ")
    # The same name is enough without a notice.
    links = master.CompanyLinks()
    master.build(
        reorganised_inputs(notice=False, old_name="Mouse Entertainment Co /DE/"),
        master.Registry(),
        links,
    )
    assert OLD_CO in links


def test_a_company_long_gone_is_not_joined_to_the_ticker_s_new_holder():
    base = reused_ticker_inputs()  # the old company stopped filing in 2016
    links = master.CompanyLinks()
    built = master.build(base, master.Registry(), links)
    assert_one_owner(built)
    assert len(links) == 0
    row = built.successor_candidates.filter(pl.col("old_cik") == OLDCO).row(0, named=True)
    assert not row["applied"] and row["new_cik"] == NEWFUND


def test_a_cik_change_seen_in_the_snapshots_keeps_the_security_id():
    """The ticker moves overnight to a filer never seen before; the first one leaves."""
    first, second = 96000, 2134000
    base = inputs(
        companies=[
            company(first, "Foodservice Corp", last_filed="2026-12-10"),
            company(second, "Foodservice Holdings Corp", last_filed="2026-12-18"),
        ],
        filings=[filing(first, "10-K", "2026-08-25", prefix="FSV")],
        sec_maps=[
            sec_map("2026-12-16", (first, "Foodservice Corp", "FSV", "NYSE")),
            sec_map("2026-12-17", (second, "Foodservice Holdings Corp", "FSV", "NYSE")),
            sec_map("2026-12-18", (second, "Foodservice Holdings Corp", "FSV", "NYSE")),
        ],
        vendor_rows=[vendor("FSV", "1973-05-08")],
    )
    registry, links = master.Registry(), master.CompanyLinks()
    built = master.build(base, registry, links)
    assert_one_owner(built)
    sid = master.primary_sid(first)
    row = built.security.row(0, named=True)
    assert built.security.height == 1 and row["sid"] == sid
    assert row["cik"] == second and row["name"] == "Foodservice Holdings Corp"
    assert row["delisted"] is None and row["listed"] == date(1973, 5, 8)
    assert master.lookup(built.ticker_history, "FSV", date(2026, 12, 18)) == sid
    assert links.items() == [(second, sid, "FSV", date(2026, 12, 17), "after")]
    assert links.sid_for(second) == sid and links.current(first) == second
    assert links.periods() == [
        (first, sid, None, date(2026, 12, 17)),
        (second, sid, date(2026, 12, 17), None),
    ]
    assert built.stats["cik_changes_seen_in_snapshots"] == 1


def test_a_new_filer_taking_a_ticker_from_a_company_still_listed_is_not_a_cik_change():
    base = inputs(
        companies=[company(1, "Seller Co", last_filed="2026-12-10")],
        filings=[],
        sec_maps=[
            sec_map("2026-12-16", (1, "Seller Co", "AAA", "NYSE"), (1, "Seller Co", "BBB", "NYSE")),
            sec_map("2026-12-17", (1, "Seller Co", "AAA", "NYSE"), (2, "Buyer Co", "BBB", "NYSE")),
        ],
        vendor_rows=[],
    )
    links = master.CompanyLinks()
    built = master.build(base, master.Registry(), links)
    assert len(links) == 0
    assert master.lookup(built.ticker_history, "BBB", date(2026, 12, 17)) == 200


def test_company_links_are_append_only():
    links = master.CompanyLinks()
    links.add(10, 2000, "T", date(2019, 5, 8))
    links.add(10, 2000, "T", date(2021, 1, 1))  # repeated: the first record stands
    assert links.items() == [(10, 2000, "T", date(2019, 5, 8), "before")]
    with pytest.raises(ValueError, match="already linked"):
        links.add(10, 3000, "T", date(2019, 5, 8))
    with pytest.raises(ValueError, match="itself"):
        links.add(20, 2000, "T", date(2019, 5, 8))
    with pytest.raises(ValueError, match="primary"):
        links.add(11, 2001, "T", date(2019, 5, 8))
    links.add(5, 1000, "T", date(2010, 1, 4))  # 5 was replaced by 10, itself replaced by 20
    assert links.sid_for(5) == 2000 and links.home(5) == 20 and links.members(20) == [20, 5, 10]
