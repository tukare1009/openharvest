"""Point-in-time fundamentals: a number is never visible before it was public,
and a restatement is a later row, never an overwrite."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from openharvest.data import filings as filings_mod
from openharvest.data import fundamentals, sec
from openharvest.data.master import CompanyLinks, primary_sid
from openharvest.data.paths import Layout
from openharvest.schemas import FUNDAMENTAL_PIT, SECURITY
from tests.data_fixtures import D, fact, facts_doc, write_zip

CIK = 4242
SID = primary_sid(CIK)
ORIGINAL, AMENDED, NEXT_YEAR = (
    "0000004242-21-000010",
    "0000004242-21-000055",
    "0000004242-22-000009",
)


def accepted_frame(rows: dict[str, str], cik: int = CIK) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "cik": [cik] * len(rows),
            "accession": list(rows),
            "accepted": [datetime.fromisoformat(v).replace(tzinfo=UTC) for v in rows.values()],
        },
        schema={"cik": pl.Int64(), "accession": pl.String(), "accepted": pl.Datetime("us", "UTC")},
    )


ACCEPTED = accepted_frame(
    {
        ORIGINAL: "2021-02-18T21:30:00",  # 16:30 New York, after the close
        AMENDED: "2021-08-05T14:00:00",  # 10:00 New York, during the session
        NEXT_YEAR: "2022-02-17T12:00:00",
    }
)


def restated_doc() -> dict:
    """Revenue for 2020 reported as 100, restated to 90 in an amendment, then
    repeated unchanged as a comparative in the next annual report."""
    year = {"start": "2020-01-01"}
    return facts_doc(
        CIK,
        {
            ("us-gaap", "Revenues"): {
                "USD": [
                    fact("2020-12-31", 100.0, ORIGINAL, "2021-02-18", **year),
                    fact("2020-12-31", 90.0, AMENDED, "2021-08-05", form="10-K/A", **year),
                    fact("2020-12-31", 90.0, NEXT_YEAR, "2022-02-17", **year),
                    fact("2021-12-31", 120.0, NEXT_YEAR, "2022-02-17", start="2021-01-01"),
                ]
            },
            ("us-gaap", "Assets"): {"USD": [fact("2020-12-31", 500.0, ORIGINAL, "2021-02-18")]},
        },
    )


def reduced(doc: dict, accepted: pl.DataFrame = ACCEPTED) -> fundamentals.Reduced:
    raw = pl.DataFrame(
        list(fundamentals.company_rows(doc["cik"], doc)),
        schema=fundamentals.RAW_SCHEMA,
        orient="row",
    )
    return fundamentals.reduce(raw, accepted)


def contract_table(done: fundamentals.Reduced) -> pl.DataFrame:
    table = done.table.with_columns(pl.col("sid").cast(pl.Int32))
    return FUNDAMENTAL_PIT.conform(table.select([c.name for c in FUNDAMENTAL_PIT.columns]))


def test_a_restatement_is_a_new_row_and_the_repeat_adds_nothing():
    done = reduced(restated_doc())
    table = contract_table(done)
    revenue_2020 = table.filter(
        (pl.col("concept") == "Revenue") & (pl.col("period_end") == date(2020, 12, 31))
    )
    assert revenue_2020.select("value", "accession", "form", "available").rows() == [
        (100.0, ORIGINAL, "10-K", date(2021, 2, 19)),  # accepted after the close: next day
        (90.0, AMENDED, "10-K/A", date(2021, 8, 5)),  # accepted in the session: same day
    ]
    assert done.stats["repeats_dropped"] == 1
    assert table.filter(pl.col("concept") == "Revenue").height == 3
    assert revenue_2020["period_start"].to_list() == [date(2020, 1, 1)] * 2


def test_as_of_sees_the_original_until_the_restatement_is_public():
    table = contract_table(reduced(restated_doc()))

    def revenue(day: date) -> list[float]:
        view = fundamentals.as_of(table, day)
        return view.filter(
            (pl.col("concept") == "Revenue") & (pl.col("period_end") == date(2020, 12, 31))
        )["value"].to_list()

    assert revenue(date(2021, 2, 18)) == []  # filed that evening: not yet public at the close
    assert revenue(date(2021, 2, 19)) == [100.0]
    assert revenue(date(2021, 8, 4)) == [100.0]
    assert revenue(date(2021, 8, 5)) == [90.0]
    assert revenue(date(2030, 1, 1)) == [90.0]


def test_a_value_restated_and_then_restored_keeps_all_three_rows():
    doc = facts_doc(
        CIK,
        {
            ("us-gaap", "Assets"): {
                "USD": [
                    fact("2020-12-31", 500.0, ORIGINAL, "2021-02-18"),
                    fact("2020-12-31", 480.0, AMENDED, "2021-08-05"),
                    fact("2020-12-31", 500.0, NEXT_YEAR, "2022-02-17"),
                ]
            }
        },
    )
    assert contract_table(reduced(doc))["value"].to_list() == [500.0, 480.0, 500.0]


def test_the_first_tag_in_the_list_wins_within_a_filing():
    doc = facts_doc(
        CIK,
        {
            ("us-gaap", "SalesRevenueNet"): {
                "USD": [fact("2020-12-31", 77.0, ORIGINAL, "2021-02-18", start="2020-01-01")]
            },
            ("us-gaap", "Revenues"): {
                "USD": [fact("2020-12-31", 100.0, ORIGINAL, "2021-02-18", start="2020-01-01")]
            },
            ("dei", "EntityCommonStockSharesOutstanding"): {
                "shares": [fact("2021-02-10", 1e6, ORIGINAL, "2021-02-18")]
            },
            ("us-gaap", "CommonStockSharesOutstanding"): {
                "shares": [fact("2020-12-31", 0.99e6, ORIGINAL, "2021-02-18")]
            },
        },
    )
    done = reduced(doc)
    table = contract_table(done)
    assert table.filter(pl.col("concept") == "Revenue")["value"].to_list() == [100.0]
    assert done.stats["duplicate_tags_dropped"] == 1
    # The cover-page and balance-sheet share counts have different dates: both stay.
    shares = table.filter(pl.col("concept") == "SharesOutstanding").sort("period_end")
    assert shares.select("period_end", "value", "unit").rows() == [
        (date(2020, 12, 31), 0.99e6, "shares"),
        (date(2021, 2, 10), 1e6, "shares"),
    ]


def test_a_quarter_and_its_year_to_date_are_two_rows():
    q2 = "0000004242-21-000030"
    doc = facts_doc(
        CIK,
        {
            ("us-gaap", "NetIncomeLoss"): {
                "USD": [
                    fact("2021-06-30", 10.0, q2, "2021-08-03", start="2021-04-01", form="10-Q"),
                    fact("2021-06-30", 25.0, q2, "2021-08-03", start="2021-01-01", form="10-Q"),
                ]
            }
        },
    )
    table = contract_table(reduced(doc, accepted_frame({q2: "2021-08-03T20:05:00"})))
    assert table.select("period_start", "value").rows() == [
        (date(2021, 1, 1), 25.0),
        (date(2021, 4, 1), 10.0),
    ]


def test_missing_and_placeholder_acceptance_times_fall_to_the_next_trading_day():
    unknown, midnight = "0000004242-21-000070", "0000004242-21-000071"
    doc = facts_doc(
        CIK,
        {
            ("us-gaap", "Assets"): {
                "USD": [
                    fact(
                        "2021-06-30", 1.0, unknown, "2021-08-06"
                    ),  # a Friday; not in the filing list
                    fact("2021-03-31", 2.0, midnight, "2021-05-04"),
                ]
            }
        },
    )
    done = reduced(doc, accepted_frame({midnight: "2021-05-04T04:00:00"}))  # 00:00 New York
    table = contract_table(done).sort("period_end")
    assert table["available"].to_list() == [date(2021, 5, 5), date(2021, 8, 9)]
    assert done.stats["accepted_time_missing"] == 1
    assert done.stats["accepted_time_placeholder"] == 1
    assert table["accepted_estimated"].to_list() == [True, True]
    estimated = table["accepted"][1]
    assert estimated == datetime(2021, 8, 7, 3, 59, 59, tzinfo=UTC)  # 23:59:59 New York on the 6th


def test_impossible_facts_are_quarantined_with_a_reason():
    doc = facts_doc(
        CIK,
        {
            ("us-gaap", "Assets"): {
                "USD": [
                    fact("2021-12-31", 9.0, ORIGINAL, "2021-02-18"),  # dated after its own filing
                    fact("2020-12-31", 500.0, ORIGINAL, "2021-02-18"),
                ]
            },
            ("us-gaap", "Revenues"): {
                "USD": [fact("2020-06-30", 5.0, ORIGINAL, "2021-02-18", start="2020-12-31")]
            },
        },
    )
    done = reduced(doc)
    assert sorted(done.quarantine["reason"].to_list()) == [
        "filed before the period ended",
        "period starts after it ends",
    ]
    assert contract_table(done)["value"].to_list() == [500.0]
    assert done.stats["quarantined"] == 2


def test_a_foreign_filer_keeps_its_reporting_currency_when_there_is_no_dollar_value():
    doc = facts_doc(
        CIK, {("us-gaap", "Assets"): {"CAD": [fact("2020-12-31", 7.0, ORIGINAL, "2021-02-18")]}}
    )
    assert contract_table(reduced(doc))["unit"].to_list() == ["CAD"]
    both = facts_doc(
        CIK,
        {
            ("us-gaap", "Assets"): {
                "CAD": [
                    fact("2020-12-31", 7.0, ORIGINAL, "2021-02-18"),
                    fact("2019-12-31", 6.0, ORIGINAL, "2021-02-18"),
                ],
                "USD": [fact("2020-12-31", 5.5, ORIGINAL, "2021-02-18")],
            }
        },
    )
    assert contract_table(reduced(both)).select("unit", "value").rows() == [("USD", 5.5)]


def test_every_concept_has_distinct_tags():
    seen = [tag for concept in fundamentals.CONCEPTS for tag in concept.tags]
    assert len(seen) == len(set(seen))
    assert len({c.name for c in fundamentals.CONCEPTS}) == len(fundamentals.CONCEPTS)


@settings(max_examples=60, deadline=None)
@given(
    st.lists(
        st.tuples(
            st.integers(0, 3),  # which period
            st.integers(0, 900),  # days after the period end that the filing was accepted
            st.integers(0, 23),  # hour of acceptance, UTC
            st.sampled_from([10.0, 20.0, 30.0]),
        ),
        min_size=1,
        max_size=12,
        unique_by=lambda t: (t[0], t[1], t[2]),
    ),
    st.integers(0, 1000),
)
def test_nothing_filed_later_changes_what_was_known(reports, cut):
    """Look-ahead check: the as-of view on day t is the same whether or not
    filings accepted after t exist."""
    period_ends = [date(2019, 12, 31) + timedelta(days=91 * i) for i in range(4)]
    facts, accepted = [], {}
    for n, (period, lag, hour, value) in enumerate(reports):
        when = datetime(2020, 1, 1, hour, 30, tzinfo=UTC) + timedelta(days=91 * period + lag)
        accession = f"0000004242-00-{n:06d}"
        accepted[accession] = when.replace(tzinfo=None).isoformat()
        facts.append(
            fact(period_ends[period].isoformat(), value, accession, when.date().isoformat())
        )
    day = date(2020, 1, 1) + timedelta(days=cut)

    def view(keep) -> list[tuple]:
        kept = [f for f in facts if keep(f)]
        if not kept:
            return []
        doc = facts_doc(CIK, {("us-gaap", "Assets"): {"USD": kept}})
        table = contract_table(reduced(doc, accepted_frame(accepted)))
        seen = fundamentals.as_of(table, day)
        return seen.select("period_end", "value").sort("period_end").rows()

    cutoff = datetime.combine(day, datetime.min.time(), UTC) + timedelta(days=2)
    everything = view(lambda f: True)
    without_future = view(
        lambda f: datetime.fromisoformat(accepted[f["accn"]]).replace(tzinfo=UTC) < cutoff
    )
    assert everything == without_future


# --- end to end on a tiny archive --------------------------------------------------


def test_build_streams_a_tiny_archive_into_a_valid_table(tmp_path):
    layout = Layout(tmp_path)
    other = 99
    write_zip(
        layout.sec_bulk / "companyfacts.zip",
        {
            f"CIK{CIK:010d}.json": restated_doc(),
            f"CIK{other:010d}.json": facts_doc(
                other,
                {
                    ("us-gaap", "Assets"): {
                        "USD": [fact("2020-12-31", 1.0, "0000000099-21-000001", "2021-03-01")]
                    }
                },
            ),
            "CIK0000000007.json": facts_doc(7, {}),
            "notes.txt": "ignored",
        },
    )
    layout.sec_cache.mkdir(parents=True)
    ACCEPTED.with_columns(pl.lit("10-K").alias("form")).write_parquet(
        layout.sec_cache / "filings.parquet"
    )
    layout.master.mkdir(parents=True)
    SECURITY.empty().vstack(
        pl.DataFrame(
            [(SID, CIK, None, "Co", "common", None, None, None, None, None)],
            schema=SECURITY.schema(),
            orient="row",
        )
    ).write_parquet(layout.master / "security.parquet")

    for chunk in (1, 400):  # one company per chunk, and all in one
        stats = fundamentals.build(layout, chunk=chunk)
        table = FUNDAMENTAL_PIT.validate(
            pl.read_parquet(layout.fundamentals / "fundamental_pit.parquet")
        )
        assert table.height == 4 and set(table["sid"]) == {SID}
        assert stats["companies_read"] == 3 and stats["rows"] == 4
        assert stats["companies_without_security"] == 1 and stats["rows_without_security"] == 1
        assert not list(layout.fundamentals.glob(".parts-*"))  # work folder removed


def test_bulk_archive_helpers(tmp_path):
    path = write_zip(
        tmp_path / "submissions.zip",
        {
            "CIK0000000012.json": {"cik": "12"},
            "CIK0000000012-submissions-001.json": {"more": 1},
            "CIK0000000300.json": {"cik": "300"},
            "placeholder.txt": "x",
        },
    )
    assert sec.archive_ciks(path) == [12, 300]
    assert [(c, n) for c, n, _ in sec.iter_members(path, {12})] == [(12, "CIK0000000012.json")]
    assert len(list(sec.iter_members(path, {12}, overflow=True))) == 2
    bad = write_zip(tmp_path / "bad.zip", {"CIK0000000001.json": "{not json"})
    with pytest.raises(ValueError):
        list(sec.iter_members(bad))


def test_extract_reads_recent_and_overflow_filing_lists(tmp_path):
    def block(rows):
        keys = (
            "accessionNumber",
            "form",
            "filingDate",
            "acceptanceDateTime",
            "items",
            "isXBRL",
            "primaryDocument",
        )
        return {k: [r[i] for r in rows] for i, k in enumerate(keys)}

    recent = block(
        [
            (
                "0000000012-19-000009",
                "25-NSE",
                "2019-11-20",
                "2019-11-20T21:39:19.000Z",
                "",
                0,
                "x.xml",
            ),
            (
                "0000000012-19-000008",
                "8-K",
                "2019-11-20",
                "2019-11-20T13:00:14.000Z",
                "2.01,3.01,5.01",
                0,
                "d8k.htm",
            ),
            (
                "0000000012-19-000007",
                "10-Q",
                "2019-10-31",
                "2019-10-31T04:00:00.000Z",
                "",
                1,
                "abcd-20190930.htm",
            ),
            (
                "0000000012-19-000006",
                "4",
                "2019-10-01",
                "2019-10-01T20:00:00.000Z",
                "",
                0,
                "form4.xml",
            ),
            (
                "0000000012-19-000005",
                "8-K",
                "2019-09-01",
                "2019-09-01T20:00:00.000Z",
                "7.01",
                0,
                "d8k.htm",
            ),
        ]
    )
    older = block(
        [
            (
                "0000000012-10-000001",
                "10-K/A",
                "2010-03-01",
                "2010-03-01T22:00:00.000Z",
                "",
                1,
                "d10k.htm",
            )
        ]
    )
    path = write_zip(
        tmp_path / "submissions.zip",
        {
            "CIK0000000012.json": {
                "cik": "12",
                "name": "ABCD CORP /DE/",
                "sic": "2834",
                "entityType": "operating",
                "tickers": [],
                "exchanges": [],
                "formerNames": [
                    {
                        "name": "OLD ABCD INC",
                        "from": "2001-01-01T00:00:00.000Z",
                        "to": "2009-05-05T00:00:00.000Z",
                    }
                ],
                "filings": {
                    "recent": recent,
                    "files": [{"name": "CIK0000000012-submissions-001.json"}],
                },
            },
            "CIK0000000012-submissions-001.json": older,
            "CIK0000000999.json": {
                "cik": "999",
                "name": "Unwanted",
                "filings": {"recent": block([])},
            },
        },
    )
    companies, filings = filings_mod.extract(path, {12})
    assert companies.select("cik", "name", "sic", "first_filed", "last_filed").rows() == [
        (12, "ABCD CORP /DE/", 2834, D("2010-03-01"), D("2019-11-20"))
    ]
    assert "OLD ABCD INC" in companies["former_names"][0]
    # The insider form and the 8-K with no relevant item are left out.
    assert filings["form"].to_list() == ["10-K/A", "10-Q", "8-K", "25-NSE"]
    assert filings["prefix"].to_list() == [None, "ABCD", None, None]
    assert filings["accepted"][3] == datetime(2019, 11, 20, 21, 39, 19, tzinfo=UTC)
    assert filings.filter(filings_mod.placeholder_time(pl.col("accepted")))["form"].to_list() == [
        "10-Q"
    ]
    prefixes = filings_mod.instance_prefixes(filings, None)
    assert prefixes.rows() == [(12, "ABCD", 1, D("2019-10-31"), D("2019-10-31"))]


def test_fsds_filing_list_gives_instance_prefixes():
    rows = [
        ("adsh", "cik", "name", "form", "filed", "accepted", "instance"),
        ("0000000012-12-000001", "12", "ABCD CORP", "10-K", "20120301", "x", "abcd-20111231.xml"),
        ("0000000013-12-000002", "13", "NO TICKER LLC", "10-Q", "20120502", "x", "form10q_htm.xml"),
        ("short", "row"),
    ]
    text = "\n".join("\t".join(row) for row in rows) + "\n"
    frame = filings_mod.parse_fsds_sub(text)
    assert frame.select("cik", "filed", "prefix").rows() == [
        (12, D("2012-03-01"), "ABCD"),
        (13, D("2012-05-02"), None),
    ]


# --- a company that changed CIK ----------------------------------------------------

OLD_CIK, NEW_CIK = 1001, 1744


def reorganised() -> tuple[pl.DataFrame, pl.DataFrame, CompanyLinks]:
    """Raw facts and filing times of a company whose shares passed to a new
    filer in spring 2019, the old one filing on as a subsidiary."""
    year = {"start": "2017-10-01"}
    old = facts_doc(
        OLD_CIK,
        {
            ("us-gaap", "Revenues"): {
                "USD": [
                    fact("2018-09-29", 59.0, "old-18", "2018-11-21", **year),
                    # Filed as a subsidiary after the switch: not the listed company's.
                    fact("2018-09-29", 58.0, "old-19", "2019-08-06", form="10-K/A", **year),
                ]
            }
        },
    )
    new = facts_doc(
        NEW_CIK,
        {
            ("us-gaap", "Revenues"): {
                "USD": [
                    fact("2018-09-29", 59.0, "new-19", "2019-11-20", **year),  # comparative
                    fact("2019-09-28", 69.0, "new-19", "2019-11-20", start="2018-09-30"),
                ]
            }
        },
    )
    raw = pl.DataFrame(
        [row for doc in (old, new) for row in fundamentals.company_rows(doc["cik"], doc)],
        schema=fundamentals.RAW_SCHEMA,
        orient="row",
    )
    accepted = pl.concat(
        [
            accepted_frame(
                {"old-18": "2018-11-21T21:30:00", "old-19": "2019-08-06T14:00:00"}, OLD_CIK
            ),
            accepted_frame({"new-19": "2019-11-20T21:30:00"}, NEW_CIK),
        ]
    )
    links = CompanyLinks([(OLD_CIK, primary_sid(NEW_CIK), "MSE", date(2019, 5, 8), "before")])
    return raw, accepted, links


def test_facts_filed_under_both_ciks_go_to_one_security_each_with_its_own_date():
    raw, accepted, links = reorganised()
    done = fundamentals.reduce(raw, accepted, fundamentals.periods_frame(links))
    table = contract_table(done)
    sid = primary_sid(NEW_CIK)
    assert table.select("sid", "period_end", "value", "accession", "available").rows() == [
        (sid, date(2018, 9, 29), 59.0, "old-18", date(2018, 11, 23)),  # 22nd: Thanksgiving
        (sid, date(2019, 9, 28), 69.0, "new-19", date(2019, 11, 21)),
    ]
    # The subsidiary's later filing is left out; the new filer's repeat of a
    # value already known adds nothing.
    assert done.stats["outside_company_period"] == 1 and done.stats["repeats_dropped"] == 1
    # Still point-in-time: early in 2019 only what the old filer had published.
    early = fundamentals.as_of(table, date(2019, 1, 2))
    assert early.select("value", "accession").rows() == [(59.0, "old-18")]
    assert fundamentals.as_of(table, date(2018, 11, 21)).is_empty()

    # Without the link the two filers are two companies.
    apart = fundamentals.reduce(raw, accepted)
    assert set(apart.table["sid"]) == {primary_sid(OLD_CIK), sid}
    assert apart.stats["outside_company_period"] == 0


def test_a_cik_that_took_over_inside_the_snapshots_reports_from_that_day():
    raw, accepted, _ = reorganised()
    # The other kind of link: the security keeps the id numbered under the old CIK.
    links = CompanyLinks([(NEW_CIK, primary_sid(OLD_CIK), "MSE", date(2019, 5, 8), "after")])
    done = fundamentals.reduce(raw, accepted, fundamentals.periods_frame(links))
    assert set(done.table["sid"]) == {primary_sid(OLD_CIK)}
    assert sorted(done.table["accession"]) == ["new-19", "old-18"]
    assert done.stats["outside_company_period"] == 1


def test_build_puts_every_cik_of_a_security_in_one_chunk(tmp_path):
    raw, accepted, links = reorganised()
    layout = Layout(tmp_path)
    year = {"start": "2017-10-01"}
    members = {}
    for cik in (OLD_CIK, 1200, 1500, NEW_CIK):
        accession = {OLD_CIK: "old-18", NEW_CIK: "new-19"}.get(cik, f"acc-{cik}")
        filed = "2019-11-20" if cik == NEW_CIK else "2018-11-21"
        members[f"CIK{cik:010d}.json"] = facts_doc(
            cik,
            {
                ("us-gaap", "Revenues"): {
                    "USD": [fact("2018-09-29", 59.0, accession, filed, **year)]
                }
            },
        )
    write_zip(layout.sec_bulk / "companyfacts.zip", members)
    layout.sec_cache.mkdir(parents=True)
    accepted.with_columns(pl.lit("10-K").alias("form")).write_parquet(
        layout.sec_cache / "filings.parquet"
    )
    layout.master.mkdir(parents=True)
    links.save(layout.master / "company_links.json")
    sids = [primary_sid(c) for c in (1200, 1500, NEW_CIK)]
    SECURITY.empty().vstack(
        pl.DataFrame(
            [(s, s // 100, None, "Co", "common", None, None, None, None, None) for s in sids],
            schema=SECURITY.schema(),
            orient="row",
        )
    ).write_parquet(layout.master / "security.parquet")
    for chunk in (1, 2, 400):
        stats = fundamentals.build(layout, chunk=chunk)
        table = FUNDAMENTAL_PIT.validate(
            pl.read_parquet(layout.fundamentals / "fundamental_pit.parquet")
        )
        # One row for the linked pair: the new filer's repeat is recognised as one.
        assert table["sid"].to_list() == sids and stats["repeats_dropped"] == 1
        assert table.filter(pl.col("sid") == sids[-1])["accession"].to_list() == ["old-18"]
        # Filings missing from the filing list are marked as estimated times.
        assert table["accepted_estimated"].to_list() == [True, True, False]
