"""Share counts per security: class mapping, plausibility flags, as-of reads.

Every figure here is invented.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from openharvest.data import edgar, sec, shares
from openharvest.schemas import CORPORATE_ACTION, SHARE_COUNT

D = date.fromisoformat


def test_member_and_security_labels():
    assert shares.member_label("CommonClassA") == "A"
    assert shares.member_label("ClassBCommonStock") == "B"
    assert shares.member_label("CapitalClassC") == "C"
    assert shares.member_label("NonvotingCommonStock") == "NV"
    assert shares.member_label("CommonStock") == ""
    assert shares.member_label("SeriesAPreferredStock") is None
    assert shares.member_label("TreasuryStock") is None
    assert shares.security_label("A", "ZED", None) == "A"
    assert shares.security_label(None, "ZED-B", None) == "B"
    assert shares.security_label(None, "ZED", None) == ""
    assert shares.security_label(None, None, None) is None
    assert shares.text_label("Class A common stock") == "A"
    assert shares.text_label("Class B") == "B"
    assert shares.text_label("Common Stock") == ""
    assert shares.text_label("Non-Voting Common Stock") == "NV"
    assert shares.text_label("Depositary Shares, Series C Preferred") is None
    assert shares.text_label("") is None and shares.text_label("$ / shares shares") is None
    assert shares.text_label("Class of Stock [Line Items]") is None
    # A class on the statement of equity carries two axes.
    assert shares.segments_label("ClassOfStock=CommonClassA;") == "A"
    assert shares.segments_label("ClassOfStock=CommonClassA;EquityComponents=CommonStock;") == "A"
    assert shares.segments_label("EquityComponents=CommonStock;") == ""
    assert (
        shares.segments_label("ClassOfStock=CommonClassA;EquityComponents=TreasuryStock;") is None
    )
    assert shares.segments_label("ClassOfStock=CommonClassA;EquityComponents=CommonClassB;") is None
    assert shares.segments_label("ClassOfStock=CommonClassA;LegalEntity=Sub;") is None


def test_classes_go_to_securities_by_label_then_elimination_and_are_not_guessed():
    # Equal labels match.
    by_label = shares.map_classes(["A", "B"], [(500, "A"), (501, "B")])
    assert by_label.by_label == {"A": (500, "label"), "B": (501, "label")}
    # One class and one security left over: by elimination.
    left = shares.map_classes(["A", "NV"], [(500, None), (501, "A")])
    assert left.by_label == {"A": (501, "label"), "NV": (500, "elimination")}
    # A class with no security is unlisted, not given to a security.
    extra = shares.map_classes(["A", "B", "C"], [(500, "A"), (501, "C")])
    assert extra.unlisted == ("B",) and extra.unmapped == ()
    # Two classes and two securities with no label in common: nothing is guessed.
    none = shares.map_classes(["A", "B"], [(500, "X"), (501, "Y")])
    assert none.by_label == {} and none.unmapped == (500, 501) and none.whole is None
    # One security, several classes, no label: it stands for the whole company.
    whole = shares.map_classes(["A", "B"], [(500, "")])
    assert whole.whole == 500 and whole.by_label == {}
    assert shares.map_classes([], [(500, "")]).whole == 500
    # A bare ticker is the plain common stock of an issuer with no class A ...
    plain = shares.map_classes(["", "B"], [(500, ""), (501, "B")])
    assert plain.by_label == {"": (500, "label"), "B": (501, "label")}
    # ... and is not taken for it when there is a class A no security claims.
    bare = shares.map_classes(["", "A", "B"], [(500, ""), (501, "B")])
    assert bare.by_label == {"B": (501, "label")} and bare.unlisted == ("", "A")
    assert bare.unmapped == (500,)


def judged(values, ends, avails, splits=(), others=None, implied=None, floor=True, ceilings=None):
    first, final = shares.judge(
        values,
        [D(x) for x in ends],
        [D(x) for x in avails],
        list(splits),
        others,
        implied,
        ceilings,
        floor=floor,
    )
    return [(f.flag, f.factor) for f in first], final, first


QUARTERS = [
    ("2012-03-31", "2012-04-20"),
    ("2012-06-30", "2012-07-20"),
    ("2012-09-30", "2012-10-22"),
    ("2012-12-31", "2013-01-22"),
    ("2013-03-31", "2013-04-22"),
    ("2013-06-30", "2013-07-22"),
    ("2013-09-30", "2013-10-22"),
    ("2013-12-31", "2014-01-22"),
    ("2014-03-31", "2014-04-22"),
    ("2014-06-30", "2014-07-22"),
]


def quarters(n: int) -> tuple[list[str], list[str]]:
    return [q[0] for q in QUARTERS[:n]], [q[1] for q in QUARTERS[:n]]


def test_a_unit_error_is_corrected_only_with_the_series_and_the_filing_as_witnesses():
    ends, avails = quarters(6)
    values = [1.0e9, 1.01e9, 1.02e9, 1.03e9, 1.04e12, 1.05e9]
    # The fifth filing is in thousands; its balance sheet has the right figure.
    others = [[], [], [], [], [1.04e9], []]
    flags, final, first = judged(values, ends, avails, others=others)
    assert flags[4] == ("unit_corrected", 1e-3)
    assert first[4].shares == pytest.approx(1.04e9)
    assert final == [(None, None)] * 6
    # Millions too (the second unit step).
    values[4] = 1040.0e6 * 1e6
    assert judged(values, ends, avails, others=others)[0][4] == ("unit_corrected", 1e-6)
    # With no second figure in the filing it is held, not corrected: the count
    # in force alone is one witness, and it may be the one that is wrong.
    values[4] = 1.04e12
    flags, final, _ = judged(values, ends, avails)
    assert flags[4] == ("held", None) and final[4] == ("rejected", D(avails[5]))
    # With a short history the count in force is not a witness at all.
    flags, _, _ = judged(values[1:], ends[1:], avails[1:], others=others[1:])
    assert flags[3] == ("held", None)


def test_a_run_of_filings_in_the_wrong_unit_never_comes_into_force():
    ends, avails = quarters(10)
    good = [4.79e8, 4.80e8, 4.81e8, 4.82e8, 4.83e8, 4.84e8]
    # Two filings in a row a million times too large, each repeating its
    # figure on both statements, then back. Neither is used; nothing is
    # rescaled; the last good count stays in force.
    beside = [[]] * 6 + [[4.851e14], [4.861e14], [], []]
    values = [*good, 4.85e14, 4.86e14, 4.87e8, 4.88e8]
    flags, final, first = judged(values, ends, avails, others=beside)
    assert [f for f, _ in flags[6:]] == ["held", "held", "accepted", "accepted"]
    assert [f for f, _ in final[6:8]] == ["rejected", "rejected"]
    assert "unit step against a settled series" in first[6].reason
    # A count that really is a thousand times larger from now on is taken as
    # filed once the series has moved: at the fourth filing.
    real = [*good, 4.85e11, 4.86e11, 4.87e11, 4.88e11]
    flags, final, first = judged(real, ends, avails, others=[[]] * 9 + [[4.879e11]])
    assert [f for f, _ in flags[6:]] == ["held", "held", "held", "accepted"]
    assert first[9].shares == 4.88e11 and all(f.factor is None for f in first)
    # With the float over the price behind it, it is taken on the day.
    flags, _, _ = judged(real, ends, avails, implied=[None] * 6 + [4.0e11] * 4)
    assert [f for f, _ in flags[6:]] == ["accepted"] * 4
    # Early in a series nothing is deep enough to guard: the step is taken.
    flags, _, _ = judged([4.8e8, 4.81e8, 4.85e11], *quarters(3), others=[[], [], [4.86e11]])
    assert flags[2] == ("accepted", None)


def test_a_first_count_worth_more_than_any_company_is_rejected_on_the_day():
    """The first filing states the count in thousands on both statements.
    Nothing in the filing says so; the price does (at $70 a share it would be
    worth $17 trillion)."""
    ends, avails = quarters(3)
    top = shares.MAX_WORTH / 70.0
    values, beside = [2.519e11, 2.524e8, 2.526e8], [[2.52e11], [], []]
    flags, final, first = judged(values, ends, avails, others=beside, ceilings=[top] * 3)
    assert [f for f, _ in flags] == ["rejected", "accepted", "accepted"]
    assert first[0].reason.startswith("worth more") and first[1].reason == "first count"
    # Without a price the first count stands until later filings replace it.
    flags, _, _ = judged(values, ends, avails, others=beside)
    assert [f for f, _ in flags] == ["accepted", "held", "accepted"]
    # A count just under the ceiling is not touched.
    assert judged([top * 0.99], *quarters(1), ceilings=[top])[0][0][0] == "accepted"
    assert 5e12 <= shares.MAX_WORTH <= 2e13


def test_a_wrong_unit_at_the_start_never_anchors_the_series():
    ends, avails = quarters(6)
    # Two filings a thousand times too large, then the right counts.
    values = [5.4e11, 5.5e11, 5.45e8, 5.5e8, 5.6e8, 5.7e8]
    flags, final, first = judged(values, ends, avails)
    assert [f for f, _ in flags] == ["accepted", "accepted", "held", "accepted"] + ["accepted"] * 2
    assert all(factor is None for _, factor in flags)  # nothing is "corrected" to the bad scale
    assert final[2] == ("accepted", D(avails[3]))
    assert first[3].shares == 5.5e8 and first[5].shares == 5.7e8
    # One wrong first count: the second filing replaces it at once.
    flags, final, first = judged([5.4e11, 5.45e8, 5.5e8], *quarters(3))
    assert [f for f, _ in flags] == ["accepted"] * 3 and final[0] == ("rejected", D(avails[1]))
    assert first[1].reason.startswith("replaces a first count")


def test_a_jump_is_held_until_the_next_filing_settles_it():
    ends, avails = quarters(4)
    # Confirmed: the held count is accepted from the day the next one is public.
    flags, final, _ = judged([1e8, 1.01e8, 2.2e8, 2.21e8], ends, avails)
    assert [f for f, _ in flags] == ["accepted", "accepted", "held", "accepted"]
    assert final[2] == ("accepted", D(avails[3]))
    # Not confirmed: rejected from that day, and the old count stays in force.
    flags, final, _ = judged([1e8, 1.01e8, 2.2e8, 1.02e8], ends, avails)
    assert [f for f, _ in flags] == ["accepted", "accepted", "held", "accepted"]
    assert final[2] == ("rejected", D(avails[3]))
    # A third value that agrees with neither does not confirm the held count:
    # that one is rejected and the new one is held in its place.
    flags, final, _ = judged([1e8, 1.01e8, 2.2e8, 6e8], ends, avails)
    assert [f for f, _ in flags] == ["accepted", "accepted", "held", "held"]
    assert final[2] == ("rejected", D(avails[3])) and final[3] == (None, None)


def test_a_step_the_filing_states_twice_is_taken_on_the_day():
    ends, avails = quarters(3)
    # The cover page and the balance sheet both show the new count.
    flags, final, first = judged([1e8, 1.01e8, 2.2e8], ends, avails, others=[[], [], [2.15e8]])
    assert flags[2] == ("accepted", None) and "second figure" in first[2].reason
    # The same figure repeated is one statement, not two.
    assert judged([1e8, 1.01e8, 2.2e8], ends, avails, others=[[], [], [2.2e8]])[0][2][0] == "held"
    # The float in the filing over the price is a witness for the count as filed.
    flags, _, _ = judged([1e8, 1.01e8, 2.2e8], ends, avails, implied=[None, None, 1.5e8])
    assert flags[2] == ("accepted", None)
    # It never rescales a count: a float a thousand times too small changes nothing.
    flags, _, _ = judged([1e8, 1.01e8, 1.02e8], ends, avails, implied=[None, None, 1.0e5])
    assert flags[2] == ("accepted", None)


def test_the_float_over_the_price_is_a_witness_only_inside_its_band():
    ends, avails = quarters(3)
    lo, hi = shares.IMPLIED_BAND
    # The step to 2.2e8 is backed when float over price implies a count the
    # filed one is between ``lo`` and ``hi`` times; outside that it is held.
    for implied, flag in (
        (2.2e8 / (hi * 0.9), "accepted"),
        (2.2e8 / (hi * 1.2), "held"),
        (2.2e8 / (lo * 1.1), "accepted"),
        (2.2e8 / (lo * 0.8), "held"),
    ):
        flags, _, _ = judged([1e8, 1.01e8, 2.2e8], ends, avails, implied=[None, None, implied])
        assert flags[2][0] == flag, implied
    assert 0.2 <= lo < 1 < hi <= 100


def test_a_comparative_in_a_later_filing_is_not_a_new_count():
    """A filing repeats last year's count beside this year's, and a later
    amendment states only an old period. Neither is news about today."""
    row = dict(source="fsds", kind="sheet", sid=1)
    stamp = lambda day: datetime.fromisoformat(f"{day}T21:00:00+00:00")  # noqa: E731
    facts = pl.DataFrame(
        [
            {
                **row,
                "accession": "a",
                "period_end": D("2015-12-31"),
                "value": 1.0e8,
                "available": D("2016-02-10"),
                "accepted": stamp("2016-02-09"),
            },
            {
                **row,
                "accession": "b",
                "period_end": D("2016-03-31"),
                "value": 1.1e8,
                "available": D("2016-05-03"),
                "accepted": stamp("2016-05-02"),
            },
            # An amendment of the annual report, filed after the first quarter's.
            {
                **row,
                "accession": "c",
                "period_end": D("2015-12-31"),
                "value": 1.0e8,
                "available": D("2016-06-02"),
                "accepted": stamp("2016-06-01"),
            },
            {
                **row,
                "accession": "d",
                "period_end": D("2016-06-30"),
                "value": 1.2e8,
                "available": D("2016-08-03"),
                "accepted": stamp("2016-08-02"),
            },
        ]
    )
    kept, aside = shares.latest_per_filing(facts, ["sid"])
    assert kept["accession"].to_list() == ["a", "b", "d"] and aside == 1


def test_a_count_under_the_floor_is_rejected_unless_the_filing_states_it_twice():
    ends, avails = quarters(3)
    flags, final, first = judged([202.0, 203.0, 2.05e8], ends, avails)
    assert [f for f, _ in flags] == ["rejected", "rejected", "accepted"]
    assert first[2].reason == "first count" and final == [(None, None)] * 3
    # A class with no security of its own can be a handful of shares.
    assert judged([202.0, 203.0], ends[:2], avails[:2], floor=False)[0][0][0] == "accepted"
    # A subsidiary with 100 shares says so on both statements.
    assert judged([100.0], ends[:1], avails[:1], others=[[101.0]])[0][0][0] == "accepted"


def test_a_first_count_no_filing_confirms_gives_way_to_the_second():
    # A stub before a carve-out lists, then the real count.
    flags, final, first = judged(
        [25000.0, 5.5e8, 5.4e8],
        ["2017-09-30", "2018-09-30", "2018-12-31"],
        ["2017-10-31", "2018-11-12", "2019-02-01"],
    )
    assert [f for f, _ in flags] == ["accepted", "accepted", "accepted"]
    assert final[0] == ("rejected", D("2018-11-12"))
    assert first[1].reason.startswith("replaces a first count")


def test_a_split_between_period_end_and_filing_is_read_on_the_closer_basis():
    split = [(D("2012-12-26"), 2.0)]
    # Balance sheet of 30 Nov filed 10 Jan, restated for the split of 26 Dec.
    flags, _, first = judged(
        [4.5e8, 9.0e8, 8.95e8],
        ["2012-08-31", "2012-11-30", "2013-02-28"],
        ["2012-10-10", "2013-01-10", "2013-04-05"],
        split,
    )
    assert [f for f, _ in flags] == ["accepted"] * 3
    assert first[1].basis_date == D("2013-01-10")  # the split is in the count
    # The same filing giving the count before the split: also accepted, on the old basis.
    flags, _, first = judged(
        [4.5e8, 4.5e8, 8.95e8],
        ["2012-08-31", "2012-11-30", "2013-02-28"],
        ["2012-10-10", "2013-01-10", "2013-04-05"],
        split,
    )
    assert [f for f, _ in flags] == ["accepted"] * 3
    assert first[1].basis_date == D("2012-11-30")  # a reader restates it for the split


def table_of(rows: list[dict]) -> pl.DataFrame:
    base = dict(
        sid=600,
        class_id="all",
        listed=True,
        role="economic",
        source="companyfacts",
        flag="accepted",
        factor=None,
        final_flag=None,
        final_from=None,
        reason="test",
    )
    out = []
    for at, row in enumerate(rows):
        row = {**base, **row}
        avail = row["available"]
        row.setdefault("accepted", datetime(avail.year, avail.month, avail.day, 14, tzinfo=UTC))
        row.setdefault("accession", f"0000-00-{at:06d}")
        row.setdefault("shares", row["value"])
        row.setdefault("basis_date", avail)
        out.append(row)
    return SHARE_COUNT.conform(pl.DataFrame(out, schema_overrides=SHARE_COUNT.schema()))


def splits_of(rows: list[tuple[int, str, float]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={"sid": pl.Int32(), "ex_date": pl.String(), "ratio": pl.Float64()},
        orient="row",
    ).with_columns(pl.col("ex_date").str.to_date())


def test_as_of_gives_the_flag_and_the_share_basis_of_the_day():
    table = table_of(
        [
            dict(period_end=D("2012-03-31"), available=D("2012-04-20"), value=1e8),
            dict(
                period_end=D("2012-06-30"),
                available=D("2012-07-20"),
                value=2.2e8,
                flag="held",
                final_flag="accepted",
                final_from=D("2012-10-22"),
            ),
            dict(period_end=D("2012-09-30"), available=D("2012-10-22"), value=2.21e8),
        ]
    )
    splits = splits_of([(600, "2012-08-01", 3.0), (600, "2013-02-01", 2.0)])

    def count(day: str) -> float | None:
        return shares.shares_outstanding(table, 600, D(day), splits)

    assert count("2012-04-19") is None
    assert count("2012-04-20") == 1e8
    assert count("2012-07-25") == 1e8  # the jump is held: the old count stays
    assert count("2012-08-01") == 3e8  # restated on the split's ex-date
    assert count("2012-10-22") == 2.21e8  # the newest accepted count
    assert count("2013-02-01") == 4.42e8
    # The held row was not usable before the day a later filing confirmed it.
    on = shares.flag_on(table, D("2012-08-15")).filter(pl.col("value") == 2.2e8)["flag"][0]
    assert on == "held"
    after = shares.flag_on(table, D("2012-10-22")).filter(pl.col("value") == 2.2e8)["flag"][0]
    assert after == "accepted"


def test_a_split_on_the_basis_day_is_already_in_the_count():
    table = table_of(
        [
            dict(
                period_end=D("2012-03-31"),
                available=D("2012-04-20"),
                value=2e8,
                basis_date=D("2012-04-20"),
            )
        ]
    )
    splits = splits_of([(600, "2012-04-20", 2.0)])
    assert shares.shares_outstanding(table, 600, D("2012-05-01"), splits) == 2e8


def classes(*rows: tuple, sid: int = 600, end: str = "2016-03-31", avail: str = "2016-05-02"):
    out = []
    for row in rows:
        class_id, value, listed = row[:3]
        extra = row[3] if len(row) > 3 else {}
        out.append(
            {
                "sid": sid,
                "period_end": D(end),
                "available": D(avail),
                "value": value,
                "class_id": class_id,
                "listed": listed,
                **extra,
            }
        )
    return out


def test_class_counts_stand_when_they_agree_with_the_company_count_and_are_not_added():
    table = table_of(
        [
            dict(period_end=D("2015-12-31"), available=D("2016-02-10"), value=1e9),
            *classes(("A", 6e8, True), ("B", 4.1e8, False)),
            dict(period_end=D("2016-04-25"), available=D("2016-05-03"), value=1.0e9),
        ]
    )
    early = shares.counts_on(table, D("2016-03-01")).row(0, named=True)
    assert early["shares"] == 1e9 and early["basis"] == "class"
    later = shares.counts_on(table, D("2016-06-01")).row(0, named=True)
    # Both are in force and agree: the classes stand and the company row is not added.
    assert later["shares"] == 6e8 and later["company_shares"] == pytest.approx(1.01e9)
    assert shares.counts_on(table, D("2018-06-01")).is_empty()  # nothing newer than 550 days
    kept = shares.counts_on(table, D("2018-06-01"), max_age_days=None)
    assert kept["company_shares"][0] == pytest.approx(1.01e9)


def test_the_company_count_stands_when_the_classes_are_at_odds_with_it():
    # A "class" that is shares issued, treasury included: a third above the count.
    issued = table_of(
        [
            *classes(("plain", 1.11e9, True)),
            dict(period_end=D("2016-04-20"), available=D("2016-05-03"), value=8.4e8),
        ]
    )
    row = shares.counts_on(issued, D("2016-06-01")).row(0, named=True)
    assert row["shares"] == 8.4e8 and row["company_shares"] == 8.4e8
    # A founders' class alone, with the main class not reported: the company count.
    partial = table_of(
        [
            *classes(("B", 1.0e7, False)),
            dict(period_end=D("2016-04-20"), available=D("2016-05-03"), value=1.9e8),
        ]
    )
    assert shares.counts_on(partial, D("2016-06-01"))["value_shares"][0] == 1.9e8
    # The company figure is often one class: the classes then stand.
    one = table_of(
        [
            *classes(("A", 6.3e8, True), ("X", 4.5e7, False)),
            dict(period_end=D("2016-04-20"), available=D("2016-05-03"), value=6.31e8),
        ]
    )
    row = shares.counts_on(one, D("2016-06-01")).row(0, named=True)
    assert row["shares"] == 6.3e8 and row["company_shares"] == pytest.approx(6.75e8)
    # Classes much older than the company count give way to it.
    old = table_of(
        [
            *classes(("A", 6e8, True), ("B", 4e8, False), end="2015-06-30", avail="2015-08-03"),
            dict(period_end=D("2016-04-20"), available=D("2016-05-03"), value=1.0e9),
        ]
    )
    assert shares.counts_on(old, D("2016-06-01"))["basis"][0] == "class"
    assert shares.counts_on(old, D("2016-06-01"))["shares"][0] == 1.0e9


def test_classes_alone_must_be_all_of_the_company():
    # The main class stopped being reported two years ago; the founders' class did not.
    table = table_of(
        [
            *classes(
                ("plain", 1.0e8, False), ("A", 1.9e6, False), end="2014-12-31", avail="2015-02-10"
            ),
            *classes(("A", 1.9e6, False), end="2016-12-31", avail="2017-02-10"),
        ]
    )
    assert shares.counts_on(table, D("2015-06-30"))["value_shares"][0] == pytest.approx(1.019e8)
    assert shares.counts_on(table, D("2017-06-30")).is_empty()
    # The same once the class has been silent for longer, by the last company count.
    lone = table_of(
        [
            dict(period_end=D("2012-09-30"), available=D("2012-10-24"), value=9.4e7),
            *classes(("A", 1.9e6, False), end="2018-12-31", avail="2019-02-08"),
        ]
    )
    assert shares.counts_on(lone, D("2019-06-28")).is_empty()


def test_a_class_that_repeats_or_totals_the_others_is_not_counted_again():
    total = table_of(classes(("A", 2.18e9, True), ("B", 3.43e8, False), ("plain", 2.523e9, False)))
    row = shares.counts_on(total, D("2016-06-01")).row(0, named=True)
    assert row["shares"] == 2.18e9 and row["company_shares"] == pytest.approx(2.523e9)
    assert shares.double_counts(total, D("2016-06-01")) == 0
    twice = table_of(classes(("A", 3e8, False), ("plain", 3e8, False), ("B", 1e8, False)))
    row = shares.counts_on(twice, D("2016-06-01")).row(0, named=True)
    assert row["company_shares"] == 4e8 and row["basis"] == "company"
    kept = shares.as_of(twice, D("2016-06-01"))["class_id"].to_list()
    assert kept == ["A", "B"]  # the lettered class is the one kept


def test_a_total_from_another_quarter_is_not_added_to_the_classes():
    """The annual report tags the total under the plain member; the quarterly
    reports tag the classes. A quarter apart they do not add up exactly, and
    the total must still not be counted with them (the 2014 case that doubled
    one large company)."""
    old = dict(period_end=D("2015-12-31"), available=D("2016-02-03"))
    day = D("2016-06-01")
    rows = classes(("A", 1.991e9, True), ("B", 5.73e8, False), ("plain", 2.547e9, False, old))
    for company in ([], classes(("all", 2.56e9, False))):
        row = shares.counts_on(table_of(rows + company), day).row(0, named=True)
        assert row["shares"] == 1.991e9 and row["company_shares"] == pytest.approx(2.564e9)
    # One class stated twice under two labels, with the company count as witness.
    same = classes(("A", 9.8e7, True), ("plain", 1.0e8, False, old), ("all", 1.0e8, False))
    assert shares.as_of(table_of(same), day)["class_id"].to_list() == ["A"]
    # It must not fire on real classes. Three classes where one happens to be
    # near the other two together (the company count is all three):
    three = classes(("A", 5.89e9, True), ("B", 8.7e8, False), ("C", 5.67e9, False))
    for company in ([], classes(("all", 1.243e10, False))):
        row = shares.counts_on(table_of(three + company), day).row(0, named=True)
        assert row["company_shares"] == pytest.approx(1.243e10)
    # A listed class issued one for one to the holders of the other two is
    # exactly their sum, and is still a class.
    issued = [
        *classes(("A", 2.8e8, True), ("B", 5.6e7, False)),
        *classes(("C", 3.36e8, True), sid=601),
    ]
    for company in ([], classes(("all", 6.72e8, False))):
        both = shares.counts_on(table_of(issued + company), day)
        assert both["shares"].to_list() == [2.8e8, 3.36e8]
        assert both["company_shares"].to_list() == [3.36e8, 3.36e8]
    # A plain class beside one lettered class is a class (common and class B).
    pair = classes(("plain", 1.5e8, True), ("B", 6.0e7, False))
    for company in ([], classes(("all", 2.1e8, False)), classes(("all", 1.5e8, False))):
        row = shares.counts_on(table_of(pair + company), day).row(0, named=True)
        assert row["company_shares"] == pytest.approx(2.1e8)
    # A plain class far from the lettered ones' sum is not their total.
    apart = classes(("A", 1e8, True), ("B", 9e7, False), ("plain", 3.0e8, False))
    assert shares.counts_on(table_of(apart), day).row(0, named=True)["company_shares"] == 4.9e8
    assert 1.1 <= shares.PLAIN_TOTAL_BAND <= 1.3


def test_votes_only_classes_and_depositary_shares_are_flagged_not_valued():
    upc = table_of(
        classes(("A", 1.5e8, True), ("D", 1.85e9, False, dict(role="no_economic_interest")))
    )
    row = shares.counts_on(upc, D("2016-06-01")).row(0, named=True)
    assert row["shares"] == 1.5e8 and row["company_shares"] == 1.5e8
    assert shares.as_of(upc, D("2016-06-01")).height == 2  # flagged, not deleted
    ads = table_of(
        [
            dict(
                period_end=D("2016-03-31"),
                available=D("2016-05-02"),
                value=2.8e9,
                role="ads_ordinary",
            )
        ]
    )
    row = shares.counts_on(ads, D("2016-06-01")).row(0, named=True)
    assert row["value_shares"] is None and row["basis"] == "ads" and row["shares"] == 2.8e9


def test_unidentified_classes_give_a_company_count_and_say_so():
    table = table_of(classes(("A", 3e8, False), ("B", 1e8, False)))
    row = shares.counts_on(table, D("2016-06-01")).row(0, named=True)
    assert row["shares"] is None and row["company_shares"] == 4e8
    assert row["value_shares"] == 4e8 and row["basis"] == "company"
    assert shares.shares_outstanding(table, 600, D("2016-06-01")) is None
    assert shares.shares_outstanding(table, 600, D("2016-06-01"), company=True) == 4e8


def test_invariants_count_series_the_corrections_dominate():
    rows = [
        dict(period_end=D(e), available=D(a), value=v, flag=f, factor=k, shares=v * (k or 1))
        for (e, a), (v, f, k) in zip(
            QUARTERS,
            [
                (5e11, "accepted", None),
                (5e8, "unit_corrected", 1e3),
                (5.1e8, "unit_corrected", 1e3),
                (5.2e8, "unit_corrected", 1e3),
            ],
            strict=False,
        )
    ]
    got = shares.invariants(table_of(rows))
    assert got["majority_corrected_series"] == 1
    assert got["corrected_rows_agreeing_with_their_series"] == 3
    assert got["series_with_a_change_of_scale"] == 1
    clean = shares.invariants(
        table_of([{**r, "flag": "accepted", "factor": None} for r in rows[1:]])
    )
    assert set(clean.values()) == {0}


def fsds_rows(rows: list[tuple]) -> pl.DataFrame:
    """Data-set rows: (cik, accession, filed, period end, segments, value[, tag])."""
    out = []
    for row in rows:
        cik, accession, filed, end, segments, value = row[:6]
        tag = row[6] if len(row) > 6 else "CommonStockSharesOutstanding"
        day = D(filed) if isinstance(filed, str) else filed
        out.append(
            (
                cik,
                accession,
                "10-Q",
                day,
                datetime(day.year, day.month, day.day, 10),
                tag,
                D(end) if isinstance(end, str) else end,
                segments,
                value,
            )
        )
    return pl.DataFrame(out, schema=sec.FSDS_SHARES_SCHEMA, orient="row")


def filings_of(fsds: pl.DataFrame) -> pl.DataFrame:
    return (
        fsds.select(
            "cik",
            "accession",
            pl.col("accepted").dt.replace_time_zone("America/New_York").dt.convert_time_zone("UTC"),
            "form",
            "filed",
        )
        .unique(subset=["cik", "accession"])
        .sort("cik", "accession")
    )


def inputs_of(fsds: pl.DataFrame, counts: pl.DataFrame, actions: pl.DataFrame | None = None):
    return dict(
        company_counts=counts,
        fsds=fsds,
        security=security_rows(),
        tickers={500: "ZED-A", 501: "ZED-B", 600: "YAK", 700: "WOL"},
        listings={},
        filings=filings_of(fsds),
        links=None,
        actions=CORPORATE_ACTION.empty() if actions is None else actions,
        cover=None,
    )


def test_a_class_label_that_appears_later_changes_nothing_before_it():
    """The look-ahead case: an issuer reports plain common stock for years,
    then a class B. Nothing about the earlier days may move."""
    rows = []
    for at, ((end, filed), value) in enumerate(
        zip(QUARTERS, [3.7e9, 3.75e9, 3.8e9, 3.9e9, 3.9e9], strict=False)
    ):
        rows.append((7, f"0007-12-{at:06d}", filed, end, "ClassOfStock=CommonStock;", value))
        if at >= 3:
            rows.append((7, f"0007-12-{at:06d}", filed, end, "ClassOfStock=CommonClassB;", 7.1e7))
    fsds = fsds_rows(rows)
    counts = company_counts(
        [
            (700, QUARTERS[0][0], QUARTERS[0][1], 3.7e9),
            (700, QUARTERS[1][0], QUARTERS[1][1], 3.75e9),
        ]
    )
    inputs = inputs_of(fsds, counts)
    full = shares.assemble(**inputs).table
    early, late = D("2012-11-30"), D("2013-06-28")
    # Before the class B appears the company count stands, and still does afterwards.
    assert shares.counts_on(full, early)["value_shares"].to_list() == [3.75e9]
    after = shares.counts_on(full, late).row(0, named=True)
    assert after["shares"] == 3.9e9 and after["company_shares"] == pytest.approx(3.971e9)
    days = tuple(D(q[1]) + timedelta(days=5) for q in QUARTERS[:5])
    assert set(shares.truncation_differences(full, inputs, days).values()) == {0}


FACT = st.tuples(
    st.sampled_from([5, 6, 7]),  # filer
    st.integers(min_value=0, max_value=1500),  # period end, days after the start
    st.integers(min_value=1, max_value=90),  # days from period end to filing
    st.sampled_from(
        [
            "",
            "ClassOfStock=CommonClassA;",
            "ClassOfStock=CommonClassB;",
            "ClassOfStock=CommonStock;",
        ]
    ),
    st.sampled_from([1e8, 1.05e8, 2.5e8, 1e11, 1e5, 9e7, 202.0]),
    st.sampled_from(["CommonStockSharesOutstanding", "EntityCommonStockSharesOutstanding"]),
)


@settings(max_examples=30, deadline=None)
@given(st.lists(FACT, min_size=2, max_size=24), st.integers(min_value=30, max_value=1600))
def test_reads_as_of_a_day_do_not_change_when_later_filings_are_added(facts, cut):
    """The point-in-time property on the whole path: class mapping, one count
    per filing, judge, flags and the reader, through ``assemble``. Built from
    inputs cut off at a day, every security's count on that day is what the
    full build gives. It covers these inputs: data-set rows with and without
    a class, a company count, and a split; not cover pages or links."""
    start = D("2012-01-02")
    rows = []
    for cik, end, lag, segments, value, tag in facts:
        filed = start + timedelta(days=end + lag)
        accession = f"{cik:04d}-{filed:%y%m%d}"
        rows.append((cik, accession, filed, start + timedelta(days=end), segments, value, tag))
    fsds = fsds_rows(rows).unique(
        subset=["cik", "accession", "tag", "period_end", "segments"], keep="first"
    )
    counts = company_counts([(600, "2012-01-31", "2012-02-15", 1.0e8)])
    actions = CORPORATE_ACTION.conform(
        pl.DataFrame(
            [
                dict(
                    action_id=1,
                    sid=600,
                    ex_date=start + timedelta(days=400),
                    pay_date=None,
                    kind="split",
                    ratio=2.0,
                    cash=None,
                    other_sid=None,
                    basis_fraction=None,
                    other_price=None,
                    source="tiingo",
                )
            ],
            schema_overrides=CORPORATE_ACTION.schema(),
        )
    )
    inputs = inputs_of(fsds, counts, actions)
    full = shares.assemble(**inputs).table
    SHARE_COUNT.validate(full)
    day = start + timedelta(days=cut)
    assert shares.truncation_differences(full, inputs, (day,)) == {day.isoformat(): 0}


SUB = "adsh\tcik\tname\tform\tfiled\taccepted\n" + "\n".join(
    [
        "0005-16-000001\t5\tZED\t10-Q\t20160502\t2016-05-02 16:31:00.0",
        "0006-16-000001\t6\tYAK\t10-Q\t20160503\t2016-05-03 09:00:00.0",
    ]
)
NUM_HEAD = "adsh\ttag\tversion\tddate\tqtrs\tuom\tsegments\tcoreg\tvalue\tfootnote"


def num(adsh, tag, ddate, segments, value, *, qtrs="0", uom="shares", coreg=""):
    return f"{adsh}\t{tag}\tus-gaap/2015\t{ddate}\t{qtrs}\t{uom}\t{segments}\t{coreg}\t{value}\t"


NUM = [
    NUM_HEAD,
    num(
        "0005-16-000001",
        "CommonStockSharesOutstanding",
        "20160331",
        "ClassOfStock=CommonClassA;",
        6e8,
    ),
    num(
        "0005-16-000001",
        "CommonStockSharesOutstanding",
        "20151231",
        "ClassOfStock=CommonClassA;",
        5.9e8,
    ),
    num(
        "0005-16-000001",
        "CommonStockSharesOutstanding",
        "20160331",
        "ClassOfStock=CommonClassB;",
        4e8,
    ),
    num(
        "0005-16-000001",
        "CommonStockSharesOutstanding",
        "20160331",
        "ClassOfStock=SeriesAPreferredStock;",
        1e6,
    ),
    num("0005-16-000001", "PreferredStockSharesOutstanding", "20160331", "", 1e6),
    num("0005-16-000001", "CommonStockSharesOutstanding", "20160331", "", 7, uom="USD"),
    num("0005-16-000001", "CommonStockSharesOutstanding", "20160331", "", 7, coreg="Sub"),
    num("0006-16-000001", "CommonStockSharesOutstanding", "20160331", "", 2.5e8),
    num("0009-16-000009", "CommonStockSharesOutstanding", "20160331", "", 1e8),
]


def test_the_data_set_parser_keeps_share_counts_with_their_class():
    got = sec.parse_fsds_shares(SUB, NUM)
    assert got.height == 5  # no preferred tag, no USD, no co-registrant, no unknown filing
    assert set(got["cik"].to_list()) == {5, 6}
    facts = shares.class_facts(got)
    assert sorted(facts.select("label", "value").iter_rows()) == [
        ("A", 5.9e8),
        ("A", 6e8),
        ("B", 4e8),
    ]
    whole = shares.whole_facts(got)
    assert whole.select("cik", "value").row(0) == (6, 2.5e8)


def security_rows() -> pl.DataFrame:
    return pl.DataFrame(
        [
            (500, "common", None, None),
            (501, "common", None, None),
            (600, "common", None, None),
            (700, "common", None, None),
            (701, "preferred", None, None),
            (800, "adr", None, None),
        ],
        schema={
            "sid": pl.Int32(),
            "security_type": pl.String(),
            "share_class": pl.String(),
            "delisted": pl.Date(),
        },
        orient="row",
    )


def company_counts(rows: list[tuple[int, str, str, float]]) -> pl.DataFrame:
    out = []
    for at, (sid, end, avail, value) in enumerate(rows):
        a = D(avail)
        out.append(
            dict(
                sid=sid,
                period_end=D(end),
                accepted=datetime(a.year, a.month, a.day, 14, tzinfo=UTC),
                accession=f"{sid:04d}-cf-{at:06d}",
                available=a,
                value=value,
            )
        )
    return pl.DataFrame(
        out,
        schema={
            "sid": pl.Int32(),
            "period_end": pl.Date(),
            "accepted": pl.Datetime("us", "UTC"),
            "accession": pl.String(),
            "available": pl.Date(),
            "value": pl.Float64(),
        },
    )


def assemble(cover: pl.DataFrame | None = None) -> shares.Built:
    fsds = sec.parse_fsds_shares(SUB, NUM)
    counts = company_counts(
        [
            (500, "2016-04-25", "2016-05-03", 1.0e9),  # an all-class total on the first security
            (600, "2015-12-31", "2016-02-10", 2.4e8),
        ]
    )
    filings = pl.DataFrame(
        [
            (
                5,
                "0005-16-000001",
                datetime(2016, 5, 2, 20, 31, tzinfo=UTC),
                "10-Q",
                D("2016-05-02"),
            ),
            (7, "0007-16-000001", datetime(2016, 5, 4, 14, 0, tzinfo=UTC), "10-Q", D("2016-05-04")),
        ],
        schema={
            "cik": pl.Int64(),
            "accession": pl.String(),
            "accepted": pl.Datetime("us", "UTC"),
            "form": pl.String(),
            "filed": pl.Date(),
        },
        orient="row",
    )
    return shares.assemble(
        counts,
        fsds,
        security_rows(),
        {500: "ZED-A", 501: "ZED-B", 600: "YAK", 700: "WOL"},
        {},
        filings,
        None,
        CORPORATE_ACTION.empty(),
        cover,
    )


def test_each_class_gets_its_own_count_and_the_company_total_is_kept_beside_them():
    built = assemble()
    SHARE_COUNT.validate(built.table)
    assert sorted(built.class_map.select("label", "sid", "rule", "listed").iter_rows()) == [
        ("A", 500, "label", True),
        ("B", 501, "label", True),
    ]
    day = D("2016-06-30")
    got = {r["sid"]: r for r in shares.counts_on(built.table, day).iter_rows(named=True)}
    assert got[500]["shares"] == 6e8 and got[501]["shares"] == 4e8
    # The all-class total on the first security is kept as the fallback and
    # is not added: the classes agree with it, so they stand.
    assert built.table.filter((pl.col("sid") == 500) & (pl.col("class_id") == "all")).height == 1
    assert got[500]["company_shares"] == 6e8
    # The filing was accepted after the close: public the next trading day.
    assert built.table.filter(pl.col("sid") == 501)["available"][0] == D("2016-05-03")
    # A one-class issuer keeps its company count; the balance sheet adds a later one.
    assert got[600]["shares"] == 2.5e8 and got[600]["basis"] == "class"
    sources = built.table.filter(pl.col("sid") == 600).sort("available")["source"].to_list()
    assert sources == ["companyfacts", "fsds"]
    # The earlier period in the same filing is a comparative, not a count.
    assert built.table.filter(pl.col("value") == 5.9e8).is_empty()
    assert built.stats["comparatives"] >= 1


def test_roles_come_from_the_security_type_and_the_recorded_classes():
    fsds = fsds_rows(
        [
            (5, "0005-16-000001", "2016-05-02", "2016-03-31", "ClassOfStock=CommonClassA;", 1.5e8),
            (5, "0005-16-000001", "2016-05-02", "2016-03-31", "ClassOfStock=CommonClassD;", 1.8e9),
            (8, "0008-16-000001", "2016-05-02", "2016-03-31", "", 2.8e9),
        ]
    )
    inputs = inputs_of(fsds, company_counts([]))
    built = shares.assemble(**inputs, no_economic={(5, "D")})
    roles = dict(built.table.select("class_id", "role").iter_rows())
    assert roles == {"A": "economic", "D": "no_economic_interest", "all": "ads_ordinary"}
    got = {
        r["sid"]: r for r in shares.counts_on(built.table, D("2016-06-30")).iter_rows(named=True)
    }
    assert got[500]["company_shares"] == 1.5e8
    assert got[800]["basis"] == "ads" and got[800]["value_shares"] is None


def test_a_vendor_factor_that_is_not_a_split_does_not_restate_a_count():
    from openharvest.data import tiingo

    for ratio in (2.0, 0.1, 1.5, 0.4, 1.05, 1.25, 7.0, 3.0):
        assert tiingo.is_split_ratio(ratio), ratio
    for ratio in (1.281, 1.046, 1.402, 0.9535, 1.941, 1.011, 0.0):
        assert not tiingo.is_split_ratio(ratio), ratio
    actions = pl.DataFrame(
        {
            "sid": [600, 600],
            "ex_date": [D("2024-04-02"), D("2021-05-03")],
            "kind": ["split", "split"],
            "ratio": [1.253, 2.0],
            "source": [tiingo.FACTOR_SOURCE, tiingo.SOURCE],
        }
    )
    assert shares.split_rows(actions).rows() == [(600, D("2021-05-03"), 2.0)]


def test_cover_page_classes_reach_an_issuer_with_one_listing_as_a_company_count():
    cover = pl.DataFrame(
        [
            (7, "0007-16-000001", "Class A common stock", D("2016-04-28"), 3e8, 1.0),
            (7, "0007-16-000001", "Class B common stock", D("2016-04-28"), 1e8, 1.0),
            (7, "0007-16-000002", None, None, None, 1.0),  # a filing whose cover had no figure
        ],
        schema=shares.COVER_SCHEMA,
        orient="row",
    )
    built = assemble(cover)
    SHARE_COUNT.validate(built.table)
    row = shares.counts_on(built.table, D("2016-06-30")).filter(pl.col("sid") == 700)
    assert row["shares"][0] is None and row["company_shares"][0] == 4e8
    assert row["basis"][0] == "company"
    assert built.ambiguous.filter(pl.col("sid") == 700).height == 1
    assert set(built.table.filter(pl.col("sid") == 700)["source"].to_list()) == {"cover"}
    assert built.table.filter(pl.col("sid") == 701).is_empty()  # a preferred gets no count


def test_a_cover_page_with_one_figure_is_the_company_count():
    cover = pl.DataFrame(
        [
            (7, "0007-16-000001", "", D("2016-04-28"), 2.63e8, None),
            (7, "0007-16-000003", "Series A Preferred Stock", D("2016-04-28"), 1e6, None),
        ],
        schema=shares.COVER_SCHEMA,
        orient="row",
    )
    built = assemble(cover)
    mine = built.table.filter(pl.col("sid") == 700)
    assert mine.select("class_id", "value", "source").rows() == [("all", 2.63e8, "cover")]


def test_assemble_is_deterministic():
    assert assemble().table.equals(assemble().table)


COVER_OLD = """<table><tr><th colspan="1">Document and Entity Information</th>
<th>6 Months Ended</th><th colspan="2"></th></tr>
<tr><th>Jun. 30, 2013</th><th>Jul. 23, 2013<br>Class A common stock</th>
<th>Jul. 23, 2013<br>Class B common stock</th></tr>
<tr><td>Document Type</td><td>10-Q</td><td>&#xA0;</td><td>&#xA0;</td></tr>
<tr><td>Entity Common Stock, Shares Outstanding</td><td>&#xA0;</td><td>216,729,216</td>
<td>721,546,655</td></tr></table>"""
COVER_NEW = """<table><tr><th>Cover - shares</th><th>9 Months Ended</th><th></th></tr>
<tr><th>Sep. 30, 2026</th><th>Oct. 15, 2026</th></tr>
<tr><td>Document Type</td><td>10-Q</td><td>&#160;</td></tr>
<tr><td colspan="3">Class A [Member]</td></tr>
<tr><td>Entity Common Stock, Shares Outstanding</td><td>&#160;</td><td>99,812,037</td></tr>
<tr><td colspan="3">Class B [Member]</td></tr>
<tr><td>Entity Common Stock, Shares Outstanding</td><td>&#160;</td><td>751,657,335</td></tr>
<tr><td>X</td></tr>
<tr><td>Entity Common Stock, Shares Outstanding</td><td>&#160;</td><td>5</td></tr></table>"""


def test_cover_page_counts_are_read_with_their_class_and_day():
    assert edgar.cover_counts(COVER_OLD) == [
        ("Class A common stock", D("2013-07-23"), 216729216.0),
        ("Class B common stock", D("2013-07-23"), 721546655.0),
    ]
    assert edgar.cover_counts(COVER_NEW) == [
        ("Class A", D("2026-10-15"), 99812037.0),
        ("Class B", D("2026-10-15"), 751657335.0),
    ]
    assert edgar.cover_counts("<html>nothing</html>") == []
    # A page whose heading says its share figures are in millions.
    in_millions = COVER_NEW.replace("Cover - shares", "Cover - shares shares in Millions").replace(
        "99,812,037", "866"
    )
    assert edgar.cover_unit(in_millions) == 1e6 and edgar.cover_unit(COVER_NEW) == 1.0
    assert edgar.cover_counts(in_millions)[0] == ("Class A", D("2026-10-15"), 866e6)
    thousands = "<table><tr><th>Document - USD ($) shares in Thousands, $ in Millions</th></tr>"
    assert edgar.cover_unit(thousands) == 1e3
    # Only the heading counts: the words further down the page do not.
    assert edgar.cover_unit(COVER_NEW + "<p>shares in Millions</p>") == 1.0


def test_coverage_counts_the_securities_of_the_largest_issuers():
    security = pl.DataFrame(
        [
            (500, "common", D("2000-01-03"), None),
            (501, "common", D("2000-01-03"), None),
            (600, "common", D("2000-01-03"), None),
            (700, "common", D("2000-01-03"), D("2015-01-02")),  # gone before the day
        ],
        schema={
            "sid": pl.Int32(),
            "security_type": pl.String(),
            "listed": pl.Date(),
            "delisted": pl.Date(),
        },
        orient="row",
    )
    floats = pl.DataFrame(
        [
            (500, D("2015-06-30"), D("2016-02-10"), 9e9),
            (600, D("2015-06-30"), D("2016-02-12"), 5e9),
            (700, D("2014-06-30"), D("2015-02-12"), 7e9),
        ],
        schema={
            "sid": pl.Int32(),
            "period_end": pl.Date(),
            "available": pl.Date(),
            "value": pl.Float64(),
        },
        orient="row",
    )
    table = table_of(
        [
            dict(sid=500, period_end=D("2016-03-31"), available=D("2016-05-02"), value=6e8),
            dict(sid=600, period_end=D("2013-03-31"), available=D("2013-05-02"), value=2e8),
        ]
    )
    before = pl.DataFrame(
        [(500, D("2016-04-25"), D("2016-05-03")), (600, D("2013-03-31"), D("2013-05-02"))],
        schema={"sid": pl.Int32(), "period_end": pl.Date(), "available": pl.Date()},
        orient="row",
    )
    by_year, missing = shares.coverage(
        table, security, floats, splits_of([]), tops=(1, 2), years=(2016, 2016), before=before
    )
    row = by_year.row(0, named=True)
    # The largest issuer has two securities; one has a count.
    assert (row["n1"], row["own1"], row["any1"]) == (2, 1, 1)
    # The second issuer's only count is three years old: filed, but not in force.
    assert (row["n2"], row["any2"], row["before2"], row["before_fresh2"]) == (3, 1, 2, 1)
    assert sorted(missing["sid"].to_list()) == [501, 600]
