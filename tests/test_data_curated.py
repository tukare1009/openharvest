"""Decisions from filings applied to prices and events; unexplained moves.

Every security, price and filing here is invented.
"""

from __future__ import annotations

from datetime import date, timedelta

import polars as pl
import pytest

from openharvest.data import curated, moves, tiingo
from openharvest.data.tradingdays import is_trading_day
from openharvest.schemas import ACTION_PROVENANCE, CORPORATE_ACTION, PRICE_DAILY

D = date.fromisoformat
SID = 700


def prices(closes: list[float], start: str = "2015-03-02", volume: float | list[float] = 1000.0):
    days, day = [], D(start)
    while len(days) < len(closes):
        if is_trading_day(day):
            days.append(day)
        day += timedelta(days=1)
    volumes = volume if isinstance(volume, list) else [volume] * len(closes)
    frame = pl.DataFrame(
        {
            "sid": [SID] * len(closes),
            "date": days,
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": volumes,
            "source": ["tiingo"] * len(closes),
        }
    )
    return PRICE_DAILY.conform(frame)


def action(day: date, kind: str, *, source: str = "tiingo", **values) -> dict:
    row = dict(
        action_id=tiingo.action_id(SID, day, kind),
        sid=SID,
        ex_date=day,
        pay_date=None,
        kind=kind,
        ratio=None,
        cash=None,
        other_sid=None,
        basis_fraction=None,
        other_price=None,
        source=source,
    )
    return {**row, **values}


def actions(*rows: dict) -> pl.DataFrame:
    if not rows:
        return CORPORATE_ACTION.empty()
    return CORPORATE_ACTION.conform(pl.DataFrame(list(rows), schema=CORPORATE_ACTION.schema()))


def curation(**entries: list[dict]) -> curated.Curation:
    out = curated.Curation()
    for name, rows in entries.items():
        for row in rows:
            out.add(name, {"sid": SID, "note": "Invented filing text.", **row})
    return out


def test_entries_need_evidence_and_adding_twice_changes_nothing(tmp_path):
    book = curated.Curation()
    entry = {"sid": SID, "ex_date": "2015-03-10", "kind": "merger_cash", "cash": 10.0}
    with pytest.raises(ValueError, match="no evidence note"):
        book.add("terminal", entry)
    with pytest.raises(ValueError, match="kind"):
        book.add("terminal", {**entry, "kind": "vanished", "note": "x"})
    entry["note"] = "Each share was converted into the right to receive $10.00 in cash."
    assert book.add("terminal", entry) is True
    assert book.add("terminal", dict(entry)) is False
    mark = book.fingerprint(SID)
    assert mark and book.fingerprint(SID + 1) == ""
    book.save(tmp_path)
    again = curated.Curation.load(tmp_path)
    assert again.entries == book.entries and again.fingerprint(SID) == mark
    assert book.add("terminal", {**entry, "cash": 11.0}) is True  # same key: replaced
    assert len(book.entries["terminal"]) == 1 and book.fingerprint(SID) != mark


def test_a_missing_split_is_found_then_applied_from_a_filing():
    table = prices([20.0, 20.2, 121.0, 122.0])  # one for six, and the vendor has no split
    found = moves.unexplained(table, actions())
    assert found.select("date", "cause").rows() == [(D("2015-03-04"), "traded")]
    book = curation(
        actions=[
            {
                "ex_date": "2015-03-04",
                "kind": "split",
                "ratio": 1 / 6,
                "form": "8-K",
                "accession": "0000-15-000001",
                "verified": True,
            }
        ]
    )
    done = curated.apply_security(SID, table, actions(), book)
    CORPORATE_ACTION.validate(done.actions)
    row = done.actions.row(0, named=True)
    assert row["kind"] == "split" and row["source"] == "sec:8-K"
    notes = curated.provenance_frame(done.provenance)
    ACTION_PROVENANCE.validate(notes)
    assert notes["action_id"].to_list() == [row["action_id"]] and notes["verified"][0] is True
    assert moves.unexplained(done.prices, done.actions).is_empty()
    assert done.counts["actions_added"] == 1


def test_rows_of_another_issuer_are_dropped_and_an_unverifiable_close_is_flagged():
    table = prices([140.0, 141.0, 35.0, 35.5, 36.0])
    cut = table["date"][1]
    book = curation(
        price_rules=[
            {"rule": "drop", "start": None, "end": str(cut)},
            {"rule": "suspect", "start": str(table["date"][3]), "end": str(table["date"][3])},
        ]
    )
    stale = actions(action(table["date"][0], "cash_dividend", cash=0.5))
    done = curated.apply_security(SID, table, stale, book)
    PRICE_DAILY.validate(done.prices)
    assert done.prices["close"].to_list() == [35.0, 35.5, 36.0]
    assert done.prices["source"].to_list() == ["tiingo", curated.SUSPECT_PRICE, "tiingo"]
    assert done.actions.is_empty()  # the other issuer's dividend went with its prices
    assert done.counts["rows_dropped_by_rule"] == 2 and done.counts["suspect_prices_curated"] == 1


def test_a_rule_for_one_symbol_leaves_the_other_symbol_alone():
    table = prices([3.0, 3.1, 3.2])
    book = curation(price_rules=[{"rule": "drop", "symbol": "OLD", "start": None, "end": None}])
    kept, _, cut = curated.apply_symbol_rules(SID, "NEW", table, actions(), book)
    assert kept.height == 3 and cut == 0
    gone, _, cut = curated.apply_symbol_rules(SID, "OLD", table, actions(), book)
    assert gone.is_empty() and cut == 3
    # The security-level pass does not apply it a second time.
    assert curated.apply_security(SID, table, actions(), book).prices.height == 3


@pytest.mark.parametrize(
    ("kind", "extra", "expect"),
    [
        ("merger_cash", {"cash": 54.2}, {"cash": 54.2, "ratio": None, "other_sid": None}),
        (
            "merger_stock",
            {"ratio": 0.8378, "cash": 145.0, "other_sid": 900},
            {"cash": 145.0, "ratio": 0.8378, "other_sid": 900},
        ),
        ("worthless", {}, {"cash": None}),
        ("delisting", {"cash": 0.12}, {"cash": 0.12}),
    ],
)
def test_each_kind_of_exit_becomes_an_action_and_stale_quotes_after_it_go(kind, extra, expect):
    # The vendor kept quoting for two days after the close: once with nothing
    # traded, once with a few shares.
    table = prices([50.0, 51.0, 52.0, 52.0, 52.0], volume=[900.0, 900.0, 900.0, 0.0, 40.0])
    ex_date = table["date"][3]
    book = curation(
        terminal=[{"ex_date": str(ex_date), "kind": kind, "form": "8-K", "verified": True, **extra}]
    )
    late = actions(action(table["date"][4], "cash_dividend", cash=0.1))
    done = curated.apply_security(SID, table, late, book)
    # The row with no volume goes; a row with volume is never dropped, it is
    # kept and flagged so that no return is formed from it.
    assert done.prices["date"].to_list() == [*table["date"][:3], table["date"][4]]
    assert done.prices["source"].to_list() == ["tiingo"] * 3 + [curated.SUSPECT_PRICE]
    assert done.counts["rows_dropped_after_exit"] == 1
    assert done.counts["rows_flagged_after_exit"] == 1
    assert done.actions.is_empty()
    last = pl.DataFrame({"sid": [SID], "last_date": [table["date"][2]], "last_close": [52.0]})
    rows, notes = curated.terminal_rows(book, last)
    exits = CORPORATE_ACTION.conform(pl.DataFrame(rows, schema=CORPORATE_ACTION.schema()))
    row = exits.row(0, named=True)
    assert row["kind"] == kind and row["ex_date"] == ex_date and row["source"] == "sec:8-K"
    for name, value in expect.items():
        assert row[name] == value
    assert notes[0]["action_id"] == row["action_id"]
    # A security with no prices gets no exit row.
    assert curated.terminal_rows(book, last.filter(pl.col("sid") != SID)) == ([], [])


def test_an_exit_takes_effect_the_day_after_the_last_traded_day():
    # Closed on the fourth day; the vendor prints the last close twice more,
    # the second time with a few shares.
    table = prices([50.0, 51.0, 52.0, 52.5, 52.5, 52.5], volume=[9e5, 9e5, 9e5, 4e6, 0.0, 300.0])
    days = table["date"].to_list()
    assert curated.last_traded_day(table, days[3]) == days[3]
    assert curated.exit_day(table, days[3]) == (days[4], True)
    # Completed before the open of the day after the last trade: still agrees.
    assert curated.exit_day(table.head(4), days[4]) == (days[4], True)
    # The 8-K's "earliest event" date is not the completion date: two real
    # trading days later the shares still traded, and the dates disagree.
    assert curated.exit_day(table, days[1]) == (days[2], True)
    assert curated.exit_day(table.head(2), days[5]) == (days[2], False)
    assert curated.exit_day(table.filter(pl.col("volume") == 0), days[5]) == (None, False)


def test_flagged_distributions_are_settled_by_the_price_or_stay_flagged():
    flag = tiingo.SUSPECT_SOURCE
    # Confirmed: the close falls by about the amount.
    table = prices([60.0, 61.0, 31.0, 31.5])
    day = table["date"][2]
    done = curated.apply_security(
        SID, table, actions(action(day, "cash_dividend", cash=30.0, source=flag)), curation()
    )
    row = done.actions.row(0, named=True)
    assert row["kind"] == "return_of_capital" and row["source"] == curated.PRICE_CONFIRMED
    assert row["action_id"] == tiingo.action_id(SID, day, "return_of_capital")
    assert done.provenance[0]["action_id"] == row["action_id"]
    assert done.provenance[0]["verified"] is False
    assert moves.unexplained(done.prices, done.actions).is_empty()
    # Refuted: more than the whole price, and the price did not move.
    flat = prices([15.0, 15.1, 15.1, 15.2])
    done = curated.apply_security(
        SID, flat, actions(action(day, "cash_dividend", cash=500.0, source=flag)), curation()
    )
    assert done.actions.is_empty() and done.counts["distributions_refuted_by_price"] == 1
    # Neither: it stays flagged, and the day is reported as such.
    done = curated.apply_security(
        SID, flat, actions(action(day, "cash_dividend", cash=4.0, source=flag)), curation()
    )
    assert done.actions["source"].to_list() == [flag]
    assert done.counts["distributions_left_flagged"] == 1


def test_curated_resolutions_of_a_distribution():
    flag = tiingo.SUSPECT_SOURCE
    table = prices([8.0, 7.8, 10.6, 10.7])  # one for six, and 5.8 a share before the split
    day = table["date"][2]
    vendor = actions(
        action(day, "split", ratio=1 / 6),
        action(day, "cash_dividend", cash=5.8, source=flag),
    )
    base = {"ex_date": str(day), "kind": "cash_dividend"}
    restated = curated.apply_security(
        SID, table, vendor, curation(distributions=[{**base, "resolution": "per_pre_split"}])
    )
    paid = restated.actions.filter(pl.col("kind") != "split").row(0, named=True)
    assert paid["cash"] == pytest.approx(34.8)  # per share after the split
    assert paid["kind"] == "return_of_capital"  # and then confirmed by the price
    special = curated.apply_security(
        SID, table, vendor, curation(distributions=[{**base, "resolution": "special_dividend"}])
    )
    kept = special.actions.filter(pl.col("kind") == "cash_dividend").row(0, named=True)
    assert kept["source"] == curated.CONFIRMED_DISTRIBUTION and kept["cash"] == 5.8
    removed = curated.apply_security(
        SID, table, vendor, curation(distributions=[{**base, "resolution": "not_an_event"}])
    )
    assert removed.actions["kind"].to_list() == ["split"]
    assert removed.counts["distributions_removed"] == 1


def test_a_print_with_no_volume_that_reverses_is_flagged_and_a_traded_one_is_not():
    closes = [40.0, 40.5, 2.6, 40.2, 40.4, 80.0, 40.1, 40.0]
    quiet = prices(closes, volume=[900.0, 900.0, 0.0, 900.0, 900.0, 900.0, 900.0, 900.0])
    done = curated.apply_security(SID, quiet, actions(), curation())
    flagged = done.prices.filter(pl.col("source") == curated.SUSPECT_PRICE)["close"].to_list()
    assert flagged == [2.6]  # the spike to 80 traded: it is a real print
    assert done.counts["suspect_prices_bad_print"] == 1
    found = moves.unexplained(done.prices, done.actions)
    assert found.filter(pl.col("close").is_in([2.6, 40.2]))["cause"].to_list() == ["flagged"] * 2
    assert found.filter(pl.col("close") == 80.0)["cause"].to_list() == ["traded"]
    # A few shares printed far from the market are no better than none; the
    # same print on ordinary volume is left alone, whatever its size.
    thin = prices(closes, volume=[9e4, 9e4, 150.0, 9e4, 9e4, 9e4, 9e4, 9e4])
    done = curated.apply_security(SID, thin, actions(), curation())
    assert done.prices.filter(pl.col("source") == curated.SUSPECT_PRICE)["close"].to_list() == [2.6]
    at_the_line = prices(
        closes, volume=[9e4, 9e4, 9e4 * curated.THIN_VOLUME + 1, 9e4, 9e4, 9e4, 9e4, 9e4]
    )
    done = curated.apply_security(SID, at_the_line, actions(), curation())
    assert done.counts["suspect_prices_bad_print"] == 0
    # The rule must not fire on a jump that does not come back, on one that
    # comes back too late, or on a small one that does.
    for calm in (
        [40.0, 40.5, 2.6, 2.7, 2.6, 2.8, 2.7, 2.6],  # stays down: a real collapse
        [40.0, 40.5, 2.6, 2.7, 2.6, 2.8, 40.2, 40.0],  # back after four rows, not three
        [40.0, 40.5, 30.0, 40.2, 40.4, 40.0, 40.1, 40.0],  # inside the band
    ):
        done = curated.apply_security(SID, prices(calm, volume=0.0), actions(), curation())
        assert done.counts["suspect_prices_bad_print"] == 0, calm
    # A split that day explains the move: nothing is flagged.
    split_day = quiet["date"][2]
    done = curated.apply_security(
        SID, quiet, actions(action(split_day, "split", ratio=15.0)), curation()
    )
    assert done.counts["suspect_prices_bad_print"] == 0


def test_moves_are_sorted_by_the_first_cause_that_fits():
    table = prices([0.5, 0.2, 0.21, 0.22])
    assert moves.unexplained(table, actions())["cause"].to_list() == ["low priced"]
    gapped = pl.concat([prices([30.0, 30.5]), prices([12.0, 12.1], start="2015-06-01")])
    assert moves.unexplained(gapped, actions())["cause"].to_list() == ["after a gap"]
    ending = prices([30.0, 30.5, 12.0])
    exit_ = actions(action(ending["date"][2] + timedelta(days=1), "merger_cash", cash=12.0))
    assert moves.unexplained(ending, exit_)["cause"].to_list() == ["exit day"]
    counted = moves.by_cause(moves.unexplained(gapped, actions()))
    assert counted["after a gap"] == 1 and sum(counted.values()) == 1
    # An ordinary dividend and a two-for-one split explain their days.
    # A split and a cash amount on one day: the amount is per share after
    # the split. Read the other way round this day would look like a move.
    both = prices([60.0, 8.0, 8.1])  # 60 / 3 - 12; read before the split it would be 16
    same_day = actions(
        action(both["date"][1], "split", ratio=3.0),
        action(both["date"][1], "return_of_capital", cash=12.0),
    )
    assert moves.unexplained(both, same_day).is_empty()
    assert not moves.unexplained(prices([60.0, 16.0, 16.1]), same_day).is_empty()
    fine = prices([50.0, 24.9, 25.0])
    explained = actions(
        action(fine["date"][1], "split", ratio=2.0),
        action(fine["date"][1], "cash_dividend", cash=0.1),
    )
    assert moves.unexplained(fine, explained).is_empty()


def test_a_traded_move_is_named_by_a_filing_or_listed_as_unexplained():
    table = pl.concat(
        [
            prices([30.0, 12.0, 12.1]),
            prices([30.0, 12.0, 12.1]).with_columns(pl.lit(SID + 100).cast(pl.Int32).alias("sid")),
        ]
    )
    found = moves.unexplained(table, actions())
    assert found["cause"].to_list() == ["traded", "traded"]
    day = table["date"][1]
    filings = pl.DataFrame(
        {
            "cik": [SID // 100, SID // 100, (SID + 100) // 100],
            "form": ["8-K", "10-Q", "8-K"],
            "filed": [day + timedelta(days=1), day, day + timedelta(days=9)],
            "items": ["2.02,9.01", "", "8.01"],
            "accession": ["0000-15-000001", "0000-15-000002", "0000-15-000003"],
        }
    )
    named = moves.name_events(found, filings).sort("sid")
    assert named["cause"].to_list() == [moves.NAMED, moves.UNNAMED]
    assert named["event"].to_list() == [
        f"8-K {day + timedelta(days=1)} items 2.02,9.01 (0000-15-000001)",
        None,
    ]
    counted = moves.by_cause(named)
    assert counted[moves.NAMED] == 1 and counted[moves.UNNAMED] == 1 and counted["traded"] == 0
