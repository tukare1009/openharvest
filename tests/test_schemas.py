"""Every table contract accepts good data and rejects each kind of bad data."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl
import pytest

from openharvest import schemas
from openharvest.schemas import (
    PRICE_DAILY,
    SECURITY,
    TABLES,
    TICKER_HISTORY,
    ContractError,
    check_ticker_ranges,
)

DOC = Path(__file__).parent.parent / "docs" / "contracts.md"


def prices() -> pl.DataFrame:
    return PRICE_DAILY.conform(
        pl.DataFrame(
            {
                "sid": [2, 1, 1],
                "date": [date(2020, 1, 2), date(2020, 1, 3), date(2020, 1, 2)],
                "source": ["a", "a", "a"],
                "open": [None, 10.0, 9.5],
                "high": [None, 10.5, 10.0],
                "low": [None, 9.9, 9.4],
                "close": [50.0, 10.2, 10.0],
                "volume": [None, 1e6, 2e6],
            }
        )
    )


def test_conform_casts_sorts_and_validates():
    df = prices()
    assert df.schema == PRICE_DAILY.schema()
    assert df["sid"].to_list() == [1, 1, 2]
    assert df["date"].to_list()[:2] == [date(2020, 1, 2), date(2020, 1, 3)]
    assert PRICE_DAILY.validate(df) is df


@pytest.mark.parametrize("table", TABLES, ids=lambda t: t.name)
def test_every_table_is_well_formed(table):
    names = [c.name for c in table.columns]
    assert len(names) == len(set(names))
    assert set(table.key) <= set(names) and set(table.sort) <= set(names)
    assert all(c.doc for c in table.columns) and table.doc
    table.validate(table.empty())


def test_table_names_are_unique():
    assert len({t.name for t in TABLES}) == len(TABLES)


def test_rejects_duplicate_key():
    df = prices()
    with pytest.raises(ContractError, match="duplicate key"):
        PRICE_DAILY.validate(pl.concat([df, df.head(1)]).sort(PRICE_DAILY.key))


def test_rejects_unsorted():
    with pytest.raises(ContractError, match="not sorted"):
        PRICE_DAILY.validate(prices().reverse())


def test_rejects_null_in_required_column():
    df = prices().with_columns(pl.lit(None, dtype=pl.Float64).alias("close"))
    with pytest.raises(ContractError, match="close"):
        PRICE_DAILY.validate(df)


def test_rejects_non_finite_number():
    df = prices().with_columns(pl.lit(float("inf")).alias("close"))
    with pytest.raises(ContractError, match="non-finite"):
        PRICE_DAILY.validate(df)


def test_rejects_wrong_type_and_missing_column():
    with pytest.raises(ContractError, match="wrong types"):
        PRICE_DAILY.validate(prices().with_columns(pl.col("sid").cast(pl.Int64)))
    with pytest.raises(ContractError, match="columns"):
        PRICE_DAILY.validate(prices().drop("volume"))
    with pytest.raises(ContractError, match="missing columns"):
        PRICE_DAILY.conform(prices().drop("volume"))


def test_rejects_value_outside_allowed_set():
    row = {
        "sid": [1],
        "cik": [320193],
        "share_class": [None],
        "name": ["Example Co"],
        "security_type": ["common"],
        "sic": [3571],
        "exchange": ["NASDAQ"],
        "listed": [date(1980, 12, 12)],
        "delisted": [None],
        "delist_reason": [None],
    }
    SECURITY.conform(pl.DataFrame(row, schema_overrides=SECURITY.schema()))
    bad = pl.DataFrame(row | {"security_type": ["stonk"]}, schema_overrides=SECURITY.schema())
    with pytest.raises(ContractError, match="stonk"):
        SECURITY.conform(bad)


def tickers(rows) -> pl.DataFrame:
    return TICKER_HISTORY.conform(
        pl.DataFrame(rows, schema=["ticker", "start", "end", "sid"], orient="row")
    )


def test_reused_ticker_is_fine_when_ranges_do_not_overlap():
    df = tickers(
        [
            ("EMC", date(1986, 4, 4), date(2016, 9, 6), 1),
            ("EMC", date(2023, 5, 1), None, 2),
        ]
    )
    assert check_ticker_ranges(df) is df


@pytest.mark.parametrize("first_end", [date(2023, 5, 1), date(2024, 1, 1), None])
def test_overlapping_ticker_ranges_are_rejected(first_end):
    df = tickers(
        [
            ("EMC", date(1986, 4, 4), first_end, 1),
            ("EMC", date(2023, 5, 1), None, 2),
        ]
    )
    with pytest.raises(ContractError, match="overlapping"):
        check_ticker_ranges(df)


def test_contracts_doc_is_generated_from_the_code():
    assert DOC.read_text(encoding="utf-8") == schemas.to_markdown()
