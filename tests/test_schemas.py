"""Every table contract accepts good data and rejects each kind of bad data."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from openharvest import schemas
from openharvest.schemas import TABLES, ContractError, Table

DOC = Path(__file__).parent.parent / "docs" / "contracts.md"
BY_NAME = {t.name: t for t in TABLES}
D1, D2, D3 = date(2020, 1, 2), date(2020, 1, 3), date(2020, 1, 6)
T1 = datetime(2020, 2, 3, 21, 30, tzinfo=UTC)  # 16:30 in New York, after the close
T2 = datetime(2020, 2, 4, 12, 0, tzinfo=UTC)

# Two valid rows for every table, already in contract order.
GOOD: dict[str, list[dict[str, Any]]] = {
    "security": [
        dict(sid=1, cik=10, share_class=None, name="Alpha", security_type="common", sic=3571,
             exchange="NASDAQ", listed=D1, delisted=None, delist_reason=None),
        dict(sid=2, cik=11, share_class="A", name="Beta", security_type="common", sic=None,
             exchange=None, listed=D1, delisted=D3, delist_reason="acquired"),
    ],
    "ticker_history": [
        dict(ticker="EMC", start=date(1986, 4, 4), end=date(2016, 9, 6), sid=1,
             link="provisional"),
        dict(ticker="EMC", start=date(2023, 5, 1), end=None, sid=2, link="snapshot"),
    ],
    "price_daily": [
        dict(sid=1, date=D1, source="a", open=9.5, high=10.0, low=9.4, close=10.0, volume=2e6),
        dict(sid=1, date=D2, source="a", open=None, high=None, low=None, close=10.2, volume=None),
    ],
    "corporate_action": [
        dict(action_id=7, sid=1, ex_date=D1, pay_date=D3, kind="cash_dividend", ratio=None,
             cash=0.25, other_sid=None, basis_fraction=None, other_price=None, source="a"),
        dict(action_id=3, sid=1, ex_date=D2, pay_date=None, kind="spin_off", ratio=0.5,
             cash=None, other_sid=2, basis_fraction=0.2, other_price=None, source="a"),
    ],
    "fundamental_pit": [
        dict(sid=1, concept="Revenues", period_start=date(2019, 1, 1),
             period_end=date(2019, 9, 30), accepted=T1, accession="0001-19-000001",
             available=date(2020, 2, 4), value=9e9, unit="USD", form="10-Q",
             accepted_estimated=False),
        dict(sid=1, concept="Revenues", period_start=date(2019, 7, 1),
             period_end=date(2019, 9, 30), accepted=T1, accession="0001-19-000001",
             available=date(2020, 2, 4), value=3e9, unit="USD", form="10-Q",
             accepted_estimated=False),
    ],
    "share_count": [
        dict(sid=1, class_id="A", listed=True, role="economic",
             period_end=date(2019, 9, 30), accepted=T1,
             accession="0001-19-000001", available=date(2020, 2, 4), value=3e8, shares=3e8,
             basis_date=date(2020, 2, 4), source="fsds", flag="accepted", factor=None,
             final_flag=None, final_from=None, reason="first count"),
        dict(sid=1, class_id="B", listed=False, role="no_economic_interest",
             period_end=date(2019, 9, 30), accepted=T1,
             accession="0001-19-000001", available=date(2020, 2, 4), value=5e4, shares=5e7,
             basis_date=date(2020, 2, 4), source="fsds", flag="unit_corrected", factor=1e3,
             final_flag=None, final_from=None, reason="filed in thousands"),
    ],
    "action_provenance": [
        dict(action_id=11, form="8-K", accession="0001-19-000002",
             url="https://www.sec.gov/Archives/edgar/data/1/000119000002/0001-19-000002.txt",
             note="Each share was converted into the right to receive $10.00 in cash.",
             verified=True),
        dict(action_id=12, form=None, accession=None, url=None,
             note="Last close used; no filing read.", verified=False),
    ],
    "index_membership": [
        dict(index="top500", effective=D1, sid=1, weight=0.6, shares=1e9),
        dict(index="top500", effective=D1, sid=2, weight=0.4, shares=2e9),
    ],
    "exposure": [
        dict(model="m", date=D1, sid=1, factor="size", value=-0.3),
        dict(model="m", date=D1, sid=1, factor="value", value=1.2),
    ],
    "factor_return": [
        dict(model="m", date=D1, factor="size", horizon_days=5, value=-0.01),
        dict(model="m", date=D1, factor="value", horizon_days=5, value=0.02),
    ],
    "factor_cov": [
        dict(model="m", date=D1, factor_i="size", factor_j="size", value=0.04),
        dict(model="m", date=D1, factor_i="size", factor_j="value", value=-0.01),
        dict(model="m", date=D1, factor_i="value", factor_j="size", value=-0.01),
        dict(model="m", date=D1, factor_i="value", factor_j="value", value=0.09),
    ],
    "specific_risk": [
        dict(model="m", date=D1, sid=1, variance=0.05),
        dict(model="m", date=D1, sid=2, variance=0.0),
    ],
    "run": [
        dict(run_id="r1", kind="backtest", started=T1, finished=T2, status="done",
             git_sha="abc", params="{}", inputs_hash="h", warnings=0, fallbacks=2),
        dict(run_id="r2", kind="backtest", started=T1, finished=None, status="running",
             git_sha="abc", params="{}", inputs_hash="h", warnings=0, fallbacks=0),
    ],
    "trade": [
        dict(run_id="r1", trade_id=0, date=D1, sid=1, lot_id=None, shares=10.0, price=5.0,
             cost=0.01),
        dict(run_id="r1", trade_id=1, date=D2, sid=1, lot_id=4, shares=-3.0, price=4.0, cost=0.0),
    ],
    "lot_snapshot": [
        dict(run_id="r1", date=D2, lot_id=4, sid=1, origin=4, shares=7.0, basis=35.0,
             acquired=D1, holding_start=D1, wash_adj=0.0, is_replacement=False, wash_eligible=True),
        dict(run_id="r1", date=D2, lot_id=5, sid=1, origin=5, shares=1.0, basis=6.0,
             acquired=D2, holding_start=D1, wash_adj=1.0, is_replacement=True, wash_eligible=True),
    ],
    "realization": [
        dict(run_id="r1", realization_id=1, sid=1, lot_id=4, origin=4, kind="sale", sold=D2,
             shares=3.0,
             proceeds=12.0, basis=15.0, acquired=D1, holding_start=D1, long_term=False,
             wash_shares=1.0, disallowed=1.0, final=False),
        dict(run_id="r1", realization_id=2, sid=1, lot_id=4, origin=4, kind="merger_boot", sold=D3,
             shares=1.0,
             proceeds=9.0, basis=5.0, acquired=D1, holding_start=D1, long_term=False,
             wash_shares=0.0, disallowed=0.0, final=True),
    ],
    "dividend_income": [
        dict(run_id="r1", income_id=0, sid=1, date=D1, shares=10.0, amount=2.5),
        dict(run_id="r1", income_id=1, sid=2, date=D1, shares=4.0, amount=0.0),
    ],
}  # fmt: skip


def frame(table: Table, rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=table.schema(), orient="row")


def good(name: str, **change: Any) -> pl.DataFrame:
    """The valid rows of a table, with ``change`` applied to the first row."""
    rows = [dict(r) for r in GOOD[name]]
    rows[0] |= change
    return frame(BY_NAME[name], rows)


@pytest.mark.parametrize("table", TABLES, ids=lambda t: t.name)
def test_every_table_is_well_formed_and_accepts_its_example(table):
    names = [c.name for c in table.columns]
    assert len(names) == len(set(names))
    assert set(table.key) <= set(names) and set(table.sort) <= set(names)
    assert all(c.doc for c in table.columns) and table.doc
    nullable = {c.name for c in table.columns if c.nullable}
    assert not nullable & (set(table.key) | set(table.order)), "key and sort columns are never null"
    table.validate(table.empty())
    df = table.conform(frame(table, GOOD[table.name]))
    assert table.validate(df) is df and len(df) == len(GOOD[table.name])
    assert table.conform(df.reverse()).equals(df)


def test_realization_kinds_match_the_ledger():
    from openharvest.lots import Kind

    assert set(schemas.REALIZATION_KINDS) == {k.value for k in Kind}
    assert {"worthless", "delisting", "merger_cash", "return_of_capital"} <= set(
        schemas.ACTION_KINDS
    )


def test_table_names_are_unique_and_all_have_examples():
    assert len(BY_NAME) == len(TABLES) and set(GOOD) == set(BY_NAME)


# Each entry: table, a change to the first good row, and the error it must raise.
BAD = [
    ("security", dict(delisted=date(2019, 1, 1)), "delisted is not before listed"),
    ("security", dict(delist_reason="bankrupt"), "delist_reason"),
    ("security", dict(security_type="stonk"), "stonk"),
    ("security", dict(sid=-1), "below its bound"),
    ("security", dict(delisted=D3, delist_reason="vanished"), "vanished"),
    ("ticker_history", dict(end=date(1980, 1, 1)), "end is not before start"),
    ("ticker_history", dict(ticker="emc"), "upper case"),
    ("ticker_history", dict(end=date(2023, 5, 1)), "two securities"),
    ("ticker_history", dict(end=None), "two securities"),
    ("ticker_history", dict(link="guessed"), "ticker_history.link"),
    ("price_daily", dict(close=-3.0, high=None, low=None), "below its bound"),
    ("price_daily", dict(close=0.0, high=None, low=None), "below its bound"),
    ("price_daily", dict(high=1.0, low=9.0), "high is not below low"),
    ("price_daily", dict(close=11.0), "close is not above high"),
    ("price_daily", dict(close=9.0), "close is not below low"),
    ("price_daily", dict(volume=-1.0), "below its bound"),
    ("price_daily", dict(close=float("inf"), high=None), "non-finite"),
    ("price_daily", dict(close=float("nan")), "non-finite"),
    ("price_daily", dict(close=None), "nulls"),
    ("price_daily", dict(sid=None), "nulls"),
    ("corporate_action", dict(cash=None), "has a cash amount"),
    ("corporate_action", dict(kind="split"), "has a ratio"),
    ("corporate_action", dict(kind="delisting", cash=None), "has a cash amount"),
    ("corporate_action", dict(other_price=0.0), "below its bound"),
    ("realization", dict(kind="gift"), "gift"),
    ("dividend_income", dict(shares=0.0), "below its bound"),
    ("dividend_income", dict(amount=-1.0), "below its bound"),
    ("corporate_action", dict(kind="merger_stock", ratio=1.0), "names the security received"),
    ("corporate_action", dict(ratio=0.0), "below its bound"),
    ("corporate_action", dict(basis_fraction=1.5), "at most one"),
    ("fundamental_pit", dict(period_start=date(2019, 10, 1)), "period_start is not after"),
    ("fundamental_pit", dict(available=date(2019, 9, 30)), "not public before"),
    ("fundamental_pit", dict(available=date(2020, 2, 2)), "acceptance day"),
    ("share_count", dict(available=date(2019, 9, 30)), "not public before its period ends"),
    ("share_count", dict(basis_date=date(2020, 3, 1)), "basis_date is not after"),
    ("share_count", dict(final_flag="rejected"), "set together"),
    ("share_count", dict(final_flag="rejected", final_from=date(2020, 1, 2)), "not settled before"),
    ("share_count", dict(factor=1e3), "a unit correction"),
    ("share_count", dict(flag="maybe"), "maybe"),
    ("share_count", dict(role="half"), "half"),
    ("share_count", dict(shares=0.0), "below its bound"),
    ("action_provenance", dict(note=None), "note"),
    ("action_provenance", dict(action_id=12), "action_provenance"),
    ("index_membership", dict(weight=0.7), "sum to one"),
    ("index_membership", dict(weight=-1.0), "below its bound"),
    ("index_membership", dict(shares=0.0), "below its bound"),
    ("factor_return", dict(horizon_days=0), "below its bound"),
    ("factor_cov", dict(value=-0.04), "variance is not negative"),
    ("specific_risk", dict(variance=-0.5), "below its bound"),
    ("run", dict(finished=datetime(2020, 1, 1, tzinfo=UTC)), "finished is not before"),
    ("run", dict(status="running"), "running exactly while"),
    ("run", dict(finished=None), "running exactly while"),
    ("run", dict(warnings=-1), "below its bound"),
    ("trade", dict(lot_id=3), "a buy has no lot"),
    ("trade", dict(shares=-10.0), "a buy has no lot"),
    ("trade", dict(shares=0.0), "not zero"),
    ("trade", dict(price=0.0), "below its bound"),
    ("trade", dict(cost=-0.5), "below its bound"),
    ("lot_snapshot", dict(shares=0.0), "below its bound"),
    ("lot_snapshot", dict(acquired=D3), "acquired is not after"),
    ("lot_snapshot", dict(holding_start=D2), "holding_start is not after"),
    ("realization", dict(wash_shares=4.0), "at most shares"),
    ("realization", dict(disallowed=3.5), "only a loss"),
    ("realization", dict(acquired=D3), "acquired is not after sold"),
]


@pytest.mark.parametrize(("name", "change", "message"), BAD, ids=lambda v: str(v)[:40])
def test_bad_rows_are_rejected(name, change, message):
    with pytest.raises(ContractError, match=message):
        BY_NAME[name].validate(good(name, **change))


def test_covariance_needs_both_triangles_and_symmetry():
    table = BY_NAME["factor_cov"]
    rows = GOOD["factor_cov"]
    with pytest.raises(ContractError, match="both triangles"):
        table.validate(frame(table, rows[:2] + rows[3:]))
    lopsided = [dict(r) for r in rows]
    lopsided[2]["value"] = -0.02
    with pytest.raises(ContractError, match="both triangles"):
        table.validate(frame(table, lopsided))


def test_rejects_duplicate_key_and_unsorted_rows():
    table = BY_NAME["price_daily"]
    df = good("price_daily")
    with pytest.raises(ContractError, match="duplicate key"):
        table.validate(pl.concat([df.head(1), df]))
    with pytest.raises(ContractError, match="not sorted"):
        table.validate(df.reverse())
    # A table sorted by something other than its key still has a unique key.
    actions = BY_NAME["corporate_action"]
    twice = [dict(r) | {"action_id": 5} for r in GOOD["corporate_action"]]
    with pytest.raises(ContractError, match="duplicate key"):
        actions.validate(frame(actions, twice))


def test_order_check_handles_several_key_columns():
    table = BY_NAME["exposure"]
    rows = [
        dict(model="m", date=d, sid=s, factor=f, value=0.0)
        for d in (D1, D2)
        for s in (1, 2)
        for f in ("a", "b")
    ]
    df = frame(table, rows)
    table.validate(df)
    for i in range(len(rows) - 1):
        swapped = rows[:i] + [rows[i + 1], rows[i]] + rows[i + 2 :]
        with pytest.raises(ContractError, match="not sorted"):
            table.validate(frame(table, swapped))


def test_rejects_wrong_type_and_missing_column():
    table = BY_NAME["price_daily"]
    with pytest.raises(ContractError, match="wrong types"):
        table.validate(good("price_daily").with_columns(pl.col("sid").cast(pl.Int64)))
    with pytest.raises(ContractError, match="columns"):
        table.validate(good("price_daily").drop("volume"))
    with pytest.raises(ContractError, match="missing columns"):
        table.conform(good("price_daily").drop("volume"))


def test_conform_casts_only_when_nothing_is_lost():
    table = BY_NAME["price_daily"]
    df = good("price_daily")
    widened = df.with_columns(pl.col("sid").cast(pl.Int64))
    assert table.conform(widened).equals(df)
    as_float = df.with_columns(pl.col("sid").cast(pl.Float64))
    assert table.conform(as_float).equals(df)  # 1.0 is a whole number
    with pytest.raises(ContractError, match="would change values"):
        table.conform(as_float.with_columns(pl.col("sid") + 0.7))
    with pytest.raises(ContractError, match="cannot cast|would change"):
        table.conform(df.with_columns(pl.lit(2**40).alias("sid")))
    with pytest.raises(ContractError, match="cannot cast"):
        table.conform(df.with_columns(pl.lit("x").alias("close")))


def test_conform_refuses_a_timestamp_with_no_time_zone():
    table = BY_NAME["run"]
    df = good("run")
    naive = df.with_columns(pl.col("started").dt.replace_time_zone(None))
    with pytest.raises(ContractError, match="time zone"):
        table.conform(naive)
    eastern = df.with_columns(pl.col("started").dt.convert_time_zone("America/New_York"))
    assert table.conform(eastern).equals(df)  # same instants, relabelled


def test_contracts_doc_is_generated_from_the_code():
    assert DOC.read_text(encoding="utf-8") == schemas.to_markdown()
