"""The real-store adapter, on a store invented in a temporary folder.

The fixture follows the layout the data pipeline writes (a ``CURRENT``
pointer, one price file per year, the corporate actions beside them); every
number in it is made up.
"""

from __future__ import annotations

import dataclasses
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from openharvest.backtest.market import BacktestError
from openharvest.backtest.real import SURVIVOR_BIASED, load_market, sources, with_acquirers
from openharvest.backtest.real import data_version as spec_version
from openharvest.backtest.run import execute
from openharvest.backtest.spec import MarketSpec, RunConfig, RunSpec, StrategySpec
from openharvest.data.paths import Layout
from openharvest.schemas import CORPORATE_ACTION, INDEX_MEMBERSHIP, PRICE_DAILY
from tests.backtest_fixtures import action, weekdays

DAYS = [*weekdays("2023-12-27", 3), *weekdays("2024-01-02", 5)]  # across a year end
CLOSES = {
    101: [50, 51, 52, 26, 26.5, 27, 27, 28],  # splits 2 for 1 on the fourth day
    102: [20, 20, 20, 20, 21, 21, 22, 22],  # pays 0.50 on the fifth day
    103: [10, 10, 11, 11, 11, None, None, None],  # last price on the fifth day
}


def write_store(root: Path) -> Layout:
    layout = Layout(root)
    version = layout.prices / "v-1"
    version.mkdir(parents=True)
    (layout.prices / "CURRENT").write_text("v-1", encoding="utf-8")
    rows = [
        {
            "sid": sid,
            "date": day,
            "source": source,
            "open": None,
            "high": None,
            "low": None,
            "close": float(close),
            "volume": None,
        }
        for sid, closes in CLOSES.items()
        for day, close in zip(DAYS, closes, strict=True)
        if close is not None
        # A second vendor has every row of 101 too, a cent higher.
        for source, close in ([("a", close), ("b", close + 0.01)] if sid == 101 else [("a", close)])
    ]
    prices = PRICE_DAILY.conform(pl.DataFrame(rows, schema=PRICE_DAILY.schema()))
    for year, part in prices.group_by(pl.col("date").dt.year()):
        part.sort("sid", "date", "source").write_parquet(version / f"year={year[0]}.parquet")
    actions = [
        action(1, 101, DAYS[3], "split", ratio=2.0),
        action(2, 102, DAYS[4], "cash_dividend", cash=0.5),
        action(3, 103, DAYS[5], "delisting", cash=11.0, source="derived:last_close"),
        action(4, 102, DAYS[6], "cash_dividend", cash=9.0, source="tiingo:suspect_distribution"),
        action(5, 999, DAYS[2], "cash_dividend", cash=1.0),  # a security outside the panel
    ]
    CORPORATE_ACTION.conform(pl.DataFrame(actions, schema=CORPORATE_ACTION.schema())).write_parquet(
        version / "corporate_action.parquet"
    )
    return layout


def test_the_store_becomes_a_panel_with_its_actions(tmp_path: Path) -> None:
    panel, counts = load_market(write_store(tmp_path), source="a")
    assert panel.dates == tuple(DAYS) and panel.symbols == ("101", "102", "103")
    assert counts == {"price_rows": 21, "duplicate_source_rows": 0}
    assert panel.close[3].tolist() == [26.0, 20.0, 11.0]
    assert np.isnan(panel.close[5:, 2]).all()
    # The split is not a loss, the dividend is return, the delisting pays out.
    assert panel.total_return[3, 0] == pytest.approx(0.0)
    assert panel.total_return[4, 1] == pytest.approx(1.5 / 20)
    assert panel.price_return[4, 1] == pytest.approx(1.0 / 20)
    assert panel.total_return[5, 2] == pytest.approx(0.0)
    # The suspect distribution is not paid. The price rose that day, so the
    # day is neutralised: holders are restated by 21/22 and the return is zero.
    assert panel.total_return[6, 1] == 0.0
    assert [(a.do, a.ratio) for a in panel.actions(6)] == [("neutralise", pytest.approx(21 / 22))]
    assert panel.reports["suspect"][0]["sid"] == 102
    assert panel.stats.actions == 4 and panel.stats.outside_universe == 1

    # Without a source named, the first in name order is used and the rest counted.
    _, counts = load_market(write_store(tmp_path / "again"))
    assert counts == {"price_rows": 21, "duplicate_source_rows": 8}
    part, _ = load_market(write_store(tmp_path / "part"), sids=[102], start=DAYS[3], end=DAYS[5])
    assert part.dates == tuple(DAYS[3:6]) and part.symbols == ("102",)
    with pytest.raises(BacktestError, match="no rows"):
        load_market(write_store(tmp_path / "none"), start=date(2030, 1, 1))


def test_a_backtest_runs_from_the_store(tmp_path: Path) -> None:
    write_store(tmp_path / "data")
    membership = tmp_path / "membership.parquet"
    INDEX_MEMBERSHIP.conform(
        pl.DataFrame(
            [
                {"index": "toy", "effective": DAYS[0], "sid": sid, "weight": w, "shares": 1.0}
                for sid, w in ((101, 0.5), (102, 0.3), (103, 0.2))
            ],
            schema=INDEX_MEMBERSHIP.schema(),
        )
    ).write_parquet(membership)
    risk = tmp_path / "risk.npz"
    np.savez(
        risk,
        symbols=np.array(["101", "102", "103"]),
        factors=np.array(["market"]),
        exposures=np.ones((3, 1)),
        factor_cov=np.array([[0.04]]),
        specific_var=np.array([0.05, 0.06, 0.07]),
    )
    market = MarketSpec(
        kind="real",
        path=str(tmp_path / "data"),
        options={"membership": str(membership), "risk": str(risk), "source": "a"},
    )
    spec = RunSpec(
        market=market, strategy=StrategySpec("no_harvest"), run=RunConfig(decide="daily")
    )
    outcome = execute(spec, tmp_path / "runs")

    assert outcome.manifest["sources"]["kind"] == "real"
    assert outcome.manifest["sources"]["prices"]["price_rows"] == 21
    assert outcome.manifest["seed"] is None
    counters = outcome.manifest["counters"]
    assert counters["actions_applied"] == 4
    assert counters["suspect_distributions_neutralised"] == 1
    assert [f["sid"] for f in outcome.manifest["flagged"]] == [102]
    assert outcome.manifest["sources"]["version"] == spec_version(market)
    assert outcome.result is not None
    kinds = outcome.result.tables["realization"]["kind"].to_list()
    assert set(kinds) == {"delisting"}
    # Without the stand-in files the adapter says what is missing.
    bare = RunSpec(market=MarketSpec(kind="real", path=str(tmp_path / "data")))
    with pytest.raises(BacktestError, match="needs an index_membership file"):
        execute(bare, tmp_path / "runs")


# A second store for what the data layer writes since 2026-12-20.
MORE = {
    104: [40, 40, 40, 400, 41, 41, 41, 42],  # the fourth close is marked suspect
    105: [30, 30, 30, 30, 30, None, None, None],  # merges into 106, outside the index
    106: [60, 60, 60, 60, 60, 60, 60, 63],
    107: [20, 20, 20, 20, 25, None, None, None],  # merges into 108, which has no prices
    109: [50, 50, 50, 50, 50, 40, 40, 40],  # a price factor of 1.25 on the sixth day
}


def write_more(root: Path) -> Layout:
    layout = Layout(root)
    version = layout.prices / "v-1"
    version.mkdir(parents=True)
    (layout.prices / "CURRENT").write_text("v-1", encoding="utf-8")
    rows = [
        {
            "sid": sid, "date": day, "open": None, "high": None, "low": None,
            "source": "tiingo:suspect_price" if (sid, at) == (104, 3) else "tiingo",
            "close": float(close), "volume": None,
        }
        for sid, closes in MORE.items()
        for at, (day, close) in enumerate(zip(DAYS, closes, strict=True))
        if close is not None
    ]  # fmt: skip
    # A second, suspect row for a day that has a good one, from a source whose
    # name sorts first: the good row is the one used.
    rows.append(
        {
            "sid": 104, "date": DAYS[6], "open": None, "high": None, "low": None,
            "source": "aaa:suspect_price", "close": 999.0, "volume": None,
        }
    )  # fmt: skip
    prices = PRICE_DAILY.conform(pl.DataFrame(rows, schema=PRICE_DAILY.schema()))
    for year, part in prices.group_by(pl.col("date").dt.year()):
        part.sort("sid", "date", "source").write_parquet(version / f"year={year[0]}.parquet")
    actions = [
        action(1, 105, DAYS[5], "merger_stock", ratio=0.5, other_sid=106, source="sec:8-K"),
        action(2, 107, DAYS[5], "merger_stock", ratio=1.0, other_sid=108, source="sec:8-K"),
        action(3, 109, DAYS[5], "split", ratio=1.25, source="tiingo:adjustment_factor"),
    ]
    CORPORATE_ACTION.conform(pl.DataFrame(actions, schema=CORPORATE_ACTION.schema())).write_parquet(
        version / "corporate_action.parquet"
    )
    return layout


def test_the_adapter_applies_the_data_layers_marks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    layout = write_more(tmp_path / "data")
    members = [104, 105, 107, 109]
    assert with_acquirers(layout, members) == [104, 105, 106, 107, 108, 109]
    membership = tmp_path / "membership.parquet"
    INDEX_MEMBERSHIP.conform(
        pl.DataFrame(
            [
                {"index": "toy", "effective": DAYS[0], "sid": sid, "weight": 0.25, "shares": 1.0}
                for sid in members
            ],
            schema=INDEX_MEMBERSHIP.schema(),
        )
    ).write_parquet(membership)
    risk = tmp_path / "risk.npz"
    names = [str(s) for s in (104, 105, 106, 107, 108, 109)]
    np.savez(
        risk,
        symbols=np.array(names),
        factors=np.array(["market"]),
        exposures=np.ones((6, 1)),
        factor_cov=np.array([[0.04]]),
        specific_var=np.full(6, 0.05),
    )
    market = MarketSpec(
        kind="real",
        path=str(tmp_path / "data"),
        options={"membership": str(membership), "risk": str(risk)},
    )
    panel = sources(market).market
    assert panel.symbols == tuple(names)  # the acquirers ride along, priced or not
    col = {s: i for i, s in enumerate(names)}
    # The suspect close: no mark, no return to it or from it against it.
    assert np.isnan(panel.close[3, col["104"]]) and panel.suspect(3) == (col["104"],)
    assert panel.total_return[3, col["104"]] == 0.0
    assert panel.total_return[4, col["104"]] == pytest.approx(41 / 40 - 1)
    assert panel.close[6, col["104"]] == 41.0 and panel.suspect(6) == ()
    assert sources(market).info["prices"]["duplicate_source_rows"] == 1
    # Half a share of 106 at 60 for a share at 30; 107 is cashed out at its last close.
    assert panel.total_return[5, col["105"]] == pytest.approx(0.0)
    assert panel.total_return[5, col["107"]] == pytest.approx(0.0)
    # The factor: 50 x (1 - 1/1.25) = 10 left, the close is 40, nothing lost.
    assert panel.total_return[5, col["109"]] == pytest.approx(0.0)
    assert panel.price_return[5, col["109"]] == pytest.approx(-0.2)
    stats = panel.stats
    assert (stats.suspect_prices, stats.mergers_cashed_out, stats.factors_as_capital) == (1, 1, 1)
    assert stats.inconsistent == 0 and stats.other_missing == 0

    spec = RunSpec(
        market=market, strategy=StrategySpec("no_harvest"), run=RunConfig(decide="daily")
    )
    manifest = execute(spec, tmp_path / "runs").manifest
    counters = manifest["counters"]
    assert counters["suspect_price_days"] == 1 and counters["mergers_cashed_out"] == 1
    assert counters["factors_as_capital"] == 1
    assert manifest["suspect_prices"] == [
        {"date": DAYS[3].isoformat(), "sid": 104, "held": True, "index_member": True}
    ]
    (cashed,) = manifest["mergers_cashed_out"]
    assert (cashed["sid"], cashed["other_sid"]) == (107, 108) and cashed["value"] > 0
    assert manifest["sources"]["panel"]["suspect_prices"] == 1
    assert manifest["sources"]["reports"]["mergers_cashed_out"][0]["why"].startswith("the acquirer")
    assert manifest["sources"]["securities_outside_the_index"] == 2
    assert manifest["spec"]["run"]["min_open_price"] == 1.0
    assert manifest["factors_restated"] == []
    # A real market says what it is good for, in the manifest and on the screen.
    assert manifest["evidence_caveat"] == SURVIVOR_BIASED
    assert (
        SURVIVOR_BIASED.startswith("survivor-biased") and "no performance claim" in SURVIVOR_BIASED
    )
    assert sources(market).info["evidence_caveat"] == SURVIVOR_BIASED
    whole = dataclasses.replace(market, options={**market.options, "store_complete": True})
    assert sources(whole).info["evidence_caveat"] is None
    almost = dataclasses.replace(market, options={**market.options, "store_complete": "yes"})
    assert sources(almost).info["evidence_caveat"] == SURVIVOR_BIASED

    from openharvest.backtest.__main__ import _report

    _report(manifest)
    assert capsys.readouterr().out.startswith(f"NOT A RESULT. {SURVIVOR_BIASED}.")


def test_a_stored_risk_model_is_found_where_the_risk_package_writes_it(tmp_path: Path) -> None:
    from openharvest.backtest.real import _risk_folder
    from openharvest.risk.store import model_dir

    market = MarketSpec(kind="real", path=str(tmp_path), options={"risk_model": "fundamental"})
    assert _risk_folder(market) == model_dir(tmp_path, "fundamental")
    assert _risk_folder(market) == tmp_path / "risk" / "fundamental"
