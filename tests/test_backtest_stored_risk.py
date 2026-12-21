"""The stored risk model as a backtest's risk source.

The model here is small and built by the risk package's own code (its
simulator and its fit) in a temporary folder; the market's closes are the
simulator's returns compounded, so the forecasts are of this very market.
"""

from __future__ import annotations

import dataclasses
import json
import re
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from openharvest.backtest import panels
from openharvest.backtest.market import BacktestError
from openharvest.backtest.run import build_sources, execute, pin
from openharvest.backtest.spec import MarketSpec, RunConfig, RunSpec, StrategySpec
from openharvest.backtest.stored_risk import StoredRisk, content_hash, listing
from openharvest.data.paths import Layout
from openharvest.risk import pipeline
from openharvest.risk.fundamental import FundamentalParams
from openharvest.risk.simulate import SimSpec, simulate
from openharvest.risk.store import RiskStore
from openharvest.schemas import INDEX_MEMBERSHIP, PRICE_DAILY
from openharvest.study.grid import StudySpec
from openharvest.study.runner import run_study, status
from tests.backtest_fixtures import Hand, hand_market, run_hand

FAST = FundamentalParams(burn_in=60, spec_min_obs=30, spec_full_obs=90, chunk=50)
N, DAYS = 24, 220


@pytest.fixture(scope="module")
def model(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("stored")
    sim = simulate(SimSpec(n_stocks=N, n_days=DAYS, seed=11, n_sectors=3))
    folder = root / "risk" / "model"
    pipeline.fit_to_store(sim.panel, folder, FAST)
    stored = RiskStore(folder).dates()
    first = sim.panel.dates.index(stored[0])
    dates = sim.panel.dates[first:]
    close = 50.0 * np.cumprod(1.0 + np.nan_to_num(sim.panel.ret[first:]), axis=0)
    ids = [int(s) for s in sim.panel.sids]
    return {"root": root, "folder": folder, "dates": dates, "ids": ids, "close": close}


def market(model: dict[str, Any], rows: slice = slice(None)) -> Hand:
    closes = {
        sid: [float(x) for x in model["close"][rows, j]] for j, sid in enumerate(model["ids"])
    }
    even = {sid: 1.0 / N for sid in model["ids"]}
    return hand_market(model["dates"][rows], closes, weights={0: even})


def with_stored(hand: Hand, model: dict[str, Any], **options: Any) -> Any:
    risk = StoredRisk(model["folder"], hand.panel.dates, tuple(model["ids"]), **options)
    return dataclasses.replace(hand, risk=risk)  # type: ignore[arg-type]


def test_forecasts_are_served_on_the_markets_calendar_a_day_late(model: dict[str, Any]) -> None:
    hand = market(model)
    risk = with_stored(hand, model).risk
    # Rows are named by security id as text, in the market's order.
    third = risk.risk(3)
    assert third.symbols == hand.panel.symbols == tuple(str(s) for s in model["ids"])
    # The forecast for a day was made at the close of the day before...
    assert third.as_of == hand.panel.dates[2] and not risk.last_first_day
    # ...except on the first day, which has no day before: it gets its own
    # forecast, and says so.
    first = risk.risk(0)
    assert first.as_of == hand.panel.dates[0] and risk.last_first_day
    # With no lag every day gets its own.
    assert with_stored(hand, model, lag=0).risk.risk(3).as_of == hand.panel.dates[3]
    assert np.isfinite(third.exposures).all() and (third.specific_var > 0).all()


def test_a_backtest_runs_on_the_stored_model(model: dict[str, Any]) -> None:
    hand = with_stored(market(model), model)
    for strategy in ("tax_aware", "index_tracker"):
        result = run_hand(hand, strategy, decide="weekly", cost_rate="0.0005")
        daily = result.tables["daily"]
        decisions = daily.filter(pl.col("decision"))
        assert decisions["forecast_te"].null_count() == 0
        assert 0.0 < decisions["forecast_te"].mean() < 0.05
        assert daily.filter(~pl.col("decision"))["forecast_te"].null_count() == len(daily) - len(
            decisions
        )
        # One decision, the first day's, used a same-day forecast.
        assert result.counters["risk_first_day"] == 1
        assert result.counters["uncovered_names"] == 0
        assert result.counters["risk_rows_filled"] == 0
    # The forecasts are of this market: the tracker's realized tracking error
    # is of the size they say.
    excess = (daily["ret"] - daily["index_ret"]).to_numpy()[1:]
    realized = float(excess.std() * np.sqrt(252))
    assert realized < 3 * decisions["forecast_te"].mean() + 0.002


def test_a_security_the_model_does_not_hold_is_stood_in_for_and_counted(
    model: dict[str, Any],
) -> None:
    base = market(model)
    closes = {int(s): list(base.panel.close[:, j]) for j, s in enumerate(base.panel.symbols)}
    closes[9001] = [20.0] * len(base.panel.dates)  # a listing the model never saw
    weights = {sid: 1.0 / (N + 1) for sid in closes}
    hand = hand_market(list(base.panel.dates), closes, weights={0: weights})
    risk = StoredRisk(model["folder"], hand.panel.dates, tuple(sorted(closes)))
    result = run_hand(dataclasses.replace(hand, risk=risk), "tax_aware", decide="monthly")  # type: ignore[arg-type]
    assert result.counters["risk_rows_filled"] == result.counters["decisions"]
    # By cause: it has a price on every forecast day, so the model lacks it.
    assert result.counters["risk_rows_filled_while_priced"] == result.counters["decisions"]
    # A late listing, an early exit and a security with no prices at all are
    # stood in for too (the store is asked for every column), and told apart.
    n = len(base.panel.dates)
    more = dict(closes)
    del more[9001]
    more[9002] = [None] * 5 + [20.0] * (n - 5)  # lists on the sixth day
    more[9003] = [20.0] * (n - 5) + [None] * 5  # last price five days before the end
    more[9004] = [None] * n  # an acquirer the store has no prices for
    even = {sid: 1.0 / N for sid in closes if sid != 9001}
    hand = hand_market(list(base.panel.dates), more, weights={0: even})
    risk = StoredRisk(model["folder"], hand.panel.dates, tuple(sorted(more)))
    for lag in (0, 1):
        result = run_hand(
            dataclasses.replace(hand, risk=risk),  # type: ignore[arg-type]
            "index_tracker",
            decide="daily",
            fill_lag=lag,
        )
        got = {
            k.removeprefix("risk_rows_filled_"): v
            for k, v in result.counters.items()
            if k.startswith("risk_rows_filled_")
        }
        # Forecast day is the day before (the first day's is its own): 9002 has
        # no close on forecast days 0 to 4, so on decisions 0 to 5.
        days = result.counters["decisions"]
        assert got["never_priced"] == days and got["not_yet_priced"] == 6, (lag, got)
        assert got["after_last_price"] >= 1 and got["while_priced"] > 0
        assert sum(got.values()) == result.counters["risk_rows_filled"]
        if lag == 0:
            once = dict(result.counters)
    # Filling a day late counts each decision's names once, not again at the fill.
    for name in ("risk_rows_filled", "missing_price_names", "low_price_names"):
        assert result.counters[name] == once[name] and (once[name] > 0 or "risk" not in name), name
    # Told not to stand in, the source refuses, and the run stops with the day.
    strict = StoredRisk(model["folder"], hand.panel.dates, tuple(sorted(closes)), fill=False)
    with pytest.raises(BacktestError, match="the risk source has no forecast"):
        run_hand(dataclasses.replace(hand, risk=strict), "tax_aware", decide="monthly")  # type: ignore[arg-type]


def test_a_calendar_that_is_not_the_models_is_refused(model: dict[str, Any]) -> None:
    hand = market(model)
    days = list(hand.panel.dates)
    # A market day the model has no forecast for, inside its span.
    holiday = days[10].replace(day=days[10].day)  # the model's own day, removed from it below
    store_days = RiskStore(model["folder"]).dates()
    assert holiday in store_days
    odd = [*days[:10], *days[11:]]
    StoredRisk(model["folder"], tuple(odd), tuple(model["ids"]))  # a subset is fine
    from datetime import timedelta

    weekend = days[4] + timedelta(days=1)
    while weekend in days:
        weekend += timedelta(days=1)
    wrong = sorted([*days, weekend])
    with pytest.raises(BacktestError, match="its calendar is not the market's"):
        StoredRisk(model["folder"], tuple(wrong), tuple(model["ids"]))
    with pytest.raises(BacktestError, match="holds no risk forecasts"):
        StoredRisk(model["root"], tuple(days), tuple(model["ids"]))
    with pytest.raises(ValueError, match="lag must be 0 or 1"):
        StoredRisk(model["folder"], tuple(days), tuple(model["ids"]), lag=2)


def test_the_fingerprint_is_of_the_files_and_never_a_class_name(model: dict[str, Any]) -> None:
    hand = with_stored(market(model), model)
    print_ = hand.risk.fingerprint
    assert re.fullmatch(r"[0-9a-f]{16}", print_) and print_ == content_hash(model["folder"])
    sources = panels.Sources(hand.panel, hand.index, hand.risk, {})
    assert sources.inputs["risk"] == print_


# ---------------------------------------------------------- through the real adapter


def write_data(model: dict[str, Any], root: Path) -> MarketSpec:
    layout = Layout(root)
    version = layout.prices / "v-1"
    version.mkdir(parents=True)
    (layout.prices / "CURRENT").write_text("v-1", encoding="utf-8")
    rows = [
        {
            "sid": sid,
            "date": day,
            "source": "a",
            "open": None,
            "high": None,
            "low": None,
            "close": float(model["close"][t, j]),
            "volume": None,
        }
        for j, sid in enumerate(model["ids"])
        for t, day in enumerate(model["dates"])
    ]
    prices = PRICE_DAILY.conform(pl.DataFrame(rows, schema=PRICE_DAILY.schema()))
    for year, part in prices.group_by(pl.col("date").dt.year()):
        part.sort("sid", "date", "source").write_parquet(version / f"year={year[0]}.parquet")
    members = [
        {
            "index": "all",
            "effective": model["dates"][0],
            "sid": sid,
            "weight": 1.0 / N,
            "shares": 1.0,
        }
        for sid in model["ids"]
    ]
    membership = root / "membership.parquet"
    INDEX_MEMBERSHIP.conform(pl.DataFrame(members, schema=INDEX_MEMBERSHIP.schema())).write_parquet(
        membership
    )
    return MarketSpec(
        kind="real",
        path=str(root),
        options={"membership": str(membership), "risk_folder": str(model["folder"])},
    )


def test_a_real_market_with_a_stored_model_runs_and_is_pinned(
    model: dict[str, Any], tmp_path: Path
) -> None:
    spec = RunSpec(
        market=write_data(model, tmp_path / "data"),
        strategy=StrategySpec("tax_aware"),
        run=RunConfig(cost_rate=Fraction(5, 10000), decide="monthly"),
    )
    outcome = execute(spec, tmp_path / "runs")
    manifest = outcome.manifest
    assert manifest["inputs"]["risk"] == content_hash(model["folder"])
    assert manifest["spec"]["market"]["version"] == pin(spec).market.version
    assert manifest["counters"]["risk_first_day"] == 1
    assert execute(spec, tmp_path / "runs").state == "kept"

    # A study shares one prepared market among its runs for a real market too:
    # the store holds the arrays, and a description of the risk model that
    # each process opens for itself.
    study = StudySpec(
        "stored",
        spec,
        (
            {
                "strategy": [
                    {"name": "tax_aware", "params": {}},
                    {"name": "no_harvest", "params": {}},
                ]
            },
        ),
    )
    folder = tmp_path / "study"
    done = run_study(study, folder, workers=0, log=lambda line: None)
    assert done["complete"] and done["panels"] == {**done["panels"], "markets": 1, "built": 1}
    (store,) = (folder / "panels").iterdir()
    meta = json.loads((store / "meta.json").read_text(encoding="utf-8"))
    assert meta["risk"]["kind"] == "stored" and not (store / "exposures.npy").exists()
    found = panels.load(store)
    assert isinstance(found.risk, StoredRisk)
    assert found.inputs == build_sources(pin(spec).market).inputs
    assert status(folder)["counts"]["finished"] == 2


def test_a_model_changed_after_the_market_was_prepared_is_refused(
    model: dict[str, Any], tmp_path: Path
) -> None:
    import shutil

    folder = tmp_path / "model"
    shutil.copytree(model["folder"], folder)
    hand = market(model)
    risk = StoredRisk(folder, hand.panel.dates, tuple(model["ids"]))
    store = tmp_path / "store"
    panels.save(store, hand.panel, hand.index, risk)
    assert isinstance(panels.load(store).risk, StoredRisk)
    before = listing(folder)
    victim = max((p for p in folder.rglob("*.parquet")), key=lambda p: p.stat().st_size)
    raw = bytearray(victim.read_bytes())
    raw[len(raw) // 2] ^= 1
    victim.write_bytes(bytes(raw))
    assert content_hash(folder) != risk.fingerprint
    if listing(folder) == before:  # same size, and the clock did not tick
        import os

        os.utime(victim, ns=(victim.stat().st_atime_ns, victim.stat().st_mtime_ns + 10**9))
    with pytest.raises(BacktestError, match="have changed since this market was prepared"):
        panels.load(store)
