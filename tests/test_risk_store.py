"""Stored tables, saved state, the loader and the commands."""

from __future__ import annotations

import dataclasses
import json
import shutil
from datetime import date

import numpy as np
import polars as pl
import pytest

from openharvest.interfaces import RiskSource
from openharvest.risk import pipeline
from openharvest.risk.__main__ import main
from openharvest.risk.baselines import PCAModel, PCAParams, ShrinkageModel, ShrinkageParams
from openharvest.risk.fundamental import FundamentalParams, fit
from openharvest.risk.simulate import SimSpec, simulate
from openharvest.risk.store import (
    RiskStore,
    StateMismatch,
    StoredRiskSource,
    load_risk,
    load_state,
    model_dir,
)
from openharvest.schemas import EXPOSURE, FACTOR_COV, FACTOR_RETURN, SPECIFIC_RISK
from tests.risk_fixtures import write_tables

pytestmark = pytest.mark.filterwarnings("ignore:polars is running")
FAST = FundamentalParams(burn_in=60, spec_min_obs=30, spec_full_obs=90, chunk=50)
TABLES = {"exposure": EXPOSURE, "factor_return": FACTOR_RETURN, "factor_cov": FACTOR_COV,
          "specific_risk": SPECIFIC_RISK}  # fmt: skip


def read_table(folder, name: str) -> pl.DataFrame:
    files = sorted((folder / name).glob("year=*/month=*.parquet"))
    return pl.concat([pl.read_parquet(f) for f in files])


@pytest.fixture(scope="module")
def sim():
    return simulate(SimSpec(n_stocks=60, n_days=260, n_sectors=3, seed=8, exit_frac=0.2,
                            missing_raw=0.1))  # fmt: skip


@pytest.fixture(scope="module")
def stored(sim, tmp_path_factory):
    folder = model_dir(tmp_path_factory.mktemp("risk_store"), "fundamental")
    summary = pipeline.fit_to_store(sim.panel, folder, FAST)
    return folder, summary


def test_stored_tables_meet_the_contracts(stored):
    folder, summary = stored
    for name, contract in TABLES.items():
        table = read_table(folder, name)
        contract.validate(table)  # types, keys, order, ranges
        assert table.height == summary["rows_written"][name] > 0
        assert table["model"].unique().to_list() == ["fundamental"]
    assert not list(folder.rglob("*.tmp"))


def test_the_loader_returns_what_the_fit_computed(sim, stored):
    folder, _ = stored
    out, _ = fit(sim.panel, FAST)
    store = RiskStore(folder)
    days = store.dates()
    assert days[0] == sim.panel.dates[FAST.burn_in] and days[-1] == sim.panel.dates[-1]
    for t in (FAST.burn_in, 150, 259):
        want = out.risk_at(t)
        got = store.load(sim.panel.dates[t])
        assert got.symbols == want.symbols and got.factors == want.factors
        assert np.array_equal(got.exposures, want.exposures)
        assert np.array_equal(got.factor_cov, want.factor_cov)
        assert np.array_equal(got.specific_var, want.specific_var)
    # A subset, in the caller's order.
    pick = [int(s) for s in want.symbols][::-7]
    sub = store.load(sim.panel.dates[259], pick)
    idx = np.array([want.symbols.index(str(s)) for s in pick])
    assert np.array_equal(sub.exposures, want.exposures[idx])
    assert np.array_equal(sub.specific_var, want.specific_var[idx])
    assert (
        load_risk(folder.parent.parent, "fundamental", sim.panel.dates[259], pick).symbols
        == sub.symbols
    )
    with pytest.raises(LookupError):
        store.load(sim.panel.dates[10])
    gone = int(np.flatnonzero(~sim.alive[-1])[0])
    with pytest.raises(LookupError, match="no forecast"):
        store.load(sim.panel.dates[259], [int(sim.panel.sids[gone])])


@pytest.mark.slow
def test_updating_day_by_day_writes_the_same_tables_as_one_fit(sim, stored, tmp_path):
    full, _ = stored
    p = sim.panel
    folder = tmp_path / "fundamental"
    pipeline.fit_to_store(p.rows(0, 200), folder, FAST)
    added = pipeline.update_store(p.rows(150, 232), folder, FAST)  # overlap is ignored
    assert added["days_added"] == 32
    assert len({(d.year, d.month) for d in p.dates[232:246]}) == 2
    for t in range(232, 246):  # then one day at a time, across a month end
        assert pipeline.update_store(p.rows(t - 5, t + 1), folder, FAST)["days_added"] == 1
    assert pipeline.update_store(p, folder, FAST)["days_added"] == 14
    assert pipeline.update_store(p, folder, FAST)["days_added"] == 0
    for name in TABLES:
        a, b = read_table(full, name), read_table(folder, name)
        keys = [c for c in a.columns if a[c].dtype != pl.Float64]
        assert a.select(keys).equals(b.select(keys)), name
        values = [c for c in a.columns if a[c].dtype == pl.Float64]
        for c in values:
            assert np.allclose(a[c].to_numpy(), b[c].to_numpy(), rtol=1e-9, atol=1e-13), (name, c)
        TABLES[name].validate(b)
    one, two = load_state(full, FAST), load_state(folder, FAST)
    assert one.last_date == two.last_date == p.dates[-1] and one.n_days == two.n_days == 260
    for key, value in one.arrays.items():
        assert np.allclose(two.arrays[key], value, rtol=1e-9, atol=1e-13, equal_nan=True), key


def test_a_saved_state_refuses_other_parameters_or_another_version(stored, tmp_path):
    folder, _ = stored
    with pytest.raises(StateMismatch, match="parameters"):
        load_state(folder, dataclasses.replace(FAST, vol_half_life=40))
    assert load_state(folder, dataclasses.replace(FAST, chunk=3)).params.chunk in (3, 50)
    with pytest.raises(FileNotFoundError):
        load_state(tmp_path / "nothing", FAST)
    copy = tmp_path / "copy"
    shutil.copytree(folder, copy)
    with np.load(copy / "state.npz", allow_pickle=False) as held:
        arrays = {k: held[k] for k in held.files}
    header = json.loads(str(arrays["__meta__"]))
    header["version"] = 0
    arrays["__meta__"] = np.array(json.dumps(header))
    np.savez(copy / "state.npz", **arrays)
    with pytest.raises(StateMismatch, match="version"):
        load_state(copy, FAST)


def test_baselines_are_stored_in_the_same_tables_and_load_back(sim, tmp_path):
    p = sim.panel
    for model in (PCAModel(p, PCAParams(n_factors=4, window=120)),
                  ShrinkageModel(p, ShrinkageParams(window=120))):  # fmt: skip
        folder = tmp_path / model.name
        out = pipeline.baseline_to_store(model, folder, [20, 200, 259])
        assert out["days"] == 2 and out["skipped"] == 1
        for name in ("exposure", "factor_cov", "specific_risk"):
            TABLES[name].validate(read_table(folder, name))
        got, want = RiskStore(folder).load(p.dates[259]), model.risk_at(259)
        assert got.symbols == want.symbols
        w = np.full(got.n_stocks, 1 / got.n_stocks)
        assert got.variance(w) == pytest.approx(want.variance(w), rel=1e-10)
        tilt = np.linspace(-1, 1, got.n_stocks) / got.n_stocks
        assert got.variance(tilt) == pytest.approx(want.variance(tilt), rel=1e-10)


def test_the_stored_source_serves_the_seam_one_day_behind(sim, stored):
    folder, _ = stored
    p = sim.panel
    sids = [int(s) for s in p.sids[sim.alive[-1]]]
    source: RiskSource = StoredRiskSource(RiskStore(folder), p.dates, sids)
    risk = source.risk(200)
    assert risk.as_of == p.dates[199] and risk.symbols == tuple(str(s) for s in sids)
    assert StoredRiskSource(RiskStore(folder), p.dates, sids, lag=0).risk(200).as_of == p.dates[200]
    with pytest.raises(LookupError):
        source.risk(0)


@pytest.mark.slow
def test_fit_and_update_commands_on_stored_tables(tmp_path, monkeypatch, capsys):
    """The real-data commands end to end on invented tables: fit to a day,
    update to the end, and the result equals one full fit. Then a state that
    cannot be continued: the update stops, and with ``--refit-on-mismatch``
    refits into a new folder and swaps it in."""
    layout = write_tables(tmp_path / "data", n_stocks=30, n_days=520)
    monkeypatch.setenv("OPENHARVEST_DATA", str(layout.root))
    days = sorted(pl.read_parquet(layout.prices / "v-test" / "year=2016.parquet")["date"].unique())
    cut: date = days[150]
    days_all = sorted(
        pl.concat(
            [pl.read_parquet(f).select("date") for f in (layout.prices / "v-test").glob("year=*")]
        )["date"].unique()
    )
    assert main(["fit", "--start", "2015-01-02", "--end", cut.isoformat()]) == 0
    assert main(["update"]) == 0
    printed = capsys.readouterr().out
    assert "days_added" in printed
    folder = model_dir(layout.root, "fundamental")
    assert (folder / "state.npz").exists() and json.loads(
        (folder / "meta.json").read_text(encoding="utf-8")
    )["model"] == "fundamental"
    other = tmp_path / "full"
    pipeline.real_fit(layout, start=date(2015, 1, 2), folder=other)
    for name in TABLES:
        a, b = read_table(other, name), read_table(folder, name)
        assert a.height == b.height, name
        keys = [c for c in a.columns if a[c].dtype != pl.Float64]
        assert a.select(keys).equals(b.select(keys)), name
        col = "variance" if name == "specific_risk" else "value"
        assert np.allclose(a[col].to_numpy(), b[col].to_numpy(), rtol=1e-8, atol=1e-12), name

    # The lists for the data stream.
    reports = layout.root / "risk" / "reports"
    excluded = pl.read_csv(reports / "excluded_returns.csv")
    assert excluded.columns == ["date", "sid", "value", "reason"] and excluded.height >= 1
    assert "flagged by the data layer" in excluded["reason"].to_list()
    assert not (reports / "share_counts_not_accepted.csv").exists()
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    assert meta["first_date"] == "2015-01-02" and meta["last_date"] == days_all[-1].isoformat()

    # A state that cannot be continued.
    assert main(["fit", "--start", "2015-01-02", "--end", cut.isoformat()]) == 0
    state_file = folder / "state.npz"
    state_file.write_bytes(state_file.read_bytes()[:1000])
    with pytest.raises(StateMismatch, match="damaged or incomplete"):
        main(["update"])
    assert RiskStore(folder).dates()[-1] == cut  # the old tables are still there
    capsys.readouterr()
    assert main(["update", "--refit-on-mismatch"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert "damaged or incomplete" in printed["refit"] and printed["days"] == 520
    for name in TABLES:
        a, b = read_table(other, name), read_table(folder, name)
        col = "variance" if name == "specific_risk" else "value"
        assert a.height == b.height and np.allclose(
            a[col].to_numpy(), b[col].to_numpy(), rtol=1e-8, atol=1e-12
        ), name
    assert load_state(folder).last_date == days_all[-1]
    assert not folder.with_name("fundamental.new").exists()
    assert not folder.with_name("fundamental.old").exists()
