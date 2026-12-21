"""What the model does with inputs that are wrong, missing or changed.

Bad prints, stocks with a price but no market cap, stocks too small to shape
the regressions, a saved state that no longer matches its history, a refit
that fails half-way, and a forecast history that cannot be right.
"""

from __future__ import annotations

import dataclasses
import json
import shutil

import numpy as np
import polars as pl
import pytest

from openharvest import risk as risk_package
from openharvest.interfaces import RiskSource
from openharvest.risk import pipeline
from openharvest.risk.baselines import (
    FLOOR_FRAC,
    PCAModel,
    PCAParams,
    ShrinkageModel,
    ShrinkageParams,
)
from openharvest.risk.fundamental import (
    CARRIED_SHARES,
    NO_CAP,
    NORMAL,
    FundamentalParams,
    fit,
)
from openharvest.risk.simulate import SimSpec, simulate
from openharvest.risk.stats import TRADING_DAYS
from openharvest.risk.store import (
    SIDE_TABLES,
    RiskStore,
    StateMismatch,
    StoredRiskSource,
    load_state,
)

pytestmark = pytest.mark.filterwarnings("ignore:polars is running")
FAST = FundamentalParams(burn_in=60, spec_min_obs=30, spec_full_obs=90, chunk=50)


@pytest.fixture(scope="module")
def sim():
    return simulate(SimSpec(n_stocks=80, n_days=300, n_sectors=3, seed=9))


@pytest.fixture(scope="module")
def clean(sim):
    return fit(sim.panel, FAST)[0]


def worst(a: np.ndarray, b: np.ndarray) -> float:
    both = np.isfinite(a) & np.isfinite(b) & (b != 0)
    return float(np.abs(a[both] / b[both] - 1.0).max())


# --- returns -------------------------------------------------------------------------


def test_a_bad_print_is_held_out_counted_and_leaves_the_forecasts_alone(sim, clean):
    """A close of 0.02 between closes of 24: +119,850% then -99.9%, no split.

    Stated tolerance: against the fit of the clean panel, every factor
    variance and the cap-weighted forecast volatility stay within 1%, and
    every other stock's specific variance within 2%, on every later day.
    Without the screen the same print moves factor variances by orders of
    magnitude.
    """
    p = sim.panel
    ret = p.ret.copy()
    stock, day = 7, 200
    ret[day, stock], ret[day + 1, stock] = 1198.5, -0.9992
    dirty, _ = fit(p.with_arrays(ret=ret), FAST)
    assert dirty.counts()["returns_held"] == 2 and clean.counts()["returns_held"] == 0
    assert dirty.held[day, stock] and dirty.held[day + 1, stock] and dirty.held.sum() == 2
    assert np.isnan(dirty.residual[day, stock])
    k = len(clean.factors)
    diag = np.arange(k)
    assert worst(dirty.factor_cov[:, diag, diag], clean.factor_cov[:, diag, diag]) < 0.01
    assert worst(dirty.market_vol, clean.market_vol) < 0.01
    others = np.arange(p.n_stocks) != stock
    assert worst(dirty.specific_var[:, others], clean.specific_var[:, others]) < 0.02
    assert worst(dirty.specific_var[:, stock], clean.specific_var[:, stock]) < 0.10

    unscreened, _ = fit(p.with_arrays(ret=ret), dataclasses.replace(FAST, hold_return=1e9,
                                                                    clip_mads=1e9))  # fmt: skip
    assert worst(unscreened.market_vol, clean.market_vol) > 1.0  # what the screen prevents


def test_a_large_move_is_clipped_unless_too_large_and_kept_if_an_action_explains_it(sim, clean):
    p = sim.panel
    ret = p.ret.copy()
    ret[150, 3] = 0.60  # large, but inside the bound for holding: clipped
    ret[160, 4] = 1.50  # beyond it, but a corporate action falls on the day: clipped, kept
    ret[170, 5] = 0.01  # ordinary, but the data layer flags it: held out
    explained = np.zeros(ret.shape, dtype=bool)
    explained[160, 4] = True
    flagged = np.zeros(ret.shape, dtype=bool)
    flagged[170, 5] = True
    out, _ = fit(p.with_arrays(ret=ret, explained=explained, flagged=flagged), FAST)
    assert out.clipped[150, 3] and not out.held[150, 3]
    assert out.clipped[160, 4] and not out.held[160, 4]
    assert out.held[170, 5] and out.held.sum() == 1
    assert out.counts()["returns_clipped"] >= clean.counts()["returns_clipped"] + 2
    # The clipped return, not the raw one, is what the regression explained.
    used = out.exposures[149, 3] @ out.factor_ret[150] + out.residual[150, 3]
    day = ret[150][np.isfinite(ret[150])]
    med = np.median(day)
    bound = max(10 * 1.4826 * np.median(np.abs(day - med)), 0.10)
    assert used == pytest.approx(med + bound, rel=1e-12) and used < 0.60
    assert worst(out.market_vol, clean.market_vol) < 0.02


# --- fallback coverage and the estimation universe -----------------------------------


@pytest.fixture(scope="module")
def partial(sim):
    """Three stocks never have a cap, one gets it late, one lists late, one is
    on a carried share count."""
    p = sim.panel
    cap = p.cap.copy()
    never = np.array([3, 40, 55])
    cap[:, never] = np.nan
    cap[:150, 20] = np.nan
    ret = p.ret.copy()
    priced = np.isfinite(p.cap)
    priced[:120, 60] = False
    cap[:120, 60] = np.nan
    ret[:121, 60] = np.nan
    flag = np.zeros(cap.shape, dtype=np.uint8)
    flag[100:, 10] = 1
    panel = p.with_arrays(cap=cap, ret=ret, priced=priced, cap_flag=flag)
    return panel, never, fit(panel, FAST)


def test_stocks_without_a_cap_get_a_forecast_and_no_say_in_the_regression(sim, partial):
    panel, never, (out, state) = partial
    f = state.factors
    ready = np.isfinite(out.factor_cov[:, 0, 0])
    assert out.counts()["covered_without_forecast"] == 0
    assert np.isfinite(out.specific_var[ready][:, never]).all()
    assert (out.fallback[:, never] == NO_CAP).all() and not out.weighted[:, never].any()
    assert (out.fallback[:150, 20] == NO_CAP).all() and (out.fallback[150:, 20] == NORMAL).all()
    assert out.weighted[152:, 20].all()
    x = out.exposures[-1, never]
    sector = [f.index(f"sector_{int(s)}") for s in panel.sector[never]]
    assert (x[:, 0] == 1).all() and (x[np.arange(3), sector] == 1).all()
    for name in ("size", "value", "quality"):  # nothing a price can tell
        assert (out.exposures[:, never, f.index(name)] == 0).all()
    for name in ("beta", "momentum", "resvol"):  # scored on the scale the others set
        col = x[:, f.index(name)]
        assert np.isfinite(col).all() and (col != 0).all() and (np.abs(col) < 6).all()
    # Their specific return is measured against factor returns they had no part in.
    t = 250
    want = panel.ret[t, never] - out.exposures[t - 1, never] @ out.factor_ret[t]
    assert np.allclose(out.residual[t, never], want, atol=1e-14)

    # No part at all: the fit without them gives the same factor returns,
    # covariances and specific risk for everyone else.
    others = np.setdiff1d(np.arange(panel.n_stocks), never)
    ref, _ = fit(panel.columns(others), FAST)
    assert np.allclose(out.factor_ret, ref.factor_ret, rtol=1e-9, atol=1e-14, equal_nan=True)
    assert np.allclose(out.factor_cov, ref.factor_cov, rtol=1e-7, atol=1e-12, equal_nan=True)
    assert np.allclose(
        out.specific_var[:, others], ref.specific_var, rtol=1e-9, atol=0, equal_nan=True
    )


def test_a_stock_has_a_forecast_on_its_first_day_and_a_carried_count_is_marked(partial):
    panel, _, (out, _) = partial
    assert not out.member[119, 60] and out.member[120, 60]
    assert np.isfinite(out.specific_var[120, 60]) and out.exposures[120, 60, 0] == 1
    assert out.risk_at(120, np.array([60])).specific_var[0] > 0
    assert (out.fallback[100:, 10] == CARRIED_SHARES).all() and (out.fallback[:100, 10] == 0).all()
    assert out.weighted[101:, 10].all()  # a carried count keeps its regression weight


def test_only_the_estimation_universe_shapes_the_factor_returns(sim):
    p = sim.panel
    price = np.full(p.cap.shape, 50.0)
    price[100:, 5] = 0.40  # a penny stock from day 100
    cap = p.cap.copy()
    cap[:, 6] = cap[:, 6] * 1e-5  # far below 2% of the median cap
    panel = p.with_arrays(cap=cap, price=price)
    out, state = fit(panel, FAST)
    assert not out.weighted[102:, 5].any() and out.weighted[50:100, 5].all()
    # Judged the day before: the return of day 100 was earned by a stock still in it.
    assert out.weighted[100, 5] and not out.weighted[101, 5]
    assert not out.weighted[:, 6].any()
    ready = np.isfinite(out.factor_cov[:, 0, 0])
    assert np.isfinite(out.specific_var[ready][:, [5, 6]]).all()  # still forecast
    assert np.isfinite(out.residual[150, [5, 6]]).all()

    # The factor returns of one day, solved again with only the stocks that
    # had weight: root-cap weights, sector returns summing to zero by cap.
    t = 250
    in_it = out.weighted[t]
    x, y, c_prev = out.exposures[t - 1][in_it], panel.ret[t][in_it], cap[t - 1][in_it]
    w = np.sqrt(c_prev)
    j = len(state.sector_names)
    constraint = np.zeros(x.shape[1])
    constraint[1 : 1 + j] = c_prev @ x[:, 1 : 1 + j] / c_prev.sum()
    kkt = np.zeros((x.shape[1] + 1, x.shape[1] + 1))
    kkt[:-1, :-1] = (x * w[:, None]).T @ x
    kkt[:-1, -1] = kkt[-1, :-1] = constraint
    rhs = np.append((x * w[:, None]).T @ y, 0.0)
    assert np.allclose(np.linalg.solve(kkt, rhs)[:-1], out.factor_ret[t], atol=1e-12)
    assert in_it.sum() == sim.panel.n_stocks - 2
    off, _ = fit(panel, dataclasses.replace(FAST, est_min_price=0.0, est_min_cap_rel=0.0))
    assert off.weighted[102:, 5].all() and off.weighted[2:, 6].all()


# --- the store: side tables, stand-in rows -------------------------------------------


@pytest.fixture(scope="module")
def stored(partial, tmp_path_factory):
    panel, never, _ = partial
    ret = panel.ret.copy()
    ret[200, 7] = 1198.5
    flagged = np.zeros(ret.shape, dtype=bool)
    flagged[210, 8] = True
    panel = panel.with_arrays(ret=ret, flagged=flagged)
    folder = tmp_path_factory.mktemp("guards") / "fundamental"
    summary = pipeline.fit_to_store(panel, folder, FAST)
    return panel, never, folder, summary


def test_whether_a_stock_day_is_a_fallback_can_be_read_back(stored):
    panel, never, folder, summary = stored
    store = RiskStore(folder)
    day = panel.dates[250]
    kinds = store.fallback_kind(day)
    assert {int(panel.sids[i]) for i in never} == {s for s, k in kinds.items() if k == "no_cap"}
    assert kinds[int(panel.sids[10])] == "carried_shares" and len(kinds) == 4
    risk = store.load(day)  # fallback names are in the contract tables like any other
    assert all(str(int(panel.sids[i])) in risk.symbols for i in never)
    diag = store.side("diagnostics")
    assert diag.height == panel.n_days and diag.columns == list(SIDE_TABLES["diagnostics"])
    row = diag.filter(pl.col("date") == day).row(0, named=True)
    assert row["no_cap"] == 3 and row["carried_shares"] == 1 and row["covered"] == 80
    assert row["with_forecast"] == 80 and 0.05 < row["market_vol"] < 0.6
    assert row["regression_names"] == 77
    held = store.side("held_returns")
    assert held.select("date", "sid", "value").rows() == [
        (panel.dates[200], int(panel.sids[7]), 1198.5),
        (panel.dates[210], int(panel.sids[8]), pytest.approx(panel.ret[210, 8])),
    ]
    assert held["reason"].to_list() == [
        "large move with no corporate action on the day",
        "flagged by the data layer",
    ]
    assert summary["counts"]["returns_held"] == 2 and summary["counts"]["fallback_stock_days"] > 0
    assert diag["returns_held"].sum() == 2


def test_a_security_the_forecast_does_not_hold_gets_a_counted_stand_in(stored):
    panel, _, folder, _ = stored
    store = RiskStore(folder)
    late, known = int(panel.sids[60]), int(panel.sids[0])
    day = panel.dates[119]  # the day before stock 60 is first priced
    with pytest.raises(LookupError, match="no forecast"):
        store.load(day, [known, late])
    risk = store.load(day, [known, late, 999], fill=True)
    f = risk.factors
    sector = f"sector_{int(panel.sector[60])}"
    assert risk.exposures[1, f.index("market")] == 1 and risk.exposures[1, f.index(sector)] == 1
    assert np.count_nonzero(risk.exposures[1]) == 2 and np.count_nonzero(risk.exposures[2]) == 1
    whole = store.load(day)
    peers = [str(int(s)) in whole.symbols and panel.sector[i] == panel.sector[60]
             for i, s in enumerate(panel.sids)]  # fmt: skip
    names = [str(int(s)) for s, p in zip(panel.sids, peers, strict=True) if p]
    want = np.median([whole.specific_var[whole.symbols.index(n)] for n in names])
    assert risk.specific_var[1] == pytest.approx(want, rel=1e-12)
    assert risk.specific_var[2] == pytest.approx(np.median(whole.specific_var), rel=1e-12)
    assert [(d, s) for d, s, _ in store.filled] == [(day, late), (day, 999)]
    assert "sector" in store.filled[0][2] and "market only" in store.filled[1][2]
    assert np.array_equal(risk.exposures[0], whole.exposures[whole.symbols.index(str(known))])

    # Through the seam with the default lag of one day: a stock first priced
    # on day t has a row in risk(t).
    source: RiskSource = StoredRiskSource(RiskStore(folder), panel.dates, [known, late])
    first = source.risk(120)
    assert first.as_of == panel.dates[119] and first.symbols == (str(known), str(late))
    assert len(source.store.filled) == 1  # type: ignore[attr-defined]
    assert source.risk(121).specific_var[1] > 0 and len(source.store.filled) == 1  # type: ignore[attr-defined]
    strict = StoredRiskSource(RiskStore(folder), panel.dates, [known, late], fill=False)
    with pytest.raises(LookupError):
        strict.risk(120)


# --- continuing a saved state --------------------------------------------------------


@pytest.fixture(scope="module")
def saved(sim, tmp_path_factory):
    folder = tmp_path_factory.mktemp("saved") / "fundamental"
    pipeline.fit_to_store(sim.panel.rows(0, 280), folder, FAST, tables=False)
    return folder


@pytest.fixture
def state_folder(saved, tmp_path):
    folder = tmp_path / "fundamental"
    shutil.copytree(saved, folder)
    return folder


def refused(panel, folder, cause: str) -> None:
    before = (folder / "state.npz").read_bytes()
    with pytest.raises(StateMismatch, match=cause) as caught:
        pipeline.update_store(panel, folder, FAST)
    assert "refit" in str(caught.value)
    assert (folder / "state.npz").read_bytes() == before  # nothing was written


def test_an_update_from_a_tail_of_the_history_equals_the_full_fit(sim, state_folder, tmp_path):
    out = pipeline.update_store(sim.panel.rows(20, 300), state_folder, FAST)
    assert out["days_added"] == 20 and out["history_days_checked"] == 252
    full = tmp_path / "full"
    pipeline.fit_to_store(sim.panel, full, FAST, tables=False)
    one, two = load_state(full, FAST), load_state(state_folder, FAST)
    assert one.last_date == two.last_date == sim.panel.dates[-1]
    for key, value in one.arrays.items():
        assert np.allclose(two.arrays[key], value, rtol=1e-9, atol=1e-13, equal_nan=True), key


def test_a_security_that_turns_up_with_history_is_refused(sim, tmp_path):
    p = sim.panel
    keep = np.setdiff1d(np.arange(p.n_stocks), [4, 30, 31, 50, 77])
    folder = tmp_path / "fundamental"
    pipeline.fit_to_store(p.columns(keep).rows(0, 280), folder, FAST, tables=False)
    refused(p.rows(20, 300), folder, "new history: 5 securities")
    # A security whose data starts after the state's last day is welcome.
    cap, ret = p.cap.copy(), p.ret.copy()
    drop = [4, 30, 31, 50, 77]
    cap[:281, drop], ret[:282, drop] = np.nan, np.nan
    out = pipeline.update_store(p.with_arrays(cap=cap, ret=ret).rows(20, 300), folder, FAST)
    assert out["days_added"] == 20 and out["securities"] == p.n_stocks


def test_revised_history_is_refused(sim, state_folder):
    p = sim.panel
    ret = p.ret.copy()
    ret[270, 9] += 0.01
    refused(p.with_arrays(ret=ret).rows(20, 300), state_folder, "history revised: 1 returns")
    cap = p.cap.copy()
    cap[100:, 9] *= 2.0  # a share count restated
    refused(p.with_arrays(cap=cap).rows(20, 300), state_folder, "history revised: .* market caps")
    # The company's value alone (a sibling class's count restated): the weights
    # and the returns are as they were, the size style is not.
    company = p.cap.copy()
    company[160:280, 9] *= 2.0  # the last 120 days the state has seen
    refused(
        p.with_arrays(size_cap=company).rows(20, 300),
        state_folder,
        "history revised: 120 company values .*first: security",
    )
    # The same values the state was fitted on are not a revision.
    assert (
        pipeline.update_store(
            p.with_arrays(size_cap=p.cap.copy()).rows(20, 300), state_folder, FAST
        )["days_added"]
        == 20
    )


def test_a_gap_or_a_different_calendar_is_refused(sim, state_folder):
    p = sim.panel
    refused(p.rows(285, 300), state_folder, "calendar gap")  # starts five days late
    refused(p.rows(280, 300), state_folder, "calendar gap")  # starts the day after
    rows = np.r_[20:250, 251:300]  # a past trading day has vanished

    def take(a):
        return None if a is None else a[rows]

    thinned = dataclasses.replace(
        p, dates=[p.dates[i] for i in rows], ret=p.ret[rows], cap=p.cap[rows],
        raw={k: v[rows] for k, v in p.raw.items()},
    )  # fmt: skip
    refused(thinned, state_folder, "calendar differs")


def test_a_sector_change_is_refused(sim, state_folder):
    p = sim.panel
    sector = p.sector.copy()
    sector[12] = (sector[12] + 1) % 3
    refused(p.with_arrays(sector=sector).rows(20, 300), state_folder, "sector changed for 1")


def test_a_damaged_state_asks_for_a_refit(sim, state_folder):
    path = state_folder / "state.npz"
    whole = path.read_bytes()
    with np.load(path, allow_pickle=False) as held:
        arrays = {k: held[k] for k in held.files}

    path.write_bytes(whole[: len(whole) // 2])  # cut short
    with pytest.raises(StateMismatch, match="damaged or incomplete.*refit"):
        load_state(state_folder, FAST)
    path.write_bytes(b"not a state file")
    with pytest.raises(StateMismatch, match="damaged or incomplete.*refit"):
        pipeline.update_store(sim.panel.rows(20, 300), state_folder, FAST)
    np.savez(path, **{k: v for k, v in arrays.items() if k != "ring"})  # an array is gone
    with pytest.raises(StateMismatch, match="ring.*refit"):
        load_state(state_folder, FAST)
    np.savez(path, **{**arrays, "sp_s": arrays["sp_s"][:-1]})  # an array has the wrong shape
    with pytest.raises(StateMismatch, match="sp_s.*refit"):
        load_state(state_folder, FAST)
    np.savez(path, **{k: v for k, v in arrays.items() if k != "__meta__"})
    with pytest.raises(StateMismatch, match="damaged or incomplete.*refit"):
        load_state(state_folder, FAST)
    header = json.loads(str(arrays["__meta__"]))
    header["version"] = 1
    np.savez(path, **{**arrays, "__meta__": np.array(json.dumps(header))})
    with pytest.raises(StateMismatch, match="version 1.*refit"):
        load_state(state_folder, FAST)


def test_a_refit_that_fails_leaves_the_old_model_readable(sim, tmp_path, monkeypatch):
    p = sim.panel.rows(0, 110).columns(np.arange(40))
    folder = tmp_path / "fundamental"
    pipeline.fit_to_store(p.rows(0, 90), folder, FAST)
    day = p.dates[89]
    before = RiskStore(folder).load(day)

    def rejects(stage):
        raise pipeline.ImplausibleForecast("no good")

    with pytest.raises(pipeline.ImplausibleForecast):
        pipeline.fit_to_store(p, folder, FAST, check=rejects)
    real = pipeline._run_to_store

    def dies_late(state, panel, stage, model, **kw):
        real(state, panel, stage, model, **kw)
        raise OSError("disk full")

    monkeypatch.setattr(pipeline, "_run_to_store", dies_late)
    with pytest.raises(OSError, match="disk full"):
        pipeline.fit_to_store(p, folder, FAST)
    monkeypatch.undo()
    after = RiskStore(folder)
    assert np.array_equal(after.load(day).exposures, before.exposures)
    assert after.dates()[-1] == day and load_state(folder, FAST).last_date == day
    assert sorted(x.name for x in tmp_path.iterdir()) == ["fundamental"]  # no debris
    pipeline.fit_to_store(p, folder, FAST)  # and a good refit replaces it whole
    assert RiskStore(folder).dates()[-1] == p.dates[-1]
    assert sorted(x.name for x in tmp_path.iterdir()) == ["fundamental"]


# --- the forecast history ------------------------------------------------------------


def test_an_implausible_level_or_jump_anywhere_in_the_history_fails_loudly(stored):
    panel, _, folder, _ = stored
    summary = pipeline.check_forecast_history(folder)
    assert summary["days"] == 240 and 0.05 < summary["min"] <= summary["max"] < 0.6
    assert summary["largest_one_day_change"] < pipeline.VOL_JUMP
    with pytest.raises(pipeline.ImplausibleForecast, match="240 outside"):
        pipeline.check_forecast_history(folder, high=0.01)
    with pytest.raises(pipeline.ImplausibleForecast, match="moving more than x1.0001 in a day"):
        pipeline.check_forecast_history(folder, jump=1.0001)
    # An update answers for the days it added only.
    assert pipeline.check_forecast_history(folder, high=0.01, since=panel.dates[-1])["days"] == 240
    with pytest.raises(pipeline.ImplausibleForecast, match="1 outside"):
        pipeline.check_forecast_history(folder, high=0.01, since=panel.dates[-2])

    # A history with one bad day in the middle is caught, not only a bad end.
    month = sorted((folder / "diagnostics").glob("year=*/month=*.parquet"))[5]
    table = pl.read_parquet(month)
    bad_day = table["date"][3]
    spoiled = table.with_columns(
        pl.when(pl.col("date") == bad_day)
        .then(2.5)
        .otherwise(pl.col("market_vol"))
        .alias("market_vol")
    )
    spoiled.write_parquet(month)
    try:
        with pytest.raises(pipeline.ImplausibleForecast, match=str(bad_day)):
            pipeline.check_forecast_history(folder)
    finally:
        table.write_parquet(month)


# --- baselines and threads -----------------------------------------------------------


def test_a_stock_that_never_moves_gets_a_floor_in_both_baselines(sim):
    p = sim.panel
    ret = p.ret.copy()
    ret[:, 11] = 0.0
    panel = p.with_arrays(ret=ret)
    lw = ShrinkageModel(panel, ShrinkageParams(window=120))
    risk = lw.risk_at(299)
    assert np.isfinite(risk.exposures).all() and np.isfinite(risk.specific_var).all()
    window = ret[180:300]
    own = ((window - window.mean(axis=0)) ** 2).mean(axis=0)
    floor = FLOOR_FRAC * np.median(own[own > 0]) * TRADING_DAYS
    one = np.zeros(p.n_stocks)
    one[11] = 1.0
    assert risk.variance(one) == pytest.approx(floor, rel=1e-10) and lw.floored == 1
    pca = PCAModel(panel, PCAParams(n_factors=4, window=120))
    got = pca.risk_at(299)
    assert got.specific_var[11] == pytest.approx(floor, rel=1e-10) and pca.floored >= 1
    assert (got.specific_var > 0).all()
    # In annual units: an equal-weighted portfolio's forecast is its sample variance.
    equal = np.full(p.n_stocks, 1.0 / p.n_stocks)
    sample = float((ret[-120:] @ equal).var()) * TRADING_DAYS
    assert got.variance(equal) == pytest.approx(sample, rel=0.15)
    assert risk.variance(equal) == pytest.approx(sample, rel=0.15)


def test_the_thread_cap_is_explicit_and_reported(sim, tmp_path):
    assert risk_package.configure_threads(2) is False  # polars is already loaded here
    size = pl.thread_pool_size()
    assert pipeline.polars_threads_in_use(None) == size
    if size > 1:
        with pytest.warns(RuntimeWarning, match=f"polars is running {size} threads"):
            assert pipeline.polars_threads_in_use(size - 1) == size
    out = pipeline.fit_to_store(
        sim.panel.rows(0, 90), tmp_path / "m", FAST, tables=False, polars_threads=None
    )
    assert out["polars_threads"] == size
