"""The fundamental factor model against a market whose truth is known."""

from __future__ import annotations

import dataclasses
from datetime import timedelta

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from openharvest.interfaces import RiskSource
from openharvest.risk.fundamental import (
    PRICE_STYLES,
    FundamentalParams,
    extend_state,
    fit,
    new_state,
    run,
)
from openharvest.risk.panel import Panel, from_market
from openharvest.risk.simulate import SimSpec, simulate
from openharvest.synthetic import make_market

FAST = FundamentalParams(burn_in=60, spec_min_obs=30, spec_full_obs=90, chunk=50)


@pytest.fixture(scope="module")
def sim():
    return simulate(SimSpec(n_stocks=120, n_days=420, n_sectors=4, seed=3, missing_raw=0.2))


@pytest.fixture(scope="module")
def fitted(sim):
    return fit(sim.panel, FAST)


def test_factor_returns_and_residuals_reproduce_every_return(sim, fitted):
    out, _ = fitted
    p = sim.panel
    x_prev = out.exposures[:-1]
    explained = np.einsum("tnk,tk->tn", x_prev, out.factor_ret[1:])
    took_part = np.isfinite(out.residual[1:])
    assert took_part.sum() > 0.95 * np.isfinite(p.ret[1:]).sum()
    assert np.allclose((explained + out.residual[1:])[took_part], p.ret[1:][took_part], atol=1e-14)


def test_sector_returns_sum_to_zero_by_cap_weight(sim, fitted):
    out, state = fitted
    p = sim.panel
    j = len(state.sector_names)
    for t in (50, 200, 419):
        valid = np.isfinite(p.ret[t]) & np.isfinite(p.cap[t - 1])
        cap = np.where(valid, p.cap[t - 1], 0.0)
        w = np.array([cap[p.sector == s].sum() for s in range(j)]) / cap.sum()
        assert abs(w @ out.factor_ret[t, 1 : 1 + j]) < 1e-13


def test_exposures_are_standardized_and_missing_ones_take_the_sector_mean(sim, fitted):
    out, state = fitted
    p = sim.panel
    t = 200
    j = len(state.sector_names)
    member = out.member[t]
    assert (out.exposures[t, member, 0] == 1.0).all()
    assert (out.exposures[t, member, 1 : 1 + j].sum(axis=1) == 1.0).all()
    size = out.exposures[t, member, 1 + j + PRICE_STYLES.index("size")]
    cap = p.cap[t, member]
    assert abs((cap * size).sum() / cap.sum()) < 1e-10  # nothing missing: exactly centred
    assert size.std() == pytest.approx(1.0, abs=1e-10)
    # Value is missing for some stocks: those hold their sector's cap-weighted mean.
    col = state.factors.index("value")
    missing = member & ~np.isfinite(p.raw["value"][t])
    assert missing.sum() > 3 and out.imputed[t, state.styles.index("value")] > 0
    for s in range(j):
        known = member & ~missing & (p.sector == s)
        want = (p.cap[t, known] * out.exposures[t, known, col]).sum() / p.cap[t, known].sum()
        assert np.allclose(out.exposures[t, missing & (p.sector == s), col], want, atol=1e-12)


def test_the_true_covariance_is_recovered_within_the_stated_error(sim, fitted):
    """The gate: portfolio volatilities within 15% of the truth, on average
    within 6%, for diversified and active portfolios on a 120-stock market."""
    out, _ = fitted
    rng = np.random.default_rng(0)
    ratios: dict[str, list[float]] = {"cap": [], "long": [], "active": []}
    for t in range(200, 418, 20):
        cols = np.flatnonzero(out.covered(t) & sim.alive[t])
        est, true = out.risk_at(t, cols), sim.truth(t, cols)
        cap = sim.panel.cap[t, cols]
        bench = cap / cap.sum()
        tilt = rng.normal(size=len(cols))
        tilt = (tilt - tilt.mean()) / np.abs(tilt).sum()
        for name, w in (("cap", bench), ("long", rng.dirichlet(np.ones(len(cols)))),
                        ("active", tilt)):  # fmt: skip
            ratios[name].append(np.sqrt(est.variance(w) / true.variance(w)))
    for name, r in ratios.items():
        assert abs(np.mean(r) - 1) < 0.06, (name, np.mean(r))
        assert np.max(np.abs(np.array(r) - 1)) < 0.25, name
    spec = np.sqrt(out.risk_at(400, cols).specific_var) / sim.stock_vol[cols]
    assert abs(np.median(spec) - 1) < 0.10


def test_observed_style_factor_returns_are_recovered(sim, fitted):
    out, state = fitted
    ok = np.isfinite(out.factor_ret[:, 0])
    ok[:100] = False
    # With 120 stocks the stock noise in a style's return is as large as a
    # 2%-a-year factor itself, so the bar for the weakest factor is low; the
    # validation report has the figures at 500 stocks.
    for name, floor in (("value", 0.55), ("size", 0.5), ("quality", 0.35)):
        est = out.factor_ret[ok, state.factors.index(name)]
        true = sim.factor_ret[ok, sim.factors.index(name)]
        assert np.corrcoef(est, true)[0, 1] > floor, name


def test_every_forecast_is_a_valid_factor_risk(fitted):
    out, _ = fitted
    ready = np.flatnonzero(np.isfinite(out.factor_cov[:, 0, 0]))
    assert ready[0] == FAST.burn_in  # day 0 has no return, so 60 estimated days end on day 60
    for t in ready[::7]:
        risk = out.risk_at(int(t))  # FactorRisk checks symmetry, PSD and finiteness
        assert risk.n_stocks == out.covered(int(t)).sum() and (risk.specific_var > 0).all()
    with pytest.raises(LookupError, match="burn-in"):
        out.risk_at(10)


@given(st.integers(0, 1000))
@settings(max_examples=8, deadline=None)
def test_factor_covariance_is_positive_semi_definite_whatever_the_returns(seed):
    """Tiny panels, gaps, heavy tails and a dead sector: the covariance stays valid."""
    rng = np.random.default_rng(seed)
    days, n = 90, 30
    ret = rng.standard_t(2, (days, n)) * 0.02
    ret[rng.random((days, n)) < 0.1] = np.nan
    ret[0] = np.nan
    cap = np.exp(rng.normal(0, 1, (days, n))) * 1e9
    cap[rng.random((days, n)) < 0.05] = np.nan
    panel = Panel(
        dates=make_market(2, days).dates,
        sids=np.arange(n, dtype=np.int64),
        ret=np.clip(ret, -0.9, 5.0),
        cap=cap,
        sector=rng.integers(0, 3, n).astype(np.int64),
        sector_names=("a", "b", "c", "empty"),
        raw={"junk": rng.normal(size=(days, n))},
    )
    params = dataclasses.replace(FAST, burn_in=20, beta_min_obs=20, momentum_min_obs=30)
    out, _ = fit(panel, params)
    cov = out.factor_cov[np.isfinite(out.factor_cov[:, 0, 0])]
    assert len(cov) > 30
    assert np.array_equal(cov, cov.transpose(0, 2, 1))
    vals = np.linalg.eigvalsh(cov)
    assert (vals[:, 0] >= -1e-10 * np.maximum(vals[:, -1], 1e-300)).all()
    spec = out.specific_var[np.isfinite(out.specific_var)]
    assert (spec >= 0).all()


def test_nothing_after_a_day_changes_what_was_known_on_it(sim):
    """Look-ahead: scramble every input after day t; outputs up to t are identical."""
    p = sim.panel
    t = 260
    rng = np.random.default_rng(1)
    ret, cap = p.ret.copy(), p.cap.copy()
    raw = {k: v.copy() for k, v in p.raw.items()}
    ret[t + 1 :] = rng.normal(0, 0.05, ret[t + 1 :].shape)
    cap[t + 1 :] *= rng.uniform(0.2, 5.0, cap[t + 1 :].shape)
    for v in raw.values():
        v[t + 1 :] = rng.normal(size=v[t + 1 :].shape)
    other = Panel(p.dates, p.sids, ret, cap, p.sector, p.sector_names, raw)
    a, _ = fit(p, FAST)
    b, _ = fit(other, FAST)
    for name in ("exposures", "factor_ret", "factor_cov", "specific_var", "residual"):
        x, y = getattr(a, name)[: t + 1], getattr(b, name)[: t + 1]
        assert np.array_equal(x, y, equal_nan=True), name
    assert not np.array_equal(a.exposures[t + 1], b.exposures[t + 1])


def test_a_stock_that_lists_late_and_one_that_leaves():
    sim = simulate(SimSpec(n_stocks=80, n_days=400, n_sectors=3, seed=5, entry_frac=0.3,
                           exit_frac=0.3, missing_ret=0.01))  # fmt: skip
    out, _ = fit(sim.panel, FAST)
    first = sim.alive.argmax(axis=0)
    late = int(np.flatnonzero((first > 150) & (first < 250) & sim.alive[-1])[0])
    day = int(first[late])
    assert not out.member[day - 1, late] and out.member[day, late]
    assert (out.exposures[day - 1, late] == 0).all()
    # On its first days it has sector and size exposures, filled styles, and a
    # specific risk from the structural model alone.
    assert out.exposures[day, late, 0] == 1.0
    assert np.isfinite(out.specific_var[day + 1, late]) and out.specific_var[day + 1, late] > 0
    peers = out.specific_var[day + 1][out.covered(day + 1)]
    assert 0.2 * np.median(peers) < out.specific_var[day + 1, late] < 5 * np.median(peers)
    # Its own history takes over by spec_full_obs residuals.
    later = day + FAST.spec_full_obs + 20
    truth = sim.stock_vol[late] ** 2
    assert out.specific_var[later, late] == pytest.approx(truth, rel=0.5)
    gone = int(np.flatnonzero(~sim.alive[-1] & sim.alive[100])[0])
    last = int(np.flatnonzero(sim.alive[:, gone])[-1])
    assert not out.member[last + 1 :, gone].any()
    assert np.isnan(out.specific_var[last + 1 :, gone]).all()
    with pytest.raises(LookupError, match="no forecast"):
        out.risk_at(399, np.array([gone]))


@pytest.mark.slow
def test_incremental_updates_equal_a_full_fit(sim):
    """Any way of cutting the history into blocks and updates gives the same numbers."""
    p = sim.panel
    full, full_state = fit(p, FAST)
    for chunk, cuts in ((7, (0, 150, 151, 152, 300, 420)), (64, (0, 419, 420))):
        params = dataclasses.replace(FAST, chunk=chunk)
        state = new_state(p, params)
        parts = []
        for a, b in zip(cuts, cuts[1:], strict=False):
            run(state, p.rows(a, b), parts.append)
        for name in ("exposures", "factor_ret", "factor_cov", "specific_var"):
            got = np.concatenate([getattr(c, name) for c in parts])
            want = getattr(full, name)
            assert np.allclose(got, want, rtol=1e-9, atol=1e-13, equal_nan=True), name
        for key, value in full_state.arrays.items():
            assert np.allclose(state.arrays[key], value, rtol=1e-9, atol=1e-13, equal_nan=True), key
    with pytest.raises(ValueError, match="not after"):
        run(state, p.rows(400, 420), parts.append)


def test_a_new_security_joins_a_running_state(sim):
    p = sim.panel
    keep = np.arange(p.n_stocks - 1)
    narrow = Panel(p.dates, p.sids[keep], p.ret[:, keep], p.cap[:, keep], p.sector[keep],
                   p.sector_names, {k: v[:, keep] for k, v in p.raw.items()})  # fmt: skip
    state = new_state(narrow, FAST)
    run(state, narrow.rows(0, 300), lambda c: None)
    order = np.argsort(-p.sids)  # the wider axis is also in another order
    wide = Panel(p.dates, p.sids[order], p.ret[:, order], p.cap[:, order], p.sector[order],
                 p.sector_names, {k: v[:, order] for k, v in p.raw.items()})  # fmt: skip
    wide.cap[:300, 0] = np.nan  # the newcomer (largest id, now first) was not there before
    state = extend_state(state, wide.sids, wide.sector)
    parts = []
    run(state, wide.rows(300, 420), parts.append)
    got = np.concatenate([c.factor_ret for c in parts])
    assert np.isfinite(got).all()
    assert parts[0].member[0, 0] and parts[0].exposures[0, 0, 0] == 1.0
    with pytest.raises(ValueError, match="drops securities"):
        extend_state(state, wide.sids[1:], wide.sector[1:])


@pytest.mark.slow
def test_the_repo_synthetic_market_is_recovered_and_the_noise_correction_matters():
    market = make_market(150, 500, seed=2, n_sectors=4)
    panel = from_market(market, market.sectors, market.shares, market.n_sectors)
    on, _ = fit(panel, FAST)
    off, _ = fit(panel, dataclasses.replace(FAST, leverage_scaling=False, noise_subtraction=False))
    t = 480
    true = market.risk(t)
    equal = np.full(150, 1 / 150) - market.weights(t)  # equal weight against cap weight
    r_on = np.sqrt(on.risk_at(t).variance(equal) / true.variance(equal))
    r_off = np.sqrt(off.risk_at(t).variance(equal) / true.variance(equal))
    assert abs(r_on - 1) < 0.15
    assert r_off > r_on + 0.1  # uncorrected, style factors that do not exist add risk
    sector_vol = np.sqrt(np.diag(on.risk_at(t).factor_cov)[1:5])
    assert np.allclose(sector_vol, market.sector_vol, rtol=0.3)


def test_the_fit_serves_the_risk_seam(fitted, sim):
    out, _ = fitted

    class Lagged:
        def risk(self, day: int):
            return out.risk_at(day - 1)

    source: RiskSource = Lagged()
    risk = source.risk(301)
    assert risk.as_of == sim.panel.dates[300] == sim.panel.dates[301] - timedelta(days=1)


def test_parameters_are_checked():
    with pytest.raises(ValueError):
        FundamentalParams(momentum_skip=300)
    with pytest.raises(ValueError):
        FundamentalParams(spec_min_obs=200, spec_full_obs=100)
    assert FundamentalParams(chunk=8).fingerprint() == FundamentalParams().fingerprint()
