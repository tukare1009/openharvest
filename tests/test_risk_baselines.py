"""The PCA and Ledoit-Wolf baselines, the test portfolios and the scoring."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from openharvest.interfaces import FactorRisk
from openharvest.risk.baselines import (
    PCAModel,
    PCAParams,
    ShrinkageModel,
    ShrinkageParams,
    ledoit_wolf_cc,
    pca_factors,
    trailing_window,
)
from openharvest.risk.evaluate import FAMILIES, Series, score, walk_forward
from openharvest.risk.fundamental import FundamentalParams, fit
from openharvest.risk.panel import Panel
from openharvest.risk.portfolios import min_variance, solve, tracker
from openharvest.risk.simulate import SimSpec, simulate


def dense_ledoit_wolf(x: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Ledoit and Wolf (2004), "Honey, I shrunk the sample covariance matrix",
    appendix B, written out with every stocks-by-stocks matrix. The reference."""
    t, n = x.shape
    s = x.T @ x / t
    var = np.diag(s)
    sd = np.sqrt(var)
    r = s / np.outer(sd, sd)
    rbar = (r.sum() - n) / (n * (n - 1))
    target = rbar * np.outer(sd, sd)
    np.fill_diagonal(target, var)
    pi_mat = np.einsum("ti,tj->ij", x**2, x**2) / t - s**2
    pi_hat = pi_mat.sum()
    rho_hat = np.trace(pi_mat)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            th_ii = np.mean((x[:, i] ** 2 - s[i, i]) * (x[:, i] * x[:, j] - s[i, j]))
            th_jj = np.mean((x[:, j] ** 2 - s[j, j]) * (x[:, i] * x[:, j] - s[i, j]))
            rho_hat += rbar / 2 * (sd[j] / sd[i] * th_ii + sd[i] / sd[j] * th_jj)
    gamma_hat = ((target - s) ** 2).sum()
    delta = min(1.0, max(0.0, (pi_hat - rho_hat) / gamma_hat / t))
    return delta, rbar, delta * target + (1 - delta) * s


@given(st.integers(0, 10_000))
@settings(max_examples=10, deadline=None)
def test_shrinkage_without_a_dense_matrix_equals_the_papers_formulas(seed):
    rng = np.random.default_rng(seed)
    rows, n = int(rng.integers(30, 80)), int(rng.integers(5, 25))
    common = rng.normal(size=(rows, 1))
    x = common * rng.uniform(0.2, 1.5, n) + rng.normal(size=(rows, n)) * rng.uniform(0.5, 2, n)
    x = (x - x.mean(axis=0)) * 0.01
    delta, rbar, _ = dense_ledoit_wolf(x)
    est = ledoit_wolf_cc(x)
    assert est.delta == pytest.approx(delta, rel=1e-8, abs=1e-12)
    assert est.rbar == pytest.approx(rbar, rel=1e-10)
    assert 0.0 <= est.delta <= 1.0


def flat_panel(ret: np.ndarray) -> Panel:
    days, n = ret.shape
    sim = simulate(SimSpec(n_stocks=2, n_days=days))
    return Panel(sim.panel.dates, np.arange(n, dtype=np.int64), ret, np.full((days, n), 1e9),
                 np.zeros(n, dtype=np.int64), ("all",))  # fmt: skip


@pytest.mark.parametrize("n", [12, 90])  # fewer stocks than days, and more
def test_shrinkage_in_factor_form_is_the_shrunk_matrix(n):
    rng = np.random.default_rng(n)
    days = 70
    ret = rng.normal(0, 0.01, (days, 1)) * rng.uniform(0.5, 1.5, n) + rng.normal(0, 0.01, (days, n))
    ret[0] = np.nan
    panel = flat_panel(ret)
    model = ShrinkageModel(panel, ShrinkageParams(window=60))
    risk = model.risk_at(days - 1)
    x = ret[-60:] - ret[-60:].mean(axis=0)
    _, _, want = dense_ledoit_wolf(x)
    assert np.allclose(risk.dense(), want * 252, rtol=1e-8, atol=1e-12)
    assert risk.exposures.shape[1] == min(n, 60) + 1  # what the seam costs: this many factors
    assert model.fallbacks == 0


def test_baselines_handle_gaps_and_short_histories_and_use_no_future_data():
    sim = simulate(SimSpec(n_stocks=60, n_days=330, n_sectors=3, seed=2, entry_frac=0.3,
                           missing_ret=0.02))  # fmt: skip
    p = sim.panel
    first = np.isfinite(p.cap).argmax(axis=0)
    t = int(first[first < 320].max()) + 8  # a few days after the last listing
    assert t > 210
    listed_days = np.isfinite(p.ret[: t + 1]).sum(axis=0)
    alive = np.isfinite(p.cap[t])
    assert ((listed_days < 20) & alive).any() and ((listed_days > 150) & alive).any()
    scrambled = Panel(p.dates, p.sids, p.ret.copy(), p.cap.copy(), p.sector, p.sector_names,
                      {k: v.copy() for k, v in p.raw.items()})  # fmt: skip
    scrambled.ret[t + 1 :] = 0.5
    scrambled.cap[t + 1 :] = 1.0
    for make in (lambda q: PCAModel(q, PCAParams(n_factors=4, window=200)),
                 lambda q: ShrinkageModel(q, ShrinkageParams(window=200))):  # fmt: skip
        model, other = make(p), make(scrambled)
        risk = model.risk_at(t)
        assert risk.n_stocks == alive.sum() == model.covered(t).sum()
        assert model.fallbacks > 0  # the newest listings got the stated fallback, counted
        assert (risk.specific_var > 0).all()
        again = other.risk_at(t)
        assert np.array_equal(risk.exposures, again.exposures)
        assert np.array_equal(risk.specific_var, again.specific_var)
        with pytest.raises(LookupError, match="not trading"):
            model.risk_at(t, np.flatnonzero(~alive)[:1])
        with pytest.raises(LookupError, match="days of returns"):
            model.risk_at(30)


@pytest.mark.parametrize("n", [40, 400])
def test_pca_finds_planted_factors(n):
    rng = np.random.default_rng(1)
    rows, k = 250, 3
    f = rng.normal(0, 0.01, (rows, k)) * np.array([3.0, 2.0, 1.5])
    load = rng.normal(size=(n, k))
    noise = rng.uniform(0.005, 0.03, n)
    x = f @ load.T + rng.normal(size=(rows, n)) * noise
    x -= x.mean(axis=0)
    est_f, est_load, spec = pca_factors(x, k, iterations=2)
    assert np.allclose(est_f.T @ est_f / rows, np.eye(k), atol=1e-8)
    # The planted factor returns lie in the span of the estimated ones.
    centred = f - f.mean(axis=0)  # the block was demeaned, so the factors are too
    _, res, *_ = np.linalg.lstsq(est_f, centred, rcond=None)
    assert (res / (centred**2).sum(axis=0)).max() < (0.05 if n == 40 else 0.005)
    common = est_load @ est_load.T
    assert np.allclose(np.diag(common) + spec, (x**2).sum(axis=0) / rows, rtol=0.05)
    assert np.median(np.sqrt(spec) / noise) == pytest.approx(1.0, abs=0.08)


def test_trailing_window_rescales_for_gaps():
    rng = np.random.default_rng(0)
    ret = rng.normal(0, 0.01, (120, 3))
    ret[0] = np.nan
    ret[60:90, 1] = np.nan
    ret[:110, 2] = np.nan
    w = trailing_window(flat_panel(ret), 119, 100, np.arange(3), 0.5)
    assert w.nobs.tolist() == [100, 70, 10] and w.full.tolist() == [True, True, False]
    seen = ret[20:120, 1][np.isfinite(ret[20:120, 1])]
    assert (w.x[:, 1] ** 2).sum() / 100 == pytest.approx(seen.var())


def random_risk(seed: int, n: int = 30, k: int = 4) -> FactorRisk:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(k, k))
    return FactorRisk(
        as_of=simulate(SimSpec(n_stocks=2, n_days=2)).panel.dates[0],
        symbols=tuple(str(i) for i in range(n)),
        factors=tuple(f"f{i}" for i in range(k)),
        exposures=rng.normal(size=(n, k)),
        factor_cov=a @ a.T / 50,
        specific_var=rng.uniform(0.01, 0.1, n),
    )


@given(st.integers(0, 10_000))
@settings(max_examples=25, deadline=None)
def test_factor_form_portfolios_match_the_dense_solutions(seed):
    risk = random_risk(seed)
    rng = np.random.default_rng(seed)
    dense = risk.dense()
    b = rng.normal(size=risk.n_stocks)
    assert np.allclose(solve(risk, b), np.linalg.solve(dense, b), rtol=1e-8, atol=1e-10)
    w = min_variance(risk)
    ref = np.linalg.solve(dense, np.ones(risk.n_stocks))
    assert np.allclose(w, ref / ref.sum(), rtol=1e-8, atol=1e-10)
    bench = rng.dirichlet(np.ones(risk.n_stocks))
    held = np.sort(rng.choice(risk.n_stocks, 8, replace=False))
    got = tracker(risk, bench, held)
    assert got.sum() == pytest.approx(1.0) and (np.delete(got, held) == 0).all()
    # Optimal among fully invested portfolios of the held names: any feasible
    # move raises the tracking error.
    base = risk.variance(got - bench)
    for _ in range(5):
        move = np.zeros(risk.n_stocks)
        step = rng.normal(size=8)
        move[held] = step - step.mean()
        assert risk.variance(got + 0.05 * move - bench) >= base - 1e-14


def test_bias_statistic_scores_a_known_miss():
    rng = np.random.default_rng(0)
    s = Series()
    true_var, forecast = 0.04, 0.04 / 1.44  # volatility understated by a factor of 1.2
    for _ in range(60):
        r = rng.normal(0, np.sqrt(true_var / 252), (21, 3))
        s.fvar.append(np.full(3, forecast))
        s.rvar.append((r * r).mean(axis=0) * 252)
        s.tvar.append(np.full(3, true_var))
        s.z2.append((r * r).sum(axis=0) / (forecast / 252))
        s.zh2.append(r.sum(axis=0) ** 2 / (forecast * 21 / 252))
        s.days.append(21)
    out = score(s)
    assert out.bias == pytest.approx(1.2, abs=0.04) and out.bias_horizon == pytest.approx(1.2, 0.2)
    assert out.vol_ratio == pytest.approx(1 / 1.2) and out.days == 1260
    assert out.bound == pytest.approx(np.sqrt(2 / 1260))
    assert out.rolling_outside > 0.8 and out.qlike > 0.02


@pytest.mark.slow
def test_walk_forward_scores_all_three_models_on_a_small_market():
    sim = simulate(SimSpec(n_stocks=70, n_days=330, n_sectors=3, seed=4, exit_frac=0.2))
    p = sim.panel
    params = FundamentalParams(burn_in=60, spec_min_obs=30, spec_full_obs=90)
    fund, _ = fit(p, params)
    models = [fund, PCAModel(p, PCAParams(n_factors=4, window=150)),
              ShrinkageModel(p, ShrinkageParams(window=150))]  # fmt: skip
    wf = walk_forward(p, models, start=180, truth=sim.truth, listed=lambda t: sim.alive[t],
                      n_held=15, n_random=3, n_trackers=2, min_stocks=30)  # fmt: skip
    scores = wf.scores()
    assert set(scores) == {"fundamental", "pca", "ledoit_wolf"} and wf.periods >= 6
    for fams in scores.values():
        assert set(fams) == set(FAMILIES)
        for s in fams.values():
            assert 0.3 < s.bias < 3 and np.isfinite(s.qlike) and 0.3 < s.vol_ratio < 3
    # The known weakness, measured: an optimizer finds what a sample-based
    # covariance understates. True risk of each model's own minimum-variance
    # portfolio is well above its forecast for the two statistical models.
    assert scores["ledoit_wolf"]["min_variance"].vol_ratio < 0.9
    assert scores["pca"]["min_variance"].vol_ratio < scores["fundamental"]["min_variance"].vol_ratio
