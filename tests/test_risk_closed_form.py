"""Each step of the fundamental model against an answer worked out independently.

The panels are small and constructed, and the expected numbers come from plain
loops written here from the formulas in ``docs/risk-model.md``, not from the
model's own code. Nothing in this file is a statistical threshold on one seed:
the random numbers only make the inputs generic, and every comparison is exact
to rounding unless it says otherwise.
"""

from __future__ import annotations

import dataclasses
from datetime import date

import numpy as np
import pytest

from openharvest.interfaces import FactorRisk
from openharvest.risk.baselines import ShrinkageModel, ShrinkageParams, ledoit_wolf_cc
from openharvest.risk.evaluate import Series, score, walk_forward
from openharvest.risk.fundamental import (
    FundamentalParams,
    _descriptors,
    _factor_cov,
    _specific_blend,
    _specific_ts,
    blend_weight,
    fit,
    new_state,
)
from openharvest.risk.panel import Panel
from openharvest.risk.simulate import SimSpec, simulate
from openharvest.risk.stats import TRADING_DAYS, decay
from openharvest.synthetic import business_days


def tiny_panel(ret: np.ndarray, cap: np.ndarray, sector: np.ndarray | None = None, **more) -> Panel:
    t, n = ret.shape
    sector = np.zeros(n, dtype=np.int64) if sector is None else sector
    return Panel(
        dates=business_days(date(2020, 1, 2), t),
        sids=np.arange(1, n + 1, dtype=np.int64) * 10,
        ret=np.asarray(ret, dtype=np.float64),
        cap=np.asarray(cap, dtype=np.float64),
        sector=sector,
        sector_names=tuple(f"sector_{i}" for i in range(int(sector.max()) + 1)),
        **more,
    )


def empty_state(n: int, params: FundamentalParams):
    return new_state(tiny_panel(np.zeros((1, n)), np.ones((1, n))), params)


def ew_lagged(f: np.ndarray, lam: float, lag: int) -> np.ndarray:
    """Exponentially weighted mean of f_t f_{t-lag}' over the days that have both."""
    last = len(f) - 1
    total, weight = np.zeros((f.shape[1], f.shape[1])), 0.0
    for t in range(lag, len(f)):
        w = lam ** (last - t)
        total += w * np.outer(f[t], f[t - lag])
        weight += w
    return total / weight


def long_run(f: np.ndarray, lam: float, lags: int) -> np.ndarray:
    out = ew_lagged(f, lam, 0)
    for lag in range(1, lags + 1):
        c = ew_lagged(f, lam, lag)
        out = out + (1.0 - lag / (lags + 1.0)) * (c + c.T)
    return out


def ew_mean(values: np.ndarray, lam: float) -> np.ndarray:
    last = len(values) - 1
    w = np.array([lam ** (last - t) for t in range(len(values))])
    return np.tensordot(w, values, axes=1) / w.sum()


def test_factor_covariance_is_the_newey_west_sum_with_two_half_lives_net_of_noise():
    params = FundamentalParams(vol_half_life=5, corr_half_life=11, nw_lags_vol=2, nw_lags_corr=2)
    state = empty_state(8, params)
    k = len(state.factors)
    rng = np.random.default_rng(0)
    f = np.zeros((40, k))
    for t in range(1, 40):  # serially correlated, so the lag terms are not small
        f[t] = 0.5 * f[t - 1] + rng.normal(0, 0.01, k)
    loads = rng.normal(0, 0.0015, (40, k, 3))
    noise = loads @ loads.transpose(0, 2, 1)  # a small sampling covariance each day
    good = np.ones(40, dtype=bool)
    var, daily, corr, days, repaired = _factor_cov(state, f, good, np.ones((40, k), bool), noise)

    lam_v, lam_c = decay(5), decay(11)
    nw_v = long_run(f, lam_v, 2)
    assert np.allclose(daily[-1], np.diag(ew_lagged(f, lam_v, 0)), rtol=1e-10)
    assert np.allclose(var[-1], np.diag(nw_v) - np.diag(ew_mean(noise, lam_v)), rtol=1e-10)
    m = long_run(f, lam_c, 2) - ew_mean(noise, lam_c)
    d = np.sqrt(np.diag(m))
    assert np.allclose(corr[-1], m / np.outer(d, d), rtol=1e-9, atol=1e-12)
    # With fewer days than factors the long-run matrix can be indefinite; not later.
    assert not repaired[-20:].any() and (days[-1] == 40).all()
    # The pieces matter in this example: none of them is lost in rounding.
    assert not np.allclose(np.diag(nw_v), np.diag(ew_lagged(f, lam_v, 0)), rtol=0.05)
    assert not np.allclose(nw_v, long_run(f, lam_c, 2), rtol=0.05)
    plain = long_run(f, lam_c, 2)
    dp = np.sqrt(np.diag(plain))
    assert np.abs(corr[-1] - plain / np.outer(dp, dp)).max() > 1e-3


def test_noise_larger_than_the_signal_cannot_make_the_covariance_indefinite():
    params = FundamentalParams(vol_half_life=5, corr_half_life=11)
    state = empty_state(8, params)
    k = len(state.factors)
    rng = np.random.default_rng(1)
    f = rng.normal(0, 0.01, (30, k))
    big = np.broadcast_to(np.eye(k) * 0.01**2 * 5.0, (30, k, k))  # five times the variance
    var, daily, corr, _, repaired = _factor_cov(
        state, f, np.ones(30, bool), np.ones((30, k), bool), big
    )
    assert (var[-1] >= 0.1 * daily[-1] - 1e-18).all()  # the stated floor
    assert np.linalg.eigvalsh(corr[-1]).min() > -1e-12
    assert np.allclose(np.diag(corr[-1]), 1.0)
    assert not repaired[-15:].any()  # taking noise out is not a repair


def test_momentum_sums_the_window_less_its_last_days():
    params = FundamentalParams(
        momentum_window=10, momentum_skip=3, momentum_min_obs=3, beta_min_obs=3
    )
    rng = np.random.default_rng(2)
    ret = rng.normal(0, 0.02, (14, 4))
    panel = tiny_panel(ret, np.full((14, 4), 1e9))
    logret = np.log1p(ret)
    raw = _descriptors(new_state(panel, params), panel, ret, logret)
    # Day 13 looks at days 4..10: the ten-day window 4..13 without its last three.
    assert np.allclose(raw["momentum"][13], logret[4:11].sum(axis=0), rtol=1e-12)
    assert np.allclose(raw["momentum"][9], logret[0:7].sum(axis=0), rtol=1e-12)
    # With the defaults that is 231 daily returns, days t-251 to t-21.
    default = FundamentalParams()
    assert default.momentum_window - default.momentum_skip == 231


def test_beta_is_the_weighted_regression_on_the_market_at_yesterdays_caps():
    params = FundamentalParams(beta_half_life=6, beta_min_obs=5)
    rng = np.random.default_rng(3)
    t_n, n = 30, 5
    ret = rng.normal(0, 0.02, (t_n, n))
    cap = np.exp(rng.normal(20, 1.5, (t_n, n)))  # weights change a lot from day to day
    panel = tiny_panel(ret, cap)
    raw = _descriptors(new_state(panel, params), panel, ret, np.log1p(ret))

    lam = decay(6)
    w = m_ = r_ = mm = mr = rr = 0.0
    w = np.zeros(n)
    m_, r_, mm, mr, rr = (np.zeros(n) for _ in range(5))
    for t in range(1, t_n):  # day 0 has no yesterday
        market = float(cap[t - 1] @ ret[t]) / float(cap[t - 1].sum())
        for acc in (w, m_, r_, mm, mr, rr):
            acc *= lam
        w += 1.0
        m_ += market
        r_ += ret[t]
        mm += market * market
        mr += market * ret[t]
        rr += ret[t] * ret[t]
    var_m = mm / w - (m_ / w) ** 2
    beta = (mr / w - (m_ / w) * (r_ / w)) / var_m
    resid = rr / w - (r_ / w) ** 2 - beta * beta * var_m
    assert np.allclose(raw["beta"][-1], beta, rtol=1e-10)
    assert np.allclose(raw["resvol"][-1], np.sqrt(resid), rtol=1e-9)
    same_day = np.array([float(cap[t] @ ret[t]) / float(cap[t].sum()) for t in range(1, t_n)])
    prev_day = np.array([float(cap[t - 1] @ ret[t]) / cap[t - 1].sum() for t in range(1, t_n)])
    assert np.abs(same_day - prev_day).max() > 1e-3  # the two markets really differ here


def test_residual_volatility_is_net_of_beta():
    rng = np.random.default_rng(4)
    t_n, n = 220, 60
    beta = np.linspace(0.4, 1.8, n)
    market = rng.normal(0, 0.01, t_n)
    # Specific volatility rises with beta, so raw residual volatility repeats beta.
    ret = np.outer(market, beta) + rng.normal(0, 1.0, (t_n, n)) * (0.012 * beta)
    cap = np.broadcast_to(np.exp(rng.normal(22, 1.0, n)), (t_n, n)).copy()
    out, state = fit(tiny_panel(ret, cap), FundamentalParams(burn_in=80))
    x = out.exposures[-1]
    b, rv = x[:, state.factors.index("beta")], x[:, state.factors.index("resvol")]
    w = np.sqrt(cap[-1])

    def wcorr(a, c):
        a, c = a - np.average(a, weights=w), c - np.average(c, weights=w)
        return float((w * a * c).sum() / np.sqrt((w * a * a).sum() * (w * c * c).sum()))

    assert wcorr(b, beta) > 0.9  # beta is found
    assert abs(wcorr(rv, b)) < 0.1  # and residual volatility no longer repeats it


def test_specific_variance_is_the_weighted_mean_square_with_its_own_half_life():
    params = FundamentalParams()  # 84 days, not the 63 of beta
    state = empty_state(3, params)
    rng = np.random.default_rng(5)
    u = rng.normal(0, 0.02, (120, 3))
    u[40:60, 1] = np.nan  # a gap
    good = np.ones(120, dtype=bool)
    good[70] = False  # and a day with no regression
    var, nobs = _specific_ts(state, u, good)
    lam = decay(params.spec_half_life)
    for i in range(3):
        s = w = 0.0
        for t in range(120):
            if not good[t]:
                continue
            s, w = s * lam, w * lam
            if np.isfinite(u[t, i]):
                s, w = s + u[t, i] ** 2, w + 1.0
        assert var[-1, i] == pytest.approx(s / w, rel=1e-12)
    assert nobs[-1].tolist() == [119.0, 99.0, 119.0]
    assert decay(params.spec_half_life) != decay(params.beta_half_life)


def blend_case(style_slope: float = 0.0):
    params = FundamentalParams(spec_shrink_q=0.0)
    n = 24
    state = empty_state(n, params)
    k = len(state.factors)
    x = np.zeros((1, n, k))
    x[0, :, 0] = 1.0  # market
    x[0, :, 1] = 1.0  # the one sector
    rng = np.random.default_rng(6)
    sig = rng.uniform(0.010, 0.020, n)
    nobs = np.full((1, n), 200.0)
    if style_slope:
        size = state.factors.index("size")
        x[0, :, size] = rng.normal(0, 1, n)
        sig = 0.015 * np.exp(style_slope * x[0, :, size])
        x[0, 20, size] = 40.0  # far outside anything the regression saw
    nobs[0, 20], sig[20] = 10.0, 0.5  # too short a history; its own number is absurd
    nobs[0, 21], sig[21] = 120.0, 0.04  # half-way between 60 and 180 residuals
    cap = np.full((1, n), 1e9)
    member = np.ones((1, n), dtype=bool)
    var, thin = _specific_blend(state, x, cap, member, (sig**2)[None], nobs)
    return params, sig, np.sqrt(var[0]), nobs[0], thin


def test_short_histories_are_blended_with_the_structural_volatility():
    params, own, got, nobs, thin = blend_case()
    full = nobs >= params.spec_full_obs
    structural = own[full].mean()  # identical exposures: every stock gets the average
    assert np.allclose(got[full], own[full], rtol=1e-12)  # a full history stands alone
    assert got[20] == pytest.approx(structural, rel=1e-6)  # none: structural only
    assert got[21] == pytest.approx(0.5 * 0.04 + 0.5 * structural, rel=1e-6)
    assert thin == 0
    weights = blend_weight(np.array([0.0, 60.0, 90.0, 120.0, 180.0, 500.0]), params)
    assert np.allclose(weights, [0.0, 0.0, 0.25, 0.5, 1.0, 1.0])


def test_structural_volatility_is_bounded_by_what_it_was_fitted_to():
    params, own, got, nobs, _ = blend_case(style_slope=0.3)
    full = np.sort(own[nobs >= params.spec_full_obs])
    high = full[int(np.ceil((len(full) - 1) * 0.95))]
    # exp(0.3 * 40) times the typical volatility without the bound.
    assert got[20] == pytest.approx(params.struct_bound * high, rel=1e-12)


@pytest.fixture(scope="module")
def regime_fits():
    sim = simulate(SimSpec(n_stocks=60, n_days=260, n_sectors=2, seed=5, regime_vol=0.3))
    base = FundamentalParams(
        burn_in=40, spec_min_obs=20, spec_full_obs=60, vra_half_life=10, leverage_scaling=False
    )
    on, _ = fit(sim.panel, base)
    off, _ = fit(sim.panel, dataclasses.replace(base, vra_half_life=0))
    plain, _ = fit(
        sim.panel,
        dataclasses.replace(
            base, vra_half_life=0, nw_lags_vol=0, nw_lags_corr=0, noise_subtraction=False
        ),
    )
    return sim.panel, base, on, off, plain


def running_mean(values: np.ndarray, lam: float) -> np.ndarray:
    out, s, w = np.ones(len(values)), 0.0, 0.0
    for t, value in enumerate(values):
        if np.isfinite(value):
            s, w = lam * s + value, lam * w + 1.0
        if w > 0:
            out[t] = s / w
    return out


def test_regime_adjustment_scales_the_factor_covariance_by_yesterdays_one_day_miss(regime_fits):
    panel, base, on, off, plain = regime_fits
    ready = np.isfinite(off.factor_cov[:, 0, 0])
    k = len(on.factors)
    # The plain one-day variance of each factor: no Newey-West, no noise taken out.
    daily = plain.factor_cov[:, np.arange(k), np.arange(k)] / TRADING_DAYS
    f = on.factor_ret
    live = np.isfinite(f) & (f != 0.0)  # momentum has no return until it has a history
    seen = np.cumsum(live, axis=0)
    miss = np.full(panel.n_days, np.nan)
    for t in range(1, panel.n_days):
        if ready[t - 1]:  # yesterday's forecast was fit to issue
            judged = live[t] & (seen[t - 1] >= base.burn_in)  # and so was the factor's own
            miss[t] = np.mean(f[t, judged] ** 2 / daily[t - 1, judged])
    want = running_mean(miss, decay(base.vra_half_life))
    assert np.allclose(
        on.factor_cov[ready], want[ready][:, None, None] * off.factor_cov[ready], rtol=1e-8
    )
    assert not live[:100, on.factors.index("momentum")].any() and live[-1].all()
    assert np.ptp(want[ready]) > 0.2  # the adjustment does something in this market


def test_regime_adjustment_scales_specific_risk_by_the_cap_weighted_miss(regime_fits):
    panel, base, on, off, _ = regime_fits
    ready = np.isfinite(off.factor_cov[:, 0, 0])
    daily = off.specific_var / TRADING_DAYS
    miss = np.full(panel.n_days, np.nan)
    for t in range(1, panel.n_days):
        if ready[t - 1]:
            u = off.residual[t]
            ok = np.isfinite(u) & np.isfinite(daily[t - 1]) & np.isfinite(panel.cap[t - 1])
            w = panel.cap[t - 1][ok]
            miss[t] = float(w @ (u[ok] ** 2 / daily[t - 1][ok])) / float(w.sum())
    want = running_mean(miss, decay(base.vra_half_life))
    ratio = on.specific_var[ready] / off.specific_var[ready]
    assert np.allclose(ratio, want[ready][:, None], rtol=1e-8, equal_nan=True)
    assert np.isfinite(ratio).sum() > 5000


def test_a_stock_with_too_little_history_gets_the_shrinkage_target():
    rng = np.random.default_rng(7)
    t_n, n = 200, 12
    ret = rng.normal(0, 0.01, (t_n, n)) * rng.uniform(0.6, 1.8, n) + rng.normal(0, 0.008, (t_n, 1))
    ret[:185, 0] = np.nan  # fifteen returns: under the twenty a stock needs
    model = ShrinkageModel(tiny_panel(ret, np.full((t_n, n), 1e9)), ShrinkageParams(window=120))
    risk = model.risk_at(t_n - 1)
    x = ret[t_n - 120 :, 1:]
    est = ledoit_wolf_cc(x - x.mean(axis=0))
    median_var = np.median(est.var) * TRADING_DAYS
    one = np.zeros(n)
    one[0] = 1.0
    # Its variance is the median stock's, and its covariance with any other
    # stock is the target's: delta * rbar * sd_i * sd_j.
    assert risk.variance(one) == pytest.approx(median_var, rel=1e-10)
    assert risk.specific_var[0] == pytest.approx((1 - est.delta * est.rbar) * median_var, rel=1e-10)
    pair = np.zeros(n)
    pair[[0, 3]] = 1.0
    cross = (risk.variance(pair) - risk.variance(one) - risk.variance(pair - one)) / 2
    want = est.delta * est.rbar * np.sqrt(median_var * est.var[2] * TRADING_DAYS)
    assert cross == pytest.approx(want, rel=1e-9)
    assert model.fallbacks == 1 and 0.05 < est.delta < 0.95 and 0.1 < est.rbar < 0.9


def test_bias_statistic_pools_over_days_when_periods_differ_in_length():
    s = Series()
    for days in (21, 10, 4):  # squared standardized returns of exactly one a day
        s.fvar.append(np.full(2, 0.04))
        s.rvar.append(np.full(2, 0.04))
        s.tvar.append(np.full(2, 0.04))
        s.z2.append(np.full(2, float(days)))
        s.zh2.append(np.ones(2))
        s.days.append(days)
    out = score(s)
    assert out.bias == pytest.approx(1.0, abs=1e-12) and out.days == 35
    assert out.bound == pytest.approx(np.sqrt(2 / 35))


class FixedModel:
    """A model that says the same thing every day."""

    name = "fixed"

    def __init__(self, panel: Panel) -> None:
        self.panel = panel

    def covered(self, t: int) -> np.ndarray:
        return np.ones(self.panel.n_stocks, dtype=bool)

    def risk_at(self, t: int, idx=None) -> FactorRisk:
        n = len(idx)
        return FactorRisk(
            as_of=self.panel.dates[t],
            symbols=tuple(str(s) for s in self.panel.sids[idx].tolist()),
            factors=("none",),
            exposures=np.zeros((n, 1)),
            factor_cov=np.eye(1),
            specific_var=np.full(n, 0.04),
        )


def test_a_forecast_is_scored_on_the_days_after_it_never_its_own_day():
    t_n, n = 130, 12
    ret = np.zeros((t_n, n))
    rebalance = list(range(20, t_n - 10, 30))
    rng = np.random.default_rng(8)
    ret[rebalance] = rng.normal(0, 0.3, (len(rebalance), n))  # all the action is on those days
    panel = tiny_panel(ret, np.full((t_n, n), 1e9))
    wf = walk_forward(panel, [FixedModel(panel)], start=20, step=30, horizon=10, n_held=4,
                      n_random=2, n_trackers=1, min_stocks=5)  # fmt: skip
    assert wf.periods == len(rebalance)
    for series in wf.series.values():
        assert all((r == 0.0).all() for r in series.rvar)  # days t+1..t+10 are flat
    ret[[t + 10 for t in rebalance]] = 0.01  # the last day held does count
    wf = walk_forward(tiny_panel(ret, panel.cap), [FixedModel(panel)], start=20, step=30,
                      horizon=10, n_held=4, n_random=2, n_trackers=1, min_stocks=5)  # fmt: skip
    cap_weighted = wf.series[("fixed", "cap_weighted")]
    assert np.allclose(np.concatenate(cap_weighted.rvar), 0.01**2 / 10 * TRADING_DAYS)
