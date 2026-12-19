"""The cross-sectional building blocks of the risk model."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from openharvest.risk.stats import (
    constrained_wls,
    decay,
    group_shrink,
    impute_by_sector,
    newey_west,
    psd_floor,
    residualize,
    screen_returns,
    standardize,
    subtract_psd,
)


def blocks(seed: int, days: int = 6, n: int = 40):
    rng = np.random.default_rng(seed)
    cap = np.exp(rng.normal(0, 1.2, (days, n)))
    x = rng.normal(0, 1, (days, n)) + 0.3 * np.log(cap)
    return rng, x, cap


@given(st.integers(0, 10_000))
@settings(max_examples=40, deadline=None)
def test_standardized_values_have_zero_cap_weighted_mean_and_unit_spread(seed):
    rng, x, cap = blocks(seed)
    x[rng.random(x.shape) < 0.1] = np.nan
    cap[rng.random(cap.shape) < 0.05] = np.nan
    x[0, 0] = 1e6  # a gross outlier must not survive
    z = standardize(x, cap)
    ok = np.isfinite(x) & np.isfinite(cap)
    assert (np.isfinite(z) == ok).all()
    w = np.where(ok, cap, 0.0)
    zz = np.where(ok, z, 0.0)
    assert np.allclose((w * zz).sum(1) / w.sum(1), 0.0, atol=1e-10)
    mean = zz.sum(1) / ok.sum(1)
    sd = np.sqrt((np.where(ok, (z - mean[:, None]) ** 2, 0.0)).sum(1) / ok.sum(1))
    assert np.allclose(sd, 1.0, atol=1e-10)
    assert np.nanmax(np.abs(z - mean[:, None])) < 6.0  # clipped at 3 before the last rescale


def test_standardize_is_unchanged_by_units_and_flat_days_give_zero():
    _, x, cap = blocks(1)
    assert np.allclose(standardize(x, cap), standardize(1000 * x + 7, cap), atol=1e-9)
    assert (standardize(np.ones_like(x), cap) == 0.0).all()


def test_missing_exposures_take_the_sector_cap_weighted_mean():
    z = np.array([[1.0, 3.0, np.nan, -2.0, np.nan, np.nan]])
    cap = np.array([[1.0, 3.0, 5.0, 2.0, 1.0, np.nan]])
    onehot = np.array([[1, 0], [1, 0], [1, 0], [0, 1], [0, 1], [0, 1]], dtype=float)
    out, filled = impute_by_sector(z, cap, onehot)
    assert out[0, 2] == pytest.approx((1 * 1 + 3 * 3) / 4)  # sector 0: stocks 0 and 1
    assert out[0, 4] == pytest.approx(-2.0)
    assert np.isnan(out[0, 5])  # not trading: no exposure, not a fill
    assert filled.tolist() == [[False, False, True, False, True, False]]
    # A sector with nothing known falls back to zero, the market mean.
    out2, _ = impute_by_sector(np.array([[1.0, np.nan]]), np.ones((1, 2)), np.eye(2))
    assert out2[0, 1] == 0.0


def test_residualize_removes_what_the_other_descriptors_explain():
    rng, x, cap = blocks(3, days=4, n=200)
    other = rng.normal(size=x.shape)
    y = 2.0 * x - 0.5 * other + 0.01 * rng.normal(size=x.shape)
    res = residualize(y, (x, other), cap)
    w = np.sqrt(cap)
    for basis in (x, other, np.ones_like(x)):
        assert np.allclose((w * res * basis).sum(1), 0.0, atol=1e-8)
    assert np.abs(res).max() < 0.1


def reference_regression(x, y, w, c):
    """One day, the slow way: eliminate the constraint with a null-space basis."""
    live = (x * w[:, None]).T @ x
    keep = np.diag(live) > 0
    xs, cs = x[:, keep], c[keep]
    if cs.any():
        _, _, vt = np.linalg.svd(cs[None, :])
        basis = vt[1:].T  # columns span {f : c'f = 0}
    else:
        basis = np.eye(keep.sum())
    design = xs @ basis
    sw = np.sqrt(w)
    g = np.linalg.lstsq(design * sw[:, None], y * sw, rcond=None)[0]
    f = np.zeros(x.shape[1])
    f[keep] = basis @ g
    return f


@given(st.integers(0, 10_000))
@settings(max_examples=25, deadline=None)
def test_constrained_regression_matches_the_reference_and_its_identities(seed):
    rng = np.random.default_rng(seed)
    days, n, n_sec, n_style = 3, 60, 4, 3
    sector = rng.integers(0, n_sec - 1, n)  # the last sector is empty
    k = 1 + n_sec + n_style
    x = np.zeros((days, n, k))
    x[:, :, 0] = 1.0
    x[:, np.arange(n), 1 + sector] = 1.0
    x[:, :, 1 + n_sec :] = rng.normal(size=(days, n, n_style))
    cap = np.exp(rng.normal(0, 1, (days, n)))
    w = np.sqrt(cap)
    w[:, :5] = 0.0  # five stocks take no part
    x[:, :5, :] = rng.normal(size=(days, 5, k))  # whatever they hold must not matter
    y = rng.normal(0, 0.02, (days, n))
    c = np.zeros((days, k))
    c[:, 1 : 1 + n_sec] = np.einsum("tn,tnj->tj", cap * (w > 0), x[:, :, 1 : 1 + n_sec])
    reg = constrained_wls(x, y, w, c)
    assert reg.estimated.all() and reg.singular == 0
    for t in range(days):
        ref = reference_regression(x[t, 5:], y[t, 5:], w[t, 5:], c[t])
        assert np.allclose(reg.factor_ret[t], ref, atol=1e-10)
    f, u = reg.factor_ret, reg.residual
    assert np.allclose((c * f).sum(1), 0.0, atol=1e-12)  # the constraint holds
    assert (f[:, n_sec] == 0.0).all()  # the empty sector's return is exactly zero
    assert np.isnan(u[:, :5]).all()
    # Returns are reproduced exactly: r = X f + u for every stock that took part.
    assert np.allclose(np.einsum("tnk,tk->tn", x, f)[:, 5:] + u[:, 5:], y[:, 5:], atol=1e-14)
    # Residuals are orthogonal (weighted) to the market and to every style.
    wu = np.where(np.isfinite(u), w * u, 0.0)
    assert np.allclose(wu.sum(1), 0.0, atol=1e-12)
    assert np.allclose(np.einsum("tn,tnk->tk", wu, x[:, :, 1 + n_sec :]), 0.0, atol=1e-12)
    # Leverage: between 0 and 1, summing to the number of free parameters.
    lev = reg.leverage[:, 5:]
    assert (lev > -1e-12).all() and (lev < 1 + 1e-12).all()
    assert np.allclose(lev.sum(1), k - 2, atol=1e-8)  # one empty sector, one constraint
    assert (np.linalg.eigvalsh(reg.noise)[:, 0] > -1e-18).all()


def test_regression_noise_is_the_sampling_variance_of_the_factor_returns():
    """With pure stock noise and no factor returns, the average reported noise
    equals the covariance of the estimated factor returns across draws."""
    rng = np.random.default_rng(0)
    days, n, k = 4000, 80, 3
    x = np.concatenate([np.ones((1, n, 1)), rng.normal(size=(1, n, k - 1))], axis=2)
    x = np.broadcast_to(x, (days, n, k)).copy()
    sigma = rng.uniform(0.01, 0.03, n)
    y = rng.normal(size=(days, n)) * sigma
    w = np.broadcast_to(np.exp(rng.normal(0, 0.5, n)), (days, n)).copy()
    reg = constrained_wls(x, y, w, np.zeros((days, k)))
    seen = np.cov(reg.factor_ret.T, bias=True)
    scale = np.diag(seen).mean()
    assert np.abs(reg.noise.mean(axis=0) - seen).max() < 0.06 * scale


def test_a_day_with_too_few_stocks_is_flagged_not_estimated():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 10, 4))
    w = np.ones((2, 10))
    w[1, 6:] = 0.0  # six stocks for four factors: fewer than factors plus five
    reg = constrained_wls(x, rng.normal(size=(2, 10)), w, np.zeros((2, 4)))
    assert reg.estimated.tolist() == [True, False]
    assert np.isnan(reg.factor_ret[1]).all() and np.isnan(reg.residual[1]).all()


def test_newey_west_recovers_the_long_run_variance_of_a_moving_average():
    rng = np.random.default_rng(0)
    theta, n = 0.4, 400_000
    e = rng.normal(size=n + 1)
    f = (e[1:] + theta * e[:-1])[:, None]
    lags = 2
    sums = np.stack([(f[lag:] * f[: n - lag]).sum(axis=0)[None, :] for lag in range(lags + 1)])
    counts = np.array([n - lag for lag in range(lags + 1)], dtype=float)
    # Bartlett weights with two lags: c0 + 2 (2/3) c1 + 2 (1/3) c2, and c2 = 0 here.
    want = (1 + theta**2) + 2 * (2 / 3) * theta
    assert newey_west(sums, counts)[0, 0] == pytest.approx(want, rel=0.02)
    assert newey_west(sums[:1], counts[:1])[0, 0] == pytest.approx(1 + theta**2, rel=0.02)


def test_newey_west_with_a_weight_per_pair_is_the_bartlett_sum_exactly():
    c0 = np.array([[4.0, 1.0], [1.0, 9.0]])
    c1 = np.array([[1.0, 0.5], [0.2, -2.0]])
    c2 = np.array([[0.4, 0.0], [0.3, 1.0]])
    w = np.array([[10.0, 8.0], [8.0, 5.0]])  # the second factor has a shorter history
    sums = np.stack([c0 * w, c1 * (w - 1), c2 * (w - 2)])
    weights = np.stack([w, w - 1, w - 2])
    want = c0 + (2 / 3) * (c1 + c1.T) + (1 / 3) * (c2 + c2.T)
    assert np.allclose(newey_west(sums, weights), want, rtol=1e-14)
    assert np.allclose(newey_west(sums[:1], weights[:1]), c0, rtol=1e-14)
    none = weights.copy()
    none[1, 0, 1] = 0.0  # a pair with no lagged observations adds nothing
    got = newey_west(sums, none)
    assert got[0, 1] == pytest.approx(want[0, 1] - (2 / 3) * c1[0, 1])


@given(st.integers(0, 10_000), st.integers(2, 8))
@settings(max_examples=40, deadline=None)
def test_the_eigenvalue_floor_repairs_and_says_so(seed, k):
    rng = np.random.default_rng(seed)
    m = rng.uniform(-1.5, 1.5, (3, k, k))
    m = 0.5 * (m + m.transpose(0, 2, 1))
    fixed, bad = psd_floor(m)
    assert (np.linalg.eigvalsh(fixed)[:, 0] > -1e-10).all()
    assert np.allclose(fixed, fixed.transpose(0, 2, 1), atol=0)
    assert np.array_equal(bad, np.linalg.eigvalsh(m)[:, 0] < -1e-10 * np.abs(
        np.linalg.eigvalsh(m)).max(axis=1))  # fmt: skip
    a = rng.normal(size=(3, k, k + 2))
    good = a @ a.transpose(0, 2, 1)
    same, flagged = psd_floor(good)
    assert not flagged.any() and np.allclose(same, good, rtol=1e-13)


@given(st.integers(0, 10_000), st.integers(2, 8))
@settings(max_examples=40, deadline=None)
def test_subtracting_noise_keeps_the_matrix_positive_semi_definite(seed, k):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(2, k, k + 3))
    cov = a @ a.transpose(0, 2, 1)
    b = rng.normal(size=(2, k, 2))
    # Noise that takes at most 30% of the variance of any direction: with
    # cov = L L', that is L P L' for a P with eigenvalues up to 0.3.
    chol = np.linalg.cholesky(cov)
    p = b @ b.transpose(0, 2, 1)
    p = 0.3 * p / np.linalg.eigvalsh(p)[:, -1][:, None, None]
    small = chol @ p @ chol.transpose(0, 2, 1)
    # Where nothing reaches the floor it is plain subtraction.
    assert np.allclose(subtract_psd(cov, small, floor=0.1), cov - small, rtol=1e-8, atol=1e-9)
    large = 50.0 * b @ b.transpose(0, 2, 1)  # more noise than signal in two directions
    out = subtract_psd(cov, large, floor=0.1)
    assert (np.linalg.eigvalsh(out)[:, 0] > -1e-9 * np.linalg.eigvalsh(cov)[:, -1]).all()
    assert np.allclose(out, out.transpose(0, 2, 1), atol=0)
    # No direction keeps less than the floor's share of its variance, or more than all of it.
    v = rng.normal(size=(2, 20, k))
    kept = np.einsum("tnk,tkl,tnl->tn", v, out, v) / np.einsum("tnk,tkl,tnl->tn", v, cov, v)
    assert (kept > 0.1 - 1e-7).all() and (kept < 1 + 1e-7).all()


def test_the_return_screen_holds_clips_and_counts():
    ret = np.zeros((2, 12))
    ret[0] = [0.01, -0.01, 0.02, -0.02, 0.0, 0.005, -0.005, 0.015, 1.5, -0.6, 0.30, np.nan]
    ret[1] = ret[0]
    explained = np.zeros(ret.shape, dtype=bool)
    explained[1, 8] = True  # the same +150% with a corporate action on the day
    flagged = np.zeros(ret.shape, dtype=bool)
    flagged[1, 0] = True
    out, kept, held, clipped = screen_returns(
        ret, explained, flagged, hold=1.0, clip_mads=10.0, clip_floor=0.10
    )
    # +150% and -60% are both beyond a doubling or a halving; +100% and -50% are not.
    assert held[0].tolist() == [False] * 8 + [True, True, False, False]
    assert held[1].tolist() == [True] + [False] * 8 + [True, False, False]
    assert np.isnan(out[0, [8, 9, 11]]).all() and np.isnan(kept[0, [8, 9, 11]]).all()
    left = ret[0, [0, 1, 2, 3, 4, 5, 6, 7, 10]]
    med = np.median(left)
    bound = max(10 * 1.4826 * np.median(np.abs(left - med)), 0.10)
    assert clipped[0].tolist() == [False] * 10 + [True, False]
    assert out[0, 10] == pytest.approx(med + bound) and kept[0, 10] == 0.30
    assert np.array_equal(out[0, :8], ret[0, :8])
    assert clipped[1, 8] and not held[1, 8] and kept[1, 8] == 1.5 and out[1, 8] < 0.5
    edge = np.array([[1.0, -0.5, 1.0001, -0.5001] + [0.0] * 6])
    assert screen_returns(edge, None, hold=1.0, clip_mads=10, clip_floor=0.1)[2][0, :4].tolist() \
        == [False, False, True, True]  # fmt: skip
    wide = screen_returns(ret, None, hold=1.0, clip_mads=10.0, clip_floor=0.50)
    assert not wide[3].any()  # the floor: a quiet day does not make 30% an outlier


def test_stocks_without_a_cap_are_scored_on_the_scale_the_others_set():
    rng = np.random.default_rng(5)
    x = rng.normal(0, 1, (4, 30))
    cap = np.exp(rng.normal(0, 1, (4, 30)))
    cover = np.ones((4, 30), dtype=bool)
    full = standardize(x, cap)
    cap2, x2 = cap.copy(), x.copy()
    cap2[:, :3] = np.nan
    x2[:, 2] = np.nan
    z = standardize(x2, cap2, cover=cover)
    ref = standardize(x[:, 3:], cap[:, 3:])
    assert np.allclose(z[:, 3:], ref, rtol=1e-12)  # the others are untouched
    assert np.isfinite(z[:, :2]).all() and np.isnan(z[:, 2]).all()
    assert np.isnan(standardize(x2, cap2)[:, :3]).all()  # without cover they stay out
    # Same line as the rest: with no clipping, z is one affine map of x per day.
    for t in range(4):
        slope, const = np.polyfit(x[t, 3:], ref[t], 1)
        inside = np.abs(z[t, :2]) < 2.5
        assert np.allclose(z[t, :2][inside], (slope * x[t, :2] + const)[inside], atol=1e-9)
    del full

    onehot = np.zeros((30, 2))
    onehot[np.arange(30), np.arange(30) % 2] = 1.0
    filled, missing = impute_by_sector(z, cap2, onehot, cover=cover)
    assert not missing[:, :3].any()  # counted among stocks with a cap only
    assert np.array_equal(filled[:, :2], z[:, :2])  # their own score when they have one
    known = np.isfinite(cap2) & np.isfinite(z)
    for t in range(4):
        peers = known[t] & (onehot[:, 0] == 1)
        assert filled[t, 2] == pytest.approx(np.average(z[t, peers], weights=cap2[t, peers]))

    y = 0.7 * x + rng.normal(0, 0.1, (4, 30))
    res = residualize(y, (x,), cap2, cover=cover)
    ref_res = residualize(y[:, 3:], (x[:, 3:],), cap[:, 3:])
    assert np.allclose(res[:, 3:], ref_res, rtol=1e-10, atol=1e-12)
    line = np.polyfit(x[0, 3:], y[0, 3:], 1, w=np.sqrt(np.sqrt(cap[0, 3:])))
    assert res[0, 0] == pytest.approx(y[0, 0] - np.polyval(line, x[0, 0]), abs=1e-9)


def test_a_stock_without_weight_gets_a_residual_and_changes_nothing():
    rng = np.random.default_rng(6)
    n, k = 40, 4
    x = np.concatenate([np.ones((1, n, 1)), rng.normal(0, 1, (1, n, k - 1))], axis=2)
    y = rng.normal(0, 0.02, (1, n))
    w = rng.uniform(0.5, 2.0, (1, n))
    w[0, :5] = 0.0
    c = np.zeros((1, k))
    exposed = np.ones((1, n), dtype=bool)
    exposed[0, 4] = False  # no return that day
    reg = constrained_wls(x, y, w, c, exposed=exposed)
    ref = constrained_wls(x[:, 5:], y[:, 5:], w[:, 5:], c)
    assert np.allclose(reg.factor_ret, ref.factor_ret, rtol=1e-12)
    assert np.allclose(reg.noise, ref.noise, rtol=1e-10)
    assert np.allclose(reg.residual[0, 5:], ref.residual[0], atol=1e-15)
    assert np.allclose(reg.residual[0, :4], y[0, :4] - x[0, :4] @ reg.factor_ret[0], atol=1e-15)
    assert np.isnan(reg.residual[0, 4]) and (reg.leverage[0, :4] == 0).all()
    assert np.isnan(constrained_wls(x, y, w, c).residual[0, :5]).all()  # the default


def test_group_shrinkage_pulls_outliers_toward_their_size_group():
    rng = np.random.default_rng(0)
    cap = np.exp(rng.normal(0, 1, (1, 200)))
    sigma = rng.uniform(0.2, 0.3, (1, 200))
    sigma[0, 0] = 2.0
    sigma[0, 1] = np.nan
    out = group_shrink(sigma, cap, q=0.1)
    assert out[0, 0] < 2.0 and np.isnan(out[0, 1])
    assert np.abs(out[0, 2:] - sigma[0, 2:]).max() < 0.05
    assert group_shrink(sigma, cap, q=0.0) is sigma


def test_decay_is_a_half_life():
    assert decay(10) ** 10 == pytest.approx(0.5)
    with pytest.raises(ValueError):
        decay(0)
