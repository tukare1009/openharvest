"""Cross-sectional and time-series building blocks, batched over days.

Arrays are (days, stocks) or (days, stocks, factors). A NaN means "not there":
a stock that is not trading, a descriptor that is not known. Nothing here
loops over stocks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]
Bools = NDArray[np.bool_]
Ints = NDArray[np.int64]

TRADING_DAYS = 252.0


def decay(half_life: float) -> float:
    """The daily weight multiplier of an exponential window with this half-life."""
    if half_life <= 0:
        raise ValueError("a half-life must be positive")
    return float(0.5 ** (1.0 / half_life))


def _moments(x: Floats, ok: Bools, w: Floats | None = None) -> tuple[Floats, Floats]:
    """Row-wise mean and standard deviation of ``x`` over ``ok``, optionally
    weighting the mean. Rows with nothing in them give NaN."""
    xs = np.where(ok, x, 0.0)
    n = ok.sum(axis=1).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        if w is None:
            mean = xs.sum(axis=1) / n
        else:
            ws = np.where(ok, w, 0.0)
            mean = (xs * ws).sum(axis=1) / ws.sum(axis=1)
        plain = xs.sum(axis=1) / n
        var = (np.where(ok, (x - plain[:, None]) ** 2, 0.0)).sum(axis=1) / n
    return mean, np.sqrt(var)


def row_median(x: Floats, count: Ints) -> Floats:
    """Median of the finite entries of each row (NaN rows give NaN)."""
    ordered = np.sort(x, axis=1)  # NaN sorts last
    last = np.maximum(count - 1, 0)
    lo = np.take_along_axis(ordered, (last // 2)[:, None], axis=1)[:, 0]
    hi = np.take_along_axis(ordered, ((last + 1) // 2)[:, None], axis=1)[:, 0]
    out: Floats = np.where(count > 0, 0.5 * (lo + hi), np.nan)
    return out


ROBUST_CLIP = 5.2  # in median absolute deviations: about 3.5 standard deviations if normal


def standardize(
    x: Floats, cap: Floats, *, clip: float = 3.0, passes: int = 2, cover: Bools | None = None
) -> Floats:
    """Winsorize and standardize a descriptor across stocks, one row per day.

    A stock counts on a day when its descriptor and its market cap are finite.
    Outliers are pulled in twice over. First to the median plus or minus
    ``ROBUST_CLIP`` median absolute deviations, which a gross error cannot
    move (skipped on a day when more than half the values are equal, where
    that deviation is zero). Then, ``passes`` times, to the equal-weighted
    mean plus or minus ``clip`` standard deviations. The result has a
    cap-weighted mean of zero and an equal-weighted standard deviation of
    one; stocks that do not count are NaN. A day on which the descriptor does
    not vary gives zeros.

    ``cover`` marks further stocks (ones with no market cap) that are scored
    on the scale the counting stocks set: same clips, same mean, same spread.
    They take no part in any of the statistics.
    """
    if x.shape != cap.shape or x.ndim != 2:
        raise ValueError("descriptor and cap must both be (days, stocks)")
    ok = np.isfinite(x) & np.isfinite(cap) & (cap > 0)
    z = np.where(ok, x, np.nan)
    extra = None if cover is None else cover & ~ok & np.isfinite(x)
    side = None if extra is None else np.where(extra, x, np.nan)
    count = ok.sum(axis=1)
    with np.errstate(invalid="ignore"):
        med = row_median(z, count)
        mad = row_median(np.abs(z - med[:, None]), count)
        wide = np.where(mad > 0, ROBUST_CLIP * mad, np.inf)
        z = np.clip(z, (med - wide)[:, None], (med + wide)[:, None])
        if side is not None:
            side = np.clip(side, (med - wide)[:, None], (med + wide)[:, None])
    for _ in range(passes):
        mean, sd = _moments(z, ok)
        lo, hi = mean - clip * sd, mean + clip * sd
        z = np.clip(z, lo[:, None], hi[:, None])
        if side is not None:
            with np.errstate(invalid="ignore"):
                side = np.clip(side, lo[:, None], hi[:, None])
    wmean, sd = _moments(z, ok, cap)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (z - wmean[:, None]) / sd[:, None]
    flat = ok & ~np.isfinite(out)  # no spread on the day: every stock is the average
    out[flat] = 0.0
    out[~ok] = np.nan
    if side is not None and extra is not None:
        with np.errstate(invalid="ignore", divide="ignore"):
            scored = (side - wmean[:, None]) / sd[:, None]
        scored[~np.isfinite(scored)] = 0.0
        out = np.where(extra, scored, out)
    return out


def screen_returns(
    ret: Floats,
    explained: Bools | None,
    flagged: Bools | None = None,
    *,
    hold: float,
    clip_mads: float,
    clip_floor: float,
) -> tuple[Floats, Floats, Bools, Bools]:
    """Screen a block of daily returns before anything is estimated from them.

    Two steps, per day.

    1. *Held for review.* A return beyond ``hold`` in either direction on a
       log scale (``hold = 1`` means above +100% or below -50%) that no
       corporate action explains (``explained`` marks stock-days with one) is
       taken out: the stock has no return that day. It is not clipped, because
       a bad print says nothing about the size of the true move. So is any
       return the data layer has ``flagged`` as not to be trusted.
    2. *Clipped.* What is left is pulled in to the day's median plus or minus
       ``clip_mads`` robust standard deviations (1.4826 times the median
       absolute deviation), and never to less than ``clip_floor``.

    Returns the screened returns, the returns with only step 1 applied, and
    the masks of held and clipped stock-days.
    """
    r = np.array(ret, dtype=np.float64, copy=True)
    fin = np.isfinite(r)
    with np.errstate(invalid="ignore", divide="ignore"):
        size = np.abs(np.log1p(np.where(fin & (r > -1.0), r, 0.0)))
    size = np.where(fin & (r <= -1.0), np.inf, size)
    held = fin & (size > np.log1p(hold))
    if explained is not None:
        held &= ~explained
    if flagged is not None:
        held |= fin & flagged
    r[held] = np.nan
    kept = r.copy()
    ok = np.isfinite(r)
    count = ok.sum(axis=1)
    with np.errstate(invalid="ignore"):
        med = row_median(r, count)
        mad = row_median(np.abs(r - med[:, None]), count)
        bound = np.maximum(clip_mads * 1.4826 * mad, clip_floor)
        lo, hi = (med - bound)[:, None], (med + bound)[:, None]
        clipped = ok & ((r < lo) | (r > hi))
        r = np.where(clipped, np.clip(r, lo, hi), r)
    return r, kept, held, clipped


def impute_by_sector(
    z: Floats, cap: Floats, onehot: Floats, *, cover: Bools | None = None
) -> tuple[Floats, Bools]:
    """Fill a missing standardized exposure with its sector's cap-weighted mean.

    Applies to stocks that have a cap but no descriptor. A sector with no
    known value on the day falls back to zero, which is the cap-weighted
    market mean. Returns the filled array and the mask of filled entries
    among stocks with a cap, so the rate can be reported. ``cover`` marks
    further stocks (no cap) that keep their own value when they have one and
    take the same sector mean when they do not; they never move the mean.
    """
    member = np.isfinite(cap) & (cap > 0)
    known = member & np.isfinite(z)
    w = np.where(known, cap, 0.0)
    num = (np.where(known, z, 0.0) * w) @ onehot  # (days, sectors)
    den = w @ onehot
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(den > 0, num / den, 0.0)
    fill = mean @ onehot.T  # (days, stocks): each stock's sector mean
    missing = member & ~known
    out = np.where(missing, fill, z)
    out[~member] = np.nan
    if cover is not None:
        extra = cover & ~member
        out = np.where(extra, np.where(np.isfinite(z), z, fill), out)
    return out, missing


def residualize(
    y: Floats, xs: tuple[Floats, ...], cap: Floats, *, cover: Bools | None = None
) -> Floats:
    """Residual of ``y`` on ``xs`` and a constant, per day, weighted by root cap.

    Stocks missing any input keep NaN. Used to take the part of one
    standardized descriptor that others already explain out of it. ``cover``
    marks stocks with no cap that get a residual from the fitted line without
    taking part in the fit (a missing regressor counts as zero for them).
    """
    ok = np.isfinite(y) & np.isfinite(cap) & (cap > 0)
    for x in xs:
        ok &= np.isfinite(x)
    w = np.where(ok, np.sqrt(np.where(ok, cap, 1.0)), 0.0)
    cols = [np.where(ok, 1.0, 0.0)] + [np.where(ok, x, 0.0) for x in xs]
    design = np.stack(cols, axis=2)  # (days, stocks, 1 + len(xs))
    yy = np.where(ok, y, 0.0)
    dw = design * w[:, :, None]
    a = dw.transpose(0, 2, 1) @ design
    b = (dw.transpose(0, 2, 1) @ yy[:, :, None])[:, :, 0]
    k = a.shape[1]
    a = a + 1e-12 * (np.trace(a, axis1=1, axis2=2)[:, None, None] + 1e-300) * np.eye(k)
    coef = np.linalg.solve(a, b[:, :, None])[:, :, 0]
    out: Floats = yy - (design @ coef[:, :, None])[:, :, 0]
    out[~ok] = np.nan
    if cover is not None:
        extra = cover & ~ok & np.isfinite(y)
        cols2 = [np.ones_like(y)] + [np.where(np.isfinite(x), x, 0.0) for x in xs]
        fitted = (np.stack(cols2, axis=2) @ coef[:, :, None])[:, :, 0]
        out = np.where(extra, np.where(extra, y, 0.0) - fitted, out)
    return out


@dataclass(frozen=True)
class Regression:
    """Per-day constrained regressions over a block of days."""

    factor_ret: Floats  # (days, factors); NaN on a day that was not estimated
    residual: Floats  # (days, stocks); NaN where the stock has no return to explain
    estimated: Bools  # (days,)
    live: Bools  # (days, factors): the factor had exposure on the day and was estimated
    leverage: Floats  # (days, stocks): how much of each stock's return its own fit absorbs
    noise: Floats  # (days, factors, factors): sampling covariance of the factor returns
    singular: int  # days that needed the least-squares fallback


def constrained_wls(
    x: Floats,
    y: Floats,
    w: Floats,
    c: Floats,
    *,
    min_extra: int = 5,
    exposed: Bools | None = None,
) -> Regression:
    """Weighted least squares per day with one linear constraint ``c'f = 0``.

    ``x`` is (days, stocks, factors), ``y`` and ``w`` (days, stocks) with zero
    weight for a stock that takes no part, ``c`` (days, factors). The solve is
    the bordered (KKT) system, so no factor is singled out for elimination. A
    factor with no weighted exposure on a day (an empty sector) gets a return
    of exactly zero. A day with fewer weighted stocks than live factors plus
    ``min_extra`` is not estimated: its returns are NaN and it is flagged.

    With ``G`` the factor block of the inverse KKT matrix, the factor returns
    are ``f = G X'W y`` and the factor portfolios are ``P = G X'W``. From them
    come each stock's leverage ``h = w x'G x`` and the
    heteroskedasticity-consistent sampling covariance of the factor returns,
    ``P diag(u^2 / (1 - h)) P'``: the part of their variance that is stock
    noise passing through the regression, not factor risk. Neither needs the
    portfolios themselves, only products of the size of ``X'WX``.

    ``exposed`` marks every stock with a return to explain (default: the ones
    with weight). A stock that is exposed but has no weight gets a residual
    against factor returns it had no part in, with leverage zero.
    """
    t, n, k = x.shape
    xw = x * w[:, :, None]
    xwt = xw.transpose(0, 2, 1)
    a = xwt @ x  # (days, k, k)
    b = (xwt @ y[:, :, None])[:, :, 0]
    diag = np.einsum("tkk->tk", a)
    dead = diag <= 0.0
    live = k - dead.sum(axis=1)
    used = (w > 0).sum(axis=1)
    good = used >= live + min_extra
    kkt = np.zeros((t, k + 1, k + 1))
    kkt[:, :k, :k] = a
    idx = np.arange(k)
    kkt[:, idx, idx] += dead  # a dead factor's row becomes f = 0
    cc = np.where(dead, 0.0, c)
    kkt[:, :k, k] = cc
    kkt[:, k, :k] = cc
    no_constraint = ~cc.any(axis=1)
    kkt[no_constraint, k, k] = 1.0  # nothing to constrain: the multiplier is zero
    kkt[~good] = np.eye(k + 1)
    singular = 0
    try:
        inv = np.linalg.inv(kkt)
    except np.linalg.LinAlgError:
        inv = np.empty_like(kkt)
        for i in range(t):
            try:
                inv[i] = np.linalg.inv(kkt[i])
            except np.linalg.LinAlgError:
                inv[i] = np.linalg.pinv(kkt[i])
                singular += 1
    g = inv[:, :k, :k]
    f = (g @ b[:, :, None])[:, :, 0]
    resid = y - (x @ f[:, :, None])[:, :, 0]
    xg = x @ g
    lever = w * (xg * x).sum(axis=2)
    unweighted = (w <= 0) | ~good[:, None]
    out_of = unweighted if exposed is None else ~exposed | ~good[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        u2 = np.where(unweighted | (lever >= 1.0 - 1e-9), 0.0, resid * resid / (1.0 - lever))
    # P diag(u2) P' = G (X'W diag(u2) W X) G'
    meat = (xw * u2[:, :, None]).transpose(0, 2, 1) @ xw
    noise = g @ meat @ g.transpose(0, 2, 1)
    noise = 0.5 * (noise + noise.transpose(0, 2, 1))
    resid[out_of] = np.nan
    lever[out_of] = np.nan
    f[~good] = np.nan
    noise[~good] = np.nan
    return Regression(f, resid, good, ~dead & good[:, None], lever, noise, singular)


def newey_west(sums: Floats, weights: Floats) -> Floats:
    """Bartlett-weighted long-run covariance from lagged moment sums.

    ``sums[l]`` is the weighted sum of ``f_t f_{t-l}'`` and ``weights[l]`` the
    sum of the weights behind it: one number per lag, or one per pair of
    factors when factors have different histories. With no lags this is the
    plain weighted covariance. An entry with no observations contributes
    nothing. This is the only implementation; the model calls it.
    """
    lags = sums.shape[0] - 1
    w = np.broadcast_to(
        weights.reshape(weights.shape + (1,) * (sums.ndim - weights.ndim)), sums.shape
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.where(w > 0, sums / np.where(w > 0, w, 1.0), 0.0)
    out: Floats = c[0].copy()
    for lag in range(1, lags + 1):
        out = out + (1.0 - lag / (lags + 1.0)) * (c[lag] + np.swapaxes(c[lag], -1, -2))
    return out


def subtract_psd(cov: Floats, noise: Floats, *, floor: float) -> Floats:
    """``cov - noise`` for positive semi-definite ``cov``, kept positive semi-definite.

    In the coordinates where ``cov`` is the identity the subtraction is
    ``I - M`` with ``M = cov^(-1/2) noise cov^(-1/2)``; each eigenvalue of
    that is held at or above ``floor`` (no direction loses more than
    ``1 - floor`` of its variance) and the result is mapped back. Where
    nothing reaches the floor this is exactly ``cov - noise``. Batched over
    leading axes.
    """
    sym = 0.5 * (cov + np.swapaxes(cov, -1, -2))
    vals, vecs = np.linalg.eigh(sym)
    top = np.maximum(vals.max(axis=-1, keepdims=True), 1e-300)
    pos = vals > 1e-12 * top
    root = np.sqrt(np.where(pos, vals, 0.0))
    with np.errstate(divide="ignore"):
        inv_root = np.where(pos, 1.0 / np.where(pos, root, 1.0), 0.0)
    vt = np.swapaxes(vecs, -1, -2)
    half = (vecs * root[..., None, :]) @ vt
    inv_half = (vecs * inv_root[..., None, :]) @ vt
    m = inv_half @ noise @ inv_half
    lam, q = np.linalg.eigh(0.5 * (m + np.swapaxes(m, -1, -2)))
    core = (q * np.maximum(1.0 - lam, floor)[..., None, :]) @ np.swapaxes(q, -1, -2)
    out = half @ core @ half
    return 0.5 * (out + np.swapaxes(out, -1, -2))


def psd_floor(cov: Floats) -> tuple[Floats, Bools]:
    """Symmetrize and clip negative eigenvalues to zero.

    Returns the matrices and which of them had an eigenvalue below zero by
    more than rounding (1e-10 of the largest)."""
    sym = 0.5 * (cov + np.swapaxes(cov, -1, -2))
    vals, vecs = np.linalg.eigh(sym)
    scale = np.maximum(np.abs(vals).max(axis=-1), 1e-300)
    bad = vals.min(axis=-1) < -1e-10 * scale
    out = (vecs * np.maximum(vals, 0.0)[..., None, :]) @ np.swapaxes(vecs, -1, -2)
    out = np.where(bad[..., None, None], 0.5 * (out + np.swapaxes(out, -1, -2)), sym)
    return out, bad


def group_shrink(sigma: Floats, cap: Floats, *, q: float, groups: int = 10) -> Floats:
    """Shrink each stock's volatility toward the cap-weighted mean of its size group.

    Per day, stocks with a finite ``sigma`` are cut into ``groups`` by market
    cap. The weight on the group mean is ``q|s - m| / (D + q|s - m|)`` with
    ``D`` the spread within the group, so estimates far from their peers are
    pulled in hardest. ``q = 0`` returns the input.
    """
    if q <= 0:
        return sigma
    ok = np.isfinite(sigma) & np.isfinite(cap) & (cap > 0)
    t, n = sigma.shape
    count = ok.sum(axis=1)
    order = np.argsort(np.where(ok, cap, np.inf), axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(n), (t, n)), axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        grp = np.minimum((rank * groups) // np.maximum(count, 1)[:, None], groups - 1)
    key = (np.arange(t)[:, None] * groups + grp)[ok]
    s, w = sigma[ok], cap[ok]
    size = t * groups
    wsum = np.bincount(key, weights=w, minlength=size)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.bincount(key, weights=w * s, minlength=size) / wsum
        cnt = np.bincount(key, minlength=size)
        spread = np.sqrt(np.bincount(key, weights=(s - mean[key]) ** 2, minlength=size) / cnt)
        gap = q * np.abs(s - mean[key])
        v = np.where(gap > 0, gap / (spread[key] + gap), 0.0)
    out = sigma.copy()
    out[ok] = v * mean[key] + (1.0 - v) * s
    return out
