"""The two baselines: a statistical (PCA) factor model and Ledoit-Wolf shrinkage.

Both are fitted on a trailing window of daily returns ending on the forecast
day, hold no state, and come out in the same factor form as the fundamental
model, so the consumer cannot tell them apart. Neither forms a stock-by-stock
matrix: the work is on the (days, stocks) return block and on Gram matrices
of its smaller side.

Both read returns through the same screen as the fundamental model
(:func:`openharvest.risk.stats.screen_returns` with the default settings), so
a bad print cannot enter one model and not another. A stock that never moves
in the window has no variance to estimate: it gets a floor,
``FLOOR_FRAC`` of the median stock's variance, all of it specific, and is
counted in ``floored``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np

from ..interfaces import FactorRisk
from .panel import Panel
from .stats import TRADING_DAYS, Bools, Floats, Ints, screen_returns

MIN_ROWS = 60  # a window shorter than this is refused
MIN_OBS = 20  # a stock with fewer returns in the window gets the stated fallback
FLOOR_FRAC = 0.01  # variance floor, as a share of the median stock's variance


def screened(panel: Panel) -> Floats:
    """The panel's returns after the screen every model applies (default settings)."""
    out, _, _, _ = screen_returns(
        panel.ret, panel.explained, panel.flagged, hold=1.0, clip_mads=10.0, clip_floor=0.10
    )
    return out


@dataclass(frozen=True)
class Window:
    """Demeaned returns of the stocks asked for, over the trailing window."""

    x: Floats  # (rows, stocks); zero where a return is missing, rescaled (see below)
    seen: Bools  # (rows, stocks): the return was there
    nobs: Ints  # returns per stock
    full: Bools  # the stock has enough returns to take part in the estimate


def trailing_window(
    panel: Panel, t: int, length: int, idx: Ints, min_frac: float, ret: Floats | None = None
) -> Window:
    """Rows ``t - length + 1 .. t`` of the returns, nothing later.

    ``ret`` replaces the panel's returns (the models pass the screened ones).

    Each stock is demeaned over its own returns. A missing return becomes a
    zero deviation and the stock's column is scaled by ``sqrt(rows / nobs)``,
    so its sample variance is unbiased by the gaps. Covariances with such a
    stock are approximate; ``full`` marks stocks with at least ``min_frac`` of
    the window, and only those shape the estimate.
    """
    lo = max(1, t - length + 1)
    r = (panel.ret if ret is None else ret)[lo : t + 1][:, idx]
    rows = r.shape[0]
    if rows < MIN_ROWS:
        raise LookupError(f"only {rows} days of returns before {panel.dates[t]}")
    seen = np.isfinite(r)
    nobs = seen.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(seen, r, 0.0).sum(axis=0) / nobs
        x = np.where(seen, r - mean, 0.0) * np.sqrt(rows / np.maximum(nobs, 1))
    full = nobs >= max(MIN_OBS, int(np.ceil(min_frac * rows)))
    return Window(x=x, seen=seen, nobs=nobs.astype(np.int64), full=full)


def _alive(panel: Panel, t: int) -> Bools:
    out: Bools = panel.rows(t, t + 1).listed[0]
    return out


def _columns(panel: Panel, t: int, idx: Ints | None) -> Ints:
    alive = _alive(panel, t)
    if idx is None:
        return np.flatnonzero(alive)
    cols = np.asarray(idx, dtype=np.int64)
    if not alive[cols].all():
        gone = panel.sids[cols[~alive[cols]]].tolist()
        raise LookupError(f"not trading on {panel.dates[t]}: securities {gone[:8]}")
    return cols


@dataclass(frozen=True)
class PCAParams:
    n_factors: int = 10
    window: int = 504
    iterations: int = 2  # reweighting passes by specific volatility; 0 is plain PCA
    min_frac: float = 0.5


def pca_factors(x: Floats, k: int, iterations: int) -> tuple[Floats, Floats, Floats]:
    """Factor returns, loadings and specific variances from a (rows, stocks) block.

    Asymptotic principal components: the factors are the leading eigenvectors
    of the rows-by-rows matrix when there are more stocks than days, and come
    from the stocks-by-stocks one otherwise. Each pass divides every stock by
    its specific volatility from the pass before, so noisy stocks do not
    steer the factors. Factor returns are scaled to unit daily variance.
    """
    rows, n = x.shape
    k = min(k, rows - 1, n)
    scale = np.ones(n)
    for _ in range(iterations + 1):
        xs = x / scale
        if n >= rows:
            vals, vecs = np.linalg.eigh(xs @ xs.T)
            f = vecs[:, -k:][:, ::-1] * np.sqrt(rows)
        else:
            vals, vecs = np.linalg.eigh(xs.T @ xs)
            f = xs @ vecs[:, -k:][:, ::-1]
            norm = np.sqrt((f * f).sum(axis=0) / rows)
            f = f / np.where(norm > 0, norm, 1.0)
        load = x.T @ f / rows  # f'f / rows is the identity
        resid = x - f @ load.T
        spec = (resid * resid).sum(axis=0) / max(rows - k, 1)
        floor = max(float(np.median(spec)) * 1e-6, 1e-300)
        scale = np.sqrt(np.maximum(spec, floor))
    return f, load, spec


@dataclass
class PCAModel:
    """Statistical factor model on a trailing window."""

    panel: Panel
    params: PCAParams = field(default_factory=PCAParams)
    name: str = "pca"
    fallbacks: int = 0  # stocks given average loadings, summed over calls
    floored: int = 0  # specific variances raised to the floor, summed over calls
    _ret: Floats | None = None

    def returns(self) -> Floats:
        if self._ret is None:
            self._ret = screened(self.panel)
        return self._ret

    def covered(self, t: int) -> Bools:
        return _alive(self.panel, t)

    def risk_at(self, t: int, idx: Ints | None = None) -> FactorRisk:
        p = self.params
        cols = _columns(self.panel, t, idx)
        w = trailing_window(self.panel, t, p.window, cols, p.min_frac, self.returns())
        if w.full.sum() <= p.n_factors:
            raise LookupError(f"too few stocks with history on {self.panel.dates[t]}")
        f, load_full, spec_full = pca_factors(w.x[:, w.full], p.n_factors, p.iterations)
        k = f.shape[1]
        n = len(cols)
        load = np.zeros((n, k))
        spec = np.zeros(n)
        load[w.full] = load_full
        spec[w.full] = spec_full
        # Short histories: regress on the factor returns over the days they have.
        short = np.flatnonzero(~w.full & (w.nobs >= MIN_OBS))
        if len(short):
            rows = f.shape[0]
            raw = w.x[:, short] / np.sqrt(rows / w.nobs[short])  # undo the gap scaling
            seen = w.seen[:, short].astype(np.float64)
            gram = np.einsum("tk,tn,tl->nkl", f, seen, f) + 1e-9 * np.eye(k)
            rhs = np.einsum("tk,tn->nk", f, raw)
            b = np.linalg.solve(gram, rhs[:, :, None])[:, :, 0]
            res = (raw - f @ b.T) * seen
            load[short] = b
            spec[short] = (res * res).sum(axis=0) / np.maximum(w.nobs[short] - k, 1)
        # Almost no history: the average stock. Counted.
        none = np.flatnonzero(~w.full & (w.nobs < MIN_OBS))
        if len(none):
            load[none] = load_full.mean(axis=0)
            spec[none] = np.median(spec_full)
            self.fallbacks += len(none)
        # A stock that never moved, or that the factors fit exactly, would
        # come out riskless. Counted.
        own = (w.x[:, w.full] ** 2).mean(axis=0)
        floor = FLOOR_FRAC * float(np.median(own[own > 0])) if (own > 0).any() else 0.0
        low = spec < floor
        spec[low] = floor
        self.floored += int(low.sum())
        return FactorRisk(
            as_of=self.panel.dates[t],
            symbols=tuple(str(s) for s in self.panel.sids[cols].tolist()),
            factors=tuple(f"pc_{i + 1}" for i in range(k)),
            exposures=load,
            factor_cov=np.eye(k) * TRADING_DAYS,
            specific_var=spec * TRADING_DAYS,
        )

    def factor_returns(self, t: int) -> tuple[list[date], Floats]:
        """In-window factor returns of the fit at ``t`` (unit daily variance)."""
        p = self.params
        cols = _columns(self.panel, t, None)
        w = trailing_window(self.panel, t, p.window, cols, p.min_frac, self.returns())
        f, _, _ = pca_factors(w.x[:, w.full], p.n_factors, p.iterations)
        return self.panel.dates[t - f.shape[0] + 1 : t + 1], f


@dataclass(frozen=True)
class ShrinkageParams:
    window: int = 252
    min_frac: float = 0.5


@dataclass(frozen=True)
class Shrinkage:
    """The pieces of a constant-correlation shrinkage estimate, daily units."""

    delta: float  # weight on the target
    rbar: float  # average sample correlation
    var: Floats  # sample variances


def ledoit_wolf_cc(x: Floats) -> Shrinkage:
    """Optimal shrinkage toward the constant-correlation target (Ledoit and Wolf 2004).

    ``x`` is (rows, stocks), demeaned. The estimate is
    ``delta * target + (1 - delta) * sample`` with the sample covariance
    ``x'x / rows``. Every sum over pairs of stocks in the paper's formulas is
    rearranged into sums over days, so the cost is rows squared times stocks
    and no stocks-by-stocks matrix is formed. ``tests/test_risk_baselines.py``
    checks this against the formulas written out densely.
    """
    rows, n = x.shape
    var = (x * x).sum(axis=0) / rows
    sd = np.sqrt(var)
    if n < 2 or (sd <= 0).any():
        # ShrinkageModel takes stocks that never move out before calling this.
        raise ValueError("shrinkage needs at least two stocks, each with some variance")
    gram = x @ x.T  # (rows, rows)
    s_norm2 = float((gram * gram).sum()) / rows**2  # squared Frobenius norm of the sample
    sum_var2 = float((var * var).sum())
    zsum = (x / sd).sum(axis=1)
    rbar = (float(zsum @ zsum) / rows - n) / (n * (n - 1))
    a = x @ sd  # (rows,): sum over stocks of sd_j x_jt
    x2 = x * x
    pi_diag = (x2 * x2).sum(axis=0) / rows - var * var  # per stock
    pi_hat = float((x2.sum(axis=1) ** 2).sum()) / rows - s_norm2
    q = ((x2 - var) * x * a[:, None]).sum(axis=0) / rows
    rho_hat = float(pi_diag.sum()) + rbar * float(((q - sd * pi_diag) / sd).sum())
    cross = float(a @ a) / rows  # sum over pairs of sd_i s_ij sd_j
    gamma_hat = (
        rbar**2 * (float(var.sum()) ** 2 - sum_var2)
        - 2.0 * rbar * (cross - sum_var2)
        + (s_norm2 - sum_var2)
    )
    kappa = (pi_hat - rho_hat) / gamma_hat if gamma_hat > 0 else 0.0
    delta = float(min(1.0, max(0.0, kappa / rows)))
    return Shrinkage(delta=delta, rbar=float(rbar), var=var)


@dataclass
class ShrinkageModel:
    """Ledoit-Wolf constant-correlation shrinkage, expressed in factor form.

    ``delta * target + (1 - delta) * x'x / rows`` is exactly a factor model:
    one factor per day of the window with exposures ``x' / sqrt(rows)`` and
    variance ``1 - delta``, one more with exposures equal to the volatilities
    and variance ``delta * rbar``, and specific variances
    ``delta * (1 - rbar) * var``. When there are fewer stocks than days the
    day factors are rotated into as many factors as stocks. So the seam
    carries it exactly; what it costs is the number of factors.
    """

    panel: Panel
    params: ShrinkageParams = field(default_factory=ShrinkageParams)
    name: str = "ledoit_wolf"
    fallbacks: int = 0  # stocks given the target only, summed over calls
    negative_rbar: int = 0  # fits whose average correlation was negative and set to zero
    floored: int = 0  # stocks that never moved in the window, given the floor
    _ret: Floats | None = None

    def returns(self) -> Floats:
        if self._ret is None:
            self._ret = screened(self.panel)
        return self._ret

    def covered(self, t: int) -> Bools:
        return _alive(self.panel, t)

    def risk_at(self, t: int, idx: Ints | None = None) -> FactorRisk:
        p = self.params
        cols = _columns(self.panel, t, idx)
        w = trailing_window(self.panel, t, p.window, cols, p.min_frac, self.returns())
        own = (w.x * w.x).mean(axis=0)
        moving = own[w.full & (own > 0)]
        floor = FLOOR_FRAC * float(np.median(moving)) if len(moving) else 0.0
        flat = w.nobs >= MIN_OBS
        flat &= own <= floor * 1e-6
        full = w.full & ~flat
        w = Window(x=w.x, seen=w.seen, nobs=w.nobs, full=full)
        xf = w.x[:, w.full]
        est = ledoit_wolf_cc(xf)
        rbar = est.rbar
        if rbar < 0:  # a negative common factor variance cannot be carried; counted
            rbar = 0.0
            self.negative_rbar += 1
        rows, m = xf.shape
        n = len(cols)
        if m < rows:
            vals, vecs = np.linalg.eigh(xf.T @ xf / rows)
            keep = vals > max(float(vals[-1]), 0.0) * 1e-12
            sample = vecs[:, keep] * np.sqrt(vals[keep])
        else:
            sample = xf.T / np.sqrt(rows)
        k = sample.shape[1]
        expo = np.zeros((n, k + 1))
        sd = np.zeros(n)
        sd[w.full] = np.sqrt(est.var)
        expo[w.full, :k] = sample
        spec = est.delta * (1.0 - rbar) * sd * sd
        # Too little history: the median volatility, the target's correlation
        # scaled by delta with everything else, and the rest specific. Counted.
        thin = np.flatnonzero(~w.full & ~flat)
        if len(thin):
            sd[thin] = np.median(np.sqrt(est.var))
            spec[thin] = (1.0 - est.delta * rbar) * sd[thin] ** 2
            self.fallbacks += len(thin)
        expo[:, k] = sd
        # Never moved in the window: the floor, uncorrelated with everything. Counted.
        if flat.any():
            expo[flat] = 0.0
            spec[flat] = floor
            self.floored += int(flat.sum())
        cov = np.eye(k + 1) * (1.0 - est.delta)
        cov[k, k] = est.delta * rbar
        return FactorRisk(
            as_of=self.panel.dates[t],
            symbols=tuple(str(s) for s in self.panel.sids[cols].tolist()),
            factors=(*(f"sample_{i + 1}" for i in range(k)), "common"),
            exposures=expo,
            factor_cov=cov * TRADING_DAYS,
            specific_var=spec * TRADING_DAYS,
        )
