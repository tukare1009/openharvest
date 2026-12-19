"""A seeded factor market with style factors, regimes, listings and gaps.

``openharvest.synthetic`` gives a market, sectors and stock noise. A risk
model also has to cope with style factors that carry risk, volatility that
changes over time, stocks that list and delist, and descriptors that are
missing. This generator has all of those and keeps the truth: the factor
returns it drew and the covariance of the next day's returns on every day.

The numbers are plausible, not calibrated. Nothing measured here says
anything about real markets; it says whether the estimator finds what was
put in.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from ..interfaces import FactorRisk
from ..synthetic import business_days
from .panel import Panel
from .stats import TRADING_DAYS, Floats, Ints, standardize

TRUE_STYLES = ("size", "beta", "value", "quality")
RAW_STYLES = ("value", "quality")


@dataclass(frozen=True)
class SimSpec:
    n_stocks: int = 500
    n_days: int = 1512
    seed: int = 0
    n_sectors: int = 10
    start: date = date(2010, 1, 4)
    market_vol: float = 0.16
    sector_vol: float = 0.08
    style_vol: tuple[float, float, float, float] = (0.03, 0.05, 0.03, 0.02)
    style_corr: float = 0.2  # scale of the random correlations among style factors
    # Spread of market betas across stocks: the beta factor's return is this
    # times the market's, plus its own piece with the volatility in style_vol.
    beta_spread: float = 0.3
    stock_vol: tuple[float, float] = (0.15, 0.45)
    regime_vol: float = 0.0  # stationary spread of log volatility; 0 keeps it constant
    regime_half_life: float = 60.0
    factor_ar: float = 0.0  # first-order serial correlation of factor returns
    entry_frac: float = 0.0  # share of stocks that list after the first day
    exit_frac: float = 0.0  # share that delist before the last day
    missing_ret: float = 0.0  # chance that a stock has no price on a day
    missing_raw: float = 0.0  # share of stocks with no raw descriptors in their first year
    extra_raw: int = 0  # raw descriptors that carry no factor: sizes a realistic model
    keep_truth: bool = True  # False drops the true exposure history (large at full size)


@dataclass(frozen=True)
class SimMarket:
    spec: SimSpec
    panel: Panel
    factors: tuple[str, ...]  # true factors: market, sectors, TRUE_STYLES
    factor_ret: Floats  # (days, factors): the true factor return of each day
    factor_cov: Floats  # annual covariance of factor returns at unit regime
    stock_vol: Floats  # annual specific volatility at unit regime
    regime: Floats  # (days,): volatility multiplier of each day's returns
    exposures: Floats | None  # (days, stocks, factors): X_t that generates day t + 1
    alive: np.ndarray  # (days, stocks) bool

    def truth(self, t: int, idx: Ints | None = None) -> FactorRisk:
        """The true annualized covariance of the returns of day ``t + 1``."""
        if self.exposures is None:
            raise ValueError("this market was generated without its truth")
        if t + 1 >= len(self.regime):
            raise IndexError("the last day has no next day")
        cols = np.arange(self.panel.n_stocks) if idx is None else np.asarray(idx)
        if not self.alive[t][cols].all():
            raise LookupError("a requested stock is not listed on that day")
        g2 = float(self.regime[t + 1] ** 2)
        return FactorRisk(
            as_of=self.panel.dates[t],
            symbols=tuple(str(s) for s in self.panel.sids[cols].tolist()),
            factors=self.factors,
            exposures=np.ascontiguousarray(self.exposures[t][cols]),
            factor_cov=self.factor_cov * g2,
            specific_var=self.stock_vol[cols] ** 2 * g2,
        )


def simulate(spec: SimSpec | None = None) -> SimMarket:
    """Generate the market day by day (exposures depend on past returns through size)."""
    s = spec or SimSpec()
    rng = np.random.default_rng(s.seed)
    n, t_n, j = s.n_stocks, s.n_days, s.n_sectors
    n_style = len(TRUE_STYLES)
    k = 1 + j + n_style
    sector = rng.integers(0, j, n)
    onehot = np.zeros((n, j))
    onehot[np.arange(n), sector] = 1.0
    sigma = rng.uniform(*s.stock_vol, n)
    beta_raw = rng.normal(1.0, 0.3, n)

    # Factor covariance: market and sectors independent, styles mildly correlated.
    a = rng.normal(size=(n_style, n_style)) * s.style_corr
    c = np.eye(n_style) + a @ a.T
    d = np.sqrt(np.diag(c))
    c = c / np.outer(d, d)
    sv = np.asarray(s.style_vol)
    f_cov = np.zeros((k, k))
    f_cov[0, 0] = s.market_vol**2
    f_cov[np.arange(1, 1 + j), np.arange(1, 1 + j)] = s.sector_vol**2
    f_cov[1 + j :, 1 + j :] = c * np.outer(sv, sv)
    # A stock with beta one spread above the average earns that much more of
    # the market's return: the beta factor moves with the market.
    ib = 1 + j + TRUE_STYLES.index("beta")
    f_cov[ib, ib] += (s.beta_spread * s.market_vol) ** 2
    f_cov[0, ib] = f_cov[ib, 0] = s.beta_spread * s.market_vol**2
    chol = np.linalg.cholesky(f_cov + 1e-18 * np.eye(k))

    # Lives: who is listed when.
    first = np.zeros(n, dtype=np.int64)
    last = np.full(n, t_n, dtype=np.int64)
    late = rng.random(n) < s.entry_frac
    first[late] = rng.integers(1, max(2, t_n - 60), late.sum())
    gone = rng.random(n) < s.exit_frac
    last[gone] = np.minimum(t_n, first[gone] + rng.integers(60, max(61, t_n), gone.sum()))
    days = np.arange(t_n)[:, None]
    alive = (days >= first[None, :]) & (days < last[None, :])

    # Raw descriptors: slow AR(1) around a stock-level mean.
    raw = {}
    for name in RAW_STYLES:
        level = rng.normal(0, 1, n)
        shocks = rng.normal(0, 0.03, (t_n, n))
        path = np.empty((t_n, n))
        x = level + rng.normal(0, 0.3, n)
        for t in range(t_n):
            x = level + 0.995 * (x - level) + shocks[t]
            path[t] = x
        raw[name] = path

    # Volatility regime: log volatility is a slow AR(1).
    regime = np.ones(t_n)
    if s.regime_vol > 0:
        phi = 0.5 ** (1.0 / s.regime_half_life)
        eps = rng.normal(0, s.regime_vol * np.sqrt(1 - phi * phi), t_n)
        lg = 0.0
        for t in range(t_n):
            lg = phi * lg + eps[t]
            regime[t] = np.exp(lg)

    f_draw = rng.normal(size=(t_n, k)) @ chol.T / np.sqrt(TRADING_DAYS)
    if s.factor_ar:
        # Serially correlated factor returns with the same daily variance.
        keep = np.sqrt(1.0 - s.factor_ar**2)
        for t in range(1, t_n):
            f_draw[t] = s.factor_ar * f_draw[t - 1] + keep * f_draw[t]
    f_ret = f_draw * regime[:, None]
    f_ret[0] = 0.0
    noise = rng.normal(size=(t_n, n)) * sigma / np.sqrt(TRADING_DAYS) * regime[:, None]

    cap = np.full((t_n, n), np.nan)
    ret = np.full((t_n, n), np.nan)
    x_hist = np.zeros((t_n, n, k)) if s.keep_truth else None
    level_cap = np.exp(rng.normal(0, 1.2, n)) * 1e9
    x_prev = np.zeros((n, k))
    for t in range(t_n):
        if t:
            r = x_prev @ f_ret[t] + noise[t]
            level_cap = level_cap * (1.0 + r)
            ret[t] = np.where(alive[t] & alive[t - 1], r, np.nan)
        cap[t] = np.where(alive[t], level_cap, np.nan)
        row_cap = cap[t][None, :]
        x = np.zeros((n, k))
        x[:, 0] = alive[t]
        x[:, 1 : 1 + j] = onehot * alive[t][:, None]
        styles = (np.log(level_cap), beta_raw, raw["value"][t], raw["quality"][t])
        for i, values in enumerate(styles):
            z = standardize(values[None, :], row_cap)[0]
            x[:, 1 + j + i] = np.where(alive[t], z, 0.0)
        if x_hist is not None:
            x_hist[t] = x
        x_prev = x

    # What the model is allowed to see: gaps in prices, late descriptors.
    seen_ret, seen_cap = ret, cap
    if s.missing_ret > 0:
        hole = rng.random((t_n, n)) < s.missing_ret
        seen_cap = np.where(hole, np.nan, cap)
        after = np.vstack([np.zeros((1, n), dtype=bool), hole[:-1]])
        seen_ret = np.where(hole | after, np.nan, ret)
    seen_raw = {name: np.where(alive, raw[name], np.nan) for name in RAW_STYLES}
    if s.missing_raw > 0:
        late_raw = rng.random(n) < s.missing_raw
        blind = (days < first[None, :] + 252) & late_raw[None, :]
        seen_raw = {name: np.where(blind, np.nan, v) for name, v in seen_raw.items()}

    for i in range(s.extra_raw):
        seen_raw[f"extra_{i + 1}"] = np.where(
            alive, rng.normal(0, 1, n)[None, :] + rng.normal(0, 0.2, (t_n, n)), np.nan
        )

    panel = Panel(
        dates=business_days(s.start, t_n),
        sids=np.arange(n, dtype=np.int64),
        ret=seen_ret,
        cap=seen_cap,
        sector=sector.astype(np.int64),
        sector_names=tuple(f"sector_{i}" for i in range(j)),
        raw=seen_raw,
    )
    return SimMarket(
        spec=s,
        panel=panel,
        factors=("market", *panel.sector_names, *TRUE_STYLES),
        factor_ret=f_ret,
        factor_cov=f_cov,
        stock_vol=sigma,
        regime=regime,
        exposures=x_hist,
        alive=alive,
    )
