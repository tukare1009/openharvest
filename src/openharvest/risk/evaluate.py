"""Forecast accuracy: walk forward, hold test portfolios, compare with what happened.

At each rebalance day every model forecasts from data up to that close. Test
portfolios are fixed there and held for the horizon. Three things are scored:

- the **bias statistic**: the root mean square of daily portfolio returns
  divided by the forecast daily volatility. One is a perfect forecast; above
  one the risk was understated. Under normal returns with a correct forecast,
  95% of values from ``n`` days fall within ``1 +- sqrt(2 / n)``. The same
  statistic from whole-period returns has far fewer observations but, unlike
  the daily one, sees serial correlation in returns;
- the **Q-like loss** of realized against forecast variance per holding
  period, ``v/f - ln(v/f) - 1`` (zero is perfect; it punishes understating
  more than overstating);
- where the truth is known, the forecast volatility over the true one.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from ..interfaces import FactorRisk
from .panel import Panel
from .portfolios import min_variance, random_active, random_long, tracker
from .stats import TRADING_DAYS, Bools, Floats, Ints

FAMILIES = ("cap_weighted", "random_long", "min_variance", "active_random", "active_tracker")
FAMILY_NOTES = {
    "cap_weighted": "the cap-weighted portfolio of the covered stocks",
    "random_long": "long-only, random weights",
    "min_variance": "fully invested minimum variance, built with the model under test",
    "active_random": "dollar-neutral long-short, random weights",
    "active_tracker": "active weights of a 50-name portfolio optimized, with the model under "
    "test, to track the cap-weighted one",
}


class PanelModel(Protocol):
    """What the harness needs from a model. All three models provide it."""

    name: str

    def covered(self, t: int) -> Bools: ...

    def risk_at(self, t: int, idx: Ints | None = None) -> FactorRisk: ...


Truth = Callable[[int, Ints], FactorRisk]


@dataclass
class Series:
    """Per (holding period, portfolio) outcomes for one model and family."""

    fvar: list[Floats] = field(default_factory=list)  # forecast annual variance
    rvar: list[Floats] = field(default_factory=list)  # realized annual variance
    tvar: list[Floats] = field(default_factory=list)  # true annual variance, NaN if unknown
    z2: list[Floats] = field(default_factory=list)  # sum of squared standardized daily returns
    zh2: list[Floats] = field(default_factory=list)  # squared standardized whole-period return
    days: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class Score:
    bias: float
    bias_horizon: float  # the same from whole-period returns: sees serial correlation
    bound: float  # half-width of the 95% interval around one for this many days
    days: int
    rolling_outside: float  # share of rolling windows whose bias is outside its bounds
    rolling_min: float
    rolling_max: float
    mrad: float  # mean absolute deviation of the rolling bias from one
    qlike: float
    vol_ratio: float  # mean forecast over true volatility; NaN without a truth
    vol_rmse: float  # root mean square of (forecast / true - 1); NaN without a truth

    def as_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.__dict__.items()}


def score(s: Series, *, rolling: int = 12) -> Score:
    f, r, tv, z2 = (np.stack(a) for a in (s.fvar, s.rvar, s.tvar, s.z2))
    days = np.asarray(s.days, dtype=np.float64)
    n = int(days.sum())
    bias = float(np.sqrt(z2.sum(axis=0) / n).mean())
    bias_h = float(np.sqrt(np.stack(s.zh2).mean(axis=0)).mean())
    if len(days) >= rolling:
        cz = np.concatenate([np.zeros((1, z2.shape[1])), np.cumsum(z2, axis=0)])
        cd = np.concatenate([[0.0], np.cumsum(days)])
        wz = cz[rolling:] - cz[:-rolling]
        wd = cd[rolling:] - cd[:-rolling]
        roll = np.sqrt(wz / wd[:, None])
        bound = np.sqrt(2.0 / wd)[:, None]
        outside = float((np.abs(roll - 1.0) > bound).mean())
        rmin, rmax, mrad = float(roll.min()), float(roll.max()), float(np.abs(roll - 1).mean())
    else:
        outside = rmin = rmax = mrad = float("nan")
    ratio = r / f
    with np.errstate(divide="ignore", invalid="ignore"):
        ql = float(np.mean(ratio - np.log(ratio) - 1.0))
        vr = np.sqrt(f / tv)
    known = np.isfinite(vr)
    return Score(
        bias=bias,
        bias_horizon=bias_h,
        bound=float(np.sqrt(2.0 / n)),
        days=n,
        rolling_outside=outside,
        rolling_min=rmin,
        rolling_max=rmax,
        mrad=mrad,
        qlike=ql,
        vol_ratio=float(vr[known].mean()) if known.any() else float("nan"),
        vol_rmse=float(np.sqrt(((vr[known] - 1.0) ** 2).mean())) if known.any() else float("nan"),
    )


@dataclass
class WalkForward:
    series: dict[tuple[str, str], Series]
    periods: int
    stocks: list[int]  # covered stocks at each rebalance
    lost_returns: int  # stock-days inside a holding period with no return (taken as zero)

    def scores(self) -> dict[str, dict[str, Score]]:
        out: dict[str, dict[str, Score]] = {}
        for (model, family), s in self.series.items():
            out.setdefault(model, {})[family] = score(s)
        return out


def walk_forward(
    panel: Panel,
    models: Sequence[PanelModel],
    *,
    start: int,
    truth: Truth | None = None,
    listed: Callable[[int], Bools] | None = None,
    step: int = 21,
    horizon: int = 21,
    n_random: int = 8,
    n_trackers: int = 4,
    n_held: int = 50,
    min_stocks: int = 60,
    seed: int = 0,
) -> WalkForward:
    """Score ``models`` on ``panel`` from day index ``start`` on.

    A portfolio is held with fixed weights for ``horizon`` days. A stock that
    stops trading inside the period contributes a zero return from then on;
    such stock-days are counted. ``listed(t)`` narrows the stocks used (for a
    truth that only covers some).
    """
    rng = np.random.default_rng(seed)
    out = WalkForward({(m.name, fam): Series() for m in models for fam in FAMILIES}, 0, [], 0)
    for t in range(start, panel.n_days - horizon, step):
        cover = np.ones(panel.n_stocks, dtype=bool)
        try:
            for m in models:
                cover &= m.covered(t)
        except LookupError:
            continue
        if listed is not None:
            cover &= listed(t)
        cols = np.flatnonzero(cover)
        n = len(cols)
        if n < max(min_stocks, n_held + 1):
            continue
        cap = panel.cap[t, cols]
        bench = cap / cap.sum()
        future = panel.ret[t + 1 : t + 1 + horizon][:, cols]
        out.lost_returns += int((~np.isfinite(future)).sum())
        future = np.where(np.isfinite(future), future, 0.0)
        shared = {
            "cap_weighted": bench[None, :],
            "random_long": random_long(rng, n, n_random),
            "active_random": random_active(rng, n, n_random),
        }
        p_held = np.sqrt(bench) / np.sqrt(bench).sum()
        held = [np.sort(rng.choice(n, n_held, replace=False, p=p_held)) for _ in range(n_trackers)]
        true = truth(t, cols) if truth is not None else None
        risks = [m.risk_at(t, cols) for m in models]
        for m, risk in zip(models, risks, strict=True):
            ports = dict(shared)
            ports["min_variance"] = min_variance(risk)[None, :]
            ports["active_tracker"] = np.stack([tracker(risk, bench, h) - bench for h in held])
            for fam, w in ports.items():
                fvar = np.array([risk.variance(x) for x in w])
                pr = future @ w.T  # (days, portfolios)
                s = out.series[(m.name, fam)]
                s.fvar.append(fvar)
                s.rvar.append((pr * pr).mean(axis=0) * TRADING_DAYS)
                s.z2.append((pr * pr).sum(axis=0) / (fvar / TRADING_DAYS))
                s.zh2.append(pr.sum(axis=0) ** 2 / (fvar * pr.shape[0] / TRADING_DAYS))
                s.days.append(pr.shape[0])
                s.tvar.append(
                    np.array([true.variance(x) for x in w])
                    if true is not None
                    else np.full(len(w), np.nan)
                )
        out.periods += 1
        out.stocks.append(n)
    if not out.periods:
        raise LookupError("no rebalance day had enough covered stocks")
    return out
