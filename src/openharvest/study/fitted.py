"""Fitted risk models on a synthetic backtest market (result 5).

The backtests trade on the generator's own covariance. Here the same market
is turned into the risk package's :class:`~openharvest.risk.panel.Panel` and
the three models of ``docs/risk-model.md`` are fitted on it as they are, with
their defaults: the fundamental model, principal components and Ledoit-Wolf.

What the panel carries, and why:

- ``ret``: the market's total return from the previous close (NaN where a
  security has no price), the return the account earns;
- ``cap``: the close times the shares outstanding from the index table,
  carried forward from the last rebuild that listed the security. A security
  never in the index has no cap; it is still priced, so the models cover it
  through their stated fallbacks;
- ``sector``: the generator's own sector of each security (the column of the
  true exposures it loads on), as a real model is given an industry
  classification. This flatters the fundamental model, and is said so;
- ``explained``: the security-days with a corporate action, so that their
  returns are not screened out as bad prints.

No fundamentals exist on this market, so the fundamental model has the
market, the sectors and the four styles made from prices and caps.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from ..backtest.market import StaticRisk
from ..backtest.synth import SynthMarket
from ..interfaces import FactorRisk
from ..risk.baselines import PCAModel, ShrinkageModel
from ..risk.fundamental import fit as fit_fundamental
from ..risk.panel import Panel

MODELS = ("truth", "fundamental", "pca", "ledoit_wolf")


class _Model(Protocol):
    def risk_at(self, t: int, idx: Any = None) -> FactorRisk: ...


def risk_panel(made: SynthMarket) -> Panel:
    """The risk package's panel for a synthetic backtest market."""
    panel = made.panel
    n_days, n = panel.close.shape
    close = np.asarray(panel.close, dtype=np.float64)
    priced = np.isfinite(close) & (close > 0)
    ret = np.asarray(panel.total_return, dtype=np.float64).copy()
    ret[~priced] = np.nan
    ret[0] = np.nan
    ret[~np.isfinite(ret)] = np.nan
    col = {s: j for j, s in enumerate(panel.symbols)}
    day = {d: t for t, d in enumerate(panel.dates)}
    shares = np.full((n_days, n), np.nan)
    m = made.membership
    for eff, sid, count in zip(
        m["effective"].to_list(), m["sid"].to_list(), m["shares"].to_list(), strict=True
    ):
        shares[day[eff], col[str(sid)]] = count
    # Carry each security's last stated count forward (and back to its first
    # listing, so a member's cap exists from the day it is priced).
    for j in range(n):
        known = np.flatnonzero(np.isfinite(shares[:, j]))
        if not len(known):
            continue
        idx = np.maximum.accumulate(np.where(np.isfinite(shares[:, j]), np.arange(n_days), -1))
        filled = np.where(idx >= 0, shares[np.maximum(idx, 0), j], shares[known[0], j])
        shares[:, j] = filled
    cap = np.where(priced, close * shares, np.nan)
    truth = made.risk.exposures
    sector = np.argmax(np.asarray(truth)[:, 1:], axis=1).astype(np.int64)
    explained = np.zeros((n_days, n), dtype=np.bool_)
    if len(panel.action_table):
        cols = np.array([col[str(s)] for s in panel.action_table["sid"].to_list()], dtype=np.int64)
        explained[np.asarray(panel.action_days, dtype=np.int64), cols] = True
    return Panel(
        dates=list(panel.dates),
        sids=np.array([int(s) for s in panel.symbols], dtype=np.int64),
        ret=ret,
        cap=np.where(np.isfinite(cap), cap, np.nan),
        sector=sector,
        sector_names=tuple(f"sector_{i}" for i in range(int(sector.max()) + 1)),
        priced=priced,
        price=np.where(priced, close, np.nan),
        explained=explained,
    )


@dataclass
class Models:
    """The fitted models of one market, each answering ``risk_at(t)``."""

    made: SynthMarket
    panel: Panel
    fitted: dict[str, _Model] = field(default_factory=dict)

    @classmethod
    def build(cls, made: SynthMarket, names: tuple[str, ...] = MODELS) -> Models:
        panel = risk_panel(made)
        out = cls(made, panel)
        for name in names:
            if name == "fundamental":
                out.fitted[name] = fit_fundamental(panel)[0]
            elif name == "pca":
                out.fitted[name] = PCAModel(panel)
            elif name == "ledoit_wolf":
                out.fitted[name] = ShrinkageModel(panel)
        return out

    def risk_at(self, name: str, t: int) -> FactorRisk:
        """The forecast made at the close of day index ``t`` (data up to it)."""
        if name == "truth":
            return self.made.risk.risk(t)
        return self.fitted[name].risk_at(t)


@dataclass
class FittedRisk:
    """A ``RiskSource`` over a fitted model, one day late like the stored model.

    The forecast used on day ``d`` was made at the close of ``d - 1``. The
    last forecast is cached, since a day is asked for more than once.
    """

    models: Models
    name: str
    lag: int = 1
    fingerprint: str = ""
    _cache: dict[int, FactorRisk] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if not self.fingerprint:
            text = f"{self.name}:{self.models.made.panel.fingerprint}"
            self.fingerprint = "fitted-" + hashlib.sha256(text.encode()).hexdigest()[:16]

    def risk(self, day: int) -> FactorRisk:
        t = max(day - self.lag, 0)
        if t not in self._cache:
            self._cache = {t: self.models.risk_at(self.name, t)}
        return self._cache[t]


def source(models: Models, name: str) -> StaticRisk | FittedRisk:
    """The risk source a run with model ``name`` trades on."""
    if name == "truth":
        return models.made.risk
    return FittedRisk(models, name)
