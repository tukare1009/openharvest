"""Test portfolios, built in factor form so no stock-by-stock matrix is needed.

These are the portfolio families a forecast is judged on. The optimized ones
(minimum variance, a tracking portfolio limited to a few names) are built with
the model under test: an optimizer leans on whatever the model understates, so
they are the hard case.
"""

from __future__ import annotations

import numpy as np

from ..interfaces import FactorRisk
from .stats import Floats, Ints


def _floored_specific(risk: FactorRisk) -> Floats:
    """Specific variances with a small floor, so the inverse exists."""
    total = ((risk.exposures @ risk.factor_cov) * risk.exposures).sum(axis=1)
    scale = float(np.mean(total + risk.specific_var))
    out: Floats = np.maximum(risk.specific_var, 1e-6 * scale)
    return out


def solve(risk: FactorRisk, b: Floats) -> Floats:
    """``inv(X F X' + D) b`` by the Woodbury identity; ``b`` is (stocks,) or (stocks, m)."""
    x, f = risk.exposures, risk.factor_cov
    d = _floored_specific(risk)
    col = b[:, None] if b.ndim == 1 else b
    db = col / d[:, None]
    xd = x / d[:, None]
    core = np.eye(f.shape[0]) + f @ (x.T @ xd)
    out = db - xd @ np.linalg.solve(core, f @ (x.T @ db))
    result: Floats = out[:, 0] if b.ndim == 1 else out
    return result


def subset(risk: FactorRisk, idx: Ints) -> FactorRisk:
    return FactorRisk(
        as_of=risk.as_of,
        symbols=tuple(risk.symbols[i] for i in idx.tolist()),
        factors=risk.factors,
        exposures=np.ascontiguousarray(risk.exposures[idx]),
        factor_cov=risk.factor_cov,
        specific_var=np.ascontiguousarray(risk.specific_var[idx]),
    )


def min_variance(risk: FactorRisk) -> Floats:
    """The fully invested minimum-variance portfolio (short positions allowed)."""
    w = solve(risk, np.ones(risk.n_stocks))
    out: Floats = w / w.sum()
    return out


def tracker(risk: FactorRisk, benchmark: Floats, held: Ints) -> Floats:
    """The fully invested portfolio of the ``held`` names with the least forecast
    tracking error against ``benchmark``. Weights elsewhere are zero."""
    x, f = risk.exposures, risk.factor_cov
    sub = subset(risk, held)
    # Covariance of the held names with the benchmark: X_S F X'b + D_S b_S.
    target = x[held] @ (f @ (x.T @ benchmark)) + _floored_specific(risk)[held] * benchmark[held]
    sol = solve(sub, np.stack([target, np.ones(len(held))], axis=1))
    a, one = sol[:, 0], sol[:, 1]
    w_held = a + (1.0 - a.sum()) / one.sum() * one
    out = np.zeros(risk.n_stocks)
    out[held] = w_held
    return out


def random_long(rng: np.random.Generator, n: int, count: int) -> Floats:
    """``count`` long-only portfolios with random weights that sum to one."""
    out: Floats = rng.dirichlet(np.ones(n), size=count)
    return out


def random_active(rng: np.random.Generator, n: int, count: int) -> Floats:
    """``count`` dollar-neutral long-short portfolios with unit gross exposure."""
    w = rng.normal(size=(count, n))
    w -= w.mean(axis=1, keepdims=True)
    out: Floats = w / np.abs(w).sum(axis=1, keepdims=True)
    return out
