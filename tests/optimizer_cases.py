"""Shared pieces for the optimizer tests: generated cases, a reference solver
and exhaustive search.

The reference solves the convex core a different way: the dense covariance
matrix, CVXPY's own canonicalization and OSQP (an operator-splitting method),
against the factor-form matrices handed straight to Clarabel (an
interior-point method). Exhaustive search then enumerates every assignment of
sides, and every set of names for the name cap, so the heuristics have an exact
optimum to be measured against.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from fractions import Fraction
from itertools import combinations, product

import cvxpy as cp
import numpy as np

from openharvest import Ledger
from openharvest.interfaces import FactorRisk, LotBook
from openharvest.lotbook import export_lots
from openharvest.optimize import OptimizerConfig, TaxAwareOptimizer
from openharvest.optimize.config import Limits
from openharvest.optimize.optimizer import _Work
from openharvest.optimize.prepare import Prepared, evaluate, prepare
from openharvest.optimize.qp import Outcome

START = date(2020, 1, 2)


@dataclass(frozen=True)
class Case:
    ledger: Ledger
    book: LotBook
    risk: FactorRisk
    target: np.ndarray
    prices: np.ndarray
    cash: float

    def inputs(self) -> dict:
        return {
            "book": self.book,
            "risk": self.risk,
            "target": self.target,
            "prices": self.prices,
            "cash": self.cash,
        }


def random_risk(rng: np.random.Generator, symbols: tuple[str, ...], on: date) -> FactorRisk:
    n, k = len(symbols), min(3, len(symbols))
    load = rng.normal(0, 0.1, (k, k))
    exposures = rng.normal(0, 1, (n, k))
    exposures[:, 0] = rng.normal(1.0, 0.25, n)
    return FactorRisk(
        as_of=on,
        symbols=symbols,
        factors=tuple(f"f{i}" for i in range(k)),
        exposures=exposures,
        factor_cov=load @ load.T + np.diag([0.02, 0.005, 0.005][:k]),
        specific_var=rng.uniform(0.02, 0.2, n),
    )


def random_case(
    seed: int,
    n: int = 6,
    *,
    steps: int = 8,
    scale: float = 1e6,
    cash_share: float = 0.03,
    loss_sales: bool = True,
    near: float | None = None,
) -> Case:
    """A ledger with a history: several purchases per stock at moving prices,
    some loss sales that leave purchases blocked, and some recent purchases
    that block loss sales. The index is unrelated to the holdings, so nearly
    every stock is far from its target, unless ``near`` is given: then the
    portfolio already tracks the index give or take ``near``, which is the
    state a managed account is in and the harder case for choosing sides
    (taking a loss and staying at target pull against each other)."""
    rng = np.random.default_rng(seed)
    symbols = tuple(f"S{i}" for i in range(n))
    ledger = Ledger()
    price = rng.uniform(20, 200, n).round(2)
    weight = rng.dirichlet(np.ones(n) * 2)
    day = START
    for step in range(steps):
        day += timedelta(days=int(rng.integers(5, 60)))
        price = (price * np.exp(rng.normal(0.0, 0.12, n))).round(2).clip(1.0)
        for i in range(n):
            if step == 0 or rng.random() < 0.45:
                dollars = scale * weight[i] / steps * rng.uniform(0.5, 2.5)
                ledger.buy(symbols[i], day, round(float(dollars / price[i]), 3), float(price[i]))
            elif loss_sales and rng.random() < 0.12 and ledger.position(symbols[i]) > 0:
                lot = ledger.lots(symbols[i])[0]
                ledger.sell(
                    symbols[i], day, lot.qty / 2, float(price[i]), picks=[(lot.id, lot.qty / 2)]
                )
    day += timedelta(days=int(rng.integers(1, 25)))
    price = (price * np.exp(rng.normal(0.0, 0.08, n))).round(2).clip(1.0)
    book = export_lots(ledger, symbols, day)
    held = float(book.position() @ price)
    risk = random_risk(rng, symbols, day)
    target = rng.dirichlet(np.ones(n) * 2)
    if near is not None:
        # An index the portfolio already tracks, give or take ``near``.
        target = book.position() * price * np.exp(rng.normal(0, near, n)) + 1e-9
        target = target / target.sum()
    return Case(
        ledger=ledger,
        book=book,
        risk=risk,
        target=target,
        prices=price,
        cash=round(held * cash_share, 2),
    )


def prepared(case: Case, cfg: OptimizerConfig) -> Prepared:
    return prepare(cfg, **case.inputs())


def limits_of(cfg: OptimizerConfig) -> Limits:
    return Limits(cfg.turnover_cap, cfg.active_bound, cfg.max_names)


# ------------------------------------------------------------------ reference


def reference_solve(
    prep: Prepared,
    cfg: OptimizerConfig,
    limits: Limits,
    free_lots: np.ndarray,
    free_stocks: np.ndarray,
    fixed_lots: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray] | None:
    """The convex core with a dense covariance, by CVXPY and OSQP.

    Returns the objective and the weights sold and bought, or None when the
    problem is infeasible.
    """
    n, lots = prep.n, prep.n_lots
    stock = prep.book.stock
    sigma = prep.risk.dense()
    sigma = (sigma + sigma.T) / 2
    add = np.zeros((n, lots))
    add[stock, np.arange(lots)] = 1.0
    y = cp.Variable(lots)
    z = cp.Variable(n)
    upper = np.where(free_lots | fixed_lots, prep.lot_weight, 0.0)
    lower = np.where(fixed_lots, prep.lot_weight, 0.0)
    active = prep.weight - add @ y + z - prep.target
    kappa = cfg.cost_rate
    cost = kappa * (cp.sum(y) + cp.sum(z))
    objective = (
        cfg.risk_aversion * cp.quad_form(active, cp.psd_wrap(sigma))
        + cfg.tax_weight * (prep.unit_tax @ y)
        + cost
    )
    constraints = [
        y >= lower,
        y <= upper,
        z >= 0,
        z <= np.where(free_stocks, 10.0, 0.0),
        (1 + kappa) * cp.sum(z) - (1 - kappa) * cp.sum(y) <= prep.cash - prep.cash_floor,
    ]
    if limits.turnover_cap is not None:
        constraints.append(cp.sum(y) + cp.sum(z) <= limits.turnover_cap)
    if limits.active_bound is not None:
        constraints.append(cp.abs(active) <= limits.active_bound)
    problem = cp.Problem(cp.Minimize(objective), constraints)
    problem.solve(
        solver=cp.OSQP,
        eps_abs=1e-10,
        eps_rel=1e-10,
        max_iter=200_000,
        polishing=True,
        verbose=False,
    )
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        return None
    sold = np.clip(np.asarray(y.value), lower, upper)
    bought = np.where(free_stocks, np.maximum(np.asarray(z.value), 0.0), 0.0)
    return evaluate(prep, cfg, sold, bought).total, sold, bought


# ----------------------------------------------------------- exhaustive search


def sides_exhaustive(
    opt: TaxAwareOptimizer,
    prep: Prepared,
    limits: Limits,
    out: np.ndarray | None = None,
    allowed: np.ndarray | None = None,
) -> float:
    """The best objective over every assignment of groups to sides."""
    n = prep.n
    out = np.zeros(n, dtype=np.bool_) if out is None else out
    allowed = np.ones(n, dtype=np.bool_) if allowed is None else allowed
    stock, group = prep.book.stock, prep.group
    has_loss = np.zeros(prep.n_groups, dtype=np.bool_)
    has_loss[group[stock[prep.loss_like & prep.can_sell & ~out[stock]]]] = True
    has_buy = np.zeros(prep.n_groups, dtype=np.bool_)
    has_buy[group[prep.can_buy & allowed & ~out]] = True
    choice = np.flatnonzero(has_loss & has_buy)
    best = np.inf
    for pattern in product((False, True), repeat=len(choice)):
        seed = np.zeros(prep.n_groups, dtype=np.bool_)
        seed[choice] = pattern
        result = opt._directed(prep, limits, _Work(), out=out, allowed=allowed, seed=seed, polish=0)
        if result.outcome in (Outcome.SOLVED, Outcome.ALMOST):
            best = min(best, evaluate(prep, opt.config, result.sold, result.bought).total)
    return float(best)


def side_gaps(
    risk_aversion: float, near: float | None, seeds: Iterable[int], *, cost: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """The optimizer against the exact optimum over all sides, case by case.

    Returns the gap in the objective (a fraction of portfolio value; zero is
    exact) and the gap as a share of what the exact optimum gains over not
    trading. Seven names, so at most 128 assignments each.
    """
    cfg = OptimizerConfig(min_trade=0, cash_buffer=0.0, risk_aversion=risk_aversion, cost_rate=cost)
    gaps, lost = [], []
    for seed in seeds:
        case = random_case(seed, 7, near=near)
        prep = prepared(case, cfg)
        opt = TaxAwareOptimizer(cfg)
        out = opt.propose(**case.inputs())
        assert out.status.value == "ok"
        hold = opt.last.hold_objective
        exact = min(sides_exhaustive(opt, prep, limits_of(cfg)), hold)
        gap = opt.last.objective - exact
        gaps.append(gap)
        lost.append(gap / (hold - exact) if hold - exact > 1e-12 else 0.0)
    return np.array(gaps), np.array(lost)


def names_exhaustive(opt: TaxAwareOptimizer, prep: Prepared, cap: int) -> float:
    """The best objective over every set of at most ``cap`` names and every
    assignment of sides: the exact optimum of the name-capped problem."""
    n = prep.n
    limits = Limits(opt.config.turnover_cap, opt.config.active_bound, None)
    stuck = np.zeros(n, dtype=np.bool_)
    stuck[prep.book.stock[~prep.can_sell & (prep.book.shares > 0)]] = True
    held = prep.weight > 0
    best = np.inf
    for size in range(cap + 1):
        for names in combinations(range(n), size):
            keep = np.zeros(n, dtype=np.bool_)
            keep[list(names)] = True
            if (stuck & ~keep).any():
                continue
            best = min(best, sides_exhaustive(opt, prep, limits, out=held & ~keep, allowed=keep))
    return float(best)


def fraction_sum(values) -> Fraction:
    return sum(values, Fraction(0))
