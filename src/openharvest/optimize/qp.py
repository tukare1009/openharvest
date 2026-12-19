"""The convex core: one quadratic program, handed to Clarabel as matrices.

With the set of lots that may be sold and stocks that may be bought fixed, the
problem is a convex QP. Variables, all in percent of portfolio value:

    y   weight sold from each free lot          0 <= y <= lot weight
    z   weight bought of each free stock        z >= 0
    a   active weight of each stock after the trades
    f   active factor exposure, f = X' a

    minimize   g * (f' F f + sum d a^2) + 100 * (t' y + k * (sum y + sum z))
    subject to a + G y - z = a0             (G adds a stock's lots)
               f - X' a = 0
               (1 + k) sum z - (1 - k) sum y <= cash - floor
               sum y + sum z <= turnover cap           (optional)
               -bound <= a <= bound                    (optional)

``g`` is the risk aversion, ``t`` the tax per dollar sold, ``k`` the cost rate.
The objective is scaled by 1e4 (so it is in basis points of value) and the
variables by 100, which keeps Clarabel's absolute tolerances meaningful. The
covariance enters only through ``F`` and ``d``: the stock-by-stock matrix is
never formed.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
from scipy import sparse

from ..interfaces import Bools, Floats
from .config import Limits, OptimizerConfig
from .prepare import Prepared

PCT = 100.0  # variables are in percent of portfolio value


class Outcome(StrEnum):
    SOLVED = "solved"
    ALMOST = "almost"  # solved to Clarabel's reduced tolerances only
    INFEASIBLE = "infeasible"
    FAILED = "failed"


@dataclass(frozen=True)
class Settings:
    """The Clarabel settings that are pinned.

    ``robust`` is the retry level. 0 is Clarabel's defaults at the pinned
    tolerances. 1 shortens the step (``max_step_fraction`` 0.9 for 0.99) and
    doubles the iteration limit. 2 also turns equilibration off and adds
    regularization. Level 1 exists because of a measured failure: on a
    ten-variable problem the default step settles into a two-step cycle and
    never closes the gap (see ``docs/optimizer.md``); a shorter step, or no
    equilibration, solves it in about ten iterations.
    """

    tolerance: float = 1e-8
    max_iterations: int = 100
    time_limit: float = 20.0
    robust: int = 0


@dataclass(frozen=True)
class ConicProblem:
    """minimize 1/2 x'Px + q'x  subject to  Ax + s = b, s in the cones.

    The first ``n_equal`` rows are equalities; the rest are ``<=`` rows.
    """

    p: sparse.csc_matrix  # upper triangle
    q: Floats
    a: sparse.csc_matrix
    b: Floats
    n_equal: int


@dataclass(frozen=True)
class ConicSolution:
    outcome: Outcome
    x: Floats
    z: Floats  # duals: P x + q + A' z = 0
    iterations: int
    seconds: float
    detail: str  # the solver's own status


ConicSolver = Callable[[ConicProblem, Settings], ConicSolution]


def clarabel_settings(settings: Settings) -> Any:
    """Clarabel's settings object for ``settings``.

    Raises ``AttributeError`` if this Clarabel has no setting of one of these
    names. That is a broken installation or an unpinned upgrade, not a solver
    failure on one problem, so it is kept out of the catch-all below and the
    tests call this directly.
    """
    import clarabel

    opts: Any = clarabel.DefaultSettings()
    opts.verbose = False
    opts.max_threads = 1
    opts.max_iter = settings.max_iterations * (1 + settings.robust)
    opts.time_limit = settings.time_limit
    opts.tol_feas = settings.tolerance
    opts.tol_gap_abs = settings.tolerance
    opts.tol_gap_rel = settings.tolerance
    if settings.robust >= 1:
        opts.max_step_fraction = 0.9
    if settings.robust >= 2:
        opts.equilibrate_enable = False
        opts.static_regularization_constant = 1e-7
        opts.iterative_refinement_max_iter = 50
    return opts


def clarabel_solve(problem: ConicProblem, settings: Settings) -> ConicSolution:
    """Solve with Clarabel. A failure on the problem is an ``Outcome.FAILED``,
    never an exception; only a setting this Clarabel does not have raises."""
    import clarabel

    opts = clarabel_settings(settings)
    start = time.perf_counter()
    try:
        m = int(problem.b.shape[0])
        cones: list[Any] = []
        if problem.n_equal:
            cones.append(clarabel.ZeroConeT(problem.n_equal))
        if m > problem.n_equal:
            cones.append(clarabel.NonnegativeConeT(m - problem.n_equal))
        solver: Any = clarabel.DefaultSolver(
            problem.p, problem.q, problem.a, problem.b, cones, opts
        )
        sol: Any = solver.solve()
        status = sol.status
        if status == clarabel.SolverStatus.Solved:
            outcome = Outcome.SOLVED
        elif status == clarabel.SolverStatus.AlmostSolved:
            outcome = Outcome.ALMOST
        elif status in (
            clarabel.SolverStatus.PrimalInfeasible,
            clarabel.SolverStatus.AlmostPrimalInfeasible,
        ):
            outcome = Outcome.INFEASIBLE
        else:
            outcome = Outcome.FAILED
        x = np.asarray(sol.x, dtype=np.float64)
        z = np.asarray(sol.z, dtype=np.float64)
        if outcome in (Outcome.SOLVED, Outcome.ALMOST) and not (
            np.isfinite(x).all() and np.isfinite(z).all()
        ):
            outcome = Outcome.FAILED
        return ConicSolution(
            outcome, x, z, int(sol.iterations), time.perf_counter() - start, str(status)
        )
    except Exception as exc:  # a solver crash must not stop a backtest
        empty = np.zeros(0)
        name = type(exc).__name__
        return ConicSolution(
            Outcome.FAILED, empty, empty, 0, time.perf_counter() - start, f"{name}: {exc}"
        )


@dataclass(frozen=True)
class Layout:
    """Which lots and stocks are variables, and where each block of rows is."""

    lots: Bools  # per lot: a sale variable
    stocks: Bools  # per stock: a purchase variable
    fixed: Bools  # per lot: sold in full, not a variable
    n_y: int
    n_z: int
    row_cash: int  # -1 when nothing can be bought and no cash has to be raised
    row_turnover: int  # -1 when there is no cap
    cash_slack: float  # percent of value that may be spent


@dataclass(frozen=True)
class QPResult:
    outcome: Outcome
    sold: Floats  # weight sold per lot, including lots fixed as sold
    bought: Floats  # weight bought per stock
    fixed: Bools  # per lot: sold in full by construction, never dropped as dust
    # Reduced costs, per lot and per stock: the rate at which the objective
    # (in basis points per percent) would change if a variable held at zero
    # were let in. Negative means the trade is wanted.
    sell_price: Floats
    buy_price: Floats
    iterations: int
    variables: int
    solver_seconds: float
    build_seconds: float  # assembling the matrices and checking the answer
    detail: str


def build(
    prep: Prepared,
    cfg: OptimizerConfig,
    limits: Limits,
    *,
    free_lots: Bools,
    free_stocks: Bools,
    fixed_lots: Bools,
) -> tuple[ConicProblem, Layout]:
    """Assemble the conic form. Vectorized: no loop over lots or stocks."""
    n, k = prep.risk.exposures.shape
    stock = prep.book.stock
    lot_idx = np.flatnonzero(free_lots)
    buy_idx = np.flatnonzero(free_stocks)
    n_y, n_z = int(lot_idx.shape[0]), int(buy_idx.shape[0])
    col_z, col_a, col_f = n_y, n_y + n_z, n_y + n_z + n
    n_var = col_f + k
    kappa = cfg.cost_rate

    fixed_w = np.where(fixed_lots, prep.lot_weight, 0.0)
    fixed_total = float(fixed_w.sum())
    a0 = prep.weight - np.bincount(stock, weights=fixed_w, minlength=n) - prep.target

    # Objective.
    gamma = cfg.risk_aversion
    f_cov = sparse.triu(sparse.csc_matrix(prep.risk.factor_cov), format="coo")
    p = sparse.csc_matrix(
        (
            np.concatenate((2.0 * gamma * prep.risk.specific_var, 2.0 * gamma * f_cov.data)),
            (
                np.concatenate((col_a + np.arange(n), col_f + f_cov.row)),
                np.concatenate((col_a + np.arange(n), col_f + f_cov.col)),
            ),
        ),
        shape=(n_var, n_var),
    )
    q = np.zeros(n_var)
    q[:n_y] = PCT * (cfg.tax_weight * prep.unit_tax[lot_idx] + kappa)
    q[col_z:col_a] = PCT * kappa

    # Constraints, as COO triplets block by block.
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    rhs: list[np.ndarray] = []

    def block(r: np.ndarray, c: np.ndarray, v: np.ndarray | float) -> None:
        rows.append(r)
        cols.append(c)
        vals.append(np.broadcast_to(np.asarray(v, dtype=np.float64), r.shape))

    ar_n, ar_k, ar_y, ar_z = np.arange(n), np.arange(k), np.arange(n_y), np.arange(n_z)
    # a + G y - z = a0
    block(ar_n, col_a + ar_n, 1.0)
    block(stock[lot_idx], ar_y, 1.0)
    block(buy_idx, col_z + ar_z, -1.0)
    rhs.append(PCT * a0)
    # f - X' a = 0
    xi, xk = np.nonzero(prep.risk.exposures)
    block(n + ar_k, col_f + ar_k, 1.0)
    block(n + xk, col_a + xi, -prep.risk.exposures[xi, xk])
    rhs.append(np.zeros(k))
    n_equal = n + k
    row = n_equal
    # y <= lot weight, y >= 0, z >= 0
    block(row + ar_y, ar_y, 1.0)
    rhs.append(PCT * prep.lot_weight[lot_idx])
    row += n_y
    block(row + ar_y, ar_y, -1.0)
    rhs.append(np.zeros(n_y))
    row += n_y
    block(row + ar_z, col_z + ar_z, -1.0)
    rhs.append(np.zeros(n_z))
    row += n_z
    # Cash after the trades stays at or above the floor. With nothing to buy
    # and cash already at the floor the row cannot bind and is left out: a row
    # that is never active only gives the solver something to go wrong on.
    # When cash is below the floor (it is negative) the row forces sales.
    cash_slack = PCT * (prep.cash - prep.cash_floor + (1.0 - kappa) * fixed_total)
    row_cash = -1
    if n_z or cash_slack < 0:
        row_cash = row
        block(np.full(n_y, row), ar_y, -(1.0 - kappa))
        block(np.full(n_z, row), col_z + ar_z, 1.0 + kappa)
        rhs.append(np.array([cash_slack]))
        row += 1
    row_turnover = -1
    if limits.turnover_cap is not None:
        row_turnover = row
        block(np.full(n_y, row), ar_y, 1.0)
        block(np.full(n_z, row), col_z + ar_z, 1.0)
        rhs.append(np.array([PCT * (limits.turnover_cap - fixed_total)]))
        row += 1
    if limits.active_bound is not None:
        block(row + ar_n, col_a + ar_n, 1.0)
        rhs.append(np.full(n, PCT * limits.active_bound))
        row += n
        block(row + ar_n, col_a + ar_n, -1.0)
        rhs.append(np.full(n, PCT * limits.active_bound))
        row += n

    a = sparse.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(row, n_var)
    )
    problem = ConicProblem(p=p, q=q, a=a, b=np.concatenate(rhs), n_equal=n_equal)
    layout = Layout(
        free_lots, free_stocks, fixed_lots, n_y, n_z, row_cash, row_turnover, cash_slack
    )
    return problem, layout


# Largest scaled residual a solution may have and still be called solved. The
# solver's own tolerance is 1e-8; solutions it calls solved measure 2e-8 or
# better here (docs/optimizer.md), so this passes them with room to spare and
# stops anything that is not a solution of the problem that was posed.
KKT_TOLERANCE = 1e-5
# For solutions the solver itself only calls almost solved.
KKT_TOLERANCE_ALMOST = 1e-3


def kkt_residuals(problem: ConicProblem, x: Floats, z: Floats) -> tuple[float, float, float]:
    """How far ``(x, z)`` is from solving ``problem``: primal, dual, gap.

    Primal: equality rows off, inequality rows violated. Dual: the gradient
    condition ``P x + q + A' z = 0`` and the sign of the inequality duals.
    Gap: the primal objective less the dual objective, ``-x'Px/2 - b'z``,
    which is how the solver itself measures it. (Slack times dual is the same
    number at an exact solution, but with duals in the millions it magnifies
    a primal residual of 1e-9 into a false alarm; that was measured.) Each is
    divided by one plus the size of the terms it is a difference of, so the
    three numbers are relative and can share a tolerance.
    """
    ne = problem.n_equal
    ax = problem.a @ x
    slack = problem.b - ax
    primal = max(float(np.abs(slack[:ne]).max(initial=0.0)), float((-slack[ne:]).max(initial=0.0)))
    primal /= 1.0 + max(
        float(np.abs(problem.b).max(initial=0.0)), float(np.abs(ax).max(initial=0.0))
    )
    # P is stored as its upper triangle.
    px = problem.p @ x + problem.p.T @ x - problem.p.diagonal() * x
    atz = problem.a.T @ z
    dual = max(
        float(np.abs(px + problem.q + atz).max(initial=0.0)),
        float((-z[ne:]).max(initial=0.0)),
    )
    dual /= 1.0 + max(
        float(np.abs(problem.q).max(initial=0.0)),
        float(np.abs(px).max(initial=0.0)),
        float(np.abs(atz).max(initial=0.0)),
    )
    half = 0.5 * float(x @ px)
    primal_value = half + float(problem.q @ x)
    dual_value = -half - float(problem.b @ z)
    gap = abs(primal_value - dual_value) / (1.0 + min(abs(primal_value), abs(dual_value)))
    return primal, dual, gap


def _checked(sol: object, problem: ConicProblem) -> ConicSolution:
    """``sol`` if it is a usable answer to ``problem``, else a failure.

    Whatever the solver is and whatever it returns, a result that is not a
    solution of the right shape with finite numbers and small residuals is a
    failed solve. A solver's own "solved" is not taken on trust.
    """
    nothing = np.zeros(0)

    def failed(detail: str, iterations: int = 0, seconds: float = 0.0) -> ConicSolution:
        return ConicSolution(Outcome.FAILED, nothing, nothing, iterations, seconds, detail)

    try:
        if not isinstance(sol, ConicSolution):
            return failed(f"the solver returned a {type(sol).__name__}")
        if sol.outcome not in (Outcome.SOLVED, Outcome.ALMOST):
            if sol.outcome not in (Outcome.INFEASIBLE, Outcome.FAILED):
                return failed("unknown outcome")
            return sol
        iterations, seconds = int(sol.iterations), float(sol.seconds)
        x = np.asarray(sol.x, dtype=np.float64)
        z = np.asarray(sol.z, dtype=np.float64)
        if (
            x.shape != problem.q.shape
            or z.shape != problem.b.shape
            or not (np.isfinite(x).all() and np.isfinite(z).all())
        ):
            return failed("unusable solution", iterations, seconds)
        worst = max(kkt_residuals(problem, x, z))
        limit = KKT_TOLERANCE if sol.outcome is Outcome.SOLVED else KKT_TOLERANCE_ALMOST
        if not worst <= limit:
            return failed(f"KKT residual {worst:.1e} ({sol.detail})", iterations, seconds)
        return ConicSolution(sol.outcome, x, z, iterations, seconds, str(sol.detail))
    except Exception as exc:  # a malformed result must not stop a backtest
        return failed(f"unusable solution: {type(exc).__name__}: {exc}")


def solve(
    prep: Prepared,
    cfg: OptimizerConfig,
    limits: Limits,
    *,
    free_lots: Bools,
    free_stocks: Bools,
    fixed_lots: Bools,
    solver: ConicSolver,
    settings: Settings,
) -> QPResult:
    """Build and solve one QP and read the trades and reduced costs back."""
    started = time.perf_counter()
    problem, lay = build(
        prep, cfg, limits, free_lots=free_lots, free_stocks=free_stocks, fixed_lots=fixed_lots
    )
    built = time.perf_counter() - started
    n = prep.n
    sold = np.where(fixed_lots, prep.lot_weight, 0.0)
    bought = np.zeros(n)
    nothing = np.zeros(0)
    variables = int(problem.q.shape[0])

    # Cheap certificates, so the solver is not asked what is already known.
    if lay.n_y == 0 and lay.n_z == 0:
        feasible = lay.cash_slack >= -1e-9 and (
            lay.row_turnover < 0 or problem.b[lay.row_turnover] >= -1e-9
        )
        if feasible and limits.active_bound is not None:
            a0 = problem.b[:n]
            feasible = bool((np.abs(a0) <= PCT * limits.active_bound + 1e-9).all())
        outcome = Outcome.SOLVED if feasible else Outcome.INFEASIBLE
        return QPResult(
            outcome,
            sold,
            bought,
            fixed_lots,
            nothing,
            nothing,
            0,
            variables,
            0.0,
            built,
            "no variables",
        )

    raw: object
    try:
        raw = solver(problem, settings)
    except Exception as exc:  # whatever the solver is, its failure is not ours to raise
        raw = ConicSolution(
            Outcome.FAILED, nothing, nothing, 0, 0.0, f"{type(exc).__name__}: {exc}"
        )
    checking = time.perf_counter()
    sol = _checked(raw, problem)
    checked = time.perf_counter() - checking
    if sol.outcome not in (Outcome.SOLVED, Outcome.ALMOST):
        return QPResult(
            sol.outcome,
            sold,
            bought,
            fixed_lots,
            nothing,
            nothing,
            sol.iterations,
            variables,
            sol.seconds,
            built + checked,
            sol.detail,
        )

    x = sol.x
    lot_idx = np.flatnonzero(lay.lots)
    buy_idx = np.flatnonzero(lay.stocks)
    sold[lot_idx] = np.clip(x[: lay.n_y] / PCT, 0.0, prep.lot_weight[lot_idx])
    bought[buy_idx] = np.maximum(x[lay.n_y : lay.n_y + lay.n_z] / PCT, 0.0)

    # Reduced cost of any sale or purchase column: its cost plus its column of
    # A against the duals. It does not depend on whether the column was in the
    # problem, so it prices the trades that were held out.
    kappa = cfg.cost_rate
    nu = sol.z[:n]
    mu_cash = sol.z[lay.row_cash] if lay.row_cash >= 0 else 0.0
    mu_turn = sol.z[lay.row_turnover] if lay.row_turnover >= 0 else 0.0
    sell_price = (
        PCT * (cfg.tax_weight * prep.unit_tax + kappa)
        + nu[prep.book.stock]
        - (1.0 - kappa) * mu_cash
        + mu_turn
    )
    buy_price = PCT * kappa - nu + (1.0 + kappa) * mu_cash + mu_turn
    return QPResult(
        sol.outcome,
        sold,
        bought,
        fixed_lots,
        sell_price,
        buy_price,
        sol.iterations,
        variables,
        sol.seconds,
        built + checked,
        sol.detail,
    )
