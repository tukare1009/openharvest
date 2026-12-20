"""Guards added after review: answers that are not solutions, inputs at the
edges, cash below zero, trades that improve nothing, and the pace at which a
name cap is approached. Each test is a case that once went wrong."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from fractions import Fraction

import numpy as np
import pytest

from openharvest.interfaces import SolveStatus
from openharvest.lotbook import apply_trades, export_lots
from openharvest.optimize import OptimizerConfig, TaxAwareOptimizer, qp
from openharvest.optimize import trades as tr
from openharvest.optimize.qp import ConicProblem, ConicSolution, Outcome, Settings

from .optimizer_cases import Case, limits_of, prepared, random_case
from .test_optimizer_core import simple_book
from .test_optimizer_properties import replay

# ----------------------------------------- answers that are not solutions


def labelled_solved(kind: str):
    rng = np.random.default_rng(0)

    def solver(problem: ConicProblem, settings: Settings):
        nx, nz = problem.q.shape[0], problem.b.shape[0]
        if kind == "none":
            return None
        if kind == "tuple":
            return (np.zeros(nx), np.zeros(nz))
        if kind == "lists":
            return ConicSolution(Outcome.SOLVED, [0.0] * nx, [0.0] * nz, 1, 0.0, "Solved")  # type: ignore[arg-type]
        if kind == "strings":
            return ConicSolution(Outcome.SOLVED, "x", "z", "one", "fast", 3)  # type: ignore[arg-type]
        if kind == "outcome":
            return ConicSolution("fine", np.zeros(nx), np.zeros(nz), 1, 0.0, "")  # type: ignore[arg-type]
        x = {
            "zeros": np.zeros(nx),
            "huge": np.full(nx, 1e6),
            "random": rng.uniform(-50, 50, nx),
        }[kind]
        z = rng.normal(size=nz) if kind == "random" else np.zeros(nz)
        return ConicSolution(Outcome.SOLVED, x, z, 1, 0.0, "Solved")

    return solver


KINDS = ["none", "tuple", "lists", "strings", "outcome", "zeros", "huge", "random"]


@pytest.mark.parametrize("cap", [None, 3])
@pytest.mark.parametrize("kind", KINDS)
def test_a_wrong_answer_labelled_solved_is_never_reported_ok(kind, cap):
    """Found in review: with a name cap that makes holding infeasible, a
    solver returning zeros labelled "solved" was reported OK, and one
    returning None raised. Every answer is now checked against the problem."""
    case = random_case(3, 8, steps=8)
    cfg = OptimizerConfig(max_names=cap)
    opt = TaxAwareOptimizer(cfg, solver=labelled_solved(kind))
    out = opt.propose(**case.inputs())
    assert out.status in (SolveStatus.FALLBACK, SolveStatus.HOLD)
    assert out.reason.startswith("solver failed: ")
    assert out.reason == opt.last.reason
    replay(case, cfg, out)


def test_the_residuals_of_a_real_solution_are_small_and_of_a_wrong_one_are_not():
    case = random_case(4, 6)
    cfg = OptimizerConfig(turnover_cap=0.3, active_bound=0.25, cost_rate=0.001)
    prep = prepared(case, cfg)
    free = np.ones(prep.n, dtype=np.bool_)
    problem, _ = qp.build(
        prep,
        cfg,
        limits_of(cfg),
        free_lots=prep.can_sell & ~prep.loss_like,
        free_stocks=prep.can_buy & free,
        fixed_lots=np.zeros(prep.n_lots, dtype=np.bool_),
    )
    sol = qp.clarabel_solve(problem, Settings())
    assert sol.outcome is Outcome.SOLVED
    assert max(qp.kkt_residuals(problem, sol.x, sol.z)) < 1e-7
    # Each kind of error shows in its own residual.
    moved = sol.x.copy()
    moved[0] += 1.0
    primal, dual, gap = qp.kkt_residuals(problem, moved, sol.z)
    assert primal > 1e-3
    primal, dual, gap = qp.kkt_residuals(problem, sol.x, sol.z + 1.0)
    assert dual > 1e-3
    # A feasible point that is not the optimum, with duals that make the
    # gradient condition hold as well as they can: the gap gives it away.
    primal, dual, gap = qp.kkt_residuals(problem, sol.x * 0.5, sol.z * 0.5)
    assert max(primal, dual, gap) > 1e-3
    primal, dual, gap = qp.kkt_residuals(problem, sol.x, -np.abs(sol.z) - 1.0)
    assert dual > 1e-3
    # And the check turns it into a failure, with the residual in the reason.
    checked = qp._checked(replace(sol, x=moved), problem)
    assert checked.outcome is Outcome.FAILED and checked.detail.startswith("KKT residual")
    assert qp._checked(sol, problem).outcome is Outcome.SOLVED
    # An "almost solved" answer is held to a looser limit, not to none.
    almost = replace(sol, outcome=Outcome.ALMOST)
    assert qp._checked(almost, problem).outcome is Outcome.ALMOST
    assert qp._checked(replace(almost, x=moved), problem).outcome is Outcome.FAILED


@pytest.mark.parametrize("level", [0, 1, 2])
def test_every_solver_setting_the_ladder_uses_exists_in_this_clarabel(level):
    """A renamed setting must fail here, not be swallowed as a failed solve."""
    opts = qp.clarabel_settings(Settings(tolerance=1e-7, max_iterations=50, robust=level))
    assert opts.max_iter == 50 * (1 + level)
    assert opts.tol_feas == opts.tol_gap_abs == opts.tol_gap_rel == 1e-7
    assert opts.max_step_fraction == (0.99 if level == 0 else 0.9)
    assert opts.equilibrate_enable is (level < 2)


def test_a_setting_this_clarabel_does_not_have_raises_from_the_solver(monkeypatch):
    def renamed(settings: Settings):
        raise AttributeError("'DefaultSettings' object has no attribute 'max_step_fraction'")

    monkeypatch.setattr(qp, "clarabel_settings", renamed)
    problem = ConicProblem(
        p=qp.sparse.csc_matrix((1, 1)),
        q=np.array([1.0]),
        a=qp.sparse.csc_matrix(np.array([[-1.0]])),
        b=np.array([0.0]),
        n_equal=0,
    )
    with pytest.raises(AttributeError):
        qp.clarabel_solve(problem, Settings())


# --------------------------------------------------------- inputs at the edges


@pytest.mark.parametrize("factor", [0.0, 0.5, 0.999, 1.001, 3.0])
def test_a_target_that_is_not_a_set_of_weights_is_refused(factor):
    case = random_case(3, 8, steps=8)
    with pytest.raises(ValueError, match="sum to one"):
        TaxAwareOptimizer().propose(**{**case.inputs(), "target": case.target * factor})


def test_a_target_within_rounding_of_one_is_accepted():
    case = random_case(3, 8, steps=8)
    out = TaxAwareOptimizer().propose(**{**case.inputs(), "target": case.target * (1 + 5e-7)})
    assert out.status is SolveStatus.OK


def test_no_usable_price_anywhere_is_a_hold_that_says_so():
    case = random_case(3, 8, steps=8)
    prices = np.full(8, np.nan)
    out = TaxAwareOptimizer().propose(**{**case.inputs(), "prices": prices})
    assert out.status is SolveStatus.HOLD
    assert out.reason == "nothing can be traded today"
    assert not out.sells.any() and not out.buys.any()


# ----------------------------------------------------------- cash below zero


def test_negative_cash_is_covered_by_sales():
    """Found in review: with cash below zero the list returned did not raise
    it, and ``apply_trades`` refuses any list that leaves cash negative."""
    base = random_case(3, 8, steps=8)
    case = replace(base, cash=-25_000.0)
    cfg = OptimizerConfig()
    out = TaxAwareOptimizer(cfg).propose(**case.inputs())
    assert out.status is SolveStatus.OK
    assert out.sells.any()
    left = replay(case, cfg, out)  # raises if refused; asserts cash is not negative
    assert left >= 0


def test_negative_cash_is_covered_even_when_nothing_else_is_worth_selling():
    """No risk term, every lot at a gain: nothing is worth selling, but cash
    is negative, so the cheapest sales are made."""
    then, now = [50.0] * 4, [80.0] * 4
    ledger, book, risk, prices, _ = simple_book(then, now, [100, 200, 300, 400])
    case = Case(ledger, book, risk, np.full(4, 0.25), prices, -4_000.0)
    cfg = OptimizerConfig(risk_aversion=0.0)
    out = TaxAwareOptimizer(cfg).propose(**case.inputs())
    assert out.status is SolveStatus.OK and out.sells.any() and not out.buys.any()
    left = replay(case, cfg, out)
    assert 0 <= left < 500  # covered, with a margin, and no more


def test_negative_cash_that_cannot_be_covered_is_a_hold_that_says_so():
    """Every lot is a loss frozen by a purchase last week. No list the ledger
    would accept exists; the answer is an empty one that says why."""
    then, now = [100.0] * 3, [70.0] * 3
    ledger, book, risk, prices, _ = simple_book(then, now, [100] * 3)
    for s in book.symbols:
        ledger.buy(s, book.on - timedelta(days=6), 1, 70.0)
    book = export_lots(ledger, book.symbols, book.on)
    opt = TaxAwareOptimizer()
    out = opt.propose(book=book, risk=risk, target=np.full(3, 1 / 3), prices=prices, cash=-500.0)
    assert out.status is SolveStatus.HOLD
    assert "cash is negative" in out.reason
    assert not out.sells.any() and not out.buys.any()


def test_cash_further_below_zero_than_the_stocks_are_worth_is_a_hold():
    case = random_case(3, 8, steps=8)
    out = TaxAwareOptimizer().propose(**{**case.inputs(), "cash": -1e9})
    assert out.status is SolveStatus.HOLD and out.reason == "the portfolio has no value"


# ------------------------------------------------ trades that improve nothing


def test_with_no_risk_term_only_losses_are_sold_and_nothing_is_bought():
    """Found in review: with no risk aversion a lot at exactly its basis was
    sold and cash was spent, for no change in the objective."""
    then, now = [50.0, 50.0, 50.0, 50.0], [50.0, 40.0, 60.0, 50.0]
    ledger, book, risk, prices, _ = simple_book(then, now, [100, 100, 100, 100])
    case = Case(ledger, book, risk, np.full(4, 0.25), prices, 5_000.0)
    cfg = OptimizerConfig(risk_aversion=0.0)
    opt = TaxAwareOptimizer(cfg)
    out = opt.propose(**case.inputs())
    assert out.status is SolveStatus.OK
    np.testing.assert_array_equal(out.sells, [0.0, 100.0, 0.0, 0.0])
    assert not out.buys.any()
    replay(case, cfg, out)


def test_an_improvement_within_solver_accuracy_is_not_traded(monkeypatch):
    """The trades returned must beat not trading by more than the solver's
    accuracy. Here the only possible gain is far below it."""
    then, now = [50.0] * 3, [50.0 - 1e-9] * 3
    ledger, book, risk, prices, _ = simple_book(then, now, [100, 100, 100])
    target = book.position() * prices
    target = target / target.sum()
    cfg = OptimizerConfig(min_trade=0.0, cash_buffer=0.0)
    opt = TaxAwareOptimizer(cfg)
    out = opt.propose(book=book, risk=risk, target=target, prices=prices, cash=0.0)
    assert out.status is SolveStatus.OK
    assert not out.sells.any() and not out.buys.any()


# ------------------------------------------------- approaching the name cap


def equal_book(n: int, *, gain: float = 1.2):
    """``n`` stocks, one lot each, equal value, all at a gain."""
    then, now = [50.0] * n, [50.0 * gain] * n
    ledger, book, risk, prices, _ = simple_book(then, now, [100] * n)
    return Case(ledger, book, risk, np.full(n, 1.0 / n), prices, 0.0)


def step(case: Case, cfg: OptimizerConfig, opt: TaxAwareOptimizer):
    """Trade, book it, and move on five weeks (past the wash window)."""
    out = opt.propose(**case.inputs())
    cash = replay(case, cfg, out)
    later = case.book.on + timedelta(days=35)
    book = export_lots(case.ledger, case.book.symbols, later)
    risk = replace(case.risk, as_of=later)
    return out, replace(case, book=book, risk=risk, cash=float(cash))


def test_a_name_cap_far_below_the_book_is_approached_over_several_calls():
    """Found in review: a cap of 20 names on a 500-name book sold 96% of it
    in one call. At most ``max_name_exits`` names are now left per call, and
    the status says the cap has not been reached yet."""
    case = equal_book(30)
    cfg = OptimizerConfig(max_names=4, max_name_exits=10)
    opt = TaxAwareOptimizer(cfg)
    held, statuses = [], []
    for _ in range(4):
        out, case = step(case, cfg, opt)
        held.append(opt.last.names_held)
        statuses.append(out.status)
        if out.status is SolveStatus.RELAXED:
            assert out.reason.startswith("max_names 4 not reached, ")
            assert "at most 10 names are left in one call" in out.reason
    assert held == [20, 10, 4, 4]
    assert statuses == [SolveStatus.RELAXED, SolveStatus.RELAXED, SolveStatus.OK, SolveStatus.OK]


def test_without_an_exit_limit_the_cap_is_met_at_once():
    case = equal_book(30)
    cfg = OptimizerConfig(max_names=4, max_name_exits=None)
    opt = TaxAwareOptimizer(cfg)
    out, _ = step(case, cfg, opt)
    assert out.status is SolveStatus.OK and opt.last.names_held == 4


def test_with_a_turnover_cap_the_name_cap_is_approached_not_dropped():
    """Twelve equal names, a cap of four and 20% turnover: two names (8.3%
    each) can be left today, not eight. The name cap used to be dropped."""
    case = equal_book(12)
    cfg = OptimizerConfig(max_names=4, turnover_cap=0.2, min_trade=0.0)
    opt = TaxAwareOptimizer(cfg)
    out, _ = step(case, cfg, opt)
    assert out.status is SolveStatus.RELAXED
    assert "max_names dropped" not in out.reason and "turnover_cap dropped" not in out.reason
    assert out.reason.startswith("max_names 4 not reached, 10 allowed today")
    assert opt.last.names_held == 10
    prep = prepared(case, cfg)
    sold = float((out.sells * case.prices[case.book.stock]).sum()) / prep.value
    bought = float(out.buys @ case.prices) / prep.value
    assert sold + bought <= 0.2 + 1e-6


def test_the_sides_of_a_capped_answer_are_in_the_trade_list_not_only_in_last():
    """Nothing a caller needs is only in ``optimizer.last``."""
    case = equal_book(30)
    cfg = OptimizerConfig(max_names=4)
    opt = TaxAwareOptimizer(cfg)
    out = opt.propose(**case.inputs())
    assert (out.status, out.reason) == (opt.last.status, opt.last.reason)
    assert tr.names_held(prepared(case, cfg), tr.hold(prepared(case, cfg))) == 30
    cash = apply_trades(case.ledger, case.book, out, case.prices, cash=Fraction(0))
    assert cash >= 0


def test_negative_cash_is_covered_when_the_solver_spreads_sales_below_the_dust_limit():
    """The solver's sales are each below ``min_trade`` and are dropped, so
    sales are added until the debt is covered. Before, the optimizer returned
    ``hold`` on the large-dust and large-debt cases here."""
    for dust in (100.0, 1000.0):
        cfg = OptimizerConfig(min_trade=dust)
        for seed in range(6):
            for share in (0.0002, 0.0024, 0.025, 0.3):
                base = random_case(seed, 30, steps=10, near=0.1)  # replay books into its ledger
                held = float((base.book.shares * base.prices[base.book.stock]).sum())
                case = replace(base, cash=-share * held)
                out = TaxAwareOptimizer(cfg).propose(**case.inputs())
                assert out.status is not SolveStatus.HOLD, (dust, seed, share, out.reason)
                left = replay(case, cfg, out)  # raises if refused; asserts cash is not negative
                # Covered, and nothing is sold wholesale: what is left over is the
                # cash buffer and purchases dropped as dust.
                assert 0 <= left <= 0.02 * held + 5 * dust, (dust, seed, share, left)


def test_covering_negative_cash_past_a_turnover_cap_is_reported_as_relaxed():
    """One dust-sized sale is more than a tight turnover cap allows. The debt
    is covered anyway, and the list says a limit was exceeded."""
    base = random_case(0, 12, steps=10, near=0.1)
    held = float((base.book.shares * base.prices[base.book.stock]).sum())
    case = replace(base, cash=-2e-5 * held)
    cfg = OptimizerConfig(min_trade=1000.0, turnover_cap=0.001)
    out = TaxAwareOptimizer(cfg).propose(**case.inputs())
    assert out.status is SolveStatus.RELAXED and "negative cash" in out.reason
    assert replay(case, cfg, out) >= 0
