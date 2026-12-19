"""How the optimizer fails: every rung of the ladder, with the fault injected,
and inputs at the edges."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from fractions import Fraction

import numpy as np
import pytest

from openharvest.interfaces import SolveStatus
from openharvest.lotbook import apply_trades, export_lots
from openharvest.optimize import OptimizerConfig, TaxAwareOptimizer
from openharvest.optimize.qp import ConicProblem, ConicSolution, Outcome, Settings, clarabel_solve

from .optimizer_cases import random_case
from .test_optimizer_core import simple_book
from .test_optimizer_properties import replay


def failing(problem: ConicProblem, settings: Settings) -> ConicSolution:
    empty = np.zeros(0)
    return ConicSolution(Outcome.FAILED, empty, empty, 0, 0.0, "NumericalError")


def raising(problem: ConicProblem, settings: Settings) -> ConicSolution:
    raise RuntimeError("the solver crashed")


def garbage(problem: ConicProblem, settings: Settings) -> ConicSolution:
    rng = np.random.default_rng(0)
    return ConicSolution(
        Outcome.SOLVED,
        rng.normal(0, 50, problem.q.shape[0]),
        rng.normal(0, 50, problem.b.shape[0]),
        1,
        0.0,
        "Solved",
    )


def not_a_number(problem: ConicProblem, settings: Settings) -> ConicSolution:
    return ConicSolution(
        Outcome.SOLVED,
        np.full(problem.q.shape[0], np.nan),
        np.zeros(problem.b.shape[0]),
        1,
        0.0,
        "Solved",
    )


def first_try_fails(problem: ConicProblem, settings: Settings) -> ConicSolution:
    """Fails with the pinned settings, solves with the robust ones."""
    if settings.robust < 2:
        return failing(problem, settings)
    return clarabel_solve(problem, settings)


def loss_case(seed: int = 0):
    """A case where the threshold rule, on its own, beats holding."""
    for s in range(seed, seed + 200):
        case = random_case(s, 6, near=0.1)
        out = TaxAwareOptimizer(solver=failing).propose(**case.inputs())
        if out.status is SolveStatus.FALLBACK and out.sells.any():
            return random_case(s, 6, near=0.1)
    raise AssertionError("no case where the threshold rule beats holding")


@pytest.mark.parametrize("solver", [failing, raising, not_a_number])
def test_a_failed_solver_ends_in_the_threshold_rule_not_an_exception(solver):
    case = loss_case()
    cfg = OptimizerConfig()
    opt = TaxAwareOptimizer(cfg, solver=solver)
    out = opt.propose(**case.inputs())
    assert out.status is SolveStatus.FALLBACK
    assert opt.last.reason.startswith("solver failed")
    assert opt.last.retries >= 1  # the robust settings were tried first
    assert out.sells.any()
    assert out.predicted_tax < 0
    assert opt.last.objective < opt.last.hold_objective
    assert opt.counters.by_status == {"fallback": 1}
    replay(case, cfg, out)


def test_a_failed_solver_holds_when_the_rule_has_nothing_better():
    then, now = [50.0] * 4, [80.0] * 4
    ledger, book, risk, prices, _ = simple_book(then, now, [100, 200, 300, 400])
    target = np.array([0.1, 0.2, 0.3, 0.4])  # already on target, all gains, no cash
    opt = TaxAwareOptimizer(solver=failing)
    out = opt.propose(book=book, risk=risk, target=target, prices=prices, cash=0.0)
    assert out.status is SolveStatus.HOLD
    assert not out.sells.any() and not out.buys.any()
    assert out.predicted_tax == 0.0
    assert opt.last.reason == "solver failed: NumericalError"
    apply_trades(ledger, book, out, prices, cash=0)


def test_a_retry_with_robust_settings_is_reported_as_relaxed():
    case = loss_case()
    cfg = OptimizerConfig()
    opt = TaxAwareOptimizer(cfg, solver=first_try_fails)
    out = opt.propose(**case.inputs())
    assert out.status is SolveStatus.RELAXED
    assert "solver settings" in opt.last.relaxed
    assert opt.last.retries >= 2  # both retry levels were needed
    replay(case, cfg, out)
    # The answer is the one the default settings give.
    plain = TaxAwareOptimizer(cfg)
    case2 = loss_case()
    same = plain.propose(**case2.inputs())
    assert opt.last.objective == pytest.approx(plain.last.objective, abs=1e-7)
    assert same.status is SolveStatus.OK


def test_a_wrong_solution_is_still_made_safe_to_book():
    """A solver that claims success with nonsense: the trades are clipped,
    checked and compared with holding and the threshold rule."""
    case = loss_case()
    cfg = OptimizerConfig()
    opt = TaxAwareOptimizer(cfg, solver=garbage)
    out = opt.propose(**case.inputs())
    assert opt.last.objective <= opt.last.hold_objective
    replay(case, cfg, out)


def test_an_infeasible_active_bound_is_dropped_and_reported():
    """One stock is far over its bound and can only be sold at a blocked loss."""
    then, now = [100.0, 50.0, 50.0], [60.0, 50.0, 50.0]
    ledger, book, risk, prices, _ = simple_book(then, now, [1000, 100, 100])
    ledger.buy("S0", book.on - timedelta(days=5), 5, 61.0)  # blocks the loss on S0
    book = export_lots(ledger, book.symbols, book.on)
    target = np.array([0.2, 0.4, 0.4])
    cfg = OptimizerConfig(active_bound=0.05)
    opt = TaxAwareOptimizer(cfg)
    out = opt.propose(book=book, risk=risk, target=target, prices=prices, cash=1000.0)
    assert out.status is SolveStatus.RELAXED
    assert opt.last.relaxed == ("active_bound dropped",)
    assert opt.last.reason == "active_bound dropped"
    apply_trades(ledger, book, out, prices, cash=1000)


def test_soft_constraints_are_dropped_in_order():
    """Leaving four of six names needs far more turnover than the cap allows:
    the name cap goes first and the turnover cap is kept."""
    then, now = [50.0] * 6, [60.0] * 6
    ledger, book, risk, prices, _ = simple_book(then, now, [100] * 6)
    cfg = OptimizerConfig(max_names=2, turnover_cap=0.01)
    opt = TaxAwareOptimizer(cfg)
    out = opt.propose(book=book, risk=risk, target=np.full(6, 1 / 6), prices=prices, cash=0.0)
    assert out.status is SolveStatus.RELAXED
    assert opt.last.relaxed == ("max_names dropped",)
    value = float(book.position() @ prices)
    sold = float((out.sells * prices[book.stock]).sum())
    assert (sold + float(out.buys @ prices)) / value <= 0.01 + 1e-5
    apply_trades(ledger, book, out, prices, cash=0)


def test_the_name_cap_is_raised_when_stocks_cannot_be_sold():
    then, now = [100.0] * 5, [70.0] * 5
    ledger, book, risk, prices, _ = simple_book(then, now, [100] * 5)
    for s in ("S0", "S1", "S2"):  # three losses blocked by purchases last week
        ledger.buy(s, book.on - timedelta(days=6), 1, 70.0)
    book = export_lots(ledger, book.symbols, book.on)
    cfg = OptimizerConfig(max_names=2)
    opt = TaxAwareOptimizer(cfg)
    out = opt.propose(book=book, risk=risk, target=np.full(5, 0.2), prices=prices, cash=0.0)
    assert out.status is SolveStatus.RELAXED
    assert out.reason == (
        "max_names 2 not reached, 3 allowed today: that many stocks cannot be sold today"
    )
    assert out.reason == opt.last.reason
    assert opt.last.names_held == 3
    before = len(ledger.realizations)
    apply_trades(ledger, book, out, prices, cash=0)
    assert all(r.disallowed == 0 for r in ledger.realizations[before:])


def test_counters_add_up_over_calls():
    opt = TaxAwareOptimizer()
    for seed in range(5):
        opt.propose(**random_case(seed, 5).inputs())
    opt.solver = failing
    opt.propose(**loss_case().inputs())
    assert opt.counters.calls == 6
    assert sum(opt.counters.by_status.values()) == 6
    assert opt.counters.by_status["fallback"] == 1
    assert opt.counters.by_reason == {"solver failed: NumericalError": 1}
    assert opt.counters.solves >= 5


# ------------------------------------------------------------------ edge inputs


def test_inputs_that_are_not_aligned_are_refused():
    case = random_case(0, 5)
    opt = TaxAwareOptimizer()
    inputs = case.inputs()
    with pytest.raises(ValueError, match="one entry per stock"):
        opt.propose(**{**inputs, "target": case.target[:-1]})
    with pytest.raises(ValueError, match="one entry per stock"):
        opt.propose(**{**inputs, "prices": case.prices[:-1]})
    with pytest.raises(ValueError, match="finite"):
        opt.propose(**{**inputs, "target": np.full(5, np.nan)})
    with pytest.raises(ValueError, match="cash"):
        opt.propose(**{**inputs, "cash": float("nan")})
    other = replace(case.risk, symbols=tuple(reversed(case.risk.symbols)))
    with pytest.raises(ValueError, match="aligned"):
        opt.propose(**{**inputs, "risk": other})


@pytest.mark.parametrize(
    "change",
    [
        {"risk_aversion": -1.0},
        {"cost_rate": 1.0},
        {"cash_buffer": 1.0},
        {"turnover_cap": -0.1},
        {"active_bound": 0.0},
        {"max_names": 0},
        {"min_trade": -1.0},
        {"name_rounds": 0},
    ],
)
def test_a_bad_configuration_is_refused(change):
    with pytest.raises(ValueError):
        OptimizerConfig(**change)


def test_nothing_held_and_no_cash_is_a_hold_that_says_so():
    ledger, book, risk, prices, _ = simple_book([50.0] * 3, [50.0] * 3, [0, 0, 0])
    out = TaxAwareOptimizer().propose(
        book=book, risk=risk, target=np.full(3, 1 / 3), prices=prices, cash=0.0
    )
    assert out.status is SolveStatus.HOLD
    assert out.reason == "the portfolio has no value"
    assert not out.buys.any() and out.sells.shape == (0,)
    assert out.predicted_tax == 0.0 and out.predicted_te == 0.0


def test_a_stock_without_a_price_is_left_alone():
    then, now = [50.0] * 4, [40.0, 60.0, 45.0, 55.0]
    ledger, book, risk, prices, _ = simple_book(then, now, [100] * 4)
    prices = prices.copy()
    prices[0] = np.nan  # halted or delisted: cannot be traded or valued today
    prices[2] = 0.0
    cfg = OptimizerConfig(risk_aversion=0.0)
    out = TaxAwareOptimizer(cfg).propose(
        book=book, risk=risk, target=np.full(4, 0.25), prices=prices, cash=500.0
    )
    assert out.status is SolveStatus.OK
    assert not out.sells[np.isin(book.stock, [0, 2])].any()
    assert not out.buys[[0, 2]].any()
    apply_trades(ledger, book, out, prices, cash=500)


def test_dust_is_not_traded_and_small_remainders_are_sold_out():
    cfg = OptimizerConfig(min_trade=250.0)
    for seed in range(15):
        case = random_case(seed, 6)
        out = TaxAwareOptimizer(cfg).propose(**case.inputs())
        lot_price = case.prices[case.book.stock]
        sold = np.bincount(case.book.stock, weights=out.sells * lot_price, minlength=6)
        bought = out.buys * case.prices
        assert (sold[sold > 0] >= 250.0).all()
        assert (bought[bought > 0] >= 250.0).all()
        partial = (out.sells > 0) & (out.sells < case.book.shares)
        left = (case.book.shares - out.sells) * lot_price
        assert (left[partial] >= 250.0).all()
        replay(case, cfg, out)


def test_whole_lots_are_sold_exactly_and_buys_are_on_the_share_grid():
    cfg = OptimizerConfig()
    grid = Fraction(1, 10**6)
    for seed in range(10):
        case = random_case(seed, 6)
        out = TaxAwareOptimizer(cfg).propose(**case.inputs())
        for q in out.buys[out.buys > 0]:
            assert Fraction(repr(float(q))) % grid == 0
        for j in np.flatnonzero(out.sells > 0):
            if out.sells[j] < case.book.shares[j]:
                assert Fraction(repr(float(out.sells[j]))) % grid == 0
        replay(case, cfg, out)
        after = export_lots(case.ledger, case.book.symbols, case.book.on)
        # No lot is left with less than a grid unit of shares.
        assert (after.shares >= 1e-6).all()


def test_cash_is_not_spent_below_the_buffer_and_never_raised_to_meet_it():
    then, now = [50.0] * 4, [80.0] * 4
    ledger, book, risk, prices, _ = simple_book(then, now, [100, 200, 300, 400])
    value = float(book.position() @ prices)
    target = np.full(4, 0.25)
    cfg = OptimizerConfig(cash_buffer=0.02, tax_weight=0.0)
    # Plenty of cash: it is spent down to the buffer, not past it.
    cash = 0.25 * value
    out = TaxAwareOptimizer(cfg).propose(
        book=book, risk=risk, target=target, prices=prices, cash=cash
    )
    change = apply_trades(ledger, book, out, prices, cash=Fraction(repr(cash)))
    left = float(Fraction(repr(cash)) + change)
    assert left >= 0.02 * (value + cash) - 1e-6
    assert left <= 0.02 * (value + cash) + 1.0  # and it does not sit on more


def test_the_turnover_cap_binds():
    case = random_case(2, 7)
    free = TaxAwareOptimizer(OptimizerConfig())
    free.propose(**case.inputs())
    cfg = OptimizerConfig(turnover_cap=0.03)
    capped = TaxAwareOptimizer(cfg)
    out = capped.propose(**case.inputs())
    assert out.status is SolveStatus.OK
    value = float(case.book.position() @ case.prices) + case.cash
    traded = float((out.sells * case.prices[case.book.stock]).sum() + out.buys @ case.prices)
    assert 0.02 < traded / value <= 0.03 + 1e-5
    assert capped.last.objective >= free.last.objective - 1e-12
    replay(case, cfg, out)


def test_the_active_bound_holds_after_rounding():
    cfg = OptimizerConfig(active_bound=0.08, tax_weight=0.0)
    hits = 0
    for seed in range(12):
        case = random_case(seed, 7, loss_sales=False)
        opt = TaxAwareOptimizer(cfg)
        out = opt.propose(**case.inputs())
        if out.status is not SolveStatus.OK:
            continue
        hits += 1
        value = float(case.book.position() @ case.prices) + case.cash
        sold = np.bincount(case.book.stock, weights=out.sells, minlength=7)
        weights = (case.book.position() - sold + out.buys) * case.prices / value
        assert np.abs(weights - case.target).max() <= 0.08 + 1e-5
    assert hits >= 3


def test_the_retry_settings_solve_a_problem_the_defaults_cycle_on():
    """Found by the property tests: ten variables, and Clarabel 0.11's default
    step alternates between two points for good. The row that sets it off (a
    cash limit with nothing to buy) is no longer built, so it is added back
    here by hand to keep the case."""
    from scipy import sparse

    from openharvest.optimize.qp import build

    from .optimizer_cases import limits_of, prepared

    cfg = OptimizerConfig(risk_aversion=5.0, cash_buffer=0.0, min_trade=0.0)
    case = random_case(76073, 3, steps=6, cash_share=0.5)
    prep = prepared(case, cfg)
    opt = TaxAwareOptimizer(cfg)
    sides = opt._sides(
        prep, np.ones(3, dtype=np.bool_), np.zeros(3, dtype=np.bool_), np.ones(3, dtype=np.bool_)
    )
    assert not sides.free_stocks.any()
    problem, layout = build(
        prep,
        cfg,
        limits_of(cfg),
        free_lots=sides.free_lots,
        free_stocks=sides.free_stocks,
        fixed_lots=sides.fixed_lots,
    )
    assert layout.row_cash == -1
    row = np.zeros((1, problem.q.shape[0]))
    row[0, : layout.n_y] = -1.0
    harder = ConicProblem(
        p=problem.p,
        q=problem.q,
        a=sparse.vstack([problem.a, sparse.csc_matrix(row)], format="csc"),
        b=np.append(problem.b, layout.cash_slack),
        n_equal=problem.n_equal,
    )
    plain = clarabel_solve(problem, Settings())
    assert plain.outcome is Outcome.SOLVED
    for level in (1, 2):
        again = clarabel_solve(harder, Settings(robust=level))
        assert again.outcome is Outcome.SOLVED
        np.testing.assert_allclose(again.x, plain.x, atol=1e-5)
    # And the optimizer as a whole solves the case without a retry.
    out = opt.propose(**case.inputs())
    assert out.status is SolveStatus.OK and opt.last.retries == 0


def always_infeasible(problem: ConicProblem, settings: Settings) -> ConicSolution:
    empty = np.zeros(0)
    return ConicSolution(Outcome.INFEASIBLE, empty, empty, 3, 0.0, "PrimalInfeasible")


def wrong_shape(problem: ConicProblem, settings: Settings) -> ConicSolution:
    return ConicSolution(Outcome.SOLVED, np.zeros(3), np.zeros(2), 1, 0.0, "Solved")


def test_a_solver_that_always_says_infeasible_drops_every_soft_constraint_then_falls_back():
    """Holding satisfies every hard constraint, so a claim of infeasibility
    with nothing soft left is a solver failure, and is handled as one."""
    case = loss_case()
    cfg = OptimizerConfig(max_names=5, active_bound=0.5, turnover_cap=0.5)
    opt = TaxAwareOptimizer(cfg, solver=always_infeasible)
    out = opt.propose(**case.inputs())
    assert opt.last.relaxed == (
        "max_names dropped",
        "active_bound dropped",
        "turnover_cap dropped",
    )
    assert out.status in (SolveStatus.FALLBACK, SolveStatus.HOLD)
    assert opt.last.reason == "infeasible with no soft constraint left"
    replay(case, cfg, out)


def test_a_solution_of_the_wrong_shape_is_a_failure():
    case = loss_case()
    cfg = OptimizerConfig()
    opt = TaxAwareOptimizer(cfg, solver=wrong_shape)
    out = opt.propose(**case.inputs())
    assert out.status is SolveStatus.FALLBACK
    assert opt.last.reason == "solver failed: unusable solution"
    replay(case, cfg, out)


def test_a_trade_list_that_fails_the_last_check_is_not_returned(monkeypatch):
    """The check cannot fail on a rounded solution by construction. If it
    ever does, the solved trades are dropped, not returned."""
    from openharvest.optimize import trades as tr

    case = loss_case()
    cfg = OptimizerConfig()
    real = tr.problems
    calls = []

    def first_one_fails(prep, cfg, trades):
        calls.append(1)
        return ["injected"] if len(calls) == 1 else real(prep, cfg, trades)

    monkeypatch.setattr(tr, "problems", first_one_fails)
    opt = TaxAwareOptimizer(cfg)
    out = opt.propose(**case.inputs())
    assert out.status is SolveStatus.FALLBACK
    assert opt.last.reason == "solution refused: injected"
    monkeypatch.undo()
    replay(case, cfg, out)


def test_clarabel_reports_infeasible_and_malformed_problems_without_raising():
    from scipy import sparse

    p = sparse.csc_matrix((1, 1))
    q = np.array([1.0])
    # x <= -1 and x >= 0
    a = sparse.csc_matrix(np.array([[1.0], [-1.0]]))
    infeasible = ConicProblem(p=p, q=q, a=a, b=np.array([-1.0, 0.0]), n_equal=0)
    assert clarabel_solve(infeasible, Settings()).outcome is Outcome.INFEASIBLE
    # min x with x <= 1 only: unbounded below
    unbounded = ConicProblem(
        p=p, q=q, a=sparse.csc_matrix(np.array([[1.0]])), b=np.array([1.0]), n_equal=0
    )
    assert clarabel_solve(unbounded, Settings()).outcome is Outcome.FAILED
    malformed = ConicProblem(p=p, q=np.array([1.0, 2.0]), a=a, b=np.array([0.0]), n_equal=0)
    out = clarabel_solve(malformed, Settings())
    assert out.outcome is Outcome.FAILED and out.detail
