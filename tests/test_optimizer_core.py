"""The optimizer against exact answers: a second solver, optimality conditions,
exhaustive search and closed-form cases."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest

from openharvest import Ledger
from openharvest.interfaces import FactorRisk, SolveStatus
from openharvest.lotbook import apply_trades, export_lots
from openharvest.optimize import OptimizerConfig, TaxAwareOptimizer
from openharvest.optimize.prepare import evaluate
from openharvest.optimize.qp import Outcome, Settings, build, clarabel_solve, solve

from .optimizer_cases import (
    limits_of,
    names_exhaustive,
    prepared,
    random_case,
    reference_solve,
    side_gaps,
)

VARIANTS = [
    OptimizerConfig(min_trade=0),
    OptimizerConfig(min_trade=0, risk_aversion=20, cost_rate=0.001),
    OptimizerConfig(min_trade=0, risk_aversion=500, turnover_cap=0.2),
    OptimizerConfig(min_trade=0, active_bound=0.3, cash_buffer=0.0),
    OptimizerConfig(min_trade=0, cost_rate=0.002, turnover_cap=0.4, active_bound=0.35),
    OptimizerConfig(min_trade=0, risk_aversion=0.0, cost_rate=0.0005),
]


def core(seed: int, cfg: OptimizerConfig, harvest: bool):
    case = random_case(seed, 6)
    prep = prepared(case, cfg)
    opt = TaxAwareOptimizer(cfg)
    sides = opt._sides(
        prep,
        np.full(prep.n_groups, harvest),
        np.zeros(prep.n, dtype=np.bool_),
        np.ones(prep.n, dtype=np.bool_),
    )
    return prep, sides


@pytest.mark.parametrize("seed", range(12))
def test_the_convex_core_matches_a_dense_solve_by_another_solver(seed):
    cfg = VARIANTS[seed % len(VARIANTS)]
    prep, sides = core(seed, cfg, harvest=seed % 2 == 0)
    args = (sides.free_lots, sides.free_stocks, sides.fixed_lots)
    ours = solve(
        prep,
        cfg,
        limits_of(cfg),
        free_lots=args[0],
        free_stocks=args[1],
        fixed_lots=args[2],
        solver=clarabel_solve,
        settings=Settings(),
    )
    ref = reference_solve(prep, cfg, limits_of(cfg), *args)
    if ref is None:
        assert ours.outcome is Outcome.INFEASIBLE
        return
    assert ours.outcome is Outcome.SOLVED
    value = evaluate(prep, cfg, ours.sold, ours.bought).total
    # Both solvers stop at about 1e-8; the objective is of order one here.
    assert value == pytest.approx(ref[0], rel=1e-7, abs=1e-9)
    if cfg.risk_aversion > 0:  # the weights are unique only with a risk term
        after = prep.weight - np.bincount(prep.book.stock, weights=ours.sold, minlength=prep.n)
        ref_after = prep.weight - np.bincount(prep.book.stock, weights=ref[1], minlength=prep.n)
        np.testing.assert_allclose(after + ours.bought, ref_after + ref[2], atol=2e-5)


@pytest.mark.parametrize("seed", range(12))
def test_the_solution_satisfies_the_optimality_conditions(seed):
    """Feasibility and the sign of every reduced cost (KKT), from the duals."""
    cfg = VARIANTS[seed % len(VARIANTS)]
    prep, sides = core(seed, cfg, harvest=seed % 2 == 0)
    limits = limits_of(cfg)
    out = solve(
        prep,
        cfg,
        limits,
        free_lots=sides.free_lots,
        free_stocks=sides.free_stocks,
        fixed_lots=sides.fixed_lots,
        solver=clarabel_solve,
        settings=Settings(),
    )
    if out.outcome is Outcome.INFEASIBLE:
        return
    assert out.outcome is Outcome.SOLVED
    if out.detail == "no variables":
        return  # without a risk term, nothing on this side is worth trading
    sold, bought = out.sold, out.bought
    kappa = cfg.cost_rate
    # Primal feasibility.
    assert (sold >= 0).all() and (sold <= prep.lot_weight + 1e-12).all()
    assert not sold[~sides.free_lots & ~sides.fixed_lots].any()
    assert not bought[~sides.free_stocks].any()
    spent = (1 + kappa) * bought.sum() - (1 - kappa) * sold.sum()
    assert spent <= prep.cash - prep.cash_floor + 1e-9
    if limits.turnover_cap is not None:
        assert sold.sum() + bought.sum() <= limits.turnover_cap + 1e-9
    active = prep.weight - np.bincount(prep.book.stock, weights=sold, minlength=prep.n)
    active = active + bought - prep.target
    if limits.active_bound is not None:
        assert (np.abs(active) <= limits.active_bound + 1e-9).all()
    # Reduced costs: zero inside the box, not negative at zero, not positive
    # at the upper bound. Units: basis points of objective per percent.
    tol = 2e-4
    inside = 1e-7
    lots = sides.free_lots
    at_zero = lots & (sold <= inside)
    at_top = lots & (sold >= prep.lot_weight - inside)
    between = lots & ~at_zero & ~at_top
    assert (out.sell_price[at_zero] >= -tol).all()
    assert (out.sell_price[at_top] <= tol).all()
    assert np.abs(out.sell_price[between]).max(initial=0.0) <= tol
    stocks = sides.free_stocks
    assert (out.buy_price[stocks & (bought <= inside)] >= -tol).all()
    assert np.abs(out.buy_price[stocks & (bought > inside)]).max(initial=0.0) <= tol


def test_the_covariance_is_only_ever_used_in_factor_form():
    """The conic matrices grow with lots + stocks, not with stocks squared."""
    cfg = OptimizerConfig()
    prep, sides = core(3, cfg, harvest=True)
    problem, _ = build(
        prep,
        cfg,
        limits_of(cfg),
        free_lots=sides.free_lots,
        free_stocks=sides.free_stocks,
        fixed_lots=sides.fixed_lots,
    )
    n, k = prep.risk.exposures.shape
    assert problem.p.nnz == n + k * (k + 1) // 2
    assert problem.a.nnz <= 5 * prep.n_lots + 5 * n + n * k + k


# ---------------------------------------------------------- exhaustive search


# Exact answers out of 20 (seeds 0 to 19) and out of 60 (seeds 100 to 159) when
# measured, by risk aversion and by whether the portfolio already tracks the
# index (``near``). The whole table, and the same before the relaxation start
# and the trial moves were added, is in docs/optimizer.md.
SIDE_CASES = [
    # risk aversion, near, exact of 20, exact of 60
    (5.0, None, 20, 59),
    (5.0, 0.1, 14, 50),
    (100.0, None, 20, 60),
    (100.0, 0.1, 19, 59),
    (1000.0, None, 20, 60),
    (1000.0, 0.1, 19, 60),
]
EXACT = 1e-7  # of portfolio value: ten cents in a million dollars


@pytest.mark.parametrize(("risk_aversion", "near", "exact_20", "exact_60"), SIDE_CASES)
def test_side_selection_against_every_assignment_of_sides(risk_aversion, near, exact_20, exact_60):
    """The heuristic against the exact optimum over all sides, 20 cases per
    setting. It is not exact everywhere: where taking a loss and staying at
    target pull hardest against each other (low risk aversion, a portfolio
    already near the index) it missed in 6 of 20, by at most 4e-4 of
    portfolio value and 7% of what the exact optimum gains over not trading.
    One case fewer than measured is allowed, for another platform's rounding."""
    gaps, lost = side_gaps(risk_aversion, near, range(20))
    assert gaps.min() > -1e-7  # nothing beats the exact optimum
    assert (gaps < EXACT).sum() >= exact_20 - 1
    assert gaps.max() < 1e-3  # measured 3.7e-4 at worst
    assert lost.max() < 0.15  # measured 7.2% at worst


@pytest.mark.slow
@pytest.mark.parametrize(("risk_aversion", "near", "exact_20", "exact_60"), SIDE_CASES)
def test_side_selection_on_the_sixty_cases_of_the_review(risk_aversion, near, exact_20, exact_60):
    """The 60 cases on which the review measured the first version (which
    was exact in 42, 43, 60, 51, 60 and 58 of them, and lost up to 71% of the
    attainable improvement). Measured now: 59, 50, 60, 59, 60, 60; worst gap
    2.4e-3 of portfolio value; worst share lost 19%."""
    gaps, lost = side_gaps(risk_aversion, near, range(100, 160))
    assert gaps.min() > -1e-7
    assert (gaps < EXACT).sum() >= exact_60 - 1
    assert gaps.max() < 5e-3
    assert lost.max() < 0.25


def test_the_name_cap_against_every_set_of_names():
    """The capped heuristic against the exact mixed-integer optimum, by
    enumerating every set of at most four of seven names and every assignment
    of sides.

    Measured over 36 cases when written: with the swap search (the default)
    exact in all 36; without it exact in 31, mean gap 3.3%, worst 56%.
    """
    with_swaps, without = [], []
    for seed in range(14):
        base = OptimizerConfig(min_trade=0, cash_buffer=0.0, max_names=4)
        case = random_case(seed, 7, scale=1e8)
        prep = prepared(case, base)
        exact = None
        for cfg, gaps in ((base, with_swaps), (replace(base, name_swaps=0), without)):
            opt = TaxAwareOptimizer(cfg)
            out = opt.propose(**case.inputs())
            if "cannot be sold today" in out.reason:
                assert out.status is SolveStatus.RELAXED
                continue
            assert out.status is SolveStatus.OK
            assert opt.last.names_held <= 4
            if exact is None:
                exact = names_exhaustive(opt, prep, 4)
            gaps.append((opt.last.objective - exact) / abs(exact))
    with_swaps, without = np.array(with_swaps), np.array(without)
    assert min(with_swaps.min(), without.min()) > -1e-6
    assert with_swaps.max() < 0.02
    assert with_swaps.mean() <= without.mean() + 1e-9
    assert without.mean() < 0.15


# -------------------------------------------------------------- closed forms


def simple_book(prices_then, prices_now, shares, *, age=400, cash=0.0):
    """One lot per stock bought ``age`` days ago at ``prices_then``."""
    n = len(prices_now)
    symbols = tuple(f"S{i}" for i in range(n))
    ledger = Ledger()
    today = date(2022, 6, 1)
    for i in range(n):
        if shares[i] > 0:
            ledger.buy(
                symbols[i], today - timedelta(days=age), int(shares[i]), float(prices_then[i])
            )
    book = export_lots(ledger, symbols, today)
    rng = np.random.default_rng(5)
    risk = FactorRisk(
        as_of=today,
        symbols=symbols,
        factors=("market",),
        exposures=rng.normal(1.0, 0.2, (n, 1)),
        factor_cov=np.array([[0.03]]),
        specific_var=rng.uniform(0.03, 0.1, n),
    )
    return ledger, book, risk, np.array(prices_now, dtype=float), cash


def test_with_no_tax_and_no_cost_it_trades_to_the_index():
    """Nothing stands between the portfolio and zero tracking error."""
    n = 8
    rng = np.random.default_rng(1)
    then = rng.uniform(20, 100, n).round(2)
    now = (then * rng.uniform(0.7, 1.4, n)).round(2)
    shares = rng.integers(100, 2000, n)
    ledger, book, risk, prices, _ = simple_book(then, now, shares, cash=25_000.0)
    target = rng.dirichlet(np.ones(n) * 3)
    opt = TaxAwareOptimizer(OptimizerConfig(tax_weight=0.0, cash_buffer=0.0, min_trade=0.0))
    out = opt.propose(book=book, risk=risk, target=target, prices=prices, cash=25_000.0)
    assert out.status is SolveStatus.OK
    value = float(book.position() @ prices) + 25_000.0
    sold = np.bincount(book.stock, weights=out.sells, minlength=n)
    weights = (book.position() - sold + out.buys) * prices / value
    np.testing.assert_allclose(weights, target, atol=2e-6)
    assert out.predicted_te < 1e-5
    apply_trades(ledger, book, out, prices, cash=25_000.0)


def test_with_no_holdings_it_buys_the_index():
    n = 10
    rng = np.random.default_rng(2)
    now = rng.uniform(20, 100, n).round(2)
    ledger, book, risk, prices, _ = simple_book(now, now, np.zeros(n))
    target = rng.dirichlet(np.ones(n) * 3)
    opt = TaxAwareOptimizer(OptimizerConfig(cash_buffer=0.0))
    out = opt.propose(book=book, risk=risk, target=target, prices=prices, cash=1_000_000.0)
    assert out.status is SolveStatus.OK and out.predicted_tax == 0.0
    np.testing.assert_allclose(out.buys * prices / 1e6, target, atol=2e-6)
    apply_trades(ledger, book, out, prices, cash=1_000_000)


def test_with_no_risk_aversion_it_harvests_every_loss_that_is_not_blocked():
    n = 8
    rng = np.random.default_rng(3)
    then = rng.uniform(20, 100, n).round(2)
    change = np.array([0.6, 0.8, 0.95, 0.99, 1.01, 1.1, 1.5, 0.7])
    now = (then * change).round(2)
    ledger, book, risk, prices, _ = simple_book(then, now, np.full(n, 500))
    # A purchase last week blocks the loss on the last stock.
    ledger.buy("S7", book.on - timedelta(days=7), 10, float(now[7]))
    book = export_lots(ledger, book.symbols, book.on)
    target = np.full(n, 1 / n)
    opt = TaxAwareOptimizer(OptimizerConfig(risk_aversion=0.0, min_trade=0.0))
    out = opt.propose(book=book, risk=risk, target=target, prices=prices, cash=0.0)
    assert out.status is SolveStatus.OK
    gain = book.unrealized(prices)
    old = book.age_days > 30
    free = (gain < 0) & (book.stock != 7)
    np.testing.assert_array_equal(out.sells[free], book.shares[free])
    assert not out.sells[(gain > 0)].any()  # no gain is taken for nothing
    assert not out.sells[(book.stock == 7) & old].any()  # the blocked loss stays
    rate = 0.238  # every lot sold is long-term
    assert out.predicted_tax == pytest.approx(rate * gain[free].sum(), rel=1e-9)
    before = len(ledger.realizations)
    apply_trades(ledger, book, out, prices, cash=0)
    assert all(r.disallowed == 0 for r in ledger.realizations[before:])


def test_with_every_lot_at_a_gain_and_a_high_tax_weight_it_holds():
    n = 8
    rng = np.random.default_rng(4)
    then = rng.uniform(20, 100, n).round(2)
    now = (then * rng.uniform(1.2, 2.0, n)).round(2)
    ledger, book, risk, prices, _ = simple_book(then, now, rng.integers(100, 2000, n))
    target = rng.dirichlet(np.ones(n))
    opt = TaxAwareOptimizer(OptimizerConfig(tax_weight=1e4))
    out = opt.propose(book=book, risk=risk, target=target, prices=prices, cash=0.0)
    # Holding is the solved optimum here, not a failure.
    assert out.status is SolveStatus.OK
    assert not out.sells.any() and not out.buys.any()
    assert out.predicted_tax == 0.0
    weights = book.position() * prices / float(book.position() @ prices)
    assert out.predicted_te == pytest.approx(risk.tracking_error(weights, target))


def test_a_gain_is_taken_when_the_risk_it_removes_is_worth_the_tax():
    """One stock is most of the portfolio; lowering the tax weight to zero
    must sell more of it than the default, and the default more than none."""
    then = [10.0, 50.0, 50.0, 50.0]
    now = [40.0, 50.5, 50.5, 50.5]
    ledger, book, risk, prices, _ = simple_book(then, now, [10_000, 500, 500, 500])
    target = np.full(4, 0.25)
    sold = []
    for tax_weight in (0.0, 1.0, 1e4):
        opt = TaxAwareOptimizer(OptimizerConfig(tax_weight=tax_weight))
        out = opt.propose(book=book, risk=risk, target=target, prices=prices, cash=0.0)
        assert out.status is SolveStatus.OK
        sold.append(float(out.sells[book.stock == 0].sum()))
    assert sold[0] > sold[1] > sold[2] == 0.0
