"""Directed tests of single rules in the optimizer: each one is a safeguard
that the larger tests exercise only together with another."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from openharvest import Ledger
from openharvest.interfaces import SolveStatus
from openharvest.lotbook import apply_trades, export_lots
from openharvest.optimize import OptimizerConfig, TaxAwareOptimizer, qp
from openharvest.optimize import trades as tr
from openharvest.optimize.qp import ConicProblem, ConicSolution, Outcome, Settings
from openharvest.smoke import ThresholdOptimizer
from tests.examples import examples

from .optimizer_cases import Case, prepared, random_case, random_risk
from .test_optimizer_core import simple_book
from .test_optimizer_ladder import loss_case
from .test_optimizer_properties import replay, tax_at


def do_nothing(problem: ConicProblem, settings: Settings) -> ConicSolution:
    """Claims to have solved, and trades nothing."""
    return ConicSolution(
        Outcome.SOLVED, np.zeros(problem.q.shape[0]), np.zeros(problem.b.shape[0]), 1, 0.0, "Solved"
    )


@pytest.fixture
def trusting(monkeypatch):
    """Take a solver's "solved" on trust: no residual check. For the guards
    that sit behind that check and would otherwise never be reached."""
    monkeypatch.setattr(qp, "KKT_TOLERANCE", np.inf)


def sell_everything(problem: ConicProblem, settings: Settings) -> ConicSolution:
    """Claims to have solved, and sells every lot it may."""
    return ConicSolution(
        Outcome.SOLVED,
        np.full(problem.q.shape[0], 1e6),
        np.zeros(problem.b.shape[0]),
        1,
        0.0,
        "Solved",
    )


@settings(max_examples=examples(100), deadline=None)
@given(
    seed=st.integers(0, 10**6),
    cost=st.sampled_from([0.0, 0.001, 0.02]),
    tax_weight=st.sampled_from([0.5, 1.0, 3.0]),
)
def test_the_tax_in_the_objective_is_the_tax_the_ledger_books(seed, cost, tax_weight):
    """For any sale, not only the optimizer's: sell a random part of every
    lot that may be sold and compare the objective's tax term with the
    realizations, trading cost included."""
    cfg = OptimizerConfig(cost_rate=cost, tax_weight=tax_weight, min_trade=0.0)
    case = random_case(seed, 5, steps=6)
    prep = prepared(case, cfg)
    rng = np.random.default_rng(seed)
    part = rng.choice([0.0, 0.3, 1.0], prep.n_lots) * prep.lot_weight
    trades = tr.to_shares(prep, cfg, np.where(prep.can_sell, part, 0.0), np.zeros(prep.n))
    before = len(case.ledger.realizations)
    out = TaxAwareOptimizer(cfg).propose(**case.inputs())  # for a well-formed TradeList
    booked_list = type(out)(
        on=out.on,
        buys=trades.buys,
        sells=trades.sells,
        predicted_tax=tr.predicted_tax(prep, cfg, trades),
        predicted_te=0.0,
    )
    apply_trades(case.ledger, case.book, booked_list, case.prices, cash=case.cash, cost_rate=cost)
    new = case.ledger.realizations[before:]
    assert all(r.disallowed == 0 for r in new)
    booked = float(tax_at(cfg.rates, new))
    in_objective = tr.objective(prep, cfg, trades).tax * prep.value / tax_weight
    assert in_objective == pytest.approx(booked, rel=1e-9, abs=1e-6)
    assert booked_list.predicted_tax == pytest.approx(booked, rel=1e-9, abs=1e-6)


@settings(max_examples=examples(100), deadline=None)
@given(seed=st.integers(0, 10**6), threshold=st.sampled_from([0.0, 0.05, 0.1, 0.3]))
def test_the_fallback_rule_is_the_stand_in(seed, threshold):
    """With no cost, no buffer and no dust limit the rule's trades are the
    stand-in's, up to rounding down to the share grid."""
    cfg = OptimizerConfig(cash_buffer=0.0, min_trade=0.0, fallback_threshold=threshold)
    case = random_case(seed, 6, steps=6, cash_share=0.05)
    prep = prepared(case, cfg)
    ours = tr.to_shares(prep, cfg, *tr.threshold_rule(prep, cfg), noise=0.0)
    theirs = ThresholdOptimizer(threshold, cfg.rates).propose(**case.inputs())
    np.testing.assert_array_equal(ours.sells, theirs.sells)
    # Floored to the grid, then scaled to the cash budget and floored again:
    # up to two grid steps and the scaling apart (largest seen 1.8e-6 shares).
    np.testing.assert_allclose(ours.buys, theirs.buys, atol=3e-6, rtol=1e-7)
    assert (ours.buys <= theirs.buys + 1e-12).all()
    assert tr.predicted_tax(prep, cfg, ours) == pytest.approx(theirs.predicted_tax, abs=1e-6)


def test_rounding_never_buys_where_a_loss_is_sold_whatever_the_solver_said():
    case = loss_case()
    cfg = OptimizerConfig(min_trade=0.0)
    prep = prepared(case, cfg)
    sold = np.where(prep.can_sell & prep.loss_like, prep.lot_weight, 0.0)
    assert sold.any()
    bought = np.full(prep.n, 0.01)  # a "solution" that buys every stock back
    trades = tr.to_shares(prep, cfg, sold, bought)
    lost = np.zeros(prep.n, dtype=np.bool_)
    lost[case.book.stock[trades.sells > 0]] = True
    assert lost.any() and not trades.buys[lost].any()
    assert not tr.problems(prep, cfg, trades)
    # And the check itself sees the violation when it is put back.
    bad = tr.Shares(trades.sells, np.where(lost, 1.0, trades.buys), trades.sold, trades.bought)
    assert "a stock is bought on the day it is sold at a loss" in tr.problems(prep, cfg, bad)


def test_the_check_names_each_kind_of_bad_trade():
    case = loss_case()
    cfg = OptimizerConfig()
    prep = prepared(case, cfg)
    none = tr.hold(prep)
    assert tr.problems(prep, cfg, none) == []
    over = tr.Shares(case.book.shares * 1.01, none.buys, none.sold, none.bought)
    assert "a sale exceeds its lot" in tr.problems(prep, cfg, over)
    negative = tr.Shares(none.sells, none.buys - 1.0, none.sold, none.bought)
    assert "a trade is negative" in tr.problems(prep, cfg, negative)
    nan = tr.Shares(none.sells, none.buys * np.nan, none.sold, none.bought)
    assert tr.problems(prep, cfg, nan) == ["a trade is not finite"]
    rich = tr.Shares(none.sells, none.buys + 1e9, none.sold, none.bought)
    assert "the purchases cost more than the cash available" in tr.problems(prep, cfg, rich)


def test_a_solution_worse_than_holding_is_not_traded(trusting):
    """Every lot is at a gain and the tax weight is high. A solver that says
    to sell everything is overruled: the answer is to hold."""
    then, now = [50.0] * 4, [80.0] * 4
    ledger, book, risk, prices, _ = simple_book(then, now, [100, 200, 300, 400])
    opt = TaxAwareOptimizer(OptimizerConfig(tax_weight=50.0), solver=sell_everything)
    out = opt.propose(
        book=book, risk=risk, target=np.array([0.1, 0.2, 0.3, 0.4]), prices=prices, cash=0.0
    )
    assert not out.sells.any() and not out.buys.any()
    assert opt.last.objective == opt.last.hold_objective


def test_the_threshold_rule_overrules_a_solution_it_beats(trusting):
    """A solver that claims the optimum is to do nothing, on a day the rule
    has losses to take: the rule's trades are returned and counted. (With
    the residual check on, the claim itself is caught first.)"""
    case = loss_case()
    cfg = OptimizerConfig()
    opt = TaxAwareOptimizer(cfg, solver=do_nothing)
    out = opt.propose(**case.inputs())
    assert out.status is SolveStatus.FALLBACK
    assert out.reason == "threshold rule beat the solver"
    assert out.sells.any() and opt.last.objective < opt.last.hold_objective
    replay(case, cfg, out)


def test_the_cash_buffer_never_forces_a_sale():
    """No cash, a 5% buffer, every lot at a gain: selling to build the buffer
    would cost tax for nothing, and is not required."""
    then, now = [50.0] * 4, [80.0] * 4
    ledger, book, risk, prices, _ = simple_book(then, now, [100, 200, 300, 400])
    cfg = OptimizerConfig(cash_buffer=0.05)
    opt = TaxAwareOptimizer(cfg)
    out = opt.propose(
        book=book, risk=risk, target=np.array([0.1, 0.2, 0.3, 0.4]), prices=prices, cash=0.0
    )
    assert out.status is SolveStatus.OK
    assert not out.sells.any() and not out.buys.any()
    prep = prepared(Case(ledger, book, risk, np.array([0.1, 0.2, 0.3, 0.4]), prices, 0.0), cfg)
    assert prep.cash_floor == 0.0


def test_leaving_a_stock_at_a_loss_blocks_buying_its_other_share_class():
    """The name cap sells out one share class at a loss. Its twin must not be
    bought the same day, although the twin itself has no loss."""

    def identical(symbol: str) -> str:
        return symbol[0]

    symbols = ("A1", "A2", "B", "C")
    ledger = Ledger(identical=identical)
    today = simple_book([1.0], [1.0], [0])[1].on
    start = today - timedelta(days=200)
    ledger.buy("A1", start, 100, 100.0)  # now 60: a loss
    ledger.buy("B", start, 100, 50.0)
    ledger.buy("C", start, 100, 50.0)
    prices = np.array([60.0, 60.0, 80.0, 80.0])
    book = export_lots(ledger, symbols, today)
    rng = np.random.default_rng(0)
    case = Case(
        ledger=ledger,
        book=book,
        risk=random_risk(rng, symbols, today),
        target=np.array([0.05, 0.45, 0.25, 0.25]),
        prices=prices,
        cash=20_000.0,
    )
    cfg = OptimizerConfig(max_names=3)
    prep = prepared(case, cfg)
    opt = TaxAwareOptimizer(cfg)
    out_mask = np.array([True, False, False, False])
    sides = opt._sides(
        prep, np.zeros(prep.n_groups, dtype=np.bool_), out_mask, np.ones(4, dtype=np.bool_)
    )
    np.testing.assert_array_equal(sides.fixed_lots, book.stock == 0)
    assert not sides.free_stocks[1]  # A2: same group as the loss being sold
    assert sides.free_stocks[2] and sides.free_stocks[3]
    out = opt.propose(**case.inputs())
    replay(case, cfg, out)


def test_solver_noise_does_not_hand_the_day_to_the_threshold_rule():
    """Found in CI: no risk aversion makes the problem a degenerate linear
    program, the interior-point answer sold 1.7e-8 of the portfolio from a
    gain lot, and the rule, exactly on the corner, was better by 6e-11."""
    cfg = OptimizerConfig(risk_aversion=0.0, cash_buffer=0.0, min_trade=0.0)
    case = random_case(156, 2, steps=6, cash_share=0.0)
    opt = TaxAwareOptimizer(cfg)
    out = opt.propose(**case.inputs())
    assert out.status is SolveStatus.OK
    gain = case.book.unrealized(case.prices)
    assert not out.sells[gain > 0].any()
    replay(case, cfg, out)


@pytest.mark.parametrize(
    ("seed", "cash_share", "settings"),
    [
        # A loss sale of 1.3e-9 of the portfolio, solver noise, once kept a
        # stock on the selling side while the threshold rule bought it.
        (939909, 0.01, {"cash_buffer": 0.0, "active_bound": 0.25, "max_names": 4}),
        # A stock that did sell a loss when buying it was worth more: the
        # rule's sides are tried again, also under a name cap.
        (138790, 0.5, {"cash_buffer": 0.001, "max_names": 2}),
    ],
)
def test_sides_the_threshold_rule_found_better_are_taken_up(seed, cash_share, settings):
    cfg = OptimizerConfig(risk_aversion=5.0, tax_weight=5.0, cost_rate=0.0005, **settings)
    case = random_case(seed, 2, steps=6, cash_share=cash_share)
    opt = TaxAwareOptimizer(cfg)
    out = opt.propose(**case.inputs())
    assert out.status is SolveStatus.OK
    prep = prepared(case, cfg)
    rule = tr.to_shares(prep, cfg, *tr.threshold_rule(prep, cfg), noise=0.0)
    assert opt.last.objective <= tr.objective(prep, cfg, rule).total + 1e-9
    replay(case, cfg, out)


# ------------------------- the ledger's groups and window, read from the book


def share_class(symbol: str) -> str:
    return "A" if symbol.startswith("A") else symbol


def class_case(ledger: Ledger, target, prices, *, cash: float = 100.0) -> Case:
    symbols = ("A1", "A2", "B")
    today = simple_book([1.0], [1.0], [0])[1].on
    risk = random_risk(np.random.default_rng(0), symbols, today)
    return Case(
        ledger=ledger,
        book=export_lots(ledger, symbols, today),
        risk=risk,
        target=np.array(target),
        prices=np.array(prices),
        cash=cash,
    )


def test_the_ledgers_share_classes_are_respected_without_any_configuration():
    """Found in review: the ledger grouped A1 and A2, the optimizer was built
    with defaults, sold A1 at a loss and bought A2 the same day, reported OK,
    and the ledger disallowed $4,000. The groups now come with the lot book."""
    today = simple_book([1.0], [1.0], [0])[1].on
    ledger = Ledger(identical=share_class)
    ledger.buy("A1", today - timedelta(days=420), 100, 100.0)
    ledger.buy("B", today - timedelta(days=420), 100, 100.0)
    case = class_case(ledger, [0.0, 0.5, 0.5], [60.0, 60.0, 100.0])
    np.testing.assert_array_equal(case.book.group, [0, 0, 2])
    cfg = OptimizerConfig()
    out = TaxAwareOptimizer(cfg).propose(**case.inputs())
    sold_loss = out.sells[case.book.stock == 0].any()
    assert not (sold_loss and out.buys[1] > 0)
    replay(case, cfg, out)


@pytest.mark.parametrize(
    ("window", "ages", "frozen"),
    [
        (60, (45,), True),  # inside the ledger's 60 days, outside the usual 30
        (30, (45,), False),
        (10, (20,), False),  # outside the ledger's 10 days, inside the usual 30
        (10, (20, 5), True),
        (30, (30,), True),  # the last day of the window
        (30, (31,), False),
    ],
)
def test_the_wash_window_is_the_ledgers(window, ages, frozen):
    """Found in review: with a 60-day ledger the optimizer used 30 days, and
    took a 45-day-old purchase for no obstacle to selling an older loss."""
    today = simple_book([1.0], [1.0], [0])[1].on
    ledger = Ledger(identical=share_class, wash_window_days=window)
    ledger.buy("A1", today - timedelta(days=420), 100, 100.0)  # the loss
    ledger.buy("B", today - timedelta(days=420), 100, 100.0)
    for age in ages:
        ledger.buy("A1", today - timedelta(days=age), 10, 50.0)  # recent, at a gain
    case = class_case(ledger, [0.5, 0.0, 0.5], [60.0, 60.0, 100.0])
    assert case.book.wash_window_days == window
    cfg = OptimizerConfig(risk_aversion=0.0)
    prep = prepared(case, cfg)
    assert bool(prep.can_sell[0]) is not frozen
    out = TaxAwareOptimizer(cfg).propose(**case.inputs())
    assert bool(out.sells[0] > 0) is not frozen
    replay(case, cfg, out)
