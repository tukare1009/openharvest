"""Properties every trade list from the optimizer must have, on generated
ledgers, replayed through the exact ledger."""

from __future__ import annotations

from datetime import date, timedelta
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import event, given, settings
from hypothesis import strategies as st

from openharvest import Ledger, LedgerError, TaxRates
from openharvest.interfaces import SolveStatus
from openharvest.lotbook import apply_trades, export_lots
from openharvest.optimize import OptimizerConfig, TaxAwareOptimizer
from openharvest.optimize import trades as tr
from openharvest.optimize.prepare import evaluate
from openharvest.smoke import ThresholdOptimizer
from tests.examples import examples

from .optimizer_cases import Case, limits_of, prepared, random_case, random_risk

configs = st.builds(
    OptimizerConfig,
    risk_aversion=st.sampled_from([0.0, 5.0, 100.0, 2000.0]),
    tax_weight=st.sampled_from([0.0, 1.0, 1.0, 5.0]),
    cost_rate=st.sampled_from([0.0, 0.0, 0.0005, 0.01]),
    cash_buffer=st.sampled_from([0.0, 0.001, 0.05]),
    turnover_cap=st.sampled_from([None, None, 0.02, 0.3]),
    active_bound=st.sampled_from([None, None, 0.02, 0.25]),
    max_names=st.sampled_from([None, None, 2, 4]),
    min_trade=st.sampled_from([0.0, 1.0, 500.0]),
)


def tax_at(rates: TaxRates, realizations) -> Fraction:
    return sum(
        (
            r.recognized * (rates.long_term if r.long_term else rates.short_term)
            for r in realizations
        ),
        Fraction(0),
    )


def replay(case: Case, cfg: OptimizerConfig, out) -> Fraction:
    """Book the trades and check them against the ledger. Returns the cash left."""
    ledger = case.ledger
    before = len(ledger.realizations)
    disallowed = sum((r.disallowed for r in ledger.realizations), Fraction(0))
    cash = Fraction(repr(case.cash))
    # A refused trade list raises here.
    cash += apply_trades(ledger, case.book, out, case.prices, cash=cash, cost_rate=cfg.cost_rate)
    assert cash >= 0
    new = ledger.realizations[before:]
    # No wash sale: nothing new is disallowed, and no earlier loss was
    # disallowed by today's purchases.
    assert all(r.disallowed == 0 for r in new)
    assert sum((r.disallowed for r in ledger.realizations), Fraction(0)) == disallowed
    booked = float(tax_at(cfg.rates, new))
    assert out.predicted_tax == pytest.approx(booked, rel=1e-9, abs=1e-6)
    return cash


@settings(max_examples=examples(500), deadline=None)
@given(
    seed=st.integers(0, 10**6),
    n=st.integers(2, 9),
    cfg=configs,
    cash_share=st.sampled_from([0.0, 0.0, 0.01, 0.5]),
    steps=st.integers(1, 8),
    scale=st.sampled_from([1e3, 1e6, 1e6, 1e10]),
    near=st.sampled_from([None, None, 0.02, 0.1]),
    loss_sales=st.booleans(),
)
def test_every_trade_list_is_booked_as_predicted_with_no_wash_sale(
    seed, n, cfg, cash_share, steps, scale, near, loss_sales
):
    case = random_case(
        seed, n, steps=steps, scale=scale, cash_share=cash_share, near=near, loss_sales=loss_sales
    )
    opt = TaxAwareOptimizer(cfg)
    out = opt.propose(**case.inputs())
    event(out.status.value)
    event("trades" if out.sells.any() or out.buys.any() else "no trades")
    prep = prepared(case, cfg)
    report = opt.last
    held = tr.Shares(
        out.sells,
        out.buys,
        out.sells * prep.lot_price / prep.value,
        out.buys * prep.price / prep.value,
    )
    assert not tr.problems(prep, cfg, held)
    # Never worse than not trading, unless not trading breaks a limit that
    # the trades were made to meet.
    limits = limits_of(cfg)
    if out.status is SolveStatus.OK and tr.within(prep, limits, tr.hold(prep)):
        assert report.objective <= report.hold_objective + 1e-12
    if out.status is SolveStatus.OK:
        if cfg.turnover_cap is not None:
            # Selling out a lot's last dust can overshoot the cap by that dust.
            dust = prep.n_lots * cfg.min_trade / prep.value
            assert held.sold.sum() + held.bought.sum() <= cfg.turnover_cap + 1e-6 + dust
        if cfg.max_names is not None:
            assert report.names_held <= cfg.max_names
    assert out.status is not SolveStatus.HOLD
    # The dust limit is applied after the solve, not inside it. When it is a
    # visible share of the account ($500 on a $1,000 account) the rounded
    # optimum can lose to the threshold rule, and the rule's trades are then
    # the right answer and are reported as a fallback. Otherwise never.
    if cfg.min_trade <= 1e-3 * prep.value:
        assert out.status is not SolveStatus.FALLBACK
    predicted_te = out.predicted_te
    replay(case, cfg, out)
    # The forecast is that of the holdings the ledger now has.
    after = export_lots(case.ledger, case.book.symbols, case.book.on)
    cost = cfg.cost_rate * float((held.sold.sum() + held.bought.sum()) * prep.value)
    weights = after.position() * prep.price / (prep.value - cost)
    assert predicted_te == pytest.approx(case.risk.tracking_error(weights, case.target), abs=1e-7)


@settings(max_examples=examples(400), deadline=None)
@given(
    seed=st.integers(0, 10**6),
    n=st.integers(2, 9),
    risk_aversion=st.sampled_from([0.0, 5.0, 100.0, 2000.0]),
    threshold=st.sampled_from([0.0, 0.05, 0.10, 0.25]),
    cash_share=st.sampled_from([0.0, 0.01, 0.3]),
)
def test_never_worse_than_holding_or_the_threshold_stand_in(
    seed, n, risk_aversion, threshold, cash_share
):
    """Under the optimizer's own objective, with the stand-in's assumptions
    (no cost, no cash buffer, no dust limit)."""
    cfg = OptimizerConfig(
        risk_aversion=risk_aversion,
        cash_buffer=0.0,
        min_trade=0.0,
        fallback_threshold=threshold,
    )
    case = random_case(seed, n, steps=6, cash_share=cash_share)
    prep = prepared(case, cfg)
    opt = TaxAwareOptimizer(cfg)
    out = opt.propose(**case.inputs())
    event(out.status.value)
    ours = opt.last.objective
    assert ours <= opt.last.hold_objective + 1e-12

    stand_in = ThresholdOptimizer(threshold, cfg.rates).propose(**case.inputs())
    theirs = evaluate(
        prep,
        cfg,
        stand_in.sells * prep.lot_price / prep.value,
        stand_in.buys * prep.price / prep.value,
    ).total
    # Rounding to the share grid moves a weight by up to a millionth of a
    # share's price over the portfolio's value.
    grid = 1e-6 * float(prep.price.sum()) / prep.value
    scale = max(risk_aversion, 1.0)
    # and the solver's own accuracy is a relative 1e-7.
    assert ours <= theirs + 2e-9 + 2e-7 * abs(theirs) + 10 * scale * grid
    replay(case, cfg, out)


@settings(max_examples=examples(150), deadline=None)
@given(seed=st.integers(0, 10**6), cfg=configs)
def test_substantially_identical_stocks_are_never_washed_against_each_other(seed, cfg):
    """Two share classes in one group: a loss in one must not be sold while
    the other is bought, today or within the window."""
    rng = np.random.default_rng(seed)
    symbols = ("A1", "A2", "B", "C", "D")

    def identical(symbol: str) -> str:
        return "A" if symbol.startswith("A") else symbol

    ledger = Ledger(identical=identical)
    day = date(2021, 3, 1)
    price = rng.uniform(20, 120, 5).round(2)
    for step in range(5):
        day += timedelta(days=int(rng.integers(8, 50)))
        price = (price * np.exp(rng.normal(-0.02, 0.12, 5))).round(2).clip(1.0)
        for i, s in enumerate(symbols):
            if step == 0 or rng.random() < 0.5:
                ledger.buy(s, day, int(rng.integers(50, 900)), float(price[i]))
            elif rng.random() < 0.2 and ledger.position(s) > 0:
                lot = ledger.lots(s)[0]
                ledger.sell(s, day, lot.qty, float(price[i]), picks=[(lot.id, lot.qty)])
    day += timedelta(days=int(rng.integers(1, 20)))
    price = (price * np.exp(rng.normal(-0.03, 0.1, 5))).round(2).clip(1.0)
    book = export_lots(ledger, symbols, day)
    case = Case(
        ledger=ledger,
        book=book,
        risk=random_risk(rng, symbols, day),
        target=rng.dirichlet(np.ones(5) * 2),
        prices=price,
        cash=round(float(book.position() @ price) * 0.02, 2),
    )
    out = TaxAwareOptimizer(cfg).propose(**case.inputs())
    event(out.status.value)
    replay(case, cfg, out)


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 10**6), cfg=configs)
def test_the_same_inputs_give_the_same_trades(seed, cfg):
    case = random_case(seed, 6, steps=5)
    a = TaxAwareOptimizer(cfg).propose(**case.inputs())
    b = TaxAwareOptimizer(cfg).propose(**case.inputs())
    np.testing.assert_array_equal(a.sells, b.sells)
    np.testing.assert_array_equal(a.buys, b.buys)
    assert (a.predicted_tax, a.predicted_te, a.status) == (
        b.predicted_tax,
        b.predicted_te,
        b.status,
    )


# ------------------------------------------ a loop with corporate actions

LOOP_SYMBOLS = ("A1", "A2", "B", "C", "D", "E")


def loop_group(symbol: str) -> str:
    return "A" if symbol.startswith("A") else symbol


stocks = st.integers(0, len(LOOP_SYMBOLS) - 1)
events = st.one_of(
    st.just(("none",)),
    st.tuples(st.just("buy"), stocks, st.integers(1, 400)),
    st.tuples(st.just("sell"), stocks, st.integers(0, 5)),
    st.tuples(st.just("split"), stocks, st.sampled_from([(2, 1), (3, 2), (1, 2), (1, 4)])),
    st.tuples(st.just("spin_off"), stocks, stocks),
    st.tuples(st.just("stock_merger"), stocks, stocks),
)
days = st.lists(
    st.tuples(
        st.sampled_from([1, 1, 1, 2, 3, 29, 30, 31]),  # days since the last step
        events,
        st.lists(st.floats(-0.09, 0.07), min_size=6, max_size=6),  # returns
        st.one_of(st.none(), stocks),  # a stock with no price today
        st.booleans(),  # whether the optimizer runs today
    ),
    min_size=2,
    max_size=14,
)


def happen(ledger: Ledger, event, day: date, price: np.ndarray) -> None:
    """Book an external event. One the ledger refuses did not happen."""
    kind = event[0]
    if kind == "none":
        return
    symbol = LOOP_SYMBOLS[event[1]]
    try:
        if kind == "buy":
            ledger.buy(symbol, day, event[2], float(price[event[1]]))
        elif kind == "sell" and ledger.position(symbol) > 0:
            lots = ledger.lots(symbol)
            lot = lots[event[2] % len(lots)]
            half = lot.qty / 2
            ledger.sell(symbol, day, half, float(price[event[1]]), picks=[(lot.id, half)])
        elif kind == "split" and ledger.position(symbol) > 0:
            ledger.split(symbol, day, Fraction(*event[2]))
        elif kind == "spin_off" and ledger.position(symbol) > 0 and event[1] != event[2]:
            ledger.spin_off(symbol, day, LOOP_SYMBOLS[event[2]], Fraction(1, 3), Fraction(1, 5))
        elif kind == "stock_merger" and ledger.position(symbol) > 0 and event[1] != event[2]:
            ledger.stock_merger(symbol, day, LOOP_SYMBOLS[event[2]], Fraction(3, 7))
    except LedgerError:
        pass


@settings(max_examples=examples(150), deadline=None)
@given(
    plan=days,
    cfg=configs,
    grouped=st.booleans(),
    weights=st.lists(st.floats(0.05, 1.0), min_size=6, max_size=6),
)
def test_a_loop_with_splits_spin_offs_mergers_and_missing_prices(plan, cfg, grouped, weights):
    """Several days of a ledger that other things happen to: outside trades,
    splits, spin-offs, stock mergers, a stock with no price, and two share
    classes that wash against each other. On every day the optimizer runs,
    its list is booked: never refused, cash never negative, no loss
    disallowed then or retroactively, the tax and the tracking error as
    predicted. Hypothesis draws the events, not a seed for them."""
    ledger = Ledger(identical=loop_group if grouped else None)
    day = date(2022, 1, 3)
    price = np.array([50.0, 52.0, 120.0, 18.0, 240.0, 75.0])
    for i, s in enumerate(LOOP_SYMBOLS):
        ledger.buy(s, day, 300, float(price[i]))
    cash = Fraction(40_000)
    target = np.array(weights) / sum(weights)
    risk = random_risk(np.random.default_rng(0), LOOP_SYMBOLS, day)
    opt = TaxAwareOptimizer(cfg)
    for gap, event_, returns, missing, runs in plan:
        day += timedelta(days=gap)
        price = (price * (1.0 + np.array(returns))).round(2).clip(0.5)
        happen(ledger, event_, day, price)
        if not runs:
            continue
        today = price.copy()
        if missing is not None:
            today[missing] = np.nan
        book = export_lots(ledger, LOOP_SYMBOLS, day)
        case = Case(ledger, book, risk, target, today, float(cash))
        out = opt.propose(**case.inputs())
        event(out.status.value)
        predicted_te = out.predicted_te
        cash = replay(case, cfg, out)
        after = export_lots(ledger, LOOP_SYMBOLS, day)
        usable = np.where(np.isfinite(today), today, 0.0)
        value = float(after.position() @ usable) + float(cash)
        if value > 0:
            actual = risk.tracking_error(after.position() * usable / value, target)
            assert predicted_te == pytest.approx(actual, abs=1e-7)
        if cfg.max_names is not None and out.status is SolveStatus.OK:
            assert opt.last.names_held <= cfg.max_names
