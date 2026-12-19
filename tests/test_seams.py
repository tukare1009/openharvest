"""The seams between modules, and the synthetic pipeline that runs through them."""

from __future__ import annotations

import copy
from datetime import date
from fractions import Fraction
from typing import Any

import numpy as np
import pytest

from openharvest import Ledger, smoke
from openharvest.interfaces import FactorRisk, SolveStatus, TradeList
from openharvest.lotbook import _to_grid, apply_trades, export_lots
from openharvest.synthetic import make_market


def risk_fields(seed: int = 0, n: int = 12, k: int = 3) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(k, k))
    return {
        "as_of": date(2020, 1, 2),
        "symbols": tuple(f"S{i}" for i in range(n)),
        "factors": tuple(f"f{i}" for i in range(k)),
        "exposures": rng.normal(size=(n, k)),
        "factor_cov": a @ a.T / 100,
        "specific_var": rng.uniform(0.01, 0.2, n),
    }


def test_factor_form_matches_the_dense_matrix():
    risk = FactorRisk(**risk_fields())
    rng = np.random.default_rng(1)
    for _ in range(20):
        w = rng.normal(size=risk.n_stocks)
        assert risk.variance(w) == pytest.approx(w @ risk.dense() @ w, rel=1e-12)
    b = np.full(risk.n_stocks, 1 / risk.n_stocks)
    assert risk.tracking_error(b, b) == 0.0
    w = rng.dirichlet(np.ones(risk.n_stocks))
    assert risk.tracking_error(w, b) == pytest.approx(np.sqrt((w - b) @ risk.dense() @ (w - b)))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"specific_var": np.array([-1.0] * 12)}, "negative"),
        ({"specific_var": np.ones(5)}, "one entry per stock"),
        ({"symbols": ("A",) * 12}, "unique"),
        ({"symbols": ("A", "B")}, "one entry per stock"),
        ({"factors": ("f", "f", "g")}, "unique"),
        ({"factor_cov": np.array([[1.0, 2.0, 0], [0, 1, 0], [0, 0, 1]])}, "symmetric"),
        ({"factor_cov": np.array([[1.0, 2.0, 0], [2.0, 1, 0], [0, 0, 1]])}, "semi-definite"),
        ({"factor_cov": np.eye(2)}, "match the exposure columns"),
        ({"exposures": np.full((12, 3), np.nan)}, "finite"),
        ({"exposures": np.zeros((12, 3), dtype=np.float32)}, "float64"),
        ({"exposures": np.zeros(12)}, "shape"),
    ],
)
def test_factor_risk_rejects_malformed_input(change, message):
    with pytest.raises(ValueError, match=message):
        FactorRisk(**(risk_fields() | change))


def test_factor_risk_accepts_a_singular_covariance():
    fields = risk_fields()
    v = np.array([1.0, 2.0, -1.0])
    risk = FactorRisk(**(fields | {"factor_cov": np.outer(v, v) / 50}))
    assert risk.variance(np.ones(12)) >= 0


def test_synthetic_market_reports_the_covariance_it_was_built_from():
    n = 40
    market = make_market(n, 6000, seed=5)
    risk = market.risk(0)
    assert risk.symbols == tuple(market.symbols)
    returns = np.diff(np.log(market.prices), axis=0)
    rng = np.random.default_rng(0)
    portfolios = [market.weights(0), np.full(n, 1 / n)]
    portfolios += [rng.dirichlet(np.ones(n)) for _ in range(8)]
    portfolios += [rng.dirichlet(np.ones(n)) - rng.dirichlet(np.ones(n)) for _ in range(8)]
    for w in portfolios:
        assert float((returns @ w).var() * 252) == pytest.approx(risk.variance(w), rel=0.05)
    # Stock by stock, and sector against sector, so a wrong parameter cannot hide.
    sample = np.cov(returns, rowvar=False) * 252
    true = risk.dense()
    assert np.diag(sample) == pytest.approx(np.diag(true), rel=0.07)
    assert np.sqrt(np.diag(sample)).mean() == pytest.approx(np.sqrt(np.diag(true)).mean(), rel=0.01)
    same = market.sectors[:, None] == market.sectors[None, :]
    off = ~np.eye(n, dtype=bool)
    assert sample[same & off].mean() == pytest.approx(true[same & off].mean(), rel=0.04)
    assert sample[~same].mean() == pytest.approx(true[~same].mean(), rel=0.04)


def test_synthetic_prices_are_positive_and_a_collapse_is_refused():
    market = make_market(30, 500, seed=2)
    assert (market.prices > 0).all() and market.prices.shape == (500, 30)
    with pytest.raises(ValueError, match="rounded to zero"):
        make_market(20, 4000, seed=0, stock_vol=(3.0, 4.0))


def holdings() -> Ledger:
    ledger = Ledger()
    ledger.buy("A", date(2020, 1, 2), 10, 100)
    ledger.buy("B", date(2020, 6, 1), 5, 40)
    ledger.buy("A", date(2021, 1, 20), 3, 80)
    ledger.sell("B", date(2021, 1, 25), 2, 30)  # a loss: buying B back is blocked
    return ledger


def test_lot_export_matches_the_ledger():
    ledger = holdings()
    on = date(2021, 2, 1)
    book = export_lots(ledger, ["A", "B", "C"], on)

    assert book.n_lots == 3 and book.symbols == ("A", "B", "C")
    assert book.position().tolist() == [13.0, 3.0, 0.0]
    assert book.basis.sum() == pytest.approx(float(ledger.basis()))
    assert [s for s, b in zip(book.symbols, book.buy_blocked, strict=True) if b] == ["B"]
    assert book.recent_purchases.tolist() == [3.0, 0.0, 0.0]
    first = int(np.flatnonzero((book.stock == 0) & (book.shares == 10))[0])
    assert book.long_term[first] and book.days_to_long_term[first] == 0
    assert book.age_days[first] == (on - date(2020, 1, 2)).days
    recent = int(np.flatnonzero(book.shares == 3)[0])
    assert not book.long_term[recent] and book.age_days[recent] == 12
    assert book.days_to_long_term[recent] == (date(2022, 1, 21) - on).days
    assert book.unrealized(np.array([90.0, 50.0, 1.0])).tolist() == [-100.0, 30.0, 30.0]
    by_id = {lot.id: lot for lot in ledger.lots()}
    for j in range(book.n_lots):
        lot = by_id[int(book.lot_id[j])]
        assert book.origin[j] == lot.origin and book.is_replacement[j] == lot.is_replacement
        assert book.exact_shares[j] == lot.qty


def test_lot_export_marks_replacement_lots():
    ledger = Ledger()
    ledger.buy("A", date(2020, 1, 2), 10, 100)
    ledger.sell("A", date(2020, 3, 2), 10, 80)
    ledger.buy("A", date(2020, 3, 10), 4, 85)  # replaces 4 of the shares sold at a loss
    book = export_lots(ledger, ["A"], date(2020, 3, 11))
    assert book.is_replacement.tolist() == [True]
    assert book.basis[0] == pytest.approx(4 * 85 + 4 * 20)
    assert book.buy_blocked.tolist() == [True]  # 6 loss shares are still unmatched


def test_export_rejects_a_holding_outside_the_universe():
    ledger = Ledger()
    ledger.buy("Z", date(2020, 1, 2), 1, 1)
    with pytest.raises(ValueError, match="outside the universe"):
        export_lots(ledger, ["A"], date(2020, 1, 3))


def test_share_grid_rounds_down_without_binary_error():
    for n in range(0, 200_000, 7):
        assert _to_grid(n / 1_000_000) == Fraction(n, 1_000_000)
    assert _to_grid(1.23456789) == Fraction("1.234567")
    assert _to_grid(0.9999999) == Fraction("0.999999")


def two_lots() -> tuple[Ledger, Any]:
    ledger = Ledger()
    ledger.buy("A", date(2020, 1, 2), Fraction(1, 3), 90)
    ledger.buy("A", date(2020, 1, 3), 2, 100)
    return ledger, export_lots(ledger, ["A", "B"], date(2020, 3, 2))


def trade(book, buys, sells, **kw) -> TradeList:
    return TradeList(
        on=kw.pop("on", book.on),
        buys=np.array(buys, dtype=float),
        sells=np.array(sells, dtype=float),
        predicted_tax=0.0,
        predicted_te=0.0,
        **kw,
    )


PRICES = np.array([120.0, 10.0])


def test_apply_trades_sells_whole_lots_exactly_and_returns_cash():
    ledger, book = two_lots()
    third = Fraction(1, 3)
    change = apply_trades(
        ledger, book, trade(book, [0, 1.23456789], [float(third), 0.5]), PRICES, cash=0
    )
    assert ledger.position("A") == Fraction(3, 2)  # the whole one-third lot is gone
    assert ledger.position("B") == Fraction("1.234567")  # rounded down to the grid
    assert change == third * 120 + Fraction(1, 2) * 120 - Fraction("1.234567") * 10


@pytest.mark.parametrize("fraction_sold", [1 - 1e-9, 1 - 1e-7, 1.0, 1 + 1e-9, 1 + 9e-7])
def test_a_sale_within_solver_tolerance_of_a_lot_leaves_no_dust(fraction_sold):
    ledger, book = two_lots()
    apply_trades(ledger, book, trade(book, [0, 0], [0, 2 * fraction_sold]), PRICES, cash=0)
    assert ledger.position("A") == Fraction(1, 3)
    assert len(ledger.lots()) == 1


def test_a_clearly_partial_sale_stays_partial():
    ledger, book = two_lots()
    apply_trades(ledger, book, trade(book, [0, 0], [0, 2 * (1 - 1e-5)]), PRICES, cash=0)
    assert ledger.position("A") == Fraction(1, 3) + Fraction(2) - Fraction("1.99998")


def test_trading_costs_are_booked_as_fees():
    ledger, book = two_lots()
    change = apply_trades(
        ledger, book, trade(book, [0, 3], [0, 1]), PRICES, cash=0, cost_rate="0.001"
    )
    assert change == 120 * Fraction("0.999") - 30 * Fraction("1.001")
    (bought,) = ledger.lots("B")
    assert bought.basis == 30 * Fraction("1.001")  # the fee is part of the basis
    assert ledger.realizations[-1].proceeds == 120 * Fraction("0.999")


def refused(make_trade, message, *, cash=0, prices=PRICES, stale=False):
    ledger, book = two_lots()
    if stale:
        ledger.sell("A", date(2020, 3, 2), 1, 100)
    before = copy.deepcopy((ledger.lots(), ledger.realizations, ledger.cost_paid))
    with pytest.raises(ValueError, match=message):
        apply_trades(ledger, book, make_trade(book), prices, cash=cash)
    after = (ledger.lots(), ledger.realizations, ledger.cost_paid)
    assert [vars_of(x) for x in before[0]] == [vars_of(x) for x in after[0]]
    assert len(before[1]) == len(after[1]) and before[2] == after[2]


def vars_of(lot) -> tuple:
    return (lot.id, lot.symbol, lot.qty, lot.basis, lot.acquired, lot.holding_start)


def test_refused_trade_lists_leave_the_ledger_unchanged():
    refused(lambda b: trade(b, [0, 0], [0, 25]), "exceeds lot")
    refused(lambda b: trade(b, [0, 0], [0, 2 * (1 + 1e-5)]), "exceeds lot")
    refused(lambda b: trade(b, [0, 1e9], [0, 1]), "in cash")
    refused(lambda b: trade(b, [0, 1], [0, 0]), "in cash", cash=Fraction("9.99"))
    refused(lambda b: trade(b, [0, 0], [0, 1], on=date(1999, 1, 1)), "the book is for")
    refused(lambda b: trade(b, [1, 1, 1], [0, 0]), "does not match")
    refused(lambda b: trade(b, [0, 0], [0]), "does not match")
    refused(lambda b: trade(b, [0, 0], [0, 1]), "stale", stale=True)
    refused(lambda b: trade(b, [0, 1], [0, 0]), "usable price", prices=np.array([120.0, np.nan]))
    refused(lambda b: trade(b, [0, 1], [0, 0]), "usable price", prices=np.array([120.0, 0.0]))
    refused(lambda b: trade(b, [0, 0], [0, 0]), "prices do not match", prices=np.array([1.0]))


def test_ledger_version_counts_accepted_events_only():
    ledger = Ledger()
    assert ledger.version == 0
    ledger.buy("A", date(2020, 1, 2), 10, 100)
    ledger.sell("A", date(2020, 2, 3), 4, 90)
    ledger.split("A", date(2020, 2, 4), 2)
    assert ledger.version == 3
    for bad in (
        lambda: ledger.sell("A", date(2020, 2, 5), 99, 90),
        lambda: ledger.buy("A", date(2019, 1, 1), 1, 1),
        lambda: ledger.split("A", date(2020, 2, 5), 0),
    ):
        with pytest.raises(ValueError):
            bad()
    assert ledger.version == 3
    assert export_lots(ledger, ["A"], date(2020, 2, 5)).ledger_version == 3


def test_affordable_exactly_is_accepted():
    ledger, book = two_lots()
    apply_trades(ledger, book, trade(book, [0, 1], [0, 0]), PRICES, cash=10)
    assert ledger.position("B") == 1


def test_trade_list_rejects_bad_numbers():
    day = date(2020, 1, 2)
    ok = np.array([1.0])
    for buys, sells in [
        (np.array([-1.0]), ok),
        (ok, np.array([-1.0])),
        (np.array([np.nan]), ok),
        (ok, np.array([np.inf])),
    ]:
        with pytest.raises(ValueError):
            TradeList(day, buys, sells, 0.0, 0.0)
    with pytest.raises(ValueError, match="predictions"):
        TradeList(day, ok, ok, float("nan"), 0.0)
    with pytest.raises(ValueError, match="hold must not trade"):
        TradeList(day, ok, np.zeros(1), 0.0, 0.0, SolveStatus.HOLD)
    assert TradeList(day, np.zeros(1), np.zeros(1), 0.0, 0.0, SolveStatus.HOLD).status == "hold"


def test_stand_in_optimizer_refuses_misaligned_inputs():
    market = make_market(5, 30, seed=1)
    book = export_lots(Ledger(), market.symbols[:4], market.dates[0])
    with pytest.raises(ValueError, match="aligned"):
        smoke.ThresholdOptimizer().propose(
            book=book,
            risk=market.risk(0),
            target=market.weights(0)[:4],
            prices=market.prices[0][:4],
            cash=1.0,
        )


def test_synthetic_pipeline_end_to_end():
    out = smoke.run(n_stocks=40, n_days=700, seed=3)
    reals = out.ledger.realizations
    assert len(reals) > 100 and all(r.gain < 0 for r in reals)
    # Distributions were paid, and reached cash.
    assert out.dividends > 0 and out.capital_returned > 0
    assert out.dividends == out.ledger.income_received
    assert all(r.disallowed == 0 for r in reals)  # the stand-in never washes
    assert sum(r.long_term for r in reals) >= 10, "the long-term path must be exercised"
    assert sum(not r.long_term for r in reals) >= 10
    # The tax the optimizer predicted is the tax the ledger booked.
    assert out.predicted_tax < 0
    assert out.predicted_tax == pytest.approx(out.booked_tax, rel=1e-9)
    assert out.cash >= 0
    assert 0.002 < out.mean_te < 0.04
    assert out.value == pytest.approx(out.index_value, rel=0.15)
    again = smoke.run(n_stocks=40, n_days=700, seed=3)
    assert again.cash == out.cash and again.value == out.value


# ------------------------------------- identity groups, window, realizations


def share_class(symbol: str) -> str:
    return symbol[0]


def test_lot_export_carries_the_ledgers_identity_groups_and_window():
    ledger = Ledger(identical=share_class, wash_window_days=45)
    ledger.buy("A2", date(2024, 1, 2), 10, 50)
    symbols = ("B", "A1", "C", "A2", "B2")
    book = export_lots(ledger, symbols, date(2024, 3, 1))
    # Each stock points at the first stock of its group in the universe.
    np.testing.assert_array_equal(book.group, [0, 1, 2, 1, 0])
    assert book.wash_window_days == 45 == ledger.wash_window_days
    assert ledger.identity_group("A2") == "A"
    # The same universe again shares the array; another universe does not reuse it.
    again = export_lots(ledger, list(symbols), date(2024, 3, 2))
    assert again.group is book.group
    other = export_lots(ledger, ("A2", "A1", "B"), date(2024, 3, 2))
    np.testing.assert_array_equal(other.group, [0, 0, 2])
    with pytest.raises(ValueError):
        book.group[0] = 3  # shared between exports, so read-only


def test_a_plain_ledger_exports_every_stock_as_its_own_group():
    ledger, book = two_lots()
    np.testing.assert_array_equal(book.group, np.arange(len(book.symbols)))
    assert book.wash_window_days == 30


def test_a_lot_book_built_by_hand_defaults_to_own_groups_and_checks_them():
    _, book = two_lots()
    fields = {f: getattr(book, f) for f in book.__dataclass_fields__}
    del fields["group"]
    plain = type(book)(**fields)
    np.testing.assert_array_equal(plain.group, np.arange(len(book.symbols)))
    with pytest.raises(ValueError, match="one entry per stock"):
        type(book)(**{**fields, "group": np.zeros(1, dtype=np.int64)})
    bad = np.full(len(book.symbols), len(book.symbols), dtype=np.int64)
    with pytest.raises(ValueError, match="positions in symbols"):
        type(book)(**{**fields, "group": bad})
    with pytest.raises(ValueError, match="wash_window_days"):
        type(book)(**{**fields, "wash_window_days": -1})


def test_realizations_since_returns_copies_of_the_tail():
    ledger = Ledger()
    ledger.buy("A", date(2024, 1, 2), 10, 50)
    ledger.buy("B", date(2024, 1, 2), 10, 50)
    ledger.sell("A", date(2024, 2, 1), 4, 60)
    assert ledger.n_realizations == 1
    mark = ledger.n_realizations
    ledger.sell("A", date(2024, 2, 2), 3, 40)
    ledger.sell("B", date(2024, 2, 2), 10, 55)
    tail = ledger.realizations_since(mark)
    assert [repr(r) for r in tail] == [repr(r) for r in ledger.realizations[mark:]]
    assert [r.symbol for r in tail] == ["A", "B"]
    assert len(tail) == 2 == ledger.n_realizations - mark
    tail[0].proceeds = Fraction(0)  # a copy: the ledger's own record is untouched
    assert ledger.realizations[mark].proceeds == 120
    assert ledger.realizations_since(ledger.n_realizations) == []
    assert len(ledger.realizations_since(0)) == 3
    with pytest.raises(ValueError):
        ledger.realizations_since(-1)


def test_a_trade_list_carries_a_reason():
    _, book = two_lots()
    plain = trade(book, np.zeros(len(book.symbols)), np.zeros(book.n_lots))
    assert plain.reason == ""
    held = TradeList(
        on=book.on,
        buys=np.zeros(len(book.symbols)),
        sells=np.zeros(book.n_lots),
        predicted_tax=0.0,
        predicted_te=0.0,
        status=SolveStatus.HOLD,
        reason="no prices",
    )
    assert held.reason == "no prices"
