"""The seams between modules, and the synthetic pipeline that runs through them."""

from __future__ import annotations

from datetime import date
from fractions import Fraction

import numpy as np
import pytest

from openharvest import Ledger, smoke
from openharvest.interfaces import FactorRisk, TradeList
from openharvest.lotbook import apply_trades, export_lots
from openharvest.synthetic import make_market


def small_risk(seed: int = 0, n: int = 12, k: int = 3) -> FactorRisk:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(k, k))
    return FactorRisk(
        as_of=date(2020, 1, 2),
        factors=tuple(f"f{i}" for i in range(k)),
        exposures=rng.normal(size=(n, k)),
        factor_cov=a @ a.T / 100,
        specific_var=rng.uniform(0.01, 0.2, n),
    )


def test_factor_form_matches_the_dense_matrix():
    risk = small_risk()
    rng = np.random.default_rng(1)
    for _ in range(20):
        w = rng.normal(size=risk.n_stocks)
        assert risk.variance(w) == pytest.approx(w @ risk.dense() @ w, rel=1e-12)
    b = np.full(risk.n_stocks, 1 / risk.n_stocks)
    assert risk.tracking_error(b, b) == 0.0


@pytest.mark.parametrize(
    "change",
    [
        {"specific_var": np.array([-1.0] * 12)},
        {"specific_var": np.ones(5)},
        {"factor_cov": np.array([[1.0, 2.0, 0], [0, 1, 0], [0, 0, 1]])},
        {"factor_cov": np.eye(2)},
        {"exposures": np.full((12, 3), np.nan)},
    ],
)
def test_factor_risk_rejects_malformed_input(change):
    good = small_risk()
    fields = {
        "as_of": good.as_of,
        "factors": good.factors,
        "exposures": good.exposures,
        "factor_cov": good.factor_cov,
        "specific_var": good.specific_var,
    }
    with pytest.raises(ValueError):
        FactorRisk(**(fields | change))


def test_synthetic_market_reports_the_covariance_it_was_built_from():
    market = make_market(40, 6000, seed=5)
    risk = market.risk(0)
    returns = np.diff(np.log(market.prices), axis=0)
    rng = np.random.default_rng(0)
    portfolios = [market.weights(0), np.full(40, 1 / 40)]
    portfolios += [rng.dirichlet(np.ones(40)) for _ in range(8)]
    portfolios += [rng.dirichlet(np.ones(40)) - rng.dirichlet(np.ones(40)) for _ in range(8)]
    for w in portfolios:
        realized = float((returns @ w).var() * 252)
        assert realized == pytest.approx(risk.variance(w), rel=0.12)


def test_lot_export_matches_the_ledger():
    ledger = Ledger()
    ledger.buy("A", date(2020, 1, 2), 10, 100)
    ledger.buy("B", date(2020, 6, 1), 5, 40)
    ledger.buy("A", date(2021, 1, 20), 3, 80)
    ledger.sell("B", date(2021, 1, 25), 2, 30)  # a loss: buying B back is blocked
    on = date(2021, 2, 1)
    book = export_lots(ledger, ["A", "B", "C"], on)

    assert book.n_lots == 3 and book.symbols == ("A", "B", "C")
    assert book.position().tolist() == [13.0, 3.0, 0.0]
    assert book.basis.sum() == pytest.approx(float(ledger.basis()))
    assert [s for s, b in zip(book.symbols, book.buy_blocked, strict=True) if b] == ["B"]
    assert book.recent_purchases.tolist() == [3.0, 0.0, 0.0]
    first = int(np.flatnonzero((book.stock == 0) & (book.shares == 10))[0])
    assert book.long_term[first] and book.days_to_long_term[first] == 0
    recent = int(np.flatnonzero(book.shares == 3)[0])
    assert not book.long_term[recent]
    assert book.days_to_long_term[recent] == (date(2022, 1, 21) - on).days
    assert book.unrealized(np.array([90.0, 50.0, 1.0])).tolist() == [-100.0, 30.0, 30.0]


def test_export_rejects_a_holding_outside_the_universe():
    ledger = Ledger()
    ledger.buy("Z", date(2020, 1, 2), 1, 1)
    with pytest.raises(ValueError, match="outside the universe"):
        export_lots(ledger, ["A"], date(2020, 1, 3))


def test_apply_trades_sells_whole_lots_exactly_and_returns_cash():
    ledger = Ledger()
    third = Fraction(1, 3)
    ledger.buy("A", date(2020, 1, 2), third, 90)
    ledger.buy("A", date(2020, 1, 3), 2, 100)
    book = export_lots(ledger, ["A", "B"], date(2020, 3, 2))
    trades = TradeList(
        on=book.on,
        buys=np.array([0.0, 1.23456789]),
        sells=np.array([float(third), 0.5]),
        predicted_tax=0.0,
        predicted_te=0.0,
    )
    cash = apply_trades(ledger, book, trades, np.array([120.0, 10.0]))
    assert ledger.position("A") == Fraction(3, 2)  # the whole one-third lot is gone
    assert ledger.position("B") == Fraction("1.234567")  # rounded down to the grid
    assert cash == third * 120 + Fraction(1, 2) * 120 - Fraction("1.234567") * 10


def test_trade_list_rejects_negative_shares_and_mismatched_books():
    with pytest.raises(ValueError):
        TradeList(date(2020, 1, 2), np.array([-1.0]), np.array([]), 0.0, 0.0)
    ledger = Ledger()
    book = export_lots(ledger, ["A"], date(2020, 1, 2))
    wrong = TradeList(book.on, np.array([1.0, 1.0]), np.array([]), 0.0, 0.0)
    with pytest.raises(ValueError, match="does not match"):
        apply_trades(ledger, book, wrong, np.array([1.0]))


def test_synthetic_pipeline_end_to_end():
    out = smoke.run(n_stocks=40, n_days=400, seed=3)
    reals = out.ledger.realizations
    assert reals and all(r.gain < 0 for r in reals)
    assert all(r.disallowed == 0 for r in reals)  # the stand-in never washes
    # The tax the optimizer predicted is the tax the ledger booked.
    assert out.predicted_tax == pytest.approx(out.booked_tax, rel=1e-9)
    assert out.cash >= 0
    assert 0 < out.mean_te < 0.10
    again = smoke.run(n_stocks=40, n_days=400, seed=3)
    assert again.cash == out.cash and again.value == out.value
