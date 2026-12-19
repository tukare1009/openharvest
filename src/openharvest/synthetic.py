"""A seeded synthetic stock market, so everything runs without downloaded data.

Returns come from a market factor, a handful of sector factors and stock-level
noise. Index weights are roughly log-normal, like a cap-weighted index. The
numbers are plausible, not calibrated: this is for tests, CI and examples, and
no result drawn from it says anything about real markets.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
from numpy.typing import NDArray

from .interfaces import FactorRisk


@dataclass(frozen=True)
class SyntheticMarket:
    """Prices plus the factor structure that generated them.

    It is both a ``MarketData`` and a ``RiskSource``: :meth:`risk` returns the
    true covariance, so a risk model can be tested against a known answer.
    """

    dates: list[date]
    symbols: list[str]
    sectors: NDArray[np.int64]  # sector number of each stock
    prices: NDArray[np.float64]  # shape (days, stocks)
    shares: NDArray[np.float64]  # shares outstanding per stock, constant
    beta: NDArray[np.float64]  # exposure of each stock to the market factor
    stock_vol: NDArray[np.float64]  # annual stock-only volatility
    market_vol: float
    sector_vol: float
    n_sectors: int

    def weights(self, day: int) -> NDArray[np.float64]:
        """Cap weights on the given day index."""
        cap = self.prices[day] * self.shares
        out: NDArray[np.float64] = cap / cap.sum()
        return out

    def risk(self, day: int) -> FactorRisk:
        """The true annualized covariance of daily log returns, in factor form.

        It does not change over time; ``day`` only dates it. The covariance of
        simple returns differs only by terms of second order in a day's move.
        """
        n = len(self.symbols)
        x = np.zeros((n, 1 + self.n_sectors))
        x[:, 0] = self.beta
        x[np.arange(n), 1 + self.sectors] = 1.0
        var = np.full(1 + self.n_sectors, self.sector_vol**2)
        var[0] = self.market_vol**2
        return FactorRisk(
            as_of=self.dates[day],
            symbols=tuple(self.symbols),
            factors=("market", *(f"sector_{i}" for i in range(self.n_sectors))),
            exposures=x,
            factor_cov=np.diag(var),
            specific_var=self.stock_vol**2,
        )


def business_days(start: date, n: int) -> list[date]:
    days: list[date] = []
    d = start
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def make_market(
    n_stocks: int = 100,
    n_days: int = 756,
    *,
    seed: int = 0,
    start: date = date(2015, 1, 2),
    n_sectors: int = 8,
    market_vol: float = 0.16,
    sector_vol: float = 0.10,
    stock_vol: tuple[float, float] = (0.15, 0.45),
    drift: float = 0.07,
) -> SyntheticMarket:
    """Generate daily prices. Volatilities and drift are annual."""
    rng = np.random.default_rng(seed)
    dt = 1 / 252
    sectors = rng.integers(0, n_sectors, n_stocks)
    beta = rng.normal(1.0, 0.25, n_stocks)
    idio = rng.uniform(*stock_vol, n_stocks)

    market = rng.normal(0, market_vol * np.sqrt(dt), n_days)
    sector = rng.normal(0, sector_vol * np.sqrt(dt), (n_days, n_sectors))
    noise = rng.normal(0, 1, (n_days, n_stocks)) * idio * np.sqrt(dt)
    returns = drift * dt + np.outer(market, beta) + sector[:, sectors] + noise
    returns[0] = 0.0

    start_price = rng.uniform(20, 200, n_stocks)
    # Subtract half the true daily variance so that prices drift at ``drift``.
    daily_var = ((beta * market_vol) ** 2 + sector_vol**2 + idio**2) * dt
    steps = returns - 0.5 * daily_var
    steps[0] = 0.0
    prices = np.round(start_price * np.exp(np.cumsum(steps, axis=0)), 2)
    if (prices <= 0).any():
        raise ValueError("a synthetic price rounded to zero; use fewer days or lower volatility")
    cap = np.exp(rng.normal(0, 1.2, n_stocks))
    return SyntheticMarket(
        dates=business_days(start, n_days),
        symbols=[f"S{i:03d}" for i in range(n_stocks)],
        sectors=sectors,
        prices=prices,
        shares=cap / start_price,
        beta=beta,
        stock_vol=idio,
        market_vol=market_vol,
        sector_vol=sector_vol,
        n_sectors=n_sectors,
    )
