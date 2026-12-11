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


@dataclass(frozen=True)
class SyntheticMarket:
    dates: list[date]
    symbols: list[str]
    sectors: np.ndarray  # sector number of each stock
    prices: np.ndarray  # shape (days, stocks)
    shares: np.ndarray  # shares outstanding per stock, constant

    def weights(self, day: int) -> np.ndarray:
        """Cap weights on the given day index."""
        cap = self.prices[day] * self.shares
        return cap / cap.sum()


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
    prices = start_price * np.exp(np.cumsum(returns - 0.5 * returns.var(axis=0), axis=0))
    cap = np.exp(rng.normal(0, 1.2, n_stocks))
    return SyntheticMarket(
        dates=business_days(start, n_days),
        symbols=[f"S{i:03d}" for i in range(n_stocks)],
        sectors=sectors,
        prices=np.round(prices, 2),
        shares=cap / start_price,
    )
