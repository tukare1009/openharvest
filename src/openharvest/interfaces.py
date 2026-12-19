"""The seams between modules: what each one hands to the next.

Four seams, each a small typed object or protocol:

- data to risk and to everything else: :class:`MarketData`
- risk to optimizer: :class:`FactorRisk`, from a :class:`RiskSource`
- ledger to optimizer: :class:`LotBook`
- optimizer to backtester: :class:`TradeList`, from an :class:`Optimizer`

Arrays are aligned to one universe: position ``i`` in every per-stock array
is the same security. Lots point into that universe by index.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]
Bools = NDArray[np.bool_]


class MarketData(Protocol):
    """Daily prices and index weights for a fixed universe."""

    @property
    def dates(self) -> list[date]: ...

    @property
    def symbols(self) -> list[str]: ...

    @property
    def prices(self) -> Floats:
        """Shape (days, stocks). USD per share."""
        ...

    def weights(self, day: int) -> Floats:
        """Index weights on day index ``day``. Sums to one."""
        ...


@dataclass(frozen=True)
class FactorRisk:
    """A covariance forecast in factor form: ``X F X' + diag(d)``.

    Variances are annualized. The dense stock-by-stock matrix is never formed
    in a hot path; use :meth:`variance` and :meth:`tracking_error`.
    """

    as_of: date
    factors: tuple[str, ...]
    exposures: Floats  # X, shape (stocks, factors)
    factor_cov: Floats  # F, shape (factors, factors)
    specific_var: Floats  # d, shape (stocks,)

    def __post_init__(self) -> None:
        n, k = self.exposures.shape
        if self.factor_cov.shape != (k, k) or len(self.factors) != k:
            raise ValueError("factor_cov and factors must match the exposure columns")
        if self.specific_var.shape != (n,):
            raise ValueError("specific_var must have one entry per stock")
        if not (
            np.isfinite(self.exposures).all()
            and np.isfinite(self.factor_cov).all()
            and np.isfinite(self.specific_var).all()
        ):
            raise ValueError("risk inputs must be finite")
        if (self.specific_var < 0).any():
            raise ValueError("specific variances must not be negative")
        if not np.allclose(self.factor_cov, self.factor_cov.T, rtol=1e-10, atol=1e-14):
            raise ValueError("factor_cov must be symmetric")

    @property
    def n_stocks(self) -> int:
        return int(self.exposures.shape[0])

    def variance(self, w: Floats) -> float:
        """Annualized variance of holdings ``w`` (weights or active weights)."""
        f = self.exposures.T @ w
        return float(f @ self.factor_cov @ f + (w * w) @ self.specific_var)

    def tracking_error(self, w: Floats, benchmark: Floats) -> float:
        """Annualized forecast tracking error of ``w`` against ``benchmark``."""
        return float(np.sqrt(max(self.variance(w - benchmark), 0.0)))

    def dense(self) -> Floats:
        """The full covariance matrix. For tests and small cases only."""
        x = self.exposures
        out: Floats = x @ self.factor_cov @ x.T + np.diag(self.specific_var)
        return out


class RiskSource(Protocol):
    def risk(self, day: int) -> FactorRisk:
        """The forecast usable on day index ``day``, built only from earlier data."""
        ...


@dataclass(frozen=True)
class LotBook:
    """Open tax lots and wash-sale restrictions on one day, as arrays.

    Per-lot arrays have one entry per open lot; ``stock`` maps each lot to its
    position in ``symbols``. Per-stock arrays have one entry per symbol.
    """

    on: date
    symbols: tuple[str, ...]
    lot_id: Ints
    stock: Ints
    shares: Floats
    basis: Floats  # adjusted basis of each lot, USD
    long_term: Bools  # a sale today would be long-term
    days_to_long_term: Ints  # 0 when already long-term
    exact_shares: tuple[Fraction, ...]  # the ledger's exact quantity per lot
    buy_blocked: Bools  # per stock: a purchase today would create a wash sale
    recent_purchases: Floats  # per stock: shares bought in the last 30 days

    @property
    def n_lots(self) -> int:
        return int(self.lot_id.shape[0])

    def position(self) -> Floats:
        """Shares held per stock."""
        out: Floats = np.bincount(self.stock, weights=self.shares, minlength=len(self.symbols))
        return out

    def unrealized(self, prices: Floats) -> Floats:
        """Unrealized gain per lot at ``prices`` (per stock). Negative for a loss."""
        out: Floats = self.shares * prices[self.stock] - self.basis
        return out


@dataclass(frozen=True)
class TradeList:
    """What an optimizer proposes for one day."""

    on: date
    buys: Floats  # shares to buy per stock, not negative
    sells: Floats  # shares to sell per lot of the LotBook it was built from
    predicted_tax: float  # USD; negative when net losses are realized
    predicted_te: float  # annualized forecast tracking error after the trades
    status: str = "ok"

    def __post_init__(self) -> None:
        if (self.buys < 0).any() or (self.sells < 0).any():
            raise ValueError("buys and sells are share counts and must not be negative")


class Optimizer(Protocol):
    def propose(
        self,
        *,
        book: LotBook,
        risk: FactorRisk,
        target: Floats,
        prices: Floats,
        cash: float,
    ) -> TradeList:
        """Trades for the day of ``book``. ``target`` is index weights per stock."""
        ...
