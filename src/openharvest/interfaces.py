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

from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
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
        """Shape (days, stocks). USD per share; NaN where the stock did not trade
        (before it listed, after it delisted)."""
        ...

    def weights(self, day: int) -> Floats:
        """Index weights on day index ``day``. Sums to one."""
        ...


@dataclass(frozen=True)
class FactorRisk:
    """A covariance forecast in factor form: ``X F X' + diag(d)``.

    Variances are annualized. The dense stock-by-stock matrix is never formed
    in a hot path; use :meth:`variance` and :meth:`tracking_error`. ``symbols``
    names the stock behind each row, so a consumer can check it is aligned.
    """

    as_of: date
    symbols: tuple[str, ...]
    factors: tuple[str, ...]
    exposures: Floats  # X, shape (stocks, factors)
    factor_cov: Floats  # F, shape (factors, factors)
    specific_var: Floats  # d, shape (stocks,)

    def __post_init__(self) -> None:
        arrays = (self.exposures, self.factor_cov, self.specific_var)
        if any(a.dtype != np.float64 for a in arrays):
            raise ValueError("risk arrays must be float64")
        if self.exposures.ndim != 2:
            raise ValueError("exposures must have shape (stocks, factors)")
        n, k = self.exposures.shape
        if self.factor_cov.shape != (k, k) or len(self.factors) != k:
            raise ValueError("factor_cov and factors must match the exposure columns")
        if self.specific_var.shape != (n,) or len(self.symbols) != n:
            raise ValueError("specific_var and symbols must have one entry per stock")
        if len(set(self.factors)) != k or len(set(self.symbols)) != n:
            raise ValueError("factor names and symbols must be unique")
        if not all(np.isfinite(a).all() for a in arrays):
            raise ValueError("risk inputs must be finite")
        if (self.specific_var < 0).any():
            raise ValueError("specific variances must not be negative")
        if not np.allclose(self.factor_cov, self.factor_cov.T, rtol=1e-10, atol=1e-14):
            raise ValueError("factor_cov must be symmetric")
        eig = np.linalg.eigvalsh(self.factor_cov)
        if eig[0] < -1e-10 * max(eig[-1], 1e-300):
            raise ValueError("factor_cov must be positive semi-definite")

    @property
    def n_stocks(self) -> int:
        return int(self.exposures.shape[0])

    def variance(self, w: Floats) -> float:
        """Annualized variance of holdings ``w`` (weights or active weights)."""
        f = self.exposures.T @ w
        return float(f @ self.factor_cov @ f + (w * w) @ self.specific_var)

    def tracking_error(self, w: Floats, benchmark: Floats) -> float:
        """Annualized forecast tracking error of ``w`` against ``benchmark``."""
        # The inputs are checked positive semi-definite, so a negative variance
        # here can only be rounding in the last bits.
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
    ledger_version: int  # the ledger's event count when this was exported
    symbols: tuple[str, ...]
    lot_id: Ints
    stock: Ints
    shares: Floats
    basis: Floats  # adjusted basis of each lot, USD
    long_term: Bools  # a sale today would be long-term
    days_to_long_term: Ints  # 0 when already long-term
    age_days: Ints  # days since the lot was bought
    origin: Ints  # id of the purchase the lot came from
    is_replacement: Bools  # the lot has already replaced shares sold at a loss
    # False for shares received in a merger or spin-off. They were not bought,
    # so they are never the replacement shares of a wash sale, whatever their age.
    wash_eligible: Bools
    exact_shares: tuple[Fraction, ...]  # the ledger's exact quantity per lot
    buy_blocked: Bools  # per stock: a purchase today would create a wash sale
    # Per stock: open shares bought in the last 30 days that could replace shares
    # sold at a loss today. It counts every such lot, including the one being
    # sold; shares from the same purchase as the lot sold never count against it
    # (compare ``origin``, ``age_days`` and ``wash_eligible`` per lot to exclude them).
    recent_purchases: Floats
    # Per stock: the position in ``symbols`` of the first stock in the same
    # "substantially identical" group, as the ledger defines the groups. A
    # purchase of one stock of a group washes a loss in another. Left out, every
    # stock is its own group.
    group: Ints = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    # Days either side of a loss sale in which a purchase washes it: the
    # ledger's own setting, and the window ``recent_purchases`` was counted over.
    wash_window_days: int = 30

    def __post_init__(self) -> None:
        n = len(self.symbols)
        if self.group.shape == (0,) and n:
            object.__setattr__(self, "group", np.arange(n, dtype=np.int64))
        if self.group.shape != (n,):
            raise ValueError("group must have one entry per stock")
        if n and (self.group.min() < 0 or self.group.max() >= n):
            raise ValueError("group entries must be positions in symbols")
        if self.wash_window_days < 0:
            raise ValueError("wash_window_days must not be negative")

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


class SolveStatus(StrEnum):
    """How a trade list was produced. Anything but ``OK`` is counted and reported."""

    OK = "ok"  # the intended method solved the intended problem
    RELAXED = "relaxed"  # solved after loosening settings or constraints
    FALLBACK = "fallback"  # produced by a simpler method
    HOLD = "hold"  # no solution; the list is empty on purpose


@dataclass(frozen=True)
class TradeList:
    """What an optimizer proposes for one day."""

    on: date
    buys: Floats  # shares to buy per stock, not negative
    sells: Floats  # shares to sell per lot of the LotBook it was built from
    predicted_tax: float  # USD; negative when net losses are realized
    predicted_te: float  # annualized forecast tracking error after the trades
    status: SolveStatus = SolveStatus.OK
    # Why the status is not ``OK``, in words, for run reports. Empty when it is.
    reason: str = ""

    def __post_init__(self) -> None:
        if not (np.isfinite(self.buys).all() and np.isfinite(self.sells).all()):
            raise ValueError("buys and sells must be finite")
        if (self.buys < 0).any() or (self.sells < 0).any():
            raise ValueError("buys and sells are share counts and must not be negative")
        if not (np.isfinite(self.predicted_tax) and np.isfinite(self.predicted_te)):
            raise ValueError("predictions must be finite")
        if self.status is SolveStatus.HOLD and (self.buys.any() or self.sells.any()):
            raise ValueError("a hold must not trade")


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
        """Trades for the day of ``book``. ``target`` is index weights per stock.

        ``risk``, ``target`` and ``prices`` are aligned to ``book.symbols``. An
        implementation takes its cost model and tax rates at construction.
        """
        ...
