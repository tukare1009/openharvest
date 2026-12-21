"""The dense input every model reads: returns, caps and raw descriptors.

A :class:`Panel` is (days, stocks) arrays on one fixed stock axis. Everything
in row ``t`` is known by the close of ``dates[t]``; the builders that make a
panel from real tables are responsible for that, and the tests check it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date

import numpy as np
from numpy.typing import NDArray

from ..interfaces import MarketData
from .stats import Bools, Floats, Ints

Raw = NDArray[np.floating]


@dataclass(frozen=True)
class Panel:
    dates: list[date]
    sids: Ints  # security id of each column
    ret: Floats  # simple total return from the previous close; NaN when there is none
    cap: Floats  # market cap at the close, USD; NaN when there is none
    sector: Ints  # index into ``sector_names`` for each column
    sector_names: tuple[str, ...]
    # Raw descriptors other than the ones made from returns and caps, by name.
    # float32 is accepted here (they are standardized before use).
    raw: dict[str, Raw] = field(default_factory=dict)
    # The stock has a price on the day. None: it has one exactly when it has a
    # cap. A priced stock without a cap is covered by the fallback rules.
    priced: Bools | None = None
    price: Floats | None = None  # the close, for the estimation-universe price screen
    # A corporate action falls on the stock-day, so a large return is expected.
    explained: Bools | None = None
    # The data layer marks the stock-day's return as not to be trusted.
    flagged: Bools | None = None
    # How the cap was made: 0 from a current share count, 1 from one carried
    # past its normal age. Recorded with the outputs.
    cap_flag: NDArray[np.uint8] | None = None
    # The company's market cap where it differs from the security's (an issuer
    # with several share classes): what the size style is measured on. None:
    # the security's cap.
    size_cap: Floats | None = None

    def __post_init__(self) -> None:
        shape = (len(self.dates), len(self.sids))
        for name, a in (("ret", self.ret), ("cap", self.cap)):
            if a.shape != shape or a.dtype != np.float64:
                raise ValueError(f"{name} must be float64 with shape {shape}, got {a.shape}")
        for name, r in self.raw.items():
            if r.shape != shape or r.dtype not in (np.float64, np.float32):
                raise ValueError(f"{name} must be a float array with shape {shape}")
        for name, o in (
            ("priced", self.priced),
            ("price", self.price),
            ("explained", self.explained),
            ("flagged", self.flagged),
            ("cap_flag", self.cap_flag),
            ("size_cap", self.size_cap),
        ):
            if o is not None and o.shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {o.shape}")
        if self.sector.shape != (shape[1],):
            raise ValueError("sector must have one entry per stock")
        if len(self.sector) and not (
            self.sector.min() >= 0 and self.sector.max() < len(self.sector_names)
        ):
            raise ValueError("a sector index is out of range")
        if len(set(self.sids.tolist())) != shape[1]:
            raise ValueError("security ids must be unique")
        if any(b <= a for a, b in zip(self.dates, self.dates[1:], strict=False)):
            raise ValueError("dates must be strictly increasing")
        if np.isinf(self.ret).any() or np.isinf(self.cap).any():
            raise ValueError("returns and caps must be finite or NaN")

    @property
    def n_days(self) -> int:
        return len(self.dates)

    @property
    def n_stocks(self) -> int:
        return len(self.sids)

    @property
    def listed(self) -> Bools:
        """(days, stocks): the stock is covered on the day."""
        has_cap: Bools = np.isfinite(self.cap) & (self.cap > 0)
        return has_cap if self.priced is None else self.priced | has_cap

    @property
    def symbols(self) -> tuple[str, ...]:
        return tuple(str(s) for s in self.sids.tolist())

    def rows(self, start: int, stop: int) -> Panel:
        """Days ``start`` to ``stop`` (exclusive) as a panel that shares memory."""
        return Panel(
            dates=self.dates[start:stop],
            sids=self.sids,
            ret=self.ret[start:stop],
            cap=self.cap[start:stop],
            sector=self.sector,
            sector_names=self.sector_names,
            raw={k: v[start:stop] for k, v in self.raw.items()},
            priced=None if self.priced is None else self.priced[start:stop],
            price=None if self.price is None else self.price[start:stop],
            explained=None if self.explained is None else self.explained[start:stop],
            flagged=None if self.flagged is None else self.flagged[start:stop],
            cap_flag=None if self.cap_flag is None else self.cap_flag[start:stop],
            size_cap=None if self.size_cap is None else self.size_cap[start:stop],
        )

    def columns(self, idx: Ints) -> Panel:
        """The panel of the stocks at column indices ``idx`` (copies)."""

        def take(a: np.ndarray | None) -> np.ndarray | None:
            return None if a is None else np.ascontiguousarray(a[:, idx])

        return replace(
            self,
            sids=self.sids[idx].copy(),
            sector=self.sector[idx].copy(),
            ret=self.ret[:, idx].copy(),
            cap=self.cap[:, idx].copy(),
            raw={k: v[:, idx].copy() for k, v in self.raw.items()},
            priced=take(self.priced),
            price=take(self.price),
            explained=take(self.explained),
            flagged=take(self.flagged),
            cap_flag=take(self.cap_flag),
            size_cap=take(self.size_cap),
        )

    def with_arrays(self, **changes: object) -> Panel:
        """A copy with some fields replaced (tests and simulations)."""
        return replace(self, **changes)  # type: ignore[arg-type]


def from_market(market: MarketData, sectors: Ints, shares: Floats, n_sectors: int) -> Panel:
    """A panel from any ``MarketData`` with constant share counts.

    ``SyntheticMarket`` fits: pass its ``sectors``, ``shares`` and ``n_sectors``.
    The first day has no return.
    """
    prices = np.asarray(market.prices, dtype=np.float64)
    ret = np.full_like(prices, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        ret[1:] = prices[1:] / prices[:-1] - 1.0
    return Panel(
        dates=list(market.dates),
        sids=np.arange(prices.shape[1], dtype=np.int64),
        ret=ret,
        cap=prices * shares,
        sector=np.asarray(sectors, dtype=np.int64),
        sector_names=tuple(f"sector_{i}" for i in range(n_sectors)),
    )
