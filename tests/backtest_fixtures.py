"""Hand-made markets and stand-in strategies for the backtest and study tests.

Nothing here is market data: prices, actions and weights are invented so that
every number in a worked example can be checked by hand.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from fractions import Fraction
from typing import Any

import numpy as np
import polars as pl

from openharvest.backtest import strategies
from openharvest.backtest.engine import Engine, Result
from openharvest.backtest.market import (
    MarketPanel,
    PanelRules,
    StaticRisk,
    TableIndex,
    build_index,
    build_panel,
)
from openharvest.backtest.spec import RunConfig, StrategySpec, TaxConfig
from openharvest.interfaces import FactorRisk, Floats, LotBook, SolveStatus, TradeList
from openharvest.schemas import CORPORATE_ACTION, INDEX_MEMBERSHIP

D = date.fromisoformat
F = Fraction
# The worked examples state their tax by hand under this convention unless
# they say otherwise: each result at its own rate, no cap, nothing carried.
UNLIMITED = TaxConfig(convention="unlimited")


def weekdays(start: str, n: int) -> list[date]:
    out, d = [], D(start)
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def action(action_id: int, sid: int, ex_date: date, kind: str, **values: Any) -> dict[str, Any]:
    return {
        "action_id": action_id,
        "sid": sid,
        "ex_date": ex_date,
        "pay_date": None,
        "kind": kind,
        "ratio": values.get("ratio"),
        "cash": values.get("cash"),
        "other_sid": values.get("other_sid"),
        "basis_fraction": values.get("basis_fraction"),
        "other_price": values.get("other_price"),
        "source": values.get("source", "invented"),
    }


@dataclass(frozen=True)
class Hand:
    panel: MarketPanel
    index: TableIndex
    risk: StaticRisk

    @property
    def dates(self) -> tuple[date, ...]:
        return self.panel.dates


def hand_market(
    dates: list[date],
    closes: dict[int, list[float | None]],
    *,
    actions: list[dict[str, Any]] | None = None,
    weights: dict[int, dict[int, float]] | None = None,
    risk_for: list[int] | None = None,
    rules: PanelRules | None = None,
    suspect: list[tuple[int, int]] | None = None,
) -> Hand:
    """A market from literal closes per security id.

    ``weights`` maps a day index to that rebuild's {sid: weight}; by default
    the index is the first security alone, from the first day. ``risk_for``
    limits the securities the risk source covers. ``suspect`` lists (day
    index, sid) whose close is marked suspect.
    """
    ids = sorted(closes)
    close = np.array(
        [
            [np.nan if closes[s][t] is None else closes[s][t] for s in ids]
            for t in range(len(dates))
        ],
        dtype=np.float64,
    )
    table = CORPORATE_ACTION.conform(pl.DataFrame(actions or [], schema=CORPORATE_ACTION.schema()))
    marked = np.zeros(close.shape, dtype=np.bool_)
    for day, sid in suspect or []:
        marked[day, ids.index(sid)] = True
    panel = build_panel(dates, [str(s) for s in ids], close, table, rules=rules, suspect=marked)
    weights = weights if weights is not None else {0: {ids[0]: 1.0}}
    members = [
        {"index": "hand", "effective": dates[day], "sid": sid, "weight": w, "shares": 1.0}
        for day, row in weights.items()
        for sid, w in row.items()
    ]
    membership = INDEX_MEMBERSHIP.conform(pl.DataFrame(members, schema=INDEX_MEMBERSHIP.schema()))
    covered = risk_for if risk_for is not None else ids
    risk = StaticRisk(
        dates=panel.dates,
        symbols=tuple(str(s) for s in covered),
        factors=("market",),
        exposures=np.ones((len(covered), 1)),
        factor_cov=np.array([[0.04]]),
        specific_var=np.linspace(0.05, 0.09, len(covered)),
    )
    return Hand(panel, build_index(panel, membership), risk)


@dataclass
class Scripted:
    """A strategy that does exactly what a script says, by date.

    ``script[day]`` is ``{"buy": {symbol: shares}, "sell": {symbol: shares}}``;
    sales take lots oldest first. Every lot book it is shown is kept in
    ``books`` so a test can look at what the engine handed over.
    """

    script: dict[date, dict[str, dict[str, float]]]
    status: dict[date, tuple[SolveStatus, str]] = field(default_factory=dict)
    books: dict[date, LotBook] = field(default_factory=dict)
    inputs: dict[date, dict[str, Any]] = field(default_factory=dict)

    def propose(
        self, *, book: LotBook, risk: FactorRisk, target: Floats, prices: Floats, cash: float
    ) -> TradeList:
        self.books[book.on] = book
        self.inputs[book.on] = {"risk": risk, "target": target, "prices": prices, "cash": cash}
        todo = self.script.get(book.on, {})
        col = {s: i for i, s in enumerate(book.symbols)}
        buys = np.zeros(len(book.symbols))
        for symbol, shares in todo.get("buy", {}).items():
            buys[col[symbol]] = shares
        sells = np.zeros(book.n_lots)
        for symbol, shares in todo.get("sell", {}).items():
            left = shares
            for j in np.flatnonzero(book.stock == col[symbol]):
                take = min(left, float(book.shares[j]))
                sells[j], left = take, left - take
        status, reason = self.status.get(book.on, (SolveStatus.OK, ""))
        return TradeList(
            on=book.on,
            buys=buys,
            sells=sells,
            predicted_tax=0.0,
            predicted_te=0.0,
            status=status,
            reason=reason,
        )


def run_hand(
    hand: Hand,
    optimizer: Any,
    *,
    tax: TaxConfig | None = None,
    **config: Any,
) -> Result:
    """Run the engine on a hand market. ``optimizer`` may be a strategy name."""
    tax = tax or UNLIMITED
    cfg = RunConfig(**config)
    if isinstance(optimizer, str):
        optimizer = strategies.make(
            StrategySpec(optimizer), tax=tax, cost_rate=cfg.cost_rate, min_trade=cfg.min_trade
        )
    return Engine(hand.panel, hand.index, hand.risk, optimizer, tax, cfg).run()


def engine_for(
    hand: Hand, optimizer: Any, *, tax: TaxConfig | None = None, **config: Any
) -> Engine:
    tax = tax or UNLIMITED
    cfg = RunConfig(**config)
    if isinstance(optimizer, str):
        optimizer = strategies.make(
            StrategySpec(optimizer), tax=tax, cost_rate=cfg.cost_rate, min_trade=cfg.min_trade
        )
    return Engine(hand.panel, hand.index, hand.risk, optimizer, tax, cfg)


def row(result: Result, table: str, **where: Any) -> dict[str, Any]:
    """The single row of a result table matching ``where``."""
    frame = result.tables[table]
    for name, value in where.items():
        frame = frame.filter(pl.col(name) == value)
    assert len(frame) == 1, f"{table}: {len(frame)} rows match {where}"
    out: dict[str, Any] = frame.row(0, named=True)
    return out
