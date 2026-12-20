"""A synthetic market with corporate actions and a rebuilt index.

``openharvest.synthetic`` gives factor-driven price paths. This module turns
them into what a backtest needs: raw closes that drop on ex-dates, a
``corporate_action`` table with every kind of event, securities that list
late and leave, and a top-N index by market value rebuilt on a schedule, as an
``index_membership`` table. Everything is seeded.

The base paths are treated as total-return paths, so the true covariance of
``SyntheticMarket.risk`` still describes total returns. The numbers show the
mechanics only; nothing here says anything about real markets.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any

import numpy as np
import polars as pl

from ..schemas import CORPORATE_ACTION, INDEX_MEMBERSHIP
from ..synthetic import make_market
from .market import MarketPanel, StaticRisk, TableIndex, build_index, build_panel

FIRST_SID = 1001
INDEX_NAME = "synthetic_top"
SOURCE = "synthetic"
YEAR = 252


@dataclass(frozen=True)
class SynthSpec:
    """Size, seed and event rates of a synthetic backtest market.

    Rates are events per 100 securities per year, except where noted.
    """

    n_index: int = 500
    n_days: int = 3780
    seed: int = 0
    start: date = date(2010, 1, 4)
    spare: float = 0.3  # securities outside the index, as a fraction of its size
    rebuild_every: int = 63  # trading days between index rebuilds
    late_listings: float = 0.1  # fraction of securities that list after the first day
    dividend_payers: float = 0.6  # fraction paying a quarterly dividend
    dividend_yield: float = 0.02  # a year
    splits: float = 2.0
    stock_dividends: float = 0.4
    returns_of_capital: float = 1.0
    spin_offs: float = 0.4
    cash_mergers: float = 1.0
    stock_mergers: float = 0.8
    delistings: float = 0.5
    worthless: float = 0.2
    ticker_changes: float = 1.0
    id_changes: float = 0.2
    suspect_distributions: float = 0.1
    # Two actions on one security-day, cycling through every combination
    # (see ``PAIRS``), and exits with a dividend or a split on the same day.
    same_day: float = 0.6
    # Securities whose prices simply stop, with no exit row.
    quiet_endings: float = 0.1
    # Fraction of spun-off companies with no price for their first days.
    late_children: float = 0.3

    def __post_init__(self) -> None:
        if self.n_index < 2 or self.n_days < 2:
            raise ValueError("a market needs at least two index members and two days")
        if self.rebuild_every < 1 or self.spare < 0:
            raise ValueError("rebuild_every must be positive and spare not negative")

    def to_json(self) -> dict[str, Any]:
        out = asdict(self)
        out["start"] = self.start.isoformat()
        return out

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> SynthSpec:
        raw = dict(raw)
        if "start" in raw:
            raw["start"] = date.fromisoformat(raw["start"])
        return cls(**raw)


@dataclass(frozen=True)
class SynthMarket:
    spec: SynthSpec
    panel: MarketPanel
    index: TableIndex
    risk: StaticRisk
    membership: pl.DataFrame


def plain(n_index: int, n_days: int, *, seed: int = 0, **changes: Any) -> SynthSpec:
    """A spec with no corporate actions at all, for closed-form checks."""
    quiet = {
        "late_listings": 0.0,
        "dividend_payers": 0.0,
        "splits": 0.0,
        "stock_dividends": 0.0,
        "returns_of_capital": 0.0,
        "spin_offs": 0.0,
        "cash_mergers": 0.0,
        "stock_mergers": 0.0,
        "delistings": 0.0,
        "worthless": 0.0,
        "ticker_changes": 0.0,
        "id_changes": 0.0,
        "suspect_distributions": 0.0,
        "same_day": 0.0,
        "quiet_endings": 0.0,
        "late_children": 0.0,
    }
    return SynthSpec(n_index=n_index, n_days=n_days, seed=seed, **{**quiet, **changes})


# Pairs of actions that can share a security-day. ``suspect`` is a flagged
# cash dividend. An exit pairs with a dividend or a split (``EXIT_EXTRAS``).
PAIRS = (
    ("split", "cash_dividend"),
    ("stock_dividend", "cash_dividend"),
    ("split", "return_of_capital"),
    ("cash_dividend", "return_of_capital"),
    ("cash_dividend", "spin_off"),
    ("split", "spin_off"),
    ("split", "suspect"),
    ("cash_dividend", "suspect"),
    ("split", "stock_dividend"),
)
EXIT_EXTRAS = ("cash_dividend", "split")


def make(spec: SynthSpec) -> SynthMarket:
    """Generate the market, its actions, its index and its true risk model."""
    rng = np.random.default_rng([spec.seed, 7919])
    n_days = spec.n_days
    n_main = spec.n_index + math.ceil(spec.spare * spec.n_index)
    years = n_days / YEAR

    def count(rate: float) -> int:
        return int(rng.poisson(rate * n_main * years / 100.0)) if rate > 0 else 0

    # --- lives: when each security lists and, for some, how it ends --------------
    listed = np.zeros(n_main, dtype=np.int64)
    late = rng.random(n_main) < spec.late_listings
    listed[late] = rng.integers(1, max(2, int(0.8 * n_days)), int(late.sum()))
    ends = np.full(n_main, n_days, dtype=np.int64)  # first day with no price
    exits: list[tuple[int, int, str]] = []  # (day, security, kind)
    kinds = (
        ["merger_cash"] * count(spec.cash_mergers)
        + ["merger_stock"] * count(spec.stock_mergers)
        + ["delisting"] * count(spec.delistings)
        + ["worthless"] * count(spec.worthless)
        + ["id_change"] * count(spec.id_changes)
    )
    order = rng.permutation(n_main)
    for kind, i in zip(kinds, order, strict=False):
        first = int(listed[i]) + 30
        if first >= n_days - 1:
            continue
        day = int(rng.integers(first, n_days))
        ends[i] = day
        exits.append((day, int(i), kind))
    exits.sort()
    # A second stream for what was added later, so the rest of the market does
    # not move when these rates change.
    extra = np.random.default_rng([spec.seed, 104729])
    exiting = {i for _, i, _ in exits}
    quiet = [i for i in extra.permutation(n_main) if int(i) not in exiting]
    n_quiet = int(extra.poisson(spec.quiet_endings * n_main * years / 100.0))
    for i in quiet[:n_quiet]:
        first = int(listed[i]) + 30
        if first < n_days - 1:
            ends[i] = int(extra.integers(first, n_days))

    def alive(i: int, day: int) -> bool:
        """Priced on ``day`` and the day before."""
        return bool(listed[i] < day < ends[i])

    def pick(n: int, margin: int = 1) -> list[tuple[int, int]]:
        """``n`` (day, security) pairs inside the security's life."""
        out = []
        for i in rng.integers(0, n_main, n):
            lo, hi = int(listed[i]) + margin, int(ends[i])
            if lo < hi:
                out.append((int(rng.integers(lo, hi)), int(i)))
        return out

    # --- events that change the price path ---------------------------------------
    taken: set[tuple[int, int]] = {(day, i) for day, i, _ in exits}
    events: list[tuple[int, int, str, dict[str, float]]] = []

    def add(day: int, i: int, kind: str, **values: float) -> bool:
        if (day, i) in taken:
            return False
        taken.add((day, i))
        events.append((day, i, kind, values))
        return True

    for day, i in pick(count(spec.splits)):
        add(day, i, "split", ratio=float(rng.choice([2.0, 3.0, 1.5, 0.5, 0.1])))
    for day, i in pick(count(spec.stock_dividends)):
        add(day, i, "stock_dividend", ratio=float(rng.choice([1.05, 1.1, 1.02])))
    for day, i in pick(count(spec.returns_of_capital)):
        add(day, i, "return_of_capital", part=float(rng.uniform(0.01, 0.05)))
    for day, i in pick(count(spec.suspect_distributions)):
        add(day, i, "suspect", part=float(rng.uniform(0.12, 0.3)))
    spins = []
    for day, i in pick(count(spec.spin_offs)):
        part, ratio = float(rng.uniform(0.1, 0.3)), float(rng.choice([0.25, 0.5, 1.0]))
        if add(day, i, "spin_off", part=part, ratio=ratio):
            spins.append((day, i))
    for day, i in pick(count(spec.ticker_changes)):
        add(day, i, "ticker_change")
    payers = np.flatnonzero(rng.random(n_main) < spec.dividend_payers)
    quarter = YEAR // 4
    per_quarter = spec.dividend_yield / 4
    for i in payers:
        offset = int(rng.integers(1, quarter + 1))
        for day in range(int(listed[i]) + offset, int(ends[i]), quarter):
            add(day, int(i), "cash_dividend", part=per_quarter)

    def values(kind: str) -> dict[str, float]:
        if kind == "split":
            return {"ratio": float(extra.choice([2.0, 3.0, 0.5]))}
        if kind == "stock_dividend":
            return {"ratio": float(extra.choice([1.05, 1.1]))}
        if kind == "spin_off":
            return {
                "part": float(extra.uniform(0.1, 0.3)),
                "ratio": float(extra.choice([0.25, 0.5, 1.0])),
            }
        if kind == "suspect":
            return {"part": float(extra.uniform(0.12, 0.3))}
        return {"part": float(extra.uniform(0.005, 0.04))}

    n_pairs = int(extra.poisson(spec.same_day * n_main * years / 100.0))
    for k in range(n_pairs):
        i = int(extra.integers(0, n_main))
        lo, hi = int(listed[i]) + 1, int(ends[i])
        if lo >= hi:
            continue
        day = int(extra.integers(lo, hi))
        if (day, i) in taken:
            continue
        taken.add((day, i))
        for kind in PAIRS[k % len(PAIRS)]:
            events.append((day, i, kind, values(kind)))
            if kind == "spin_off":
                spins.append((day, i))
    exit_extras: dict[tuple[int, int], str] = {}
    for k, (day, i, _) in enumerate(exits):
        if extra.random() < min(1.0, spec.same_day / 2.0):
            exit_extras[(day, i)] = EXIT_EXTRAS[k % len(EXIT_EXTRAS)]

    # One fresh column for each spun-off company and each security given a new id.
    id_changes = [(day, i) for day, i, kind in exits if kind == "id_change"]
    children = {key: n_main + k for k, key in enumerate(spins)}
    successors = {key: n_main + len(spins) + k for k, key in enumerate(id_changes)}
    n = n_main + len(spins) + len(id_changes)

    base = make_market(n, n_days, seed=spec.seed, start=spec.start)
    path = base.prices

    step = np.ones((n_days, n))
    share_step = np.ones((n_days, n))
    for day, i, kind, v in events:
        if kind in ("split", "stock_dividend"):
            step[day, i] /= v["ratio"]
            share_step[day, i] *= v["ratio"]
        elif kind in ("cash_dividend", "return_of_capital", "suspect", "spin_off"):
            step[day, i] *= 1.0 - v["part"]
    close = np.maximum(np.round(path * np.cumprod(step, axis=0), 2), 0.01)
    shares_out = base.shares * np.cumprod(share_step, axis=0)
    for i in range(n_main):
        close[: listed[i], i] = np.nan
        close[ends[i] :, i] = np.nan

    rows: list[dict[str, Any]] = []

    def sid(i: int) -> int:
        return FIRST_SID + i

    def row(day: int, i: int, kind: str, **values: Any) -> None:
        rows.append(
            {
                "action_id": len(rows),
                "sid": sid(i),
                "ex_date": base.dates[day],
                "pay_date": None,
                "kind": kind,
                "ratio": values.get("ratio"),
                "cash": values.get("cash"),
                "other_sid": values.get("other_sid"),
                "basis_fraction": values.get("basis_fraction"),
                "other_price": values.get("other_price"),
                "source": values.get("source", SOURCE),
            }
        )

    def start_column(j: int, day: int, price: float) -> None:
        """Column ``j`` starts trading on ``day`` at ``price`` and follows its own path."""
        close[:, j] = np.maximum(np.round(path[:, j] * (price / path[day, j]), 2), 0.01)
        close[:day, j] = np.nan
        # Keep its market value continuous with the price it starts at.
        shares_out[:, j] = shares_out[:, j] * path[day, j] / price

    for day, i, kind, v in sorted(events, key=lambda e: (e[0], e[1])):
        price = float(close[day, i])
        if kind in ("split", "stock_dividend"):
            row(day, i, kind, ratio=v["ratio"])
        elif kind == "ticker_change":
            row(day, i, kind)
        elif kind in ("cash_dividend", "return_of_capital", "suspect"):
            cash = round(price * v["part"] / (1.0 - v["part"]), 4)
            if cash <= 0:
                continue
            if kind == "suspect":
                row(day, i, "cash_dividend", cash=cash, source=f"{SOURCE}:suspect_distribution")
            else:
                row(day, i, kind, cash=cash)
        else:  # spin_off
            j = children[(day, i)]
            child_price = max(round(price * v["part"] / (1.0 - v["part"]) / v["ratio"], 2), 0.01)
            start_column(j, day, child_price)
            worth = v["ratio"] * float(close[day, j])
            if extra.random() < spec.late_children:
                close[day : day + int(extra.integers(1, 4)), j] = np.nan
            row(
                day,
                i,
                "spin_off",
                ratio=v["ratio"],
                other_sid=sid(j),
                basis_fraction=round(worth / (worth + price), 6),
            )

    for day, i, kind in exits:
        before = float(close[day - 1, i])
        also = exit_extras.get((day, i))
        if also == "cash_dividend":
            row(day, i, also, cash=max(round(before * 0.01, 4), 0.0001))
        elif also == "split":
            row(day, i, also, ratio=2.0)
        if kind == "merger_cash":
            row(day, i, kind, cash=round(before * float(rng.uniform(1.05, 1.4)), 2))
        elif kind == "delisting":
            row(day, i, kind, cash=max(round(before * float(rng.uniform(0.2, 0.9)), 2), 0.01))
        elif kind == "worthless":
            row(day, i, kind)
        elif kind == "id_change":
            j = successors[(day, i)]
            start_column(j, day, max(round(before * path[day, i] / path[day - 1, i], 2), 0.01))
            row(day, i, "ticker_change", other_sid=sid(j))
        else:  # merger_stock
            buyers = [int(a) for a in rng.permutation(n_main)[:50] if a != i and alive(int(a), day)]
            if not buyers:
                row(day, i, "merger_cash", cash=round(before * 1.2, 2))
                continue
            a = buyers[0]
            worth = before * float(rng.uniform(1.05, 1.4))
            with_cash = rng.random() < 0.4
            cash = round(0.3 * worth, 2) if with_cash else 0.0
            ratio = max(round((worth - cash) / float(close[day - 1, a]), 4), 0.0001)
            row(
                day,
                i,
                kind,
                ratio=ratio,
                cash=cash if with_cash else None,
                other_sid=sid(a),
                other_price=float(close[day, a]) if with_cash else None,
            )

    symbols = tuple(str(sid(i)) for i in range(n))
    actions = CORPORATE_ACTION.conform(pl.DataFrame(rows, schema=CORPORATE_ACTION.schema()))
    panel = build_panel(base.dates, symbols, close, actions)

    members: list[dict[str, Any]] = []
    for day in range(0, n_days, spec.rebuild_every):
        priced = np.flatnonzero(np.isfinite(close[day]))
        value = close[day, priced] * shares_out[day, priced]
        top = priced[np.argsort(-value, kind="stable")[: spec.n_index]]
        top.sort()
        total = float((close[day, top] * shares_out[day, top]).sum())
        for i in top:
            members.append(
                {
                    "index": INDEX_NAME,
                    "effective": base.dates[day],
                    "sid": sid(int(i)),
                    "weight": float(close[day, i] * shares_out[day, i]) / total,
                    "shares": float(shares_out[day, i]),
                }
            )
    membership = INDEX_MEMBERSHIP.conform(pl.DataFrame(members, schema=INDEX_MEMBERSHIP.schema()))
    truth = base.risk(0)
    risk = StaticRisk(
        dates=panel.dates,
        symbols=symbols,
        factors=truth.factors,
        exposures=truth.exposures,
        factor_cov=truth.factor_cov,
        specific_var=truth.specific_var,
    )
    return SynthMarket(spec, panel, build_index(panel, membership), risk, membership)
