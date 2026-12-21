"""Everything that defines one backtest, as plain values that round-trip through JSON.

A :class:`RunSpec` plus the code version and the input hashes is the whole
recipe for a run: the manifest stores it, and a run started again from its
manifest gives the same tables.

Money is exact here too: amounts and rates are ``Fraction`` and are written to
JSON as strings.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date
from fractions import Fraction
from typing import Any

from .._num import Num, frac
from ..tax import TaxRates
from .synth import SynthSpec

CONVENTIONS = ("unlimited", "netted")
FREQUENCIES = ("daily", "weekly", "monthly")
PERIODS = ("month", "quarter", "year")
SNAPSHOTS = ("final", "year_end")


def _f(x: Num) -> Fraction:
    return frac(x)


@dataclass(frozen=True)
class TaxConfig:
    """Rates, the netting convention and when tax is paid.

    ``convention``: ``netted`` (the default, and the headline) treats the
    account on its own, with the yearly loss cap against ordinary income and
    carryforwards. ``unlimited`` taxes each year's short- and long-term
    results at their own rates and treats a net loss as a saving at once: it
    assumes unlimited gains elsewhere for the losses to offset, and is an
    upper bound on what harvesting is worth.

    Tax for a calendar year is settled on the first trading day on or after
    ``pay_month``/``pay_day`` of the next year. With ``pay_from_account`` the
    amount leaves (or, for a saving, enters) the account's cash that day;
    without it the tax is only recorded.
    """

    short_term: Fraction = Fraction("0.408")
    long_term: Fraction = Fraction("0.238")
    ordinary: Fraction = Fraction("0.37")
    dividend: Fraction = Fraction("0.238")  # every cash dividend is taxed at this rate
    loss_cap: Fraction = Fraction(3000)
    convention: str = "netted"
    pay_month: int = 4
    pay_day: int = 15
    pay_from_account: bool = True

    def __post_init__(self) -> None:
        for name in ("short_term", "long_term", "ordinary", "dividend", "loss_cap"):
            object.__setattr__(self, name, _f(getattr(self, name)))
        if self.convention not in CONVENTIONS:
            raise ValueError(f"convention must be one of {CONVENTIONS}")
        if min(self.short_term, self.long_term, self.ordinary, self.dividend, self.loss_cap) < 0:
            raise ValueError("tax rates and the loss cap must not be negative")
        date(2001, self.pay_month, self.pay_day)  # raises if it is not a day of the year

    @property
    def rates(self) -> TaxRates:
        return TaxRates(self.short_term, self.long_term, self.ordinary, self.loss_cap)

    def to_json(self) -> dict[str, Any]:
        return {
            "short_term": str(self.short_term),
            "long_term": str(self.long_term),
            "ordinary": str(self.ordinary),
            "dividend": str(self.dividend),
            "loss_cap": str(self.loss_cap),
            "convention": self.convention,
            "pay_month": self.pay_month,
            "pay_day": self.pay_day,
            "pay_from_account": self.pay_from_account,
        }

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> TaxConfig:
        return cls(**raw)


ZERO_TAX = TaxConfig(short_term=0, long_term=0, ordinary=0, dividend=0)  # type: ignore[arg-type]


@dataclass(frozen=True)
class Flow:
    """Cash into the account on a day (negative: a withdrawal)."""

    on: date
    amount: Fraction

    def __post_init__(self) -> None:
        object.__setattr__(self, "amount", _f(self.amount))


@dataclass(frozen=True)
class Recurring:
    """The same flow on the first trading day of every month, quarter or year."""

    amount: Fraction
    every: str = "month"
    first: date | None = None  # no flow before this day
    last: date | None = None  # none after it

    def __post_init__(self) -> None:
        object.__setattr__(self, "amount", _f(self.amount))
        if self.every not in PERIODS:
            raise ValueError(f"every must be one of {PERIODS}")


@dataclass(frozen=True)
class RunConfig:
    """The account, its schedule and the engine's settings.

    ``decide``: ``daily``, ``weekly`` (the last trading day of each week),
    ``monthly`` (the last of each month) or a number of trading days. The
    first day is always a decision day.
    """

    start: date | None = None  # first day; the market's first when None
    end: date | None = None  # last day, inclusive; the market's last when None
    decide: str | int = "weekly"
    decide_on_rebuild: bool = True  # an index rebuild day is a decision day
    decide_on_flow: bool = True  # so is a day with a scheduled cash flow
    initial_cash: Fraction = Fraction(1_000_000)
    flows: tuple[Flow, ...] = ()
    recurring: tuple[Recurring, ...] = ()
    cost_rate: Fraction = Fraction(0)  # trading cost as a fraction of traded value
    wash_sales: bool = True
    wash_window_days: int = 30
    snapshots: str = "year_end"  # when open lots are written: also always on the last day
    checkpoint_every: int = 252  # trading days between checkpoints; 0 for none
    # Float-valued conservation checks pass within this fraction of the
    # account's value (plus a millionth of a dollar). Exact checks are exact.
    value_tolerance: float = 1e-9
    # No purchase smaller than this many dollars, whatever the strategy.
    min_trade: float = 100.0
    # Trading days between a decision and its fill: 0 books at the close the
    # decision was taken on, 1 at the next close.
    fill_lag: int = 0
    # Stop the run when a held security or an index member has a distribution
    # the data builder flagged as suspect, instead of neutralising the day.
    refuse_flagged: bool = False
    # No new position in a security whose close is under this many dollars: a
    # cent is a large return there and the quotes are the least reliable in
    # the store. A position already held is kept and can be sold. 0 for none.
    min_open_price: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "initial_cash", _f(self.initial_cash))
        if self.fill_lag not in (0, 1) or self.min_trade < 0:
            raise ValueError("fill_lag must be 0 or 1 and min_trade must not be negative")
        if self.min_open_price < 0:
            raise ValueError("min_open_price must not be negative")
        object.__setattr__(self, "cost_rate", _f(self.cost_rate))
        object.__setattr__(self, "flows", tuple(self.flows))
        object.__setattr__(self, "recurring", tuple(self.recurring))
        if isinstance(self.decide, str) and self.decide not in FREQUENCIES:
            raise ValueError(f"decide must be one of {FREQUENCIES} or a number of trading days")
        if isinstance(self.decide, int) and self.decide < 1:
            raise ValueError("decide must be at least one trading day")
        if self.initial_cash < 0 or not 0 <= self.cost_rate < 1:
            raise ValueError("initial_cash must not be negative and cost_rate must be in [0, 1)")
        if self.snapshots not in SNAPSHOTS:
            raise ValueError(f"snapshots must be one of {SNAPSHOTS}")
        if self.checkpoint_every < 0 or self.wash_window_days < 0:
            raise ValueError("checkpoint_every and wash_window_days must not be negative")
        if self.start and self.end and self.end < self.start:
            raise ValueError("end is before start")

    def to_json(self) -> dict[str, Any]:
        return {
            "start": self.start.isoformat() if self.start else None,
            "end": self.end.isoformat() if self.end else None,
            "decide": self.decide,
            "decide_on_rebuild": self.decide_on_rebuild,
            "decide_on_flow": self.decide_on_flow,
            "initial_cash": str(self.initial_cash),
            "flows": [{"on": f.on.isoformat(), "amount": str(f.amount)} for f in self.flows],
            "recurring": [
                {
                    "amount": str(r.amount),
                    "every": r.every,
                    "first": r.first.isoformat() if r.first else None,
                    "last": r.last.isoformat() if r.last else None,
                }
                for r in self.recurring
            ],
            "cost_rate": str(self.cost_rate),
            "wash_sales": self.wash_sales,
            "wash_window_days": self.wash_window_days,
            "snapshots": self.snapshots,
            "checkpoint_every": self.checkpoint_every,
            "value_tolerance": self.value_tolerance,
            "min_trade": self.min_trade,
            "fill_lag": self.fill_lag,
            "refuse_flagged": self.refuse_flagged,
            "min_open_price": self.min_open_price,
        }

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> RunConfig:
        raw = dict(raw)

        def day(x: str | None) -> date | None:
            return date.fromisoformat(x) if x else None

        for key in ("start", "end"):
            if key in raw:
                raw[key] = day(raw[key])
        raw["flows"] = tuple(
            Flow(date.fromisoformat(f["on"]), f["amount"]) for f in raw.get("flows", ())
        )
        raw["recurring"] = tuple(
            Recurring(r["amount"], r.get("every", "month"), day(r.get("first")), day(r.get("last")))
            for r in raw.get("recurring", ())
        )
        return cls(**raw)


@dataclass(frozen=True)
class StrategySpec:
    """A strategy by name with its parameters (see ``strategies.make``)."""

    name: str = "tax_aware"
    params: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "params": dict(sorted(self.params.items()))}

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> StrategySpec:
        return cls(raw["name"], dict(raw.get("params", {})))


@dataclass(frozen=True)
class MarketSpec:
    """Where the market, index and risk model come from.

    ``synthetic``: generated from ``synth``. ``store``: a panel store folder
    written by ``panels.save`` (``path``). ``real``: the price store under a
    data root (``path``; None for the default root), with ``options`` passed
    to ``real.load``.
    """

    kind: str = "synthetic"
    synth: SynthSpec = field(default_factory=SynthSpec)
    path: str | None = None
    options: dict[str, Any] = field(default_factory=dict)
    # For ``store`` and ``real``: the version of the data, part of the run id.
    # ``run.pin`` fills it in; a run refuses data of another version.
    version: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("synthetic", "store", "real"):
            raise ValueError("market kind must be synthetic, store or real")

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind}
        if self.kind == "synthetic":
            out["synth"] = self.synth.to_json()
        else:
            out["path"] = self.path
            out["options"] = dict(sorted(self.options.items()))
            out["version"] = self.version
        return out

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> MarketSpec:
        return cls(
            kind=raw.get("kind", "synthetic"),
            synth=SynthSpec.from_json(raw.get("synth", {})),
            path=raw.get("path"),
            options=dict(raw.get("options", {})),
            version=raw.get("version"),
        )


@dataclass(frozen=True)
class RunSpec:
    market: MarketSpec = field(default_factory=MarketSpec)
    strategy: StrategySpec = field(default_factory=StrategySpec)
    tax: TaxConfig = field(default_factory=TaxConfig)
    run: RunConfig = field(default_factory=RunConfig)

    def to_json(self) -> dict[str, Any]:
        return {
            "market": self.market.to_json(),
            "strategy": self.strategy.to_json(),
            "tax": self.tax.to_json(),
            "run": self.run.to_json(),
        }

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> RunSpec:
        return cls(
            market=MarketSpec.from_json(raw.get("market", {})),
            strategy=StrategySpec.from_json(raw.get("strategy", {"name": "tax_aware"})),
            tax=TaxConfig.from_json(raw.get("tax", {})),
            run=RunConfig.from_json(raw.get("run", {})),
        )

    def canonical(self) -> str:
        """One line of JSON that is the same for equal specs."""
        return json.dumps(self.to_json(), sort_keys=True, separators=(",", ":"))

    def run_id(self) -> str:
        """A short id that names this spec. Equal specs share it."""
        return "bt-" + hashlib.sha256(self.canonical().encode()).hexdigest()[:12]
