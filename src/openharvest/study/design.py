"""The M8 study design: every grid, fixed before any of it was run.

``docs/study.md`` ("Design") states the same choices in words and gives the
reasons. Two presets share one structure:

- ``full``: the study the write-up and the site report.
- ``quick``: the same grids on small markets, for CI and for checking the
  pipeline end to end in a few minutes. Its numbers mean nothing.

Runs the study runner can express are one :class:`StudySpec` (``runner_spec``).
Two parts need what a run spec cannot say, a legacy portfolio held before
the account is handed over (result 4) and a fitted risk model in the loop
(result 5): those are :class:`CustomRun` lists, run by ``study.custom`` on
the engine directly with the same tables and the same kind of manifest.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any

from ..backtest.spec import MarketSpec, RunConfig, RunSpec, StrategySpec, TaxConfig
from ..backtest.synth import SynthSpec
from ..synthetic import business_days
from .grid import StudySpec

FIRST_DAY = date(2010, 1, 4)
COST = "0.0005"  # 5 bp a side, the base case
COSTS = ("0", "0.002")  # the sensitivity: none and 20 bp a side
DEPOSIT = "25000"  # a quarter, on 1,000,000 of initial cash: 10% a year
LUMP = "1000000"  # one deposit equal to the initial cash, in year 5
EQUAL_RATE = "0.238"  # short-term rate set to the long-term rate (decomposition)

TAX_AWARE: dict[str, Any] = {"name": "tax_aware", "params": {}}  # risk aversion 100
THRESHOLD: dict[str, Any] = {"name": "threshold", "params": {}}
NO_HARVEST: dict[str, Any] = {"name": "no_harvest", "params": {}}
TRACKER: dict[str, Any] = {"name": "index_tracker", "params": {}}
FOUR = (TAX_AWARE, THRESHOLD, NO_HARVEST, TRACKER)
HARVESTERS = (TAX_AWARE, THRESHOLD, NO_HARVEST)  # with the baseline they are measured against


@dataclass(frozen=True)
class Preset:
    """Sizes of one version of the study. Days are trading days."""

    name: str
    n_index: int
    market_days: int
    horizon: int  # length of every run except where a result says otherwise
    starts: int  # start dates per market, every ``step`` days from the first
    step: int
    seeds: tuple[int, ...]
    caps: tuple[int, ...]  # name caps for result 3; the uncapped run is the core run
    lump_day: int  # day of the one large deposit (result 2)
    # Result 4: a legacy portfolio bought on day 0, held, then handed over.
    legacy_names: int
    hold_days: int
    after_days: int
    aversions: tuple[float, ...]
    cost_aversions: tuple[float, ...]  # the onboarding points rerun at 20 bp
    # Result 5: the optimizer run on each fitted risk model.
    risk_seeds: tuple[int, ...]
    risk_start: int
    risk_days: int
    eval_every: int  # result 5: forecasts scored every this many days of each run
    eval_ahead: int  # over the next this many days
    cap_cost: int  # the cap rerun at 20 bp in the cost sensitivity

    @property
    def days(self) -> list[date]:
        return business_days(FIRST_DAY, self.market_days)

    def synth(self, seed: int, **changes: Any) -> SynthSpec:
        return SynthSpec(
            n_index=self.n_index, n_days=self.market_days, seed=seed, start=FIRST_DAY, **changes
        )


FULL = Preset(
    name="full",
    n_index=500,
    market_days=13 * 252,
    horizon=10 * 252,
    starts=8,
    step=63,
    seeds=tuple(range(20)),
    caps=(30, 60, 120, 250),
    lump_day=5 * 252,
    legacy_names=20,
    hold_days=3 * 252,
    after_days=3 * 252,
    aversions=(1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0),
    cost_aversions=(10.0, 100.0, 1000.0),
    risk_seeds=(0, 1, 2, 3, 4),
    risk_start=2 * 252,
    risk_days=2 * 252,
    eval_every=252,
    eval_ahead=63,
    cap_cost=60,
)

QUICK = Preset(
    name="quick",
    n_index=40,
    market_days=600,
    horizon=504,
    starts=2,
    step=63,
    seeds=(0, 1),
    caps=(10, 20),
    lump_day=252,
    legacy_names=6,
    hold_days=126,
    after_days=126,
    aversions=(10.0, 100.0, 1000.0),
    cost_aversions=(100.0,),
    risk_seeds=(0,),
    risk_start=200,
    risk_days=63,
    eval_every=63,
    eval_ahead=21,
    cap_cost=10,
)

PRESETS = {"full": FULL, "quick": QUICK}


def run_node(
    p: Preset,
    first: int,
    *,
    cost: str = COST,
    recurring: list[dict[str, Any]] | None = None,
    flows: list[dict[str, Any]] | None = None,
    days: int | None = None,
) -> dict[str, Any]:
    """The ``run`` part of a run spec, for a run that starts on day ``first``."""
    calendar = p.days
    last = first + (p.horizon if days is None else days) - 1
    if last >= p.market_days:
        raise ValueError("a run does not fit in its market")
    cfg = RunConfig(start=calendar[first], end=calendar[last], cost_rate=cost)  # type: ignore[arg-type]
    node = cfg.to_json()
    node["recurring"] = recurring or []
    node["flows"] = flows or []
    return node


def base_spec(p: Preset) -> RunSpec:
    return RunSpec(
        market=MarketSpec(synth=p.synth(0)),
        strategy=StrategySpec("tax_aware"),
        tax=TaxConfig(),
        run=RunConfig(cost_rate=COST),  # type: ignore[arg-type]
    )


def start_days(p: Preset) -> list[int]:
    return [k * p.step for k in range(p.starts)]


def runner_spec(p: Preset) -> StudySpec:
    """Every run of results 1, 2, 3 and 6 and the decomposition, as one study."""
    calendar = p.days
    seeds = list(p.seeds)
    first = run_node(p, 0)
    netted = ["netted"]
    capped = [{"name": "tax_aware", "params": {"max_names": c}} for c in p.caps]
    grids: list[dict[str, list[Any]]] = [
        # Result 1 (and the decay of result 2): every strategy, start dates,
        # both conventions.
        {
            "run": [run_node(p, d) for d in start_days(p)],
            "tax.convention": ["netted", "unlimited"],
            "market.synth.seed": seeds,
            "strategy": list(FOUR),
        },
        # Result 2: deposits, quarterly or one lump in year five.
        {
            "run": [
                run_node(
                    p,
                    0,
                    recurring=[
                        {
                            "amount": DEPOSIT,
                            "every": "quarter",
                            "first": calendar[1].isoformat(),
                            "last": None,
                        }
                    ],
                ),
                run_node(p, 0, flows=[{"on": calendar[p.lump_day].isoformat(), "amount": LUMP}]),
            ],
            "tax.convention": netted,
            "market.synth.seed": seeds,
            "strategy": list(HARVESTERS),
        },
        # Result 3: the cap on the number of names.
        {"run": [first], "tax.convention": netted, "market.synth.seed": seeds, "strategy": capped},
        # Result 6: costs, for every strategy, and one cap at the high cost.
        {
            "run": [run_node(p, 0, cost=c) for c in COSTS],
            "tax.convention": netted,
            "market.synth.seed": seeds,
            "strategy": list(FOUR),
        },
        {
            "run": [run_node(p, 0, cost=COSTS[1])],
            "tax.convention": netted,
            "market.synth.seed": seeds,
            "strategy": [{"name": "tax_aware", "params": {"max_names": p.cap_cost}}],
        },
        # Result 6: the same markets' recipe with no delistings and no
        # worthless exits (the placeholder for survivorship on real data).
        {
            "run": [first],
            "tax.convention": netted,
            "market.synth.seed": seeds,
            "market.synth.delistings": [0.0],
            "market.synth.worthless": [0.0],
            "strategy": list(FOUR),
        },
        # The decomposition: the short-term rate set to the long-term rate.
        {
            "run": [first],
            "tax.convention": ["netted", "unlimited"],
            "tax.short_term": [EQUAL_RATE],
            "market.synth.seed": seeds,
            "strategy": list(HARVESTERS),
        },
    ]
    return StudySpec(name=f"m8-{p.name}", base=base_spec(p), grids=tuple(grids))


# --------------------------------------------------------------- custom runs


@dataclass(frozen=True)
class CustomRun:
    """A run the study runner cannot express, described as plain values.

    ``kind``: ``onboard`` (a legacy portfolio bought on day 0 and held until
    ``hold_days``, then the strategy named) or ``risk`` (the tax-aware
    optimizer on the fitted risk model ``risk``). ``spec`` is the run spec the
    engine is given; ``extra`` is what the run spec has no field for.
    """

    kind: str
    spec: dict[str, Any]
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {"kind": self.kind, "spec": self.spec, "extra": dict(sorted(self.extra.items()))}

    def run_id(self) -> str:
        text = json.dumps(self.to_json(), sort_keys=True, separators=(",", ":"))
        prefix = "ob-" if self.kind == "onboard" else "rk-"
        return prefix + hashlib.sha256(text.encode()).hexdigest()[:12]

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> CustomRun:
        return cls(raw["kind"], raw["spec"], dict(raw.get("extra", {})))


def _spec_json(
    p: Preset, seed: int, strategy: dict[str, Any], run: dict[str, Any]
) -> dict[str, Any]:
    spec = base_spec(p).to_json()
    spec["market"]["synth"] = p.synth(seed).to_json()
    spec["strategy"] = strategy
    spec["run"] = run
    return spec


def onboarding_runs(p: Preset) -> list[CustomRun]:
    """Result 4: hand a concentrated legacy portfolio to each strategy setting."""
    out: list[CustomRun] = []
    days = p.hold_days + p.after_days
    settings: list[tuple[str, dict[str, Any]]] = [
        (COST, {"name": "tax_aware", "params": {"risk_aversion": a}}) for a in p.aversions
    ]
    settings += [(COST, TRACKER), (COST, {"name": "hold", "params": {}})]
    settings += [
        (COSTS[1], {"name": "tax_aware", "params": {"risk_aversion": a}}) for a in p.cost_aversions
    ]
    settings += [(COSTS[1], TRACKER)]
    for seed in p.seeds:
        for cost, strategy in settings:
            spec = _spec_json(p, seed, strategy, run_node(p, 0, cost=cost, days=days))
            extra = {"legacy_names": p.legacy_names, "hold_days": p.hold_days}
            out.append(CustomRun("onboard", spec, extra))
    return out


RISK_MODELS = ("truth", "fundamental", "pca", "ledoit_wolf")


def risk_runs(p: Preset) -> list[CustomRun]:
    """Result 5: the optimizer with each risk model in the loop."""
    out: list[CustomRun] = []
    for seed in p.risk_seeds:
        for model in RISK_MODELS:
            spec = _spec_json(p, seed, TAX_AWARE, run_node(p, p.risk_start, days=p.risk_days))
            out.append(CustomRun("risk", spec, {"risk": model}))
    return out


def custom_runs(p: Preset) -> list[CustomRun]:
    return onboarding_runs(p) + risk_runs(p)


def describe(p: Preset) -> dict[str, Any]:
    """The preset and the count of runs in each part, for manifests."""
    spec = runner_spec(p)
    return {
        "preset": asdict(p),
        "runner_runs": len(spec.runs()),
        "onboarding_runs": len(onboarding_runs(p)),
        "risk_runs": len(risk_runs(p)),
        "study_id": spec.study_id(),
    }
