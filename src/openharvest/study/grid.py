"""A study: a base run and the grids of changes to fan it over.

A grid is a mapping from a dotted path into the run spec's JSON to the values
to try there; the runs of a grid are the product of its axes, and a study is
the union of its grids (so baselines need not be crossed with every optimizer
parameter). A value that is a mapping replaces the whole node, which is how a
strategy and its parameters are varied together::

    {"name": "demo",
     "base": {...a run spec...},
     "grids": [
       {"strategy": [{"name": "tax_aware", "params": {}}, {"name": "threshold", "params": {}}],
        "run.start": ["2010-01-04", "2011-01-03"],
        "market.synth.seed": [0, 1]}]}

Equal specs are one run however many grids produce them.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from ..backtest.spec import MarketSpec, RunConfig, RunSpec, StrategySpec, TaxConfig
from ..backtest.synth import SynthSpec
from ..synthetic import business_days


def _set(tree: dict[str, Any], path: str, value: Any) -> None:
    node = tree
    keys = path.split(".")
    for key in keys[:-1]:
        nxt = node.get(key)
        if not isinstance(nxt, dict):
            raise ValueError(f"grid path {path!r} does not lead into the run spec")
        node = nxt
    if keys[-1] not in node:
        raise ValueError(f"grid path {path!r} names nothing in the run spec")
    node[keys[-1]] = value


@dataclass(frozen=True)
class StudySpec:
    name: str
    base: RunSpec = field(default_factory=RunSpec)
    grids: tuple[dict[str, list[Any]], ...] = ({},)

    def runs(self) -> list[RunSpec]:
        """Every distinct run, in a fixed order."""
        seen: dict[str, RunSpec] = {}
        for grid in self.grids:
            paths = sorted(grid)
            for values in itertools.product(*(grid[p] for p in paths)):
                raw = json.loads(json.dumps(self.base.to_json()))
                for path, value in zip(paths, values, strict=True):
                    _set(raw, path, value)
                spec = RunSpec.from_json(raw)
                seen.setdefault(spec.run_id(), spec)
        return list(seen.values())

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "base": self.base.to_json(),
            "grids": [dict(sorted(g.items())) for g in self.grids],
        }

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> StudySpec:
        return cls(
            name=raw["name"],
            base=RunSpec.from_json(raw.get("base", {})),
            grids=tuple(dict(g) for g in raw.get("grids", [{}])),
        )

    def study_id(self) -> str:
        text = json.dumps(self.to_json(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()[:12]


STRATEGIES: list[dict[str, Any]] = [
    {"name": "tax_aware", "params": {}},
    {"name": "threshold", "params": {}},
    {"name": "no_harvest", "params": {}},
    {"name": "index_tracker", "params": {}},
]


def small(*, n_index: int = 20, n_days: int = 260, seeds: int = 2) -> StudySpec:
    """A study that runs in seconds: every strategy, two start dates, both conventions."""
    start = date(2010, 1, 4)
    days = business_days(start, n_days)
    base = RunSpec(
        market=MarketSpec(synth=SynthSpec(n_index=n_index, n_days=n_days, start=start)),
        strategy=StrategySpec("tax_aware"),
        tax=TaxConfig(),
        run=RunConfig(cost_rate="0.0005"),  # type: ignore[arg-type]
    )
    return StudySpec(
        name="small",
        base=base,
        grids=(
            {
                "strategy": STRATEGIES,
                "run.start": [days[0].isoformat(), days[n_days // 3].isoformat()],
                "tax.convention": ["unlimited", "netted"],
                "market.synth.seed": list(range(seeds)),
            },
        ),
    )


def representative(
    *,
    n_index: int = 500,
    n_days: int = 3780,
    starts: int = 12,
    seeds: int = 10,
    risk_aversions: tuple[float, ...] = (30.0, 100.0, 300.0),
) -> StudySpec:
    """The grid the study budget is stated for.

    Ten synthetic markets of 15 years (the seed is an axis: one market is one
    draw, and a difference between strategies on one draw is mostly that
    draw), twelve start dates evenly through each, both tax conventions, the
    tax-aware optimizer at three risk aversions and the three reference
    strategies: 10 x 12 x 2 x 6 = 1,440 runs, half of them with the optimizer
    in the loop. A run that starts later is shorter, so the mean run covers a
    little over half the market.
    """
    start = date(2010, 1, 4)
    days = business_days(start, n_days)
    step = n_days // max(starts, 1)
    firsts = [days[k * step].isoformat() for k in range(starts)]
    base = RunSpec(
        market=MarketSpec(synth=SynthSpec(n_index=n_index, n_days=n_days, start=start)),
        strategy=StrategySpec("tax_aware"),
        tax=TaxConfig(),
        run=RunConfig(cost_rate="0.0005"),  # type: ignore[arg-type]
    )
    common: dict[str, list[Any]] = {
        "run.start": firsts,
        "tax.convention": ["netted", "unlimited"],
        "market.synth.seed": list(range(seeds)),
    }
    return StudySpec(
        name="representative",
        base=base,
        grids=(
            {
                **common,
                "strategy": [
                    {"name": "tax_aware", "params": {"risk_aversion": r}} for r in risk_aversions
                ],
            },
            {**common, "strategy": STRATEGIES[1:]},
        ),
    )


PRESETS = {"small": small, "representative": representative}
