"""Which runs a figure reads, labelled by the part of the design they belong to.

A :class:`Catalog` is built from a study folder and a preset: every run the
design names, each verified, with its parameters turned into the labels the
builders select on. A runner run is verified by the runner's own rule: its
files match ``COMPLETE.json`` and its inputs are the ones it was run on. A
custom run is checked for its files and its description only; its inputs
hash needs its market built, and ``study.custom`` compares it whenever the
``custom`` or ``build`` command runs. A builder never globs for
runs: it asks the catalog, and lists the run ids it used in its manifest.

Layout of a study folder (``folder``)::

    study.json, runs/, panels/   the study runner's runs (``design.runner_spec``)
    custom/runs/                 the custom runs (``design.custom_runs``)
    results/<name>/              each figure's data and manifest
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from fractions import Fraction
from pathlib import Path
from typing import Any

import polars as pl

from ..backtest.run import read_manifest, verify
from ..backtest.spec import RunSpec
from .design import COST, Preset, custom_runs, runner_spec
from .runner import classify, pinned_runs


class Incomplete(RuntimeError):
    """The study folder does not hold every run a figure needs."""


def strategy_label(strategy: dict[str, Any]) -> str:
    name = str(strategy["name"])
    params = strategy.get("params", {})
    if "max_names" in params:
        return f"{name}_cap{int(params['max_names'])}"
    if "risk_aversion" in params:
        return f"{name}_ra{float(params['risk_aversion']):g}"
    return name


def _g(x: Any) -> str:
    """A rate as the design writes it: Fraction("1/2000") is "0.0005"."""
    return format(float(Fraction(str(x))), "g")


def _label(spec: dict[str, Any], p: Preset) -> dict[str, Any]:
    run = spec["run"]
    synth = spec["market"]["synth"]
    calendar = p.days
    start = date.fromisoformat(run["start"])
    deposit = "none"
    if run.get("recurring"):
        deposit = "quarterly"
    elif run.get("flows"):
        deposit = "lump"
    return {
        "seed": int(synth["seed"]),
        "start": start,
        "start_day": calendar.index(start),
        "convention": spec["tax"]["convention"],
        "cost": _g(run["cost_rate"]),
        "short_rate": _g(spec["tax"]["short_term"]),
        "exits": float(synth["delistings"]) > 0 or float(synth["worthless"]) > 0,
        "deposit": deposit,
        "strategy": strategy_label(spec["strategy"]),
    }


SUMMARY = (
    "days",
    "growth",
    "index_growth",
    "value",
    "value_after_tax_due",
    "liquidation_value",
    "liquidation_tax",
    "taxes_paid",
    "tax_due",
    "flows_in",
    "tracking_error_realized",
    "forecast_te_rms",
    "forecast_te_mean",
    "turnover_annual",
    "costs",
    "gains_recognized",
    "losses_recognized",
    "disallowed",
    "carry_left",
    "carry_left_after_liquidation",
    "names",
    "open_lots",
)


@dataclass
class Catalog:
    folder: Path
    preset: Preset
    runs: pl.DataFrame  # one row per run: id, part, labels, summary numbers
    manifests: dict[str, dict[str, Any]] = field(repr=False, default_factory=dict)
    missing: dict[str, str] = field(default_factory=dict)  # run id -> why not usable

    @classmethod
    def load(cls, folder: Path, preset: Preset, *, allow_partial: bool = False) -> Catalog:
        rows: list[dict[str, Any]] = []
        manifests: dict[str, dict[str, Any]] = {}
        missing: dict[str, str] = {}
        specs = pinned_runs(runner_spec(preset))
        if (folder / "study.json").exists():
            states = classify(folder, specs)
        else:
            states = {s.run_id(): ("pending", "no study folder") for s in specs}
        for spec in specs:
            run_id = spec.run_id()
            state, why = states[run_id]
            if state != "finished":
                missing[run_id] = f"{state}: {why}"
                continue
            m = read_manifest(folder / "runs" / run_id)
            manifests[run_id] = m
            rows.append(_row(run_id, "runner", m["spec"], m, preset))
        for run in custom_runs(preset):
            run_id = run.run_id()
            path = folder / "custom" / "runs" / run_id
            bad = verify(path) if path.exists() else "not run"
            if bad is not None:
                missing[run_id] = bad
                continue
            m = read_manifest(path)
            if m.get("custom") != run.to_json():
                missing[run_id] = "its manifest describes another run"
                continue
            manifests[run_id] = m
            row = _row(run_id, run.kind, run.spec, m, preset)
            row["risk"] = run.extra.get("risk")
            row["handover"] = m.get("handover")
            rows.append(row)
        if missing and not allow_partial:
            raise Incomplete(
                f"{folder}: {len(missing)} of {len(missing) + len(rows)} runs are not finished; "
                "run the study (python -m openharvest.study build) or pass --allow-partial"
            )
        frame = pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()
        return cls(folder, preset, frame, manifests, missing)

    def path(self, run_id: str) -> Path:
        kind = self.runs.filter(pl.col("run_id") == run_id)["kind"].item()
        base = self.folder if kind == "runner" else self.folder / "custom"
        return base / "runs" / run_id

    def table(self, run_id: str, name: str) -> pl.DataFrame:
        return pl.read_parquet(self.path(run_id) / f"{name}.parquet")

    def select(self, **labels: Any) -> pl.DataFrame:
        """Runs whose labels equal the values given (a list or tuple: any of them)."""
        out = self.runs
        for key, value in labels.items():
            if isinstance(value, (list, tuple, set)):
                out = out.filter(pl.col(key).is_in(list(value)))
            elif value is None:
                out = out.filter(pl.col(key).is_null())
            else:
                out = out.filter(pl.col(key) == value)
        return out

    def core(self, **labels: Any) -> pl.DataFrame:
        """Runner runs with the base settings unless ``labels`` say otherwise."""
        base: dict[str, Any] = {
            "kind": "runner",
            "cost": COST,
            "short_rate": "0.408",
            "exits": True,
            "deposit": "none",
        }
        base.update(labels)
        return self.select(**base)

    def caveats(self, run_ids: list[str]) -> list[str]:
        """Every distinct ``evidence_caveat`` among the runs: empty on synthetic markets."""
        found = {self.manifests[r].get("evidence_caveat") for r in run_ids}
        return sorted(c for c in found if c)


def _row(
    run_id: str, kind: str, spec: dict[str, Any], m: dict[str, Any], p: Preset
) -> dict[str, Any]:
    row: dict[str, Any] = {"run_id": run_id, "kind": kind, **_label(spec, p)}
    s = m["summary"]
    for key in SUMMARY:
        row[key] = s.get(key)
    row["initial_cash"] = float(spec["run"]["initial_cash"])
    row["years"] = (int(s["days"]) - 1) / 252.0
    row["git_sha"] = m["code"].get("git_sha")
    row["dirty"] = bool(m["code"].get("dirty"))
    row["seconds"] = m["seconds"]["total"]
    row["evidence_caveat"] = m.get("evidence_caveat")
    row["risk"] = None
    row["handover"] = None
    return row


def spec_of(manifest: dict[str, Any]) -> RunSpec:
    return RunSpec.from_json(manifest["spec"])


def dump(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, default=str)
