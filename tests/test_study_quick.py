"""The quick preset end to end, and two headline numbers recomputed by hand.

The recomputation reads the runs' own files (``daily.parquet`` and each
run's manifest) and nothing from ``openharvest.study`` beyond the run ids
the figure's manifest lists, so a slip in the builders' pairing, averaging
or interval code would show here as a mismatch.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from fractions import Fraction
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from openharvest.study import design, report, results
from openharvest.study.__main__ import main

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[1]
T975 = {1: 12.706204736, 2: 4.30265273, 3: 3.182446305, 4: 2.776445105, 19: 2.093024054}


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("study") / "quick"
    site = folder.parent / "site"
    args = ["build", "--preset", "quick", "--folder", str(folder), "--workers", "2"]
    assert main([*args, "--out", str(site)]) == 0
    return folder


def _manifest(path: Path) -> dict[str, Any]:
    out: dict[str, Any] = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    return out


def _run(folder: Path, run_id: str) -> Path:
    for base in (folder / "runs", folder / "custom" / "runs"):
        if (base / run_id).exists():
            return base / run_id
    raise FileNotFoundError(run_id)


def _t_interval(x: list[float]) -> tuple[float, float, float]:
    m = statistics.fmean(x)
    half = T975[len(x) - 1] * statistics.stdev(x) / math.sqrt(len(x))
    return m, m - half, m + half


def test_every_figure_lists_its_runs_and_code(built: Path) -> None:
    for name in report.NAMES:
        m = _manifest(built / "results" / name)
        assert m["code"]["git_sha"]
        assert m["missing_runs"] == 0
        for run_id in m["runs"]:
            assert (_run(built, run_id) / "COMPLETE.json").exists()
        assert m["evidence_caveats"] == []  # synthetic markets carry none
    site = json.loads((built.parent / "site" / "site.json").read_text(encoding="utf-8"))
    assert set(site["results"]) == set(report.NAMES)
    assert site["market"] == "synthetic"


def test_h1_recomputed_from_the_run_files(built: Path) -> None:
    """tax_aware over no_harvest after liquidation, netted, by hand."""
    used = _manifest(built / "results" / "tax_alpha")["runs"]
    rows = []
    for run_id in used:
        path = _run(built, run_id)
        m = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        spec = m["spec"]
        if (
            spec["tax"]["convention"] != "netted"
            or float(Fraction(spec["tax"]["short_term"])) < 0.4
        ):
            continue
        if Fraction(spec["run"]["cost_rate"]) != Fraction(1, 2000) or spec["run"]["recurring"]:
            continue
        if spec["run"]["flows"] or spec["market"]["synth"]["delistings"] == 0:
            continue
        days = pl.read_parquet(path / "daily.parquet").height
        rows.append({
            "seed": spec["market"]["synth"]["seed"],
            "start": spec["run"]["start"],
            "strategy": spec["strategy"]["name"],
            "params": json.dumps(spec["strategy"].get("params", {}), sort_keys=True),
            "liq": m["summary"]["liquidation_value"],
            "years": (days - 1) / 252,
        })  # fmt: skip
    frame = pl.DataFrame(rows).filter(pl.col("params") == "{}")
    s = frame.filter(pl.col("strategy") == "tax_aware")
    b = frame.filter(pl.col("strategy") == "no_harvest")
    both = s.join(b, on=["seed", "start"], suffix="_b")
    assert len(both) == len(design.QUICK.seeds) * design.QUICK.starts
    both = both.with_columns(a=1e4 * (pl.col("liq") / pl.col("liq_b")).log() / pl.col("years"))
    per = both.group_by("seed").agg(pl.col("a").mean()).sort("seed")["a"].to_list()
    mean, lo, hi = _t_interval(per)
    got = json.loads((built / "results" / "tax_alpha" / "data.json").read_text(encoding="utf-8"))
    n = got["numbers"]
    assert n["H1.mean"] == pytest.approx(mean, abs=1e-9)
    assert n["H1.lo"] == pytest.approx(lo, abs=1e-6)
    assert n["H1.hi"] == pytest.approx(hi, abs=1e-6)


def test_h3_tracking_error_recomputed_from_daily_returns(built: Path) -> None:
    """Realized tracking error at the headline cap, from each run's daily returns."""
    cap = design.QUICK.caps[-1]
    used = _manifest(built / "results" / "name_cap")["runs"]
    per = []
    for run_id in used:
        path = _run(built, run_id)
        spec = json.loads((path / "manifest.json").read_text(encoding="utf-8"))["spec"]
        if spec["strategy"].get("params", {}).get("max_names") != cap:
            continue
        d = pl.read_parquet(path / "daily.parquet")
        diff = (d["ret"] - d["index_ret"]).to_list()[1:]
        per.append(
            (spec["market"]["synth"]["seed"], 1e4 * statistics.pstdev(diff) * math.sqrt(252))
        )
    per.sort()
    assert len(per) == len(design.QUICK.seeds)
    mean, lo, hi = _t_interval([v for _, v in per])
    n = json.loads((built / "results" / "name_cap" / "data.json").read_text(encoding="utf-8"))[
        "numbers"
    ]
    assert n["H3_cap"] == cap
    assert n["H3.te.mean"] == pytest.approx(mean, rel=1e-9)
    assert n["H3.te.lo"] == pytest.approx(lo, rel=1e-6)


def test_every_marker_in_the_write_up_resolves(built: Path) -> None:
    """The quick outputs carry every number and block the write-up quotes."""
    text = (ROOT / "docs" / "study.md").read_text(encoding="utf-8")
    report.render(text, report.load_all(built, design.QUICK), design.QUICK)


def test_a_second_build_reruns_nothing(built: Path) -> None:
    before = {p.name: p.stat().st_mtime_ns for p in (built / "runs").iterdir()}
    assert main(["build", "--preset", "quick", "--folder", str(built), "--workers", "2",
                 "--out", str(built.parent / "site")]) == 0  # fmt: skip
    after = {p.name: p.stat().st_mtime_ns for p in (built / "runs").iterdir()}
    assert before == after


def test_verify_rebuilds_from_the_runs_and_finds_a_forged_number(built: Path) -> None:
    """A number changed in data.json, with its hash made to match, still fails."""
    args = ["verify", "--preset", "quick", "--folder", str(built), "--workers", "2"]
    assert main(args) == 0
    out = built / "results" / "tax_alpha"
    data, manifest = (out / "data.json"), (out / "manifest.json")
    kept = data.read_bytes(), manifest.read_bytes()
    try:
        forged = json.loads(kept[0])
        forged["numbers"]["H1.mean"] = 99.9
        data.write_text(json.dumps(forged), encoding="utf-8")
        assert main(args) == 1  # the hash no longer fits
        m = json.loads(kept[1])
        m["files"]["data.json"] = hashlib.sha256(data.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(m), encoding="utf-8")
        report.load_all(built, design.QUICK)  # the hash alone is satisfied
        wrong = results.verify_results(built, design.QUICK, workers=2)
        assert any("H1.mean" in w for w in wrong)
    finally:
        data.write_bytes(kept[0])
        manifest.write_bytes(kept[1])
