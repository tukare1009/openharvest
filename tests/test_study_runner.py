"""The study runner: grids, resuming, failures, damaged runs, collection, dead workers."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from openharvest.backtest import proc, synth
from openharvest.backtest.run import CHECKPOINT, execute, load_tables, verify
from openharvest.backtest.spec import MarketSpec, RunConfig, RunSpec, StrategySpec
from openharvest.backtest.tables import REPRODUCIBLE, RUN_TABLES
from openharvest.study import __main__ as cli
from openharvest.study.grid import StudySpec, representative, small
from openharvest.study.runner import (
    FAULT_ENV,
    LOCK,
    StudyError,
    attempts,
    collect,
    run_study,
    status,
    study_lock,
)

GOLDEN = Path(__file__).with_name("study_golden.json")
QUIET: Any = lambda line: None  # noqa: E731


def study(
    name: str = "test",
    *,
    strategies: tuple[Any, ...] = ("threshold", "no_harvest"),
    n_days: int = 120,
) -> StudySpec:
    base = RunSpec(
        market=MarketSpec(synth=synth.SynthSpec(n_index=8, n_days=n_days)),
        run=RunConfig(cost_rate=Fraction(5, 10000), checkpoint_every=40),
    )
    named = [s if isinstance(s, dict) else {"name": s, "params": {}} for s in strategies]
    return StudySpec(name, base, ({"strategy": named, "market.synth.seed": [0, 1]},))


def starts(folder: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    for record in attempts(folder):
        if record["event"] == "start":
            out[record["run_id"]] = out.get(record["run_id"], 0) + 1
    return out


def test_a_grid_is_the_product_of_its_axes_and_a_study_the_union_of_its_grids() -> None:
    spec = study()
    runs = spec.runs()
    assert len(runs) == 4 and len({r.run_id() for r in runs}) == 4
    assert {(r.strategy.name, r.market.synth.seed) for r in runs} == {
        ("threshold", 0),
        ("threshold", 1),
        ("no_harvest", 0),
        ("no_harvest", 1),
    }
    # The same run reached through two grids is one run.
    doubled = StudySpec("t", spec.base, (*spec.grids, *spec.grids))
    assert [r.run_id() for r in doubled.runs()] == [r.run_id() for r in runs]
    assert StudySpec.from_json(json.loads(json.dumps(spec.to_json()))).study_id() == spec.study_id()
    with pytest.raises(ValueError, match="names nothing"):
        StudySpec("t", spec.base, ({"run.no_such_field": [1]},)).runs()
    with pytest.raises(ValueError, match="does not lead"):
        StudySpec("t", spec.base, ({"run.start.year": [1]},)).runs()


def test_the_representative_grid_is_the_size_the_budget_is_stated_for() -> None:
    runs = representative().runs()
    assert len(runs) == 1440
    assert sum(r.strategy.name == "tax_aware" for r in runs) == 720
    assert len({r.run.start for r in runs}) == 12
    assert len({r.market.synth.seed for r in runs}) == 10
    # One floor on trade size for every strategy, set by the run and not by the strategy.
    assert {r.run.min_trade for r in runs} == {100.0}
    assert all("min_trade" not in r.strategy.params for r in runs)
    assert len(small().runs()) == 32


def test_a_study_resumes_without_redoing_finished_runs(tmp_path: Path) -> None:
    spec = study()
    first = run_study(spec, tmp_path, workers=0, limit=2, log=QUIET)
    assert first["runs"] == {
        "total": 4,
        "finished": 2,
        "corrupt": 0,
        "stale": 0,
        "failed": 0,
        "partial": 0,
        "pending": 2,
        "kept": 0,
        "ran": 2,
        "resumed": 0,
        "failed_now": 0,
        "redone_corrupt": 0,
        "redone_stale": 0,
        "checkpoints_discarded": 0,
        "worker_deaths": 0,
        "stale_lock_cleared": False,
    }
    assert first["complete"] is False
    assert status(tmp_path)["counts"] == {
        "finished": 2,
        "corrupt": 0,
        "stale": 0,
        "failed": 0,
        "partial": 0,
        "pending": 2,
    }
    # What was collected says it is not the whole study, and which runs are missing.
    left_out = json.loads((tmp_path / "tables" / "INCOMPLETE.json").read_text(encoding="utf-8"))
    assert left_out["finished"] == 2 and len(left_out["left_out"]) == 2
    stamps = {p: p.stat().st_mtime_ns for p in (tmp_path / "runs").glob("*/*.parquet")}
    assert len(stamps) == 2 * len(RUN_TABLES)

    second = run_study(spec, tmp_path, workers=0, log=QUIET)
    assert (second["runs"]["kept"], second["runs"]["ran"], second["runs"]["finished"]) == (2, 2, 4)
    third = run_study(spec, tmp_path, workers=0, log=QUIET)
    assert (third["runs"]["kept"], third["runs"]["ran"]) == (4, 0)
    # Each run was started exactly once across the three invocations, and the
    # files of the first two were never written again.
    assert sorted(starts(tmp_path).values()) == [1, 1, 1, 1]
    for path, stamp in stamps.items():
        assert path.stat().st_mtime_ns == stamp
    assert third["complete"] is True and not (tmp_path / "tables" / "INCOMPLETE.json").exists()
    assert not (tmp_path / "study.lock").exists()
    assert json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))["study"] == "test"


def test_a_run_that_fails_is_recorded_and_the_study_goes_on(tmp_path: Path) -> None:
    broken = {"name": "threshold", "params": {"no_such_parameter": 1}}
    spec = study(strategies=("no_harvest", broken))
    manifest = run_study(spec, tmp_path, workers=0, log=QUIET)

    assert manifest["runs"]["failed"] == 2 and manifest["runs"]["finished"] == 2
    assert manifest["complete"] is False
    assert all("no_such_parameter" in f["error"] for f in manifest["failures"])
    report = status(tmp_path)
    assert report["counts"]["failed"] == 2 and report["counts"]["finished"] == 2
    assert "no_such_parameter" in report["failed"][0]["error"]
    # The tables hold the runs that finished.
    runs = pl.read_parquet(tmp_path / "tables" / "runs.parquet")
    assert runs["strategy"].to_list() == ["no_harvest", "no_harvest"]
    assert cli.main(["run", str(tmp_path), "--workers", "0"]) == 1
    assert cli.main(["status", str(tmp_path)]) == 0


@pytest.mark.slow
def test_a_damaged_run_is_found_and_done_again(tmp_path: Path) -> None:
    spec = study()
    run_study(spec, tmp_path, workers=0, log=QUIET)
    victim, half = spec.runs()[0].run_id(), spec.runs()[1].run_id()
    # One finished run has a table cut short after the fact...
    path = tmp_path / "runs" / victim / "daily.parquet"
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    # ...and another is as a crash between writing tables and finishing would
    # leave it: tables in the partial folder, no completion record.
    final = tmp_path / "runs" / half
    (final / "COMPLETE.json").unlink()
    os.replace(final, tmp_path / "runs" / f"{half}.partial")
    assert status(tmp_path)["counts"] == {
        "finished": 2,
        "corrupt": 1,
        "stale": 0,
        "failed": 0,
        "partial": 1,
        "pending": 0,
    }
    # Without hashing the files the damage is not seen, and the report says
    # that it did not look.
    quick = status(tmp_path, check=False)
    assert quick["counts"]["corrupt"] == 0 and quick["files_checked"] is False

    manifest = run_study(spec, tmp_path, workers=0, log=QUIET)
    assert manifest["runs"]["redone_corrupt"] == 1
    assert (manifest["runs"]["kept"], manifest["runs"]["ran"]) == (2, 2)
    assert starts(tmp_path)[victim] == 2 and starts(tmp_path)[half] == 2
    assert all(verify(tmp_path / "runs" / r.run_id()) is None for r in spec.runs())
    assert status(tmp_path)["counts"]["finished"] == 4


def test_collected_tables_follow_the_contracts(tmp_path: Path) -> None:
    spec = study()
    manifest = run_study(spec, tmp_path, workers=0, log=QUIET)
    ids = sorted(r.run_id() for r in spec.runs())
    for table in RUN_TABLES:
        frame = table.validate(pl.read_parquet(tmp_path / "tables" / f"{table.name}.parquet"))
        assert frame["run_id"].unique(maintain_order=True).to_list() == ids
        assert manifest["collected"][table.name] == len(frame)
    assert manifest["collected"]["daily"] == 4 * 120
    runs = pl.read_parquet(tmp_path / "tables" / "runs.parquet")
    assert runs["run_id"].to_list() == ids
    for column in (
        "strategy",
        "market.synth.seed",
        "tax.convention",
        "run.decide",
        "value",
        "liquidation_value",
        "value_after_tax_due",
        "status_ok",
        "n_decisions",
        "seconds",
        "peak_rss_mb",
        "inputs_hash",
        "git_sha",
    ):
        assert column in runs.columns, column
    # Collecting again from the runs gives the same tables.
    before = pl.read_parquet(tmp_path / "tables" / "daily.parquet")
    assert collect(tmp_path) == manifest["collected"]
    assert pl.read_parquet(tmp_path / "tables" / "daily.parquet").equals(before)


def test_a_folder_holds_one_study(tmp_path: Path) -> None:
    run_study(study(), tmp_path, workers=0, limit=1, log=QUIET)
    with pytest.raises(StudyError, match="holds another study"):
        run_study(study(strategies=("no_harvest",)), tmp_path, workers=0, log=QUIET)
    with pytest.raises(StudyError, match="holds no study"):
        status(tmp_path / "elsewhere")
    assert cli.main(["status", str(tmp_path / "elsewhere")]) == 2


@pytest.mark.slow
def test_the_command_line_starts_resumes_and_reports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(json.dumps(study().to_json()), encoding="utf-8")
    folder = str(tmp_path / "s")
    assert (
        cli.main(["run", folder, "--spec", str(spec_file), "--workers", "0", "--limit", "3"]) == 0
    )
    assert cli.main(["run", folder, "--workers", "0"]) == 0  # resumes from the folder's own spec
    capsys.readouterr()
    assert cli.main(["status", folder, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["counts"]["finished"] == 4
    assert cli.main(["collect", folder]) == 0
    assert json.loads(capsys.readouterr().out)["runs"] == 4
    assert cli.main(["spec", "--preset", "small"]) == 0
    assert len(StudySpec.from_json(json.loads(capsys.readouterr().out)).runs()) == 32


def test_a_small_study_matches_its_golden_file(tmp_path: Path) -> None:
    # A regression snapshot, not a statement of what is right: the numbers
    # were produced by this code and are compared with what it produces now,
    # so a change in behaviour cannot pass unnoticed. What is right is the
    # business of the worked examples and the differential tests.
    #
    # Eight runs over 19 months, so that they hold a tax settlement (April of
    # the second year), long-term lots and realizations, and the optimizer.
    # Counts must match exactly and dollar figures to 1e-6 of their size for
    # the rule-based strategies; the optimizer's go through a numerical
    # solver and are held to 1% (and its counts to 5%).
    # To rewrite after an intended change: OPENHARVEST_UPDATE_GOLDEN=1 uv run pytest -k golden
    spec = study(
        "golden", strategies=("threshold", "no_harvest", "index_tracker", "tax_aware"), n_days=400
    )
    manifest = run_study(spec, tmp_path, workers=0, log=QUIET)
    runs = pl.read_parquet(tmp_path / "tables" / "runs.parquet")
    counts = [
        "days",
        "trades",
        "realizations",
        "open_lots",
        "names",
        "status_ok",
        "n_decisions",
        "n_actions_applied",
        "n_actions_not_held",
    ]
    labels = ["strategy", "market.synth.seed", "tax.convention", "run.min_trade"]
    close = [
        "value",
        "cash",
        "value_after_tax_due",
        "liquidation_value",
        "liquidation_tax",
        "tax_due",
        "taxes_paid",
        "carry_left",
        "growth",
        "index_growth",
        "costs",
        "gains_recognized",
        "losses_recognized",
        "disallowed",
        "dividends",
        "forecast_te_rms",
        "tracking_error_realized",
    ]
    got = {
        "rows": manifest["collected"],
        "runs": {r["run_id"]: {k: r[k] for k in labels + counts + close} for r in runs.to_dicts()},
    }
    if os.environ.get("OPENHARVEST_UPDATE_GOLDEN"):
        GOLDEN.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    want = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert got["runs"].keys() == want["runs"].keys()
    solver_free = True
    for run_id, row in want["runs"].items():
        mine = got["runs"][run_id]
        solved = row["strategy"] == "tax_aware"
        solver_free = solver_free and not solved
        for key in labels:
            assert mine[key] == row[key], (run_id, key)
        for key in counts:
            slack = 0.05 * row[key] if solved else 0
            assert abs(mine[key] - row[key]) <= slack, (run_id, key)
        for key in close:
            rel, floor = (1e-2, 25.0) if solved else (1e-6, 1e-6)
            if key in ("growth", "index_growth", "forecast_te_rms", "tracking_error_realized"):
                floor = 1e-4 if solved else 1e-9
            assert mine[key] == pytest.approx(row[key], rel=rel, abs=floor), (run_id, key)
    assert not solver_free
    for name in ("daily", "tax_year", "run"):  # tables whose size no solver decides
        assert got["rows"][name] == want["rows"][name], name
    # The snapshot holds what it is said to hold.
    years = pl.read_parquet(tmp_path / "tables" / "tax_year.parquet")
    assert years.filter(pl.col("settled").is_not_null())["tax"].abs().min() > 0
    reals = pl.read_parquet(tmp_path / "tables" / "realization.parquet")
    assert reals["long_term"].any() and not reals["long_term"].all()
    lots = pl.read_parquet(tmp_path / "tables" / "lot_snapshot.parquet")
    last = lots.filter(pl.col("date") == lots["date"].max())
    assert (last["date"] - last["holding_start"]).dt.total_days().max() > 366
    assert {r["tax.convention"] for r in want["runs"].values()} == {"netted"}
    assert any(r["carry_left"] > 0 for r in want["runs"].values())


# ------------------------------------------------------------- worker processes


@pytest.mark.slow
def test_a_killed_worker_costs_only_its_own_run_and_that_run_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = study()
    runs = spec.runs()
    victim = runs[0]
    marker = tmp_path / "killed"
    # The worker running the victim exits hard on day 90 of 120, after the
    # checkpoints at days 40 and 80. Nothing gets to clean up.
    monkeypatch.setenv(FAULT_ENV, f"{victim.run_id()}:90:{marker}")
    folder = tmp_path / "study"
    manifest = run_study(spec, folder, workers=2, log=QUIET)

    assert marker.exists()
    assert manifest["runs"]["worker_deaths"] == 1
    assert manifest["runs"]["failed"] == 0 and manifest["runs"]["finished"] == 4
    assert manifest["runs"]["checkpoints_discarded"] == 0
    assert (manifest["runs"]["ran"], manifest["runs"]["resumed"]) == (3, 1)
    log = [r for r in attempts(folder) if r.get("run_id") == victim.run_id()]
    assert [r["event"] for r in log] == ["start", "died", "start", "done"]
    assert "exit code 77" in log[1]["error"]
    assert log[3]["state"] == "resumed"
    # No other run was started twice.
    assert starts(folder) == {**{r.run_id(): 1 for r in runs}, victim.run_id(): 2}
    # The resumed run picked up at the day-80 checkpoint and equals a run
    # that was never interrupted.
    monkeypatch.delenv(FAULT_ENV)
    resumed = json.loads(
        (folder / "runs" / victim.run_id() / "manifest.json").read_text(encoding="utf-8")
    )
    days = synth.make(victim.market.synth).panel.dates
    assert resumed["resumed_at"] == [days[80].isoformat()]
    clean = execute(victim, tmp_path / "clean")
    mine, theirs = load_tables(folder / "runs" / victim.run_id()), load_tables(clean.folder)
    for name in REPRODUCIBLE:
        assert mine[name].equals(theirs[name]), name
    assert not (folder / "runs" / victim.run_id() / CHECKPOINT).exists()
    # Two workers, and a replacement unless the survivor was free to take the run.
    assert len(manifest["startup_seconds"]) in (2, 3)

    # Starting the study again does nothing.
    again = run_study(spec, folder, workers=2, log=QUIET)
    assert (again["runs"]["kept"], again["runs"]["ran"], again["runs"]["resumed"]) == (4, 0, 0)
    assert starts(folder) == {**{r.run_id(): 1 for r in runs}, victim.run_id(): 2}


@pytest.mark.slow
def test_a_run_that_keeps_killing_its_worker_is_given_up_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = study()
    victim = spec.runs()[0].run_id()
    monkeypatch.setenv(FAULT_ENV, f"{victim}:10:always")
    manifest = run_study(spec, tmp_path, workers=2, max_attempts=2, log=QUIET)
    assert manifest["runs"]["failed"] == 1 and manifest["runs"]["finished"] == 3
    assert manifest["runs"]["worker_deaths"] == 2
    assert manifest["failures"] == [{"run_id": victim, "error": "its worker died (exit code 77)"}]
    assert status(tmp_path)["counts"]["failed"] == 1


@pytest.mark.slow
def test_a_run_over_its_time_limit_is_stopped(tmp_path: Path) -> None:
    spec = StudySpec(
        "slow",
        RunSpec(
            market=MarketSpec(synth=synth.SynthSpec(n_index=100, n_days=3780)),
            strategy=StrategySpec("tax_aware"),
        ),
    )
    manifest = run_study(spec, tmp_path, workers=1, max_attempts=1, run_timeout=3.0, log=QUIET)
    assert manifest["runs"]["failed"] == 1
    assert "timed out" in manifest["failures"][0]["error"]


# ------------------------------------------------------- what is finished, and locks


def restamp(run: Path, change: Any) -> None:
    """Edit a finished run's manifest and make its completion record agree."""
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    change(manifest)
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    done = json.loads((run / "COMPLETE.json").read_text(encoding="utf-8"))
    done["files"]["manifest.json"] = hashlib.sha256(
        (run / "manifest.json").read_bytes()
    ).hexdigest()
    (run / "COMPLETE.json").write_text(json.dumps(done), encoding="utf-8")


def test_status_and_collect_agree_on_what_is_finished(tmp_path: Path) -> None:
    spec = study()
    run_study(spec, tmp_path, workers=0, log=QUIET)
    ids = sorted(r.run_id() for r in spec.runs())
    damaged, old = ids[0], ids[1]
    # One run's table has a byte changed; another was run on other inputs
    # (its files are intact and say so themselves).
    path = tmp_path / "runs" / damaged / "daily.parquet"
    raw = bytearray(path.read_bytes())
    raw[len(raw) // 2] ^= 1
    path.write_bytes(bytes(raw))
    restamp(tmp_path / "runs" / old, lambda m: m["inputs"].update(hash="0" * 64))

    report = status(tmp_path)
    assert report["counts"] == {
        "finished": 2, "corrupt": 1, "stale": 1, "failed": 0, "partial": 0, "pending": 0
    }  # fmt: skip
    assert {(u["run_id"], u["state"]) for u in report["unusable"]} == {
        (damaged, "corrupt"),
        (old, "stale"),
    }
    # Collecting refuses a set that is not whole, and says what is wrong with it.
    with pytest.raises(StudyError, match="2 of 4 runs are not finished .1 corrupt, 1 stale."):
        collect(tmp_path)
    assert cli.main(["collect", str(tmp_path)]) == 2
    # Asked to, it collects exactly the runs status calls finished and marks the set.
    counts = collect(tmp_path, allow_partial=True)
    assert counts["runs"] == 2 and counts["daily"] == 2 * 120
    runs = pl.read_parquet(tmp_path / "tables" / "runs.parquet")
    assert runs["run_id"].to_list() == sorted(report["states"]["finished"])
    left = json.loads((tmp_path / "tables" / "INCOMPLETE.json").read_text(encoding="utf-8"))
    assert left["left_out"][damaged]["state"] == "corrupt"
    assert left["left_out"][old] == {
        "state": "stale",
        "why": "its inputs are not the ones it was run on",
    }

    manifest = run_study(spec, tmp_path, workers=0, log=QUIET)
    assert (manifest["runs"]["redone_corrupt"], manifest["runs"]["redone_stale"]) == (1, 1)
    assert manifest["complete"] and manifest["runs"]["kept"] == 2
    assert collect(tmp_path)["runs"] == 4
    assert not (tmp_path / "tables" / "INCOMPLETE.json").exists()
    events = [r["event"] for r in attempts(tmp_path) if r.get("run_id") == old]
    assert events == ["start", "done", "stale", "start", "done"]


def test_a_run_table_holding_another_runs_rows_is_not_collected(tmp_path: Path) -> None:
    spec = study()
    run_study(spec, tmp_path, workers=0, log=QUIET)
    a, b = (tmp_path / "runs" / r.run_id() for r in spec.runs()[:2])
    # A whole, valid table in the wrong folder, with the completion record
    # made to agree: only reading it shows it.
    (a / "trade.parquet").write_bytes((b / "trade.parquet").read_bytes())
    done = json.loads((a / "COMPLETE.json").read_text(encoding="utf-8"))
    done["files"]["trade.parquet"] = hashlib.sha256((a / "trade.parquet").read_bytes()).hexdigest()
    (a / "COMPLETE.json").write_text(json.dumps(done), encoding="utf-8")
    with pytest.raises(StudyError, match="holds rows of another run"):
        collect(tmp_path)


def test_one_study_run_at_a_time_in_a_folder(tmp_path: Path) -> None:
    spec = study()
    run_study(spec, tmp_path, workers=0, limit=1, log=QUIET)
    lock = tmp_path / LOCK
    # Held by a process that exists (this one): refused, and nothing is touched.
    here = {"pid": os.getpid(), "host": socket.gethostname(), "at": "now"}
    lock.write_text(json.dumps(here), encoding="utf-8")
    with pytest.raises(StudyError, match="another study run is working"):
        run_study(spec, tmp_path, workers=0, log=QUIET)
    assert lock.exists() and cli.main(["run", str(tmp_path), "--workers", "0"]) == 2
    # Held by a process on another machine: cannot be told, so refused.
    lock.write_text(json.dumps({**here, "host": "elsewhere", "pid": 1}), encoding="utf-8")
    with pytest.raises(StudyError, match="on elsewhere"):
        run_study(spec, tmp_path, workers=0, log=QUIET)
    # Left by a process that is gone: cleared, and reported.
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    lock.write_text(json.dumps({**here, "pid": gone.pid}), encoding="utf-8")
    said: list[str] = []
    manifest = run_study(spec, tmp_path, workers=0, log=said.append)
    assert manifest["runs"]["stale_lock_cleared"] is True and manifest["complete"]
    assert any("cleared a stale lock" in line for line in said)
    assert not lock.exists()
    with study_lock(tmp_path, QUIET) as cleared:
        assert cleared is False and lock.exists()
    assert not lock.exists()


ORPHAN = """
import multiprocessing as mp, os, time
from openharvest.study.runner import _exit_with_parent

def child():
    _exit_with_parent()
    time.sleep(120)

if __name__ == "__main__":
    p = mp.get_context("spawn").Process(target=child)
    p.start()
    print(p.pid, flush=True)
    time.sleep(3)
    os._exit(1)  # the parent goes without telling anyone
"""


@pytest.mark.slow
def test_a_worker_leaves_when_its_parent_is_gone(tmp_path: Path) -> None:
    script = tmp_path / "orphan.py"
    script.write_text(ORPHAN, encoding="utf-8")
    parent = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, text=True)
    assert parent.stdout is not None
    child = int(parent.stdout.readline())
    try:
        assert proc.pid_alive(child)
        assert parent.wait(timeout=30) == 1
        deadline = time.monotonic() + 20
        while proc.pid_alive(child) and time.monotonic() < deadline:
            time.sleep(0.2)
        assert not proc.pid_alive(child)
    finally:
        if proc.pid_alive(child):
            os.kill(child, signal.SIGTERM)


@pytest.mark.slow
def test_workers_run_under_the_thread_cap_whatever_the_parent_has(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    monkeypatch.setenv("POLARS_MAX_THREADS", "8")
    spec = study()
    manifest = run_study(spec, tmp_path, workers=2, log=QUIET)
    assert manifest["threads_per_worker"] == 1 and manifest["workers"] == 2
    for run in spec.runs():
        threads = json.loads(
            (tmp_path / "runs" / run.run_id() / "manifest.json").read_text(encoding="utf-8")
        )["threads"]
        assert threads["polars_pool"] == 1
        assert set(threads["env"].values()) == {"1"}
    assert os.environ["OMP_NUM_THREADS"] == "8"
    # In this process (workers=0) nothing can be set after the fact: what is
    # in force is recorded instead.
    inline = run_study(study("inline"), tmp_path / "inline", workers=0, log=QUIET)
    assert inline["threads_in_force"] == [proc.threads_in_force()]
