"""Nothing is resumed, kept or read back on trust.

A checkpoint is used only if it matches its checksum and was written for the
same inputs, settings and code; a finished run is kept only if its files and
its inputs are still the ones recorded; a panel store is opened only if every
file and the fingerprint derived from its contents match.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from openharvest.backtest import panels, proc, synth
from openharvest.backtest.engine import CHECKPOINT_MAGIC
from openharvest.backtest.market import BacktestError
from openharvest.backtest.run import (
    CHECKPOINT,
    build_sources,
    execute,
    inputs_hash,
    load_tables,
    pin,
)
from openharvest.backtest.spec import MarketSpec, RunConfig, RunSpec, StrategySpec
from openharvest.backtest.tables import REPRODUCIBLE


def spec_for(name: str = "threshold", seed: int = 2, **run_changes: Any) -> RunSpec:
    return RunSpec(
        market=MarketSpec(synth=synth.SynthSpec(n_index=10, n_days=130, seed=seed)),
        strategy=StrategySpec(name),
        run=RunConfig(cost_rate=Fraction(5, 10000), checkpoint_every=50, **run_changes),
    )


def stopped(spec: RunSpec, out: Path, **kwargs: Any) -> Path:
    """Run ``spec`` until day 110 and stop: the checkpoint of day 100 is left behind."""

    def stop(day: int, last: int) -> None:
        if day == 110:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        execute(spec, out, progress=stop, **kwargs)
    path = out / f"{spec.run_id()}.partial" / CHECKPOINT
    assert path.exists()
    return path


def same(a: Path, b: Path) -> None:
    mine, theirs = load_tables(a), load_tables(b)
    for name in REPRODUCIBLE:
        assert mine[name].equals(theirs[name]), name


def flip(path: Path, bit: int) -> None:
    raw = bytearray(path.read_bytes())
    raw[bit // 8] ^= 1 << (bit % 8)
    path.write_bytes(bytes(raw))


def bit_flips(n: int, size: int) -> list[int]:
    """Bits spread over a file of ``size`` bytes, the header and checksum included."""
    rng = np.random.default_rng(7)
    head = len(CHECKPOINT_MAGIC) * 8
    fixed = [0, head - 1, head, head + 255, head + 256, size * 8 - 1]
    return fixed + [int(b) for b in rng.integers(0, size * 8, n - len(fixed))]


def check_flips(tmp_path: Path, n: int) -> None:
    spec = spec_for()
    straight = execute(spec, tmp_path / "straight")
    checkpoint = stopped(spec, tmp_path / "s")
    pristine = checkpoint.read_bytes()
    for k, bit in enumerate(bit_flips(n, len(pristine))):
        out = tmp_path / f"flip{k}"
        target = out / f"{spec.run_id()}.partial"
        target.mkdir(parents=True)
        (target / CHECKPOINT).write_bytes(pristine)
        flip(target / CHECKPOINT, bit)
        outcome = execute(spec, out)
        # Not one damaged checkpoint is resumed from; each is reported and counted.
        assert outcome.state == "ran" and outcome.manifest["resumed_at"] == [], bit
        assert outcome.manifest["checkpoint_not_used"] == "damaged: it does not match its checksum"
        run = pl.read_parquet(outcome.folder / "run.parquet")
        base = pl.read_parquet(straight.folder / "run.parquet")
        assert run["warnings"][0] == base["warnings"][0] + 1
        same(outcome.folder, straight.folder)
    # The undamaged file is used.
    resumed = execute(spec, tmp_path / "s")
    assert resumed.state == "resumed" and resumed.manifest["checkpoint_not_used"] is None
    same(resumed.folder, straight.folder)


def test_a_checkpoint_with_one_bit_changed_is_never_resumed_from(tmp_path: Path) -> None:
    check_flips(tmp_path, 8)


@pytest.mark.slow
def test_sixty_single_bit_changes_to_a_checkpoint(tmp_path: Path) -> None:
    check_flips(tmp_path, 60)


def test_a_checkpoint_for_other_inputs_or_other_code_is_not_resumed_from(tmp_path: Path) -> None:
    spec = spec_for()
    straight = execute(spec, tmp_path / "straight")
    note = "written for other inputs, settings or code"

    # A checkpoint in an earlier layout is whole, not damaged, and is called that.
    old = stopped(spec, tmp_path / "old")
    raw = old.read_bytes()
    assert raw.startswith(CHECKPOINT_MAGIC) and CHECKPOINT_MAGIC.endswith(b"-3\n")
    old.write_bytes(raw.replace(b"-3\n", b"-2\n", 1))
    outcome = execute(spec, tmp_path / "old")
    assert outcome.state == "ran"
    assert outcome.manifest["checkpoint_not_used"] == "written by another version of the code"
    same(outcome.folder, straight.folder)

    # The same run id, other code.
    stopped(spec, tmp_path / "code", code={"git_sha": "0" * 7, "dirty": False})
    outcome = execute(spec, tmp_path / "code", code={"git_sha": "1" * 7, "dirty": False})
    assert (outcome.state, outcome.manifest["checkpoint_not_used"]) == ("ran", note)
    same(outcome.folder, straight.folder)

    # The same run id, other data behind it (as when a data folder is rebuilt
    # in place): the market fingerprint in the checkpoint is not this one.
    other = build_sources(spec_for(seed=3).market)
    stopped(spec, tmp_path / "data", sources=other)
    outcome = execute(spec, tmp_path / "data")
    assert (outcome.state, outcome.manifest["checkpoint_not_used"]) == ("ran", note)
    same(outcome.folder, straight.folder)

    # The same everything: resumed.
    stopped(spec, tmp_path / "same")
    assert execute(spec, tmp_path / "same").state == "resumed"


def test_a_finished_run_on_other_inputs_is_done_again(tmp_path: Path) -> None:
    spec = spec_for("no_harvest")
    other = build_sources(spec_for(seed=3).market)
    first = execute(spec, tmp_path, sources=other)
    assert first.manifest["inputs"]["hash"] == inputs_hash(other, spec)
    # With the same inputs it is kept...
    assert execute(spec, tmp_path, sources=other).state == "kept"
    # ...with the inputs the spec really names, it is not.
    again = execute(spec, tmp_path)
    assert again.state == "ran"
    assert again.redone == "its inputs are not the ones it was run on"
    assert again.manifest["redone"] == again.redone
    assert again.manifest["inputs"]["hash"] != first.manifest["inputs"]["hash"]
    assert execute(spec, tmp_path).state == "kept"


def test_the_inputs_hash_covers_every_input_and_every_parameter() -> None:
    spec = spec_for()
    sources = build_sources(spec.market)
    base = inputs_hash(sources, spec)
    assert base == inputs_hash(build_sources(spec.market), spec)
    assert base != inputs_hash(sources, spec_for(initial_cash=Fraction(5)))
    assert base != inputs_hash(sources, replace(spec, strategy=StrategySpec("no_harvest")))
    other = build_sources(spec_for(seed=3).market)
    for part in ("market", "index", "risk"):
        mixed = panels.Sources(**{**sources.__dict__, part: getattr(other, part)})
        assert inputs_hash(mixed, spec) != base, part

    class Nameless:
        def risk(self, day: int) -> Any:
            raise NotImplementedError

    # A source that cannot say what it is does not get a class name for a hash.
    with pytest.raises(BacktestError, match="has no fingerprint"):
        _ = panels.Sources(sources.market, sources.index, Nameless(), {}).inputs


# ------------------------------------------------------------------ panel stores


def store(tmp_path: Path, seed: int = 1) -> Path:
    made = synth.make(synth.SynthSpec(n_index=8, n_days=60, seed=seed))
    folder = tmp_path / f"store{seed}"
    panels.save(folder, made.panel, made.index, made.risk)
    return folder


def rewrite_meta(folder: Path, change: Any, *, rehash: bool) -> None:
    meta = json.loads((folder / panels.META).read_text(encoding="utf-8"))
    change(meta)
    if rehash:
        meta["files"] = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.iterdir())
            if p.name != panels.META
        }
        body = {k: v for k, v in meta.items() if k != "check"}
        meta["check"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    (folder / panels.META).write_text(json.dumps(meta), encoding="utf-8")


def test_a_store_reads_back_as_what_was_written(tmp_path: Path) -> None:
    made = synth.make(synth.SynthSpec(n_index=8, n_days=60, seed=1))
    found = panels.load(store(tmp_path))
    assert found.inputs == {
        "market": made.panel.fingerprint,
        "index": made.index.fingerprint,
        "risk": made.risk.fingerprint,
    }
    assert found.inputs == panels.inputs_of(tmp_path / "store1")
    assert np.array_equal(found.market.total_return, made.panel.total_return)
    assert found.market.steps == made.panel.steps and found.market.no_trade == made.panel.no_trade
    assert not found.market.close.flags.writeable


@pytest.mark.parametrize("name", ["close", "total_return", "weights", "level", "specific_var"])
def test_a_store_with_a_changed_array_is_refused(tmp_path: Path, name: str) -> None:
    folder = store(tmp_path)
    path = folder / f"{name}.npy"
    flip(path, path.stat().st_size * 8 - 3)
    with pytest.raises(BacktestError, match=f"{name}.npy does not match its recorded hash"):
        panels.load(folder)


def test_a_store_whose_description_was_edited_is_refused(tmp_path: Path) -> None:
    folder = store(tmp_path)
    rewrite_meta(folder, lambda m: m.update(index_fingerprint="0" * 16), rehash=False)
    with pytest.raises(BacktestError, match="does not match its own hash"):
        panels.load(folder)
    with pytest.raises(BacktestError, match="does not match its own hash"):
        panels.inputs_of(folder)
    (folder / "close.npy").unlink()
    shutil.rmtree(folder)
    with pytest.raises(BacktestError, match="not a readable panel store"):
        panels.load(folder)


def test_a_store_made_consistent_around_changed_prices_is_still_refused(tmp_path: Path) -> None:
    # Someone changes a close and then recomputes every hash in the
    # description. The fingerprint derived from the closes is not the one
    # recorded, and that is what runs were identified by.
    folder = store(tmp_path)
    close = np.load(folder / "close.npy")
    close[10, 0] *= 1.01
    np.save(folder / "close.npy", close)
    rewrite_meta(folder, lambda m: None, rehash=True)
    with pytest.raises(BacktestError, match="give market fingerprint"):
        panels.load(folder)
    # The same for the risk arrays.
    folder = store(tmp_path, seed=2)
    var = np.load(folder / "specific_var.npy")
    var[0] *= 2
    np.save(folder / "specific_var.npy", var)
    rewrite_meta(folder, lambda m: None, rehash=True)
    with pytest.raises(BacktestError, match="risk arrays do not match their fingerprint"):
        panels.load(folder)


def test_the_version_of_a_store_is_in_the_run_id(tmp_path: Path) -> None:
    one, two = store(tmp_path, 1), store(tmp_path, 2)
    spec = replace(spec_for("no_harvest"), market=MarketSpec(kind="store", path=str(one)))
    pinned = pin(spec)
    assert pinned.market.version == panels.version(one)
    assert pinned.run_id() != spec.run_id() and pin(pinned) == pinned
    # A synthetic market is its own recipe.
    assert pin(spec_for()) == spec_for()

    first = execute(spec, tmp_path / "runs")
    assert first.run_id == pinned.run_id()
    assert first.manifest["spec"]["market"]["version"] == pinned.market.version
    # Other data at the same path is another run, not a run to keep...
    shutil.rmtree(one)
    shutil.copytree(two, one)
    second = execute(spec, tmp_path / "runs")
    assert second.state == "ran" and second.run_id != first.run_id
    # ...and a spec pinned to the old data refuses to read the new.
    with pytest.raises(BacktestError, match="pinned to data version"):
        execute(pinned, tmp_path / "runs")


# ----------------------------------------------------------------------- threads


def test_the_thread_cap_is_set_not_defaulted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "16")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    import os

    with proc.thread_cap(1):
        assert {os.environ[name] for name in proc.THREAD_VARS} == {"1"}
    assert os.environ["OMP_NUM_THREADS"] == "16" and "MKL_NUM_THREADS" not in os.environ
    assert proc.thread_env(2) == dict.fromkeys(proc.THREAD_VARS, "2")
    state = proc.threads_in_force()
    assert state["polars_pool"] >= 1 and set(state["env"]) == set(proc.THREAD_VARS)
    assert proc.capped(1) is (
        state["polars_pool"] == 1 and all(v == "1" for v in state["env"].values())
    )
    assert 1 <= proc.physical_cores() <= (os.cpu_count() or 1)
    assert proc.pid_alive(os.getpid()) and not proc.pid_alive(0)


def test_a_run_records_the_threads_it_ran_under(tmp_path: Path) -> None:
    outcome = execute(spec_for("no_harvest"), tmp_path)
    assert outcome.manifest["threads"] == proc.threads_in_force()


@pytest.mark.slow
def test_the_command_lines_restart_themselves_under_the_cap(tmp_path: Path) -> None:
    # Started in a shell that asks for many threads, a single run and a study
    # run in-process both end up with one thread per library, and say so.
    import os
    import subprocess
    import sys

    env = {**os.environ, "OMP_NUM_THREADS": "7", "POLARS_MAX_THREADS": "7"}
    env.pop("OPENHARVEST_THREADS_SET", None)
    small = ["--strategy", "no_harvest", "--stocks", "8", "--days", "60"]
    subprocess.run(
        [
            sys.executable,
            "-m",
            "openharvest.backtest",
            "run",
            "--out",
            str(tmp_path / "one"),
            *small,
        ],
        env=env,
        check=True,
        capture_output=True,
    )
    from openharvest.study.grid import StudySpec

    study = StudySpec("threads", spec_for("no_harvest"), ({"market.synth.seed": [0, 1]},))
    spec_file = tmp_path / "study.json"
    spec_file.write_text(json.dumps(study.to_json()), encoding="utf-8")
    subprocess.run(
        [sys.executable, "-m", "openharvest.study", "run", str(tmp_path / "study")]
        + ["--spec", str(spec_file), "--workers", "0"],
        env=env,
        check=True,
        capture_output=True,
    )
    manifests = [*(tmp_path / "one").glob("*/manifest.json")]
    manifests += [*(tmp_path / "study" / "runs").glob("*/manifest.json")]
    assert len(manifests) == 3
    for path in manifests:
        threads = json.loads(path.read_text(encoding="utf-8"))["threads"]
        assert set(threads["env"].values()) == {"1"} and threads["polars_pool"] == 1, path
    # Asked for two, two it is.
    subprocess.run(
        [sys.executable, "-m", "openharvest.backtest", "--threads", "2", "run"]
        + ["--out", str(tmp_path / "two"), *small],
        env=env,
        check=True,
        capture_output=True,
    )
    (path,) = (tmp_path / "two").glob("*/manifest.json")
    threads = json.loads(path.read_text(encoding="utf-8"))["threads"]
    assert set(threads["env"].values()) == {"2"} and threads["polars_pool"] == 2
