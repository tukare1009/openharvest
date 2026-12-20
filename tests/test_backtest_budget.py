"""The single-run budget: a 15-year weekly 500-stock backtest with the tax-aware optimizer.

Under 180 s and under 2 GB at peak, measured in a process of its own through
the benchmark case of the same name. Marked slow (about 90 s on the reference
machine). Skipped on shared CI runners, which are too noisy and too slow for a
timing claim; there the benchmark's smoke run proves the case still runs.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.slow
@pytest.mark.skipif(bool(os.environ.get("CI")), reason="timing budgets are checked off CI")
def test_a_full_size_tax_aware_backtest_meets_its_budget() -> None:
    done = subprocess.run(
        [sys.executable, "-m", "benchmarks.run", "--backtest-case", "bt_tax_aware_500x3780"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert result["decisions"] > 780  # weekly for 15 years, and the rebuild days
    assert result["seconds"] < 180.0, result
    assert result["peak_rss_mb"] < 2048.0, result
    # The optimizer is where the time goes; the engine around it is the smaller part.
    assert result["propose_s"] > 0.5 * result["seconds"], result
