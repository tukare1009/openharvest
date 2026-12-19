"""The validation harness.

The run of the harness itself takes about half a minute and is marked
``slow``: the default ``pytest`` leaves it out, CI runs it.

    uv run pytest -m slow tests/test_risk_validation.py
"""

from __future__ import annotations

import json

import pytest

from openharvest.data.paths import Layout
from openharvest.risk import validate
from openharvest.risk.evaluate import FAMILIES


def test_the_report_renders_and_is_written_only_under_the_risk_folder(tmp_path):
    score = {"bias": 1.0, "bias_horizon": 1.0, "bound": 0.05, "days": 800, "rolling_outside": 0.05,
             "rolling_min": 0.9, "rolling_max": 1.1, "mrad": 0.03, "qlike": 0.05,
             "vol_ratio": 1.0, "vol_rmse": 0.02}  # fmt: skip
    report = {
        "made": "2026-01-01T00:00:00+00:00", "quick": True, "machine": "test", "numpy": "x",
        "polars": "y", "seconds": 1.0,
        "accuracy": [{"case": "c", "what": "w", "stocks": 10, "days": 20, "periods": 3,
                      "mean_covered": 10.0, "lost_stock_days": 0,
                      "scores": {m: dict.fromkeys(FAMILIES, score) for m in validate.MODELS}}],
        "ablations": [], "recovery": [], "size_grid": [],
    }  # fmt: skip
    text = validate.render(report)
    assert "| fundamental | min_variance | 1.000 ± 0.050 |" in text
    written = validate.write_report(report, Layout(tmp_path), docs=False)
    assert [p.name for p in written] == ["validation_quick.json", "validation_quick.md"]
    assert all(p.parent == tmp_path / "risk" / "reports" for p in written)
    assert json.loads(written[0].read_text(encoding="utf-8"))["quick"] is True


@pytest.mark.slow
def test_regression_pin_on_the_quick_validation_run():
    """A pin on fixed seeds, not the M4 gate.

    On the two markets of the quick run (seeds 11 and 12, 150 stocks, 900
    days) the fundamental model's forecast volatility is within 15% of the
    truth for every portfolio family (20% for minimum variance) and it is
    closer than both baselines on its own minimum-variance portfolio. An
    independent review found the same bounds hold on 5 of 12 other seeds at
    this size, so this says only that these numbers have not moved; what the
    model achieves is in the full-size tables of ``docs/risk-model.md``, and
    the real-data half of the gate is not met by anything here.
    """
    report = validate.run(quick=True, layout=None, real=False)
    for case in report["accuracy"]:
        scores = case["scores"]
        for family in FAMILIES:
            ratio = scores["fundamental"][family]["vol_ratio"]
            limit = 0.20 if family == "min_variance" else 0.15
            assert abs(ratio - 1) < limit, (case["case"], family, ratio)
        ours = abs(scores["fundamental"]["min_variance"]["vol_ratio"] - 1)
        for other in ("pca", "ledoit_wolf"):
            assert ours < abs(scores[other]["min_variance"]["vol_ratio"] - 1), case["case"]
    text = validate.render(report)
    assert "inside their own bound" in text and "no noise subtraction" in text
