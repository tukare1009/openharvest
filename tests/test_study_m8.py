"""The M8 study: its design, statistics and the write-up's number markers."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from openharvest.study import design, report
from openharvest.study.runner import pinned_runs
from openharvest.study.stats import bias_band, interval, verdict

ROOT = Path(__file__).resolve().parents[1]


def test_full_design_counts_match_the_write_up() -> None:
    p = design.FULL
    assert len(pinned_runs(design.runner_spec(p))) == 1860
    assert len(design.onboarding_runs(p)) == 260
    assert len(design.risk_runs(p)) == 20
    # docs/study.md section 2.4 states the total.
    assert 1860 + 260 + 20 == 2140


def test_run_ids_are_stable_and_distinct() -> None:
    runs = design.custom_runs(design.QUICK)
    ids = [r.run_id() for r in runs]
    assert len(set(ids)) == len(ids)
    again = [design.CustomRun.from_json(r.to_json()).run_id() for r in runs]
    assert again == ids


def test_every_start_has_a_full_horizon_inside_the_market() -> None:
    for p in (design.FULL, design.QUICK):
        for spec in pinned_runs(design.runner_spec(p)):
            end = spec.run.end
            assert end is not None and end <= p.days[-1]


def test_interval_matches_a_hand_calculation() -> None:
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    iv = interval(x, boot=2000)
    sd = float(np.std(x, ddof=1))
    half = 2.7764451051977987 * sd / math.sqrt(5)  # t(0.975, 4)
    assert iv["mean"] == pytest.approx(3.0)
    assert iv["lo"] == pytest.approx(3.0 - half)
    assert iv["hi"] == pytest.approx(3.0 + half)
    assert iv["ahead"] == 5 and iv["n"] == 5
    assert iv["boot_lo"] < 3.0 < iv["boot_hi"]


def test_interval_drops_and_counts_missing_values() -> None:
    iv = interval([1.0, float("nan"), 3.0])
    assert iv["n"] == 2 and iv["dropped"] == 1
    assert interval([2.0])["lo"] is None


def test_verdicts() -> None:
    assert verdict({"lo": -3.0, "hi": 4.0}) == "negligible"
    assert verdict({"lo": -30.0, "hi": 4.0}) == "zero"
    assert verdict({"lo": 6.0, "hi": 40.0}) == "positive"
    assert verdict({"lo": -60.0, "hi": -6.0}) == "negative"


def test_bias_band_for_63_days() -> None:
    lo, hi = bias_band(63)
    assert lo == pytest.approx(1 - 1.959964 / math.sqrt(126), abs=1e-6)
    assert hi == pytest.approx(1 + 1.959964 / math.sqrt(126), abs=1e-6)


@pytest.mark.parametrize(
    ("x", "kind", "text"),
    [
        (12.34, "bp", "+12.3"),
        (-12.34, "bp", "−12.3"),
        (0.04, "bp", "0.0"),
        (86.6, "te", "87"),
        (0.4567, "pct1", "45.7%"),
        (None, "bp", "–"),
        (1234.0, "int", "1,234"),
    ],
)
def test_formats(x: float | None, kind: str, text: str) -> None:
    assert report.fmt(x, kind) == text


def _fake() -> dict[str, dict[str, object]]:
    return {"tax_alpha": {"numbers": {"H1.mean": 21.04, "H1.lo": 12.0}}}


def test_render_fills_markers_and_reports_drift() -> None:
    text = "Tax alpha <!-- n:tax_alpha:H1.mean:bp -->+9.9<!-- /n --> bp."
    new, drift = report.render(text, _fake(), design.QUICK)  # type: ignore[arg-type]
    assert new == "Tax alpha <!-- n:tax_alpha:H1.mean:bp -->+21.0<!-- /n --> bp."
    assert drift and "H1.mean" in drift[0]
    again, none = report.render(new, _fake(), design.QUICK)  # type: ignore[arg-type]
    assert again == new and none == []


def test_render_fails_on_an_unknown_number() -> None:
    with pytest.raises(KeyError):
        report.render("<!-- n:tax_alpha:H9.mean:bp -->0<!-- /n -->", _fake(), design.QUICK)  # type: ignore[arg-type]


def test_untraced_finds_typed_numbers_only() -> None:
    text = (
        "<!-- traced -->\n## 3. Results\n"
        "Table 3.1 shows H1 at <!-- n:tax_alpha:H1.mean:bp -->+21.0<!-- /n --> bp; "
        "`tax_aware_cap60` too.\n"
        "Typed by hand: 42 bp.\n<!-- /traced -->\nOutside: 7."
    )
    assert report.untraced(text) == ["Typed by hand: 42 bp."]


def test_the_write_up_has_no_typed_numbers_and_known_markers() -> None:
    text = (ROOT / "docs" / "study.md").read_text(encoding="utf-8")
    assert report.untraced(text) == []
    blocks, inline = report.markers(text)
    assert set(blocks) <= set(report.BLOCKS)
    for result, _key, kind in inline:
        assert result in report.NAMES
        assert kind in report.FORMATS


FULL = ROOT / "data" / "study" / "full"


@pytest.mark.skipif(
    not (FULL / "results" / "sensitivity" / "manifest.json").exists(),
    reason="no full study outputs on this machine",
)
def test_the_write_up_matches_the_full_outputs() -> None:
    drift = report.render_doc(FULL, design.FULL, ROOT / "docs" / "study.md", check=True)
    assert drift == []


def test_an_evidence_caveat_reaches_the_site(tmp_path: Path) -> None:
    """A caveat on any run a figure read is carried to site.json, which shows it on every page."""
    import json

    caveat = "Prices from a survivor-only store: exits are missing."
    for name in report.NAMES:
        out = tmp_path / "results" / name
        out.mkdir(parents=True)
        (out / "data.json").write_text(
            json.dumps({"name": name, "title": name, "data": {}, "numbers": {}}), encoding="utf-8"
        )
        manifest = {
            "name": name,
            "command": f"python -m openharvest.study {name} --folder C:/somewhere/private",
            "run_count": 1,
            "run_code": ["abc1234"],
            "runs_from_dirty_tree": 0,
            "evidence_caveats": [caveat] if name == "decay" else [],
            "built": "2026-12-21T00:00:00+00:00",
            "code": {"git_sha": "abc1234", "dirty": False},
        }
        (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    path = report.export_site(tmp_path, design.QUICK, tmp_path / "site")
    site = json.loads(path.read_text(encoding="utf-8"))
    assert site["evidence_caveats"] == [caveat]
    assert site["market"] == "synthetic"
    # The page shows the command a reader types, never the folder of the machine that built it.
    for entry in site["results"].values():
        assert "private" not in entry["manifest"]["command"]
