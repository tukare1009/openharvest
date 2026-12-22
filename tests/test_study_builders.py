"""The figure builders on small tables made by hand, each answer worked out here.

``tests/test_study_quick.py`` runs the whole pipeline and recomputes two
headlines; these cover the pieces between: pairing, the splits, the yearly
losses, the onboarding tax and window, the scoring window, cost shifts, the
lag of a fitted model, and the checks on a figure's own files.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from openharvest.backtest.synth import SynthSpec, make
from openharvest.study import design, report, results
from openharvest.study.catalog import Catalog
from openharvest.study.fitted import Models, source
from openharvest.study.stats import fragility, interval, perfect_bias

P = design.QUICK
DAYS = P.days


@dataclass
class Fake(Catalog):
    """A catalog whose tables are given, not read."""

    tables: dict[tuple[str, str], pl.DataFrame] = field(default_factory=dict)

    def table(self, run_id: str, name: str) -> pl.DataFrame:
        return self.tables[run_id, name]


def _runs(rows: list[dict[str, Any]]) -> pl.DataFrame:
    base = {
        "years": 2.0,
        "growth": 1.0,
        "value_after_tax_due": 100.0,
        "liquidation_value": 100.0,
        "initial_cash": 100.0,
        "carry_left": 0.0,
        "carry_left_after_liquidation": 0.0,
        "tracking_error_realized": 0.01,
    }
    return pl.DataFrame([{**base, **r} for r in rows])


# ------------------------------------------------------------- statistics


def test_bootstrap_draws_every_market_and_cuts_both_tails_at_a_fortieth() -> None:
    # Two markets, 0 and 10: a resampled mean is 0, 5 or 10 with chances 1/4, 1/2, 1/4.
    two = interval([0.0, 10.0])
    assert (two["boot_lo"], two["boot_hi"]) == (0.0, 10.0)
    # Three markets: every draw the same market has chance 1/27 = 3.7%, which is
    # above 2.5% and below 5%, so only the right quantile gives the extremes.
    three = interval([0.0, 3.0, 9.0])
    assert (three["boot_lo"], three["boot_hi"]) == (0.0, 9.0)


def test_fragility_counts_the_markets_the_reading_rests_on() -> None:
    # Mean 4, sd 1, n 4: t = 8, p = 0.0041 on 3 degrees of freedom.
    x = [3.0, 3.0, 5.0, 5.0]
    t = 4.0 / (np.std(x, ddof=1) / 2)
    f = fragility(x)
    # The t distribution with 3 degrees of freedom has a closed form.
    u = t / math.sqrt(3)
    tail = 0.5 - (math.atan(u) + u / (1 + u * u)) / math.pi
    assert f["p"] == pytest.approx(2 * tail, rel=1e-9)
    assert f["drops"] == 0
    # Mean 3.4, above zero with all five; only without the 1 is it still so.
    frail = [6.0, 6.0, 2.0, 2.0, 1.0]
    assert interval(frail)["lo"] > 0
    assert interval(frail[:4])["lo"] > 0 > interval(frail[1:])["lo"]
    assert fragility(frail)["drops"] == 4
    assert fragility([1.0, 2.0]) == {"p": None, "drops": None}


def test_a_perfect_forecast_reads_just_below_one() -> None:
    # Two normal draws: the sd about their mean is |x - y| / 2, whose mean is 1 / sqrt(pi).
    assert perfect_bias(2) == pytest.approx(1 / math.sqrt(math.pi))
    rng = np.random.default_rng(0)
    assert perfect_bias(63) == pytest.approx(
        rng.standard_normal((40_000, 63)).std(axis=1).mean(), abs=1e-3
    )


# ------------------------------------------------------------ the advantage


def test_pairs_gives_the_four_figures_in_logs() -> None:
    s = _runs(
        [
            {
                "run_id": "s",
                "seed": 0,
                "strategy": "tax_aware",
                "growth": 1.50,
                "value_after_tax_due": 140.0,
                "liquidation_value": 130.0,
                "carry_left": 20.0,
                "carry_left_after_liquidation": 5.0,
            }
        ]
    )
    b = _runs(
        [
            {
                "run_id": "b",
                "seed": 0,
                "strategy": "no_harvest",
                "growth": 1.60,
                "value_after_tax_due": 135.0,
                "liquidation_value": 128.0,
            }
        ]
    )
    row = results.pairs(Fake(Path(), P, s), s, b, ("seed",)).to_dicts()[0]
    post = 1e4 * (math.log(130) - math.log(128)) / 2
    pre = 1e4 * (math.log(140) - math.log(135)) / 2
    gross = 1e4 * (math.log(1.5) - math.log(1.6)) / 2
    assert row["a_post"] == pytest.approx(post)
    assert row["a_pre"] == pytest.approx(pre)
    assert row["pre_tax"] == pytest.approx(gross)
    assert row["tax_part"] == pytest.approx(post - gross)
    assert (row["carry_share"], row["carry_after_share"]) == (0.2, 0.05)


def test_pairs_refuses_a_run_without_its_baseline() -> None:
    s = _runs([{"run_id": "s", "seed": 1, "strategy": "x"}])
    b = _runs([{"run_id": "b", "seed": 0, "strategy": "y"}])
    with pytest.raises(ValueError, match="no baseline"):
        results.pairs(Fake(Path(), P, s), s, b, ("seed",))


def test_a_market_counts_once_however_many_starts_it_has() -> None:
    f = pl.DataFrame({"seed": [0, 0, 0, 1], "v": [1.0, 2.0, 6.0, 5.0]})
    out = results.across(f, "v")[0]
    assert out["values"] == [3.0, 5.0]  # 0's mean, not its first start
    assert out["mean"] == 4.0 and out["n"] == 2


def test_the_tax_part_splits_into_rate_arbitrage_and_deferral() -> None:
    def pair(tag: str, tax: float) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "seed": [0],
                "run_id": [tag],
                "run_id_b": [tag + "b"],
                "a_post": [tax - 3.0],
                "a_pre": [9.0],
                "pre_tax": [-3.0],
                "tax_part": [tax],
            }
        )

    row = results.decompose(pair("base", 7.0), pair("eq", 2.0), ("seed",)).to_dicts()[0]
    assert (row["rate_arbitrage"], row["deferral"]) == (5.0, 2.0)
    assert row["pre_tax"] + row["rate_arbitrage"] + row["deferral"] == row["a_post"] == 4.0
    assert row["final_tax"] == 5.0


# ------------------------------------------------------------ the pre-tax split


def _daily(**cols: list[float]) -> pl.DataFrame:
    n = len(cols["value"])
    base = {"cash": [0.0] * n, "cost": [0.0] * n, "ret": [0.0] * n, "index_ret": [0.0] * n}
    return pl.DataFrame({**base, **cols})


def test_split_puts_cost_cash_and_holdings_where_they_belong() -> None:
    scale = 1e4 * 252 / 2
    # Day 1: a tenth in cash while the index rose 2%, all else as the index,
    # and a cost of 3 on a value of 1,000. Day 2: fully invested, 1% over the index.
    d = _daily(
        value=[1000.0, 1000.0, 1000.0],
        cash=[100.0, 0.0, 50.0],
        cost=[7.0, 3.0, 0.0],  # the first day's cost is not in the return
        ret=[0.0, 0.9 * 0.02 - 0.003, 0.02],
        index_ret=[0.5, 0.02, 0.01],  # nor is the first day's index return
    )
    s = results.split(d)
    assert s["cost"] == pytest.approx(-scale * 0.003)
    assert s["cash"] == pytest.approx(-scale * 0.1 * 0.02)
    assert s["held"] == pytest.approx(scale * 0.01)
    logs = math.log(1.015) + math.log(1.02) - math.log(1.02) - math.log(1.01)
    assert s["total"] == pytest.approx(scale * logs)
    assert s["cost"] + s["cash"] + s["held"] + s["compounding"] == pytest.approx(s["total"])
    assert s["cash_share"] == pytest.approx(1e4 * 0.05)


def test_split_less_the_baseline_is_matched_and_signed() -> None:
    parts = {c: [1.0] for c in results.SPLIT}
    s = pl.DataFrame({"seed": [0], "strategy": ["tax_aware"], **{c: [4.0] for c in parts}})
    b = pl.DataFrame({"seed": [0], **parts})
    assert results.less(s, b, ("seed",)).select(results.SPLIT).row(0) == (3.0,) * 5
    with pytest.raises(ValueError, match="no baseline"):
        results.less(s, b.with_columns(seed=pl.lit(9)), ("seed",))


def test_the_adjusted_advantage_takes_out_what_was_held() -> None:
    keys = {"seed": [0], "start_day": [63], "strategy": ["tax_aware"]}
    parts = pl.DataFrame({**keys, "held": [-6.0]})
    pairs = pl.DataFrame({**keys, "a_post": [-10.0]})
    # Ten behind, six of it bad luck in what was held: four behind without it.
    assert results.without_held(parts, pairs)["adjusted"].to_list() == [-4.0]
    with pytest.raises(ValueError, match="no pair"):
        results.without_held(parts, pairs.with_columns(start_day=pl.lit(0, pl.Int64)))


# ------------------------------------------------------------------- decay


def _sales(rows: list[tuple[date, float, float, float]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows, schema=["sold", "proceeds", "basis", "disallowed"], orient="row"
    ).with_columns(kind=pl.lit("sale"))


def test_losses_fall_in_their_year_less_what_the_wash_sale_rule_disallows() -> None:
    n = 2 * 252 + 1
    real = _sales(
        [
            (DAYS[0], 90.0, 100.0, 4.0),  # 10 lost, 4 disallowed: 6
            (DAYS[251], 50.0, 60.0, 0.0),  # the last day of year 1: 10
            (DAYS[252], 70.0, 100.0, 0.0),  # the first of year 2: 30
            (DAYS[300], 100.0, 80.0, 0.0),  # a gain
        ]
    )
    income = real.with_columns(kind=pl.lit("exit"))  # not a sale: left out
    daily = pl.DataFrame({"date": DAYS[:n], "value": [1000.0] * 252 + [2000.0] * (n - 252)})
    cat = Fake(
        Path(),
        P,
        pl.DataFrame(),
        tables={("r", "realization"): pl.concat([real, income]), ("r", "daily"): daily},
    )
    one, two = results._yearly_losses(cat, "r", 0)
    assert (one["losses"], one["loss_share"]) == (16.0, 0.016)
    assert (two["losses"], two["gains"], two["loss_share"]) == (30.0, 20.0, 0.015)


def test_halves_are_equal_halves() -> None:
    rows = [{"loss_share": s} for s in (0.4, 0.1, 0.1, 0.05)]
    assert results._ratio_halves(rows) == pytest.approx(0.15 / 0.5)
    assert results._ratio_halves(rows[:1]) is None


def test_paired_differences_are_by_market() -> None:
    f = pl.DataFrame({"seed": [0, 1, 1, 0], "k": ["a", "a", "b", "b"], "v": [5.0, 9.0, 2.0, 1.0]})
    out = results.paired(f, "v", "k", "a", "b").sort("seed")
    assert out["diff"].to_list() == [4.0, 7.0]


# -------------------------------------------------------------- onboarding


def test_onboarding_tax_uses_each_sales_own_rate_and_window() -> None:
    d0 = date(2020, 1, 1)
    real = _sales(
        [
            (d0 - timedelta(days=1), 900.0, 100.0, 0.0),  # before the handover
            (d0, 200.0, 100.0, 0.0),  # long: +100
            (d0 + timedelta(days=5), 60.0, 100.0, 10.0),  # short: -30 after the disallowed 10
            (d0 + timedelta(days=9), 300.0, 100.0, 0.0),  # on the end day: outside the year
        ]
    ).with_columns(long_term=pl.Series([True, True, False, True]))
    year = results._realized_tax(real, d0, d0 + timedelta(days=9))
    assert year == pytest.approx(100 * 0.238 - 30 * 0.408)
    assert results._realized_tax(real, d0, None) == pytest.approx(year + 200 * 0.238)


def test_the_onboarding_window_starts_the_day_after_the_handover() -> None:
    daily = pl.DataFrame({"ret": [0.0, 9.0, 0.01, 0.03, 7.0], "index_ret": [0.0] * 5})
    assert results._window(daily, 1, 2) == pytest.approx(0.01 * math.sqrt(252))
    assert results._window(daily, 4, 2) is None


# ------------------------------------------------------------- risk models


def test_only_a_gain_over_the_floor_counts_as_a_portfolio_with_a_gain() -> None:
    frame = pl.DataFrame({"gain": [-40.0, 0.0, 15.0, 15.1, 48.0]})
    groups = frame.select(results.gain_group())["group"].to_list()
    assert groups == ["rest", "rest", "rest", "gain", "gain"]


def test_a_forecast_is_scored_on_the_days_after_it_about_their_mean() -> None:
    # One stock. Day 1 is the forecast's own day and must not count, nor may day 4.
    returns = np.array([[0.0], [0.5], [0.01], [0.03], [0.9]])
    assert results.realized_sd(returns, np.array([2.0]), 1, 2) == pytest.approx(0.02)


def test_a_fitted_model_trades_on_yesterdays_forecast() -> None:
    made = make(SynthSpec(n_index=30, n_days=320, seed=3, start=DAYS[0]))
    models = Models.build(made, ("pca",))
    src = source(models, "pca")
    for day in (300, 310):
        got, late, today = src.risk(day), models.risk_at("pca", day - 1), models.risk_at("pca", day)
        assert np.array_equal(got.specific_var, late.specific_var)
        assert np.array_equal(got.factor_cov, late.factor_cov)
        assert not np.array_equal(got.specific_var, today.specific_var)


# ------------------------------------------------------------- sensitivity


def test_a_cost_shift_is_the_advantage_less_the_same_pairs_at_the_base_cost() -> None:
    f = pl.DataFrame(
        {
            "seed": [0, 0, 1, 1],
            "strategy": ["tax_aware"] * 4,
            "cost": [design.COST, "0.002"] * 2,
            "a_post": [10.0, 4.0, -2.0, -3.0],
        }
    )
    out = results.cost_shift(f).filter(pl.col("cost") == "0.002").sort("seed")
    assert out["shift"].to_list() == [-6.0, -1.0]


# ------------------------------------------------- a figure's files and gaps


CAVEAT = "Prices from a survivor-only store: exits are missing."


def _written(folder: Path, *, missing: int = 0, caveat: str | None = CAVEAT) -> None:
    """Every figure of the quick preset, with one number each, as ``write`` leaves it."""
    runs = pl.DataFrame({"run_id": ["r1"], "git_sha": ["abc1234"], "dirty": [False]})
    cat = Fake(
        folder,
        P,
        runs,
        manifests={"r1": {"evidence_caveat": caveat}},
        missing={f"m{i}": "not run" for i in range(missing)},
    )
    for name in report.NAMES:
        found = results.Result(name, name, {}, {"x": 1.0}, ["r1"], {"t": pl.DataFrame({"a": [1]})})
        results.write(found, cat, folder, f"python -m openharvest.study {name} --folder C:/private")


def test_caveats_and_missing_runs_reach_the_site_and_the_write_up(tmp_path: Path) -> None:
    _written(tmp_path, missing=3)
    site = json.loads(report.export_site(tmp_path, P, tmp_path / "site").read_text("utf-8"))
    assert site["evidence_caveats"] == [CAVEAT] and site["missing_runs"] == 3
    for entry in site["results"].values():
        assert entry["manifest"]["evidence_caveats"] == [CAVEAT]
        assert entry["manifest"]["missing_runs"] == 3
        # The page shows the command a reader types, never the builder's folder.
        assert "private" not in entry["manifest"]["command"]
    text = report._evidence(report.load_all(tmp_path, P), P)
    assert "3 runs" in text and CAVEAT in text


def test_a_clean_build_says_so(tmp_path: Path) -> None:
    _written(tmp_path, caveat=None)
    text = report._evidence(report.load_all(tmp_path, P), P)
    assert "Every run" in text and "caveat about its data" in text


def test_outputs_of_another_preset_are_refused(tmp_path: Path) -> None:
    _written(tmp_path)
    with pytest.raises(results.Mismatch, match="preset 'quick'"):
        report.export_site(tmp_path, design.FULL, tmp_path / "site")
    assert not (tmp_path / "site").exists()


@pytest.mark.parametrize("file", ["data.json", "t.parquet"])
def test_a_changed_file_is_refused(tmp_path: Path, file: str) -> None:
    _written(tmp_path)
    path = tmp_path / "results" / "decay" / file
    path.write_bytes(path.read_bytes().replace(b"1", b"2", 1))
    with pytest.raises(results.Mismatch, match="not the file its builder wrote"):
        report.load_all(tmp_path, P)


def test_differences_ignore_rounding_and_timing_only() -> None:
    a = {"numbers": {"x": 1.0, "seconds": 5.0}, "data": [{"y": None}, {"y": 2}]}
    assert results.differences(a, {**a, "numbers": {"x": 1.0 + 1e-12, "seconds": 9.0}}) == []
    assert results.differences(a, {**a, "numbers": {"x": 1.1, "seconds": 5.0}}) == [
        "numbers.x: 1.0 against 1.1"
    ]
    assert results.differences(a, {**a, "data": [{"y": 0.0}, {"y": 2}]})
    assert results.differences(a, {**a, "data": []})
