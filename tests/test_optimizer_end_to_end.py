"""The optimizer in the weekly loop on the synthetic market, against the
stand-in it replaces. ``simulate.run`` asserts share and cash conservation and
that predicted tax equals booked tax at every step."""

from __future__ import annotations

import numpy as np
import pytest

from openharvest import smoke
from openharvest.optimize import OptimizerConfig, TaxAwareOptimizer
from openharvest.optimize.simulate import compare, run
from openharvest.smoke import ThresholdOptimizer


def test_the_helper_reproduces_the_smoke_run_for_the_stand_in():
    """Same market, same loop: the helper is the smoke run without payouts."""
    ours = run(ThresholdOptimizer(), 30, 200, seed=1)
    theirs = smoke.run(30, 200, seed=1, payout_every=10**9)
    assert ours.steps == theirs.steps
    assert ours.cash == theirs.cash
    assert ours.value == pytest.approx(theirs.value)
    assert ours.booked_tax == pytest.approx(theirs.booked_tax)
    assert ours.mean_te == pytest.approx(theirs.mean_te)


def test_one_year_at_the_default_against_the_stand_in():
    """One year, 60 stocks. Every call solved, the books balance, nothing is
    disallowed, and the forecast tracking error is below the stand-in's."""
    (_, stand_in), (_, ours) = compare(60, 252, seed=0)
    assert ours.statuses == {"ok": ours.steps}
    assert ours.disallowed == 0.0 and stand_in.disallowed == 0.0
    assert ours.predicted_tax == pytest.approx(ours.booked_tax, rel=1e-9)
    assert ours.losses > 0
    assert ours.mean_te < stand_in.mean_te


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(5))
def test_three_years_against_the_stand_in_on_five_markets(seed):
    """100 stocks, three years, five seeds whose index returns run from -30%
    to +65%. Asserted is what held on all five with room to spare, through
    three versions of the side search (docs/optimizer.md):

    - at the default risk aversion the mean forecast tracking error is under
      0.6 of the stand-in's (measured 0.30 to 0.54);
    - at risk aversion 30 the losses harvested are at least 0.9 of the
      stand-in's (measured 0.98 to 1.25).

    Not asserted, because it did not hold on all five or moved from one
    version to the next: more losses than the stand-in at risk aversion 30
    (four of five; within 2% either way on the market that rose 65%), lower
    tracking error at risk aversion 30 (four of five), and losses at the
    default near the stand-in's (72% to 120%). A three-year path is sensitive
    to small changes in early trades, so totals move by a few percent when the
    search changes."""
    stand_in = run(ThresholdOptimizer(), 100, 756, seed=seed)
    default = run(TaxAwareOptimizer(OptimizerConfig()), 100, 756, seed=seed)
    keen = run(TaxAwareOptimizer(OptimizerConfig(risk_aversion=30.0)), 100, 756, seed=seed)
    for ours in (default, keen):
        assert ours.statuses == {"ok": ours.steps}
        assert ours.disallowed == 0.0
        assert ours.predicted_tax == pytest.approx(ours.booked_tax, rel=1e-9)
    assert default.mean_te < 0.6 * stand_in.mean_te
    assert keen.losses > 0.9 * stand_in.losses


def test_more_risk_aversion_means_less_tracking_error_and_less_harvested():
    out = [
        run(TaxAwareOptimizer(OptimizerConfig(risk_aversion=g)), 30, 252, seed=3)
        for g in (10.0, 100.0, 1000.0)
    ]
    te = [o.mean_te for o in out]
    losses = [o.losses for o in out]
    assert te[0] > te[1] > te[2]
    assert losses[0] > losses[1] > losses[2]
    assert all(o.disallowed == 0.0 for o in out)


def test_with_costs_a_name_cap_and_a_turnover_cap_the_books_still_balance():
    cfg = OptimizerConfig(cost_rate=0.001, max_names=25, turnover_cap=0.25, active_bound=0.2)
    opt = TaxAwareOptimizer(cfg)
    out = run(opt, 40, 252, seed=2, cost_rate=0.001)
    assert out.disallowed == 0.0
    assert out.predicted_tax == pytest.approx(out.booked_tax, rel=1e-9)
    assert "hold" not in out.statuses and "fallback" not in out.statuses
    held = {lot.symbol for lot in out.ledger.lots()}
    assert len(held) <= 25
    assert opt.counters.calls == out.steps


def test_with_no_tax_weight_it_tracks_the_index():
    out = run(TaxAwareOptimizer(OptimizerConfig(tax_weight=0.0)), 30, 200, seed=4)
    assert out.mean_te < 0.001
    assert np.isfinite(out.value)
