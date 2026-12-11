"""The synthetic market is reproducible and the example runs end to end."""

from __future__ import annotations

import importlib.util
from fractions import Fraction
from pathlib import Path

import numpy as np

from openharvest.synthetic import make_market

EXAMPLE = Path(__file__).parent.parent / "examples" / "naive_harvest.py"


def load_example():
    spec = importlib.util.spec_from_file_location("naive_harvest", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_market_is_seeded_and_well_formed():
    a, b = make_market(30, 120, seed=7), make_market(30, 120, seed=7)
    assert np.array_equal(a.prices, b.prices)
    assert not np.array_equal(a.prices, make_market(30, 120, seed=8).prices)
    assert a.prices.shape == (120, 30) and (a.prices > 0).all()
    assert all(d.weekday() < 5 for d in a.dates) and a.dates == sorted(set(a.dates))
    assert abs(a.weights(0).sum() - 1) < 1e-12


def test_naive_harvest_runs_and_never_triggers_a_wash_sale():
    out = load_example().run(n_stocks=30, n_days=300, seed=3)
    ledger = out["ledger"]
    reals = ledger.realizations
    assert reals, "the example should harvest something"
    assert all(r.gain < 0 for r in reals)
    # The rule waits 31 days and skips recent purchases, so nothing is disallowed.
    assert all(r.disallowed == 0 for r in reals)
    assert out["cash"] >= 0
    assert out["cash"] == 1_000_000 - ledger.cost_paid + ledger.proceeds_received
    total = sum((r.recognized for r in reals), Fraction(0))
    assert total == ledger.proceeds_received - ledger.cost_paid + ledger.basis()
