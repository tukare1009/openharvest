"""The lot-based ledger must agree exactly with the per-share reference model."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta
from fractions import Fraction

from hypothesis import given, settings
from hypothesis import strategies as st

from openharvest import Ledger

from .reference import ReferenceLedger

START = date(2020, 1, 2)

ops = st.lists(
    st.tuples(
        st.sampled_from(["buy", "buy", "sell", "sell", "split"]),
        st.sampled_from([0, 0, 1, 3, 10, 20, 29, 30, 31, 45, 200]),  # days since last event
        st.integers(1, 12),  # shares
        st.integers(4, 16),  # price
        st.sampled_from([0, 0, 1]),  # fees
    ),
    max_size=25,
)


def open_state_engine(ledger: Ledger):
    state = defaultdict(lambda: [Fraction(0), Fraction(0)])
    for lot in ledger.lots("X"):
        key = (lot.acquired, lot.holding_start, lot.is_replacement)
        state[key][0] += lot.qty
        state[key][1] += lot.basis
    return {k: tuple(v) for k, v in state.items()}


def open_state_reference(ref: ReferenceLedger):
    state = defaultdict(lambda: [Fraction(0), Fraction(0)])
    for s in ref.open:
        key = (s.acquired, s.holding_start, s.replacement)
        state[key][0] += 1
        state[key][1] += s.cost
    return {k: tuple(v) for k, v in state.items()}


def realized_engine(ledger: Ledger):
    state = defaultdict(lambda: [Fraction(0), Fraction(0)])
    for r in ledger.realizations:
        state[(r.sold, r.long_term)][0] += r.recognized
        state[(r.sold, r.long_term)][1] += r.disallowed
    return {k: tuple(v) for k, v in state.items()}


def realized_reference(ref: ReferenceLedger):
    state = defaultdict(lambda: [Fraction(0), Fraction(0)])
    for s in ref.sold:
        state[(s.sold, s.long_term)][0] += s.gain + s.disallowed
        state[(s.sold, s.long_term)][1] += s.disallowed
    return {k: tuple(v) for k, v in state.items()}


@settings(max_examples=600, deadline=None)
@given(ops)
def test_ledger_matches_per_share_reference(sequence):
    ledger, ref = Ledger(), ReferenceLedger()
    today = START
    for kind, gap, qty, price, fees in sequence:
        today += timedelta(days=gap)
        if kind == "buy":
            ledger.buy("X", today, qty, price, fees)
            ref.buy(today, qty, Fraction(price), Fraction(fees))
        elif kind == "sell":
            qty = min(qty, len(ref.open))
            if qty == 0:
                continue
            ledger.sell("X", today, qty, price, fees)
            ref.sell(today, qty, Fraction(price), Fraction(fees))
        else:
            ratio = 2 + qty % 2
            if len(ref.open) * ratio > 400:
                continue
            ledger.split("X", today, ratio)
            ref.split(today, ratio)

        assert open_state_engine(ledger) == open_state_reference(ref)
        assert realized_engine(ledger) == realized_reference(ref)
