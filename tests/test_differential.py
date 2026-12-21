"""The lot-based ledger must agree exactly with the per-share reference model.

Every event type is generated. After each event the open shares, the realized
results and the cash totals of the two models are compared with ``==``.

The generator is weighted so that the cases the rules exist for come up
often: a loss sale still waiting for a replacement when a split, merger,
spin-off or ticker change arrives, cash in a merger on lots with a loss or a
small gain, a return of capital larger than some lots' basis. Each such case
is reported as a hypothesis event; run with ``--hypothesis-show-statistics``
to see how often each one occurred.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta
from fractions import Fraction

import pytest
from hypothesis import event, given, settings
from hypothesis import strategies as st

from openharvest import Ledger, LedgerError
from tests.examples import examples

from .reference import ReferenceLedger

START = date(2020, 1, 2)
SYMBOLS = ["X", "Y", "Z"]  # Z is rarely bought, so it is often free to rename or merge into
MAX_SHARES = 300  # per symbol, to keep the per-share model quick

KINDS = [
    *["buy"] * 5,
    *["sell"] * 2,
    *["dump"] * 4,  # a sale far below cost: a loss that waits for a replacement
    "split",
    "stock_dividend",
    "dividend",
    *["return_of_capital"] * 3,
    "cash_merger",
    *["stock_merger"] * 2,
    *["mixed_merger"] * 3,
    *["spin_off"] * 5,
    *["rename"] * 3,
    "delist",
    "worthless",
]

ops = st.lists(
    st.tuples(
        st.sampled_from(KINDS),
        st.sampled_from(["X", "X", "Y"]),
        st.integers(0, 7),  # mostly: act on a security that is held, whichever was named
        st.sampled_from(SYMBOLS),  # the other security of a merger, spin-off or rename
        st.sampled_from([0, 0, 0, 1, 1, 3, 10, 20, 29, 30, 31, 45, 200]),  # days since last event
        st.integers(1, 12),  # shares, or what a ratio is drawn from
        st.integers(4, 16),  # price, or cash per share
        st.sampled_from([0, 0, 1]),  # fees
    ),
    min_size=8,
    max_size=30,
)


def open_state_engine(ledger: Ledger):
    state = defaultdict(lambda: [Fraction(0), Fraction(0)])
    for lot in ledger.lots():
        key = (lot.symbol, lot.acquired, lot.holding_start, lot.is_replacement, lot.wash_eligible)
        state[key][0] += lot.qty
        state[key][1] += lot.basis
    return {k: tuple(v) for k, v in state.items()}


def open_state_reference(ref: ReferenceLedger):
    state = defaultdict(lambda: [Fraction(0), Fraction(0)])
    for s in ref.shares:
        key = (s.symbol, s.acquired, s.holding_start, s.replacement, s.bought)
        state[key][0] += 1
        state[key][1] += s.cost
    return {k: tuple(v) for k, v in state.items()}


def realized_engine(ledger: Ledger):
    state = defaultdict(lambda: [Fraction(0), Fraction(0)])
    for r in ledger.realizations:
        state[(r.symbol, r.sold, r.long_term)][0] += r.recognized
        state[(r.symbol, r.sold, r.long_term)][1] += r.disallowed
    return {k: tuple(v) for k, v in state.items() if any(v)}


def realized_reference(ref: ReferenceLedger):
    state = defaultdict(lambda: [Fraction(0), Fraction(0)])
    for s in ref.sold:
        state[(s.symbol, s.sold, s.long_term)][0] += s.gain + s.disallowed
        state[(s.symbol, s.sold, s.long_term)][1] += s.disallowed
    return {k: tuple(v) for k, v in state.items() if any(v)}


def refused(event) -> None:
    with pytest.raises(LedgerError):
        event()


def step(ledger: Ledger, ref: ReferenceLedger, today: date, op) -> None:
    """Apply one generated event to both models, or check that the ledger refuses it."""
    kind, symbol, aim, other, _, n, amount, fees = op
    owned = [s for s in SYMBOLS if ref.open(s)]
    if kind != "buy" and owned and aim < 6:
        # Without this most events after a merger or spin-off would miss the
        # shares it produced, and the rules for those shares would go untested.
        symbol = owned[aim % len(owned)]
    hot = [s for s in SYMBOLS if ref.waiting(s, today)]
    if kind == "buy" and hot and aim % 2:
        # Buy back what was just sold at a loss, under whatever symbol it has
        # now: the purchase that shows whether the loss is still tracked.
        symbol = hot[aim % len(hot)]
    held = len(ref.open(symbol))
    price = Fraction(amount)
    ratio = 1 + n % 3  # 1, 2 or 3 new shares per old share
    pending = bool(ref.waiting(symbol, today))
    adjusted = any(s.replacement for s in ref.open(symbol))

    if kind == "dump":
        kind, amount, price, fees = "sell", Fraction(1, 4), Fraction(1, 4), 0
    if kind == "buy":
        ledger.buy(symbol, today, n, amount, fees)
        ref.buy(symbol, today, n, price, Fraction(fees))
    elif kind == "sell":
        qty = min(n, held)
        if qty == 0:
            return refused(lambda: ledger.sell(symbol, today, n, amount, fees))
        ledger.sell(symbol, today, qty, amount, fees)
        ref.sell(symbol, today, qty, price, Fraction(fees))
    elif kind in ("split", "stock_dividend"):
        if held * (ratio + 1) > MAX_SHARES:
            return None
        if pending:
            event("split with a loss sale still waiting")
        if kind == "split":
            ledger.split(symbol, today, ratio + 1)
        else:
            ledger.stock_dividend(symbol, today, ratio)  # 100% to 300% in new shares
        ref.split(symbol, today, ratio + 1)
    elif kind == "rename":
        if other == symbol or not ref.can_rename(other, today):
            return refused(lambda: ledger.rename(symbol, today, other))
        if pending:
            event("ticker change with a loss sale still waiting")
        ledger.rename(symbol, today, other)
        ref.rename(symbol, today, other)
    elif held == 0:
        # Everything below acts on a holding and is refused without one.
        return refused(
            lambda: {
                "dividend": lambda: ledger.dividend(symbol, today, price),
                "return_of_capital": lambda: ledger.return_of_capital(symbol, today, price),
                "cash_merger": lambda: ledger.cash_merger(symbol, today, price),
                "delist": lambda: ledger.delist(symbol, today, price),
                "worthless": lambda: ledger.worthless(symbol, today),
                "stock_merger": lambda: ledger.stock_merger(symbol, today, "Q", ratio),
                "mixed_merger": lambda: ledger.stock_merger(
                    symbol, today, "Q", ratio, cash=1, into_price=1
                ),
                "spin_off": lambda: ledger.spin_off(symbol, today, "Q", ratio, Fraction(1, 4)),
            }[kind]()
        )
    elif kind == "dividend":
        ledger.dividend(symbol, today, Fraction(amount, 8))
        ref.dividend(symbol, today, Fraction(amount, 8))
    elif kind == "return_of_capital":
        # From a small part of the cost to more than all of it.
        paid = Fraction(amount * n, 8)
        costs = [s.cost for s in ref.open(symbol)]
        if min(costs) < paid <= max(costs):
            event("return of capital above the basis of some lots only")
        ledger.return_of_capital(symbol, today, paid)
        ref.return_of_capital(symbol, today, paid)
    elif kind == "cash_merger":
        ledger.cash_merger(symbol, today, price)
        ref.cash_merger(symbol, today, price)
    elif kind == "delist":
        ledger.delist(symbol, today, Fraction(amount, 16))
        ref.cash_merger(symbol, today, Fraction(amount, 16))
    elif kind == "worthless":
        ledger.worthless(symbol, today)
        ref.worthless(symbol, today)
    elif other == symbol:
        refused(lambda: ledger.stock_merger(symbol, today, other, ratio))
        refused(lambda: ledger.spin_off(symbol, today, other, ratio, Fraction(1, 4)))
    elif (held + len(ref.open(other))) * ratio > MAX_SHARES:
        return None
    elif kind == "stock_merger":
        if pending:
            event("stock merger with a loss sale still waiting")
        if adjusted:
            event("lot received in a merger carries a wash-sale adjustment")
        ledger.stock_merger(symbol, today, other, ratio)
        ref.stock_merger(symbol, today, other, ratio)
    elif kind == "mixed_merger":
        cash, worth = Fraction(n, 2), Fraction(amount, ratio)
        realized = [amount + cash - s.cost for s in ref.open(symbol)]
        if any(r < 0 for r in realized):
            event("cash-and-stock merger with a loss lot")
        if any(0 < r < cash for r in realized):
            event("cash-and-stock merger with a gain smaller than the cash")
        if pending:
            event("stock merger with a loss sale still waiting")
        if adjusted:
            event("lot received in a merger carries a wash-sale adjustment")
        ledger.stock_merger(symbol, today, other, ratio, cash=cash, into_price=worth)
        ref.stock_merger(symbol, today, other, ratio, cash, worth)
    else:
        part = Fraction(n, 13)
        if pending:
            event("spin-off with a loss sale still waiting")
        if adjusted:
            event("lot received in a spin-off carries a wash-sale adjustment")
        ledger.spin_off(symbol, today, other, ratio, part)
        ref.spin_off(symbol, today, other, ratio, part)
    return None


@pytest.mark.slow
@settings(max_examples=examples(1500), deadline=None)
@given(ops)
def test_ledger_matches_per_share_reference(sequence):
    compare(sequence)


@settings(max_examples=examples(300), deadline=None)
@given(
    st.sampled_from(["split", "stock_merger", "mixed_merger", "spin_off", "rename"]),
    st.sampled_from([0, 1, 29, 30]),
    st.integers(1, 12),
    st.integers(4, 16),
    ops,
)
def test_ledger_matches_reference_after_a_loss_then_an_event(kind, gap, n, amount, sequence):
    """Every example starts: buy X, sell part at a loss, then one event on X in the window."""
    start = [
        ("buy", "X", 0, "X", 0, 10, 10, 0),
        ("dump", "X", 0, "X", 1, 4, 1, 0),
        (kind, "X", 0, "Z", gap, n, amount, 0),
    ]
    compare(start + sequence)


def compare(sequence):
    ledger, ref = Ledger(), ReferenceLedger()
    today = START
    for op in sequence:
        today += timedelta(days=op[4])
        step(ledger, ref, today, op)

        assert open_state_engine(ledger) == open_state_reference(ref)
        assert realized_engine(ledger) == realized_reference(ref)
        assert ledger.income_received == ref.income
        assert ledger.capital_returned == ref.returned
        assert (
            ledger.proceeds_received
            + ledger.income_received
            + ledger.capital_returned
            - ledger.cost_paid
            == ref.cash
        )
