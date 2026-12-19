"""The incremental lot export must equal an export rebuilt from nothing.

``export_from_scratch`` reads only the ledger's public copies (``lots`` and
``realizations``) and converts every lot each time. The real export keeps
derived arrays between calls. They are compared after every event of random
event streams, on the event's day and on other days.
"""

from __future__ import annotations

import copy
from datetime import date, timedelta
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from openharvest import Ledger, LedgerError, Method
from openharvest.interfaces import LotBook
from openharvest.lotbook import export_lots
from openharvest.lots import one_year_after

START = date(2019, 1, 2)
UNIVERSE = ["D", "B", "A", "C", "E"]  # deliberately not the order of first purchase
GROUPS = {"A": "AB", "B": "AB"}
WINDOW = timedelta(days=30)


def identical(symbol: str) -> str:
    return GROUPS.get(symbol, symbol)


def export_from_scratch(ledger: Ledger, symbols: list[str], on: date, identical) -> LotBook:
    index = {s: i for i, s in enumerate(symbols)}
    lots = ledger.lots()
    blocked = np.zeros(len(symbols), dtype=np.bool_)
    recent = np.zeros(len(symbols))
    for s, i in index.items():
        key = identical(s)
        blocked[i] = any(
            identical(r.symbol) == key and r.unmatched > 0 and r.sold + WINDOW >= on
            for r in ledger.realizations
        )
        if any(lot.symbol == s for lot in lots):
            recent[i] = float(
                sum(
                    (
                        lot.qty
                        for lot in lots
                        if identical(lot.symbol) == key
                        and not lot.is_replacement
                        and lot.wash_eligible
                        and on - WINDOW <= lot.acquired <= on
                    ),
                    Fraction(0),
                )
            )
    to_long = [
        max((one_year_after(lot.holding_start + timedelta(days=1)) - on).days, 0) for lot in lots
    ]
    return LotBook(
        on=on,
        ledger_version=ledger.version,
        symbols=tuple(symbols),
        lot_id=np.array([lot.id for lot in lots], dtype=np.int64),
        stock=np.array([index[lot.symbol] for lot in lots], dtype=np.int64),
        shares=np.array([float(lot.qty) for lot in lots], dtype=np.float64),
        basis=np.array([float(lot.basis) for lot in lots], dtype=np.float64),
        long_term=np.array([d == 0 for d in to_long], dtype=np.bool_),
        days_to_long_term=np.array(to_long, dtype=np.int64),
        age_days=np.array([(on - lot.acquired).days for lot in lots], dtype=np.int64),
        origin=np.array([lot.origin for lot in lots], dtype=np.int64),
        is_replacement=np.array([lot.is_replacement for lot in lots], dtype=np.bool_),
        wash_eligible=np.array([lot.wash_eligible for lot in lots], dtype=np.bool_),
        exact_shares=tuple(lot.qty for lot in lots),
        buy_blocked=blocked,
        recent_purchases=recent,
    )


ARRAYS = (
    "lot_id",
    "stock",
    "shares",
    "basis",
    "long_term",
    "days_to_long_term",
    "age_days",
    "origin",
    "is_replacement",
    "wash_eligible",
    "buy_blocked",
    "recent_purchases",
)


def assert_same_book(fast: LotBook, slow: LotBook) -> None:
    assert (fast.on, fast.ledger_version, fast.symbols) == (
        slow.on,
        slow.ledger_version,
        slow.symbols,
    )
    assert fast.exact_shares == slow.exact_shares
    for name in ARRAYS:
        a, b = getattr(fast, name), getattr(slow, name)
        assert a.dtype == b.dtype, name
        assert a.shape == b.shape, name
        assert a.flags.c_contiguous and a.flags.owndata and a.flags.writeable, name
        assert np.array_equal(a, b), name  # bit for bit: no tolerance


symbols = st.sampled_from(UNIVERSE)
qty = st.fractions(min_value=Fraction(1, 4), max_value=30, max_denominator=4)
price = st.fractions(min_value=2, max_value=12, max_denominator=4)
ratio = st.sampled_from([Fraction(1, 2), Fraction(3, 2), Fraction(2), Fraction(3)])
part = st.sampled_from([Fraction(1, 10), Fraction(1, 3), Fraction(1, 2)])

event = st.one_of(
    st.tuples(st.just("buy"), symbols, qty, price),
    st.tuples(st.just("buy"), symbols, qty, price),
    st.tuples(st.just("sell"), symbols, qty, price, st.sampled_from(list(Method))),
    st.tuples(st.just("sell"), symbols, qty, price, st.sampled_from(list(Method))),
    st.tuples(st.just("split"), symbols, ratio),
    st.tuples(st.just("stock_dividend"), symbols, part),
    st.tuples(st.just("dividend"), symbols, price),
    st.tuples(st.just("return_of_capital"), symbols, price),
    st.tuples(st.just("cash_merger"), symbols, price),
    st.tuples(st.just("stock_merger"), symbols, symbols, ratio, st.none() | price),
    st.tuples(st.just("mixed_merger"), symbols, symbols, ratio, price, price),
    st.tuples(st.just("spin_off"), symbols, symbols, ratio, part),
    st.tuples(st.just("rename"), symbols, symbols),
    st.tuples(st.just("delist"), symbols, price),
    st.tuples(st.just("worthless"), symbols),
)
gaps = st.sampled_from([0, 0, 1, 3, 10, 29, 30, 31, 200, 400])
look = st.sampled_from([0, 0, 1, 29, 30, 31, 366, -1, -31])  # export day against the clock


def apply(ledger: Ledger, on: date, ev: tuple, aim: int) -> None:
    kind, symbol = ev[0], ev[1]
    owned = ledger.symbols()
    if kind != "buy" and owned and aim < 6:
        symbol = owned[aim % len(owned)]  # mostly act on something that is held
    held = ledger.position(symbol)
    if kind == "buy":
        ledger.buy(symbol, on, ev[2], ev[3])
    elif kind == "sell":
        if held:
            ledger.sell(symbol, on, min(ev[2], held), ev[3], method=ev[4])
    elif kind == "split":
        ledger.split(symbol, on, ev[2])
    elif kind == "stock_dividend":
        ledger.stock_dividend(symbol, on, ev[2])
    elif kind == "dividend":
        ledger.dividend(symbol, on, ev[2])
    elif kind == "return_of_capital":
        ledger.return_of_capital(symbol, on, ev[2])
    elif kind == "cash_merger":
        ledger.cash_merger(symbol, on, ev[2])
    elif kind == "stock_merger":
        ledger.stock_merger(symbol, on, ev[2], ev[3], cash_in_lieu=ev[4])
    elif kind == "mixed_merger":
        ledger.stock_merger(symbol, on, ev[2], ev[3], cash=ev[4], into_price=ev[5])
    elif kind == "spin_off":
        ledger.spin_off(symbol, on, ev[2], ev[3], ev[4])
    elif kind == "rename":
        ledger.rename(symbol, on, ev[2])
    elif kind == "delist":
        ledger.delist(symbol, on, ev[2])
    else:
        ledger.worthless(symbol, on)


@settings(max_examples=600, deadline=None)
@given(st.lists(st.tuples(gaps, event, look, st.integers(0, 7)), max_size=30), st.booleans())
def test_incremental_export_equals_a_rebuild_after_every_event(steps, grouped):
    key = identical if grouped else str
    ledger = Ledger(identical=key)
    today = START
    accepted = 0
    for gap, ev, ahead, aim in steps:
        today += timedelta(days=gap)
        before = ledger.version
        try:
            apply(ledger, today, ev, aim)
        except LedgerError:
            assert ledger.version == before  # a refused event is not counted
        else:
            accepted += ledger.version - before
            assert ledger.version - before in (0, 1)
        for on in (today, today + timedelta(days=ahead)):
            if ledger.as_of is not None and on < ledger.as_of:
                # The ledger keeps no history, so it must refuse rather than guess.
                with pytest.raises(ValueError, match="cannot export"):
                    export_lots(ledger, UNIVERSE, on)
                continue
            fast = export_lots(ledger, UNIVERSE, on)
            assert_same_book(fast, export_from_scratch(ledger, UNIVERSE, on, key))
    assert ledger.version == accepted


def test_a_wash_sale_matched_in_another_symbol_of_the_group_is_exported():
    ledger = Ledger(identical=identical)
    ledger.buy("A", START, 10, 10)
    ledger.buy("B", START + timedelta(days=20), 10, 7)
    on = START + timedelta(days=25)
    before = export_lots(ledger, UNIVERSE, on)
    assert before.basis.tolist() == [100.0, 70.0]
    ledger.sell("A", on, 4, 6)  # the loss on 4 A shares lands on 4 of the B shares
    after = export_lots(ledger, UNIVERSE, on)
    assert_same_book(after, export_from_scratch(ledger, UNIVERSE, on, identical))
    assert sorted(after.basis.tolist()) == [42.0, 44.0, 60.0]
    assert after.is_replacement.sum() == 1


def test_queries_about_a_day_before_the_last_event_are_refused():
    ledger = Ledger()
    ledger.buy("A", START, 10, 10)
    ledger.sell("A", START + timedelta(days=40), 10, 6)
    ledger.buy("B", START + timedelta(days=90), 1, 1)  # the A loss is forgotten by now
    past = START + timedelta(days=41)
    for query in (ledger.buy_blocked_until, ledger.recent_purchases):
        with pytest.raises(LedgerError, match="before the last event"):
            query("A", past)
    assert ledger.as_of == START + timedelta(days=90)
    assert ledger.buy_blocked_until("A", ledger.as_of) is None
    assert Ledger().as_of is None
    assert Ledger().buy_blocked_until("A", past) is None


def test_two_ledgers_do_not_share_derived_arrays():
    a, b = Ledger(), Ledger()
    a.buy("A", START, 3, 10)
    b.buy("A", START, 5, 20)
    assert export_lots(a, ["A"], START).shares.tolist() == [3.0]
    assert export_lots(b, ["A"], START).shares.tolist() == [5.0]
    assert export_lots(a, ["A"], START).basis.tolist() == [30.0]


def test_an_exported_book_is_not_changed_by_later_exports_or_by_its_reader():
    ledger = Ledger()
    ledger.buy("A", START, 3, 10)
    first = export_lots(ledger, ["A"], START)
    first.shares[0] = 99.0  # a reader scribbling on its copy
    again = export_lots(ledger, ["A"], START)
    assert again.shares.tolist() == [3.0]
    ledger.sell("A", START + timedelta(days=5), 1, 10)
    assert again.shares.tolist() == [3.0]
    assert export_lots(ledger, ["A"], START + timedelta(days=5)).shares.tolist() == [2.0]


def test_the_universe_may_change_between_exports():
    ledger = Ledger()
    ledger.buy("A", START, 3, 10)
    ledger.buy("B", START, 4, 10)
    assert export_lots(ledger, ["A", "B"], START).stock.tolist() == [0, 1]
    assert export_lots(ledger, ["C", "B", "A"], START).stock.tolist() == [2, 1]


def test_a_copied_ledger_exports_on_its_own():
    ledger = Ledger()
    ledger.buy("A", START, 3, 10)
    export_lots(ledger, ["A"], START)
    twin = copy.deepcopy(ledger)
    twin.sell("A", START + timedelta(days=1), 1, 10)
    assert export_lots(twin, ["A"], START + timedelta(days=1)).shares.tolist() == [2.0]
    assert export_lots(ledger, ["A"], START + timedelta(days=1)).shares.tolist() == [3.0]
