"""Laws the ledger must obey for any sequence of trades."""

from __future__ import annotations

from datetime import date, timedelta
from fractions import Fraction

from hypothesis import given, settings
from hypothesis import strategies as st

from openharvest import Ledger, Method, summarize, tax_netted, tax_unlimited

START = date(2018, 1, 2)
SYMBOLS = ["A", "B"]
ZERO = Fraction(0)

quantities = st.fractions(min_value=Fraction(1, 8), max_value=40, max_denominator=8)
prices = st.fractions(min_value=4, max_value=12, max_denominator=2)

trades = st.lists(
    st.tuples(
        st.sampled_from(["buy", "sell"]),
        st.sampled_from(["A", "A", "A", "B"]),
        # Mostly short gaps, so purchases often land inside a wash-sale window.
        st.sampled_from([0, 0, 1, 2, 5, 10, 15, 29, 30, 31, 60, 370]),
        quantities,
        prices,
        st.sampled_from(list(Method)),
    ),
    min_size=6,
    max_size=30,
)


def run(sequence, *, wash_sales=True, force_method=None, price_scale=1, qty_scale=1) -> Ledger:
    ledger = Ledger(wash_sales=wash_sales)
    today = START
    for kind, symbol, gap, qty, price, method in sequence:
        today += timedelta(days=gap)
        if kind == "buy":
            ledger.buy(symbol, today, qty * qty_scale, price * price_scale)
        else:
            held = ledger.position(symbol)
            if held == 0:
                continue
            ledger.sell(
                symbol,
                today,
                min(qty * qty_scale, held),
                price * price_scale,
                method=force_method or method,
            )
    return ledger


def total(values):
    return sum(values, ZERO)


@settings(max_examples=300, deadline=None)
@given(trades)
def test_shares_and_dollars_are_conserved(sequence):
    ledger = run(sequence)
    reals = ledger.realizations
    for symbol in SYMBOLS:
        bought = total(q for k, s, _, q, _, _ in sequence if k == "buy" and s == symbol)
        sold = total(r.qty for r in reals if r.symbol == symbol)
        assert ledger.position(symbol) == bought - sold

    disallowed = total(r.disallowed for r in reals)
    # Every dollar paid is in an open lot or a sold lot; disallowed losses were added on top.
    assert ledger.basis() + total(r.basis for r in reals) == ledger.cost_paid + disallowed
    assert total(r.proceeds for r in reals) == ledger.proceeds_received
    # Equivalently: recognized results differ from cash results only by what is still open.
    assert (
        total(r.recognized for r in reals)
        == ledger.proceeds_received - ledger.cost_paid + ledger.basis()
    )


@settings(max_examples=300, deadline=None)
@given(trades)
def test_bounds_on_every_lot_and_sale(sequence):
    ledger = run(sequence)
    for r in ledger.realizations:
        assert r.qty > 0
        assert 0 <= r.wash_qty <= r.qty
        if r.gain >= 0:
            assert r.disallowed == 0 and r.wash_qty == 0
        else:
            assert 0 <= r.disallowed <= -r.gain
            assert r.disallowed == -r.gain * r.wash_qty / r.qty
        assert r.holding_start <= r.acquired <= r.sold
    for lot in ledger.lots():
        assert lot.qty > 0
        assert 0 <= lot.wash_adj <= lot.basis
        assert lot.holding_start <= lot.acquired
        assert (lot.wash_adj > 0) <= lot.is_replacement
        if not lot.is_replacement:
            assert lot.holding_start == lot.acquired


@settings(max_examples=300, deadline=None)
@given(trades)
def test_wash_sales_defer_losses_but_never_destroy_them(sequence):
    """After selling everything and waiting, total recognized equals cash profit."""
    ledger = run(sequence)
    end = START + timedelta(days=30 * 400)
    for symbol in ledger.symbols():
        ledger.sell(symbol, end, ledger.position(symbol), 7)
    assert ledger.basis() == 0
    recognized = total(r.recognized for r in ledger.realizations)
    assert recognized == ledger.proceeds_received - ledger.cost_paid


@settings(max_examples=300, deadline=None)
@given(trades)
def test_against_a_ledger_without_the_wash_rule(sequence):
    """With FIFO both ledgers sell the same shares, so they differ only by deferral."""
    washed = run(sequence, force_method=Method.FIFO)
    plain = run(sequence, force_method=Method.FIFO, wash_sales=False)
    deferred = total(lot.wash_adj for lot in washed.lots())
    assert washed.basis() - plain.basis() == deferred
    assert (
        total(r.recognized for r in washed.realizations)
        - total(r.recognized for r in plain.realizations)
        == deferred
    )
    assert all(r.disallowed == 0 for r in plain.realizations)
    if all(r.disallowed == 0 for r in washed.realizations):
        assert summarize(washed.realizations) == summarize(plain.realizations)


@settings(max_examples=200, deadline=None)
@given(trades)
def test_no_purchase_near_a_loss_means_no_wash_sale(sequence):
    ledger = run(sequence)
    buys: dict[str, list[date]] = {}
    today = START
    for kind, symbol, gap, *_ in sequence:
        today += timedelta(days=gap)
        if kind == "buy":
            buys.setdefault(symbol, []).append(today)
    for r in ledger.realizations:
        near = [d for d in buys.get(r.symbol, []) if abs((d - r.sold).days) <= 30]
        if not near:
            assert r.disallowed == 0


@settings(max_examples=200, deadline=None)
@given(trades, st.fractions(min_value=Fraction(1, 4), max_value=9, max_denominator=4))
def test_scaling_prices_scales_every_dollar_amount(sequence, k):
    base, scaled = run(sequence), run(sequence, price_scale=k)
    assert scaled.basis() == k * base.basis()
    assert [r.recognized for r in scaled.realizations] == [
        k * r.recognized for r in base.realizations
    ]
    assert [lot.holding_start for lot in scaled.lots()] == [
        lot.holding_start for lot in base.lots()
    ]


@settings(max_examples=200, deadline=None)
@given(trades, st.integers(2, 5))
def test_scaling_quantities_scales_every_dollar_amount(sequence, k):
    base, scaled = run(sequence), run(sequence, qty_scale=k)
    assert scaled.basis() == k * base.basis()
    assert [r.disallowed for r in scaled.realizations] == [
        k * r.disallowed for r in base.realizations
    ]


@settings(max_examples=200, deadline=None)
@given(trades)
def test_symbols_do_not_interact(sequence):
    together = run(sequence)
    for symbol in SYMBOLS:
        # Keep the other symbols' date gaps so the calendar is unchanged.
        alone = Ledger()
        today = START
        for kind, s, gap, qty, price, method in sequence:
            today += timedelta(days=gap)
            if s != symbol:
                continue
            if kind == "buy":
                alone.buy(s, today, qty, price)
            elif alone.position(s) > 0:
                alone.sell(s, today, min(qty, alone.position(s)), price, method=method)
        assert alone.basis(symbol) == together.basis(symbol)
        assert summarize(alone.realizations) == summarize(
            r for r in together.realizations if r.symbol == symbol
        )


amounts = st.fractions(min_value=-50_000, max_value=50_000, max_denominator=4)
carries = st.fractions(min_value=0, max_value=20_000, max_denominator=4)


@given(amounts, amounts, carries, carries)
def test_netting_accounts_for_every_dollar(short, long, carry_short, carry_long):
    from openharvest import TaxRates

    rates = TaxRates()
    out = tax_netted(short, long, rates, carry_short=carry_short, carry_long=carry_long)
    assert out.carry_short >= 0 and out.carry_long >= 0
    net = short + long - carry_short - carry_long
    carried = out.carry_short + out.carry_long
    if net >= 0:
        assert out.tax >= 0
        assert carried == 0
    else:
        used = -out.tax / rates.ordinary
        assert 0 <= used <= rates.loss_cap
        assert used + carried == -net
        assert carried == 0 or used == rates.loss_cap


@given(amounts, amounts, st.fractions(min_value=0, max_value=5_000, max_denominator=4))
def test_more_gain_never_means_less_tax(short, long, extra):
    base = tax_netted(short, long).tax
    assert tax_netted(short + extra, long).tax >= base
    assert tax_netted(short, long + extra).tax >= base
    assert tax_unlimited(short + extra, long) >= tax_unlimited(short, long)


@given(
    st.fractions(min_value=0, max_value=50_000, max_denominator=4),
    st.fractions(min_value=0, max_value=50_000, max_denominator=4),
)
def test_netting_agrees_with_unlimited_when_there_are_only_gains(short, long):
    assert tax_netted(short, long).tax == tax_unlimited(short, long)
