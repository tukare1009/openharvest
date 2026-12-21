"""Laws the ledger must obey for any sequence of trades."""

from __future__ import annotations

from datetime import date, timedelta
from fractions import Fraction

from hypothesis import assume, given, settings
from hypothesis import strategies as st

from openharvest import Ledger, LedgerError, Method, summarize, tax_netted, tax_unlimited
from tests.examples import examples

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


@settings(max_examples=examples(300), deadline=None)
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


@settings(max_examples=examples(300), deadline=None)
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


@settings(max_examples=examples(300), deadline=None)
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


@settings(max_examples=examples(300), deadline=None)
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


@settings(max_examples=examples(200), deadline=None)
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


@settings(max_examples=examples(200), deadline=None)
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


@settings(max_examples=examples(200), deadline=None)
@given(trades, st.integers(2, 5))
def test_scaling_quantities_scales_every_dollar_amount(sequence, k):
    base, scaled = run(sequence), run(sequence, qty_scale=k)
    assert scaled.basis() == k * base.basis()
    assert [r.disallowed for r in scaled.realizations] == [
        k * r.disallowed for r in base.realizations
    ]


@settings(max_examples=examples(200), deadline=None)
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


# ------------------------------------------------- with every kind of event

ALL = ["A", "B", "C"]
ratios = st.sampled_from([Fraction(1, 3), Fraction(1, 2), Fraction(1), Fraction(3, 2), Fraction(2)])
parts = st.sampled_from([Fraction(0), Fraction(1, 10), Fraction(1, 3), Fraction(3, 4)])
cash = st.fractions(min_value=Fraction(1, 2), max_value=14, max_denominator=2)
maybe_cash = st.none() | cash
names = st.sampled_from(ALL)

actions = st.one_of(
    *[st.tuples(st.just("buy"), names, quantities, prices)] * 4,
    *[st.tuples(st.just("sell"), names, quantities, prices, st.sampled_from(list(Method)))] * 4,
    st.tuples(st.just("split"), names, ratios),
    st.tuples(st.just("stock_dividend"), names, ratios),
    st.tuples(st.just("dividend"), names, cash),
    st.tuples(st.just("return_of_capital"), names, cash),
    st.tuples(st.just("cash_merger"), names, cash),
    st.tuples(st.just("stock_merger"), names, names, ratios, maybe_cash),
    st.tuples(st.just("mixed_merger"), names, names, ratios, cash, cash, maybe_cash),
    st.tuples(st.just("spin_off"), names, names, ratios, parts),
    st.tuples(st.just("rename"), names, names),
    st.tuples(st.just("delist"), names, cash),
    st.tuples(st.just("worthless"), names),
)
events = st.lists(
    st.tuples(
        st.sampled_from([0, 0, 1, 2, 5, 10, 15, 29, 30, 31, 60, 370]),
        st.integers(0, 7),  # mostly: act on a security that is held
        actions,
    ),
    min_size=4,
    max_size=30,
)


class Books:
    """What the events themselves say happened to shares and cash.

    Kept with one line of arithmetic per event and no lots, so it shares
    nothing with the ledger's bookkeeping.
    """

    def __init__(self) -> None:
        self.shares = dict.fromkeys(ALL, ZERO)
        self.cash = ZERO
        self.dividends = ZERO


def play(sequence, *, wash_sales=True, fifo=False, check=None) -> tuple[Ledger, Books]:
    ledger, books = Ledger(wash_sales=wash_sales), Books()
    held = books.shares
    today = START
    for gap, aim, action in sequence:
        today += timedelta(days=gap)
        kind, s = action[0], action[1]
        owned = [x for x in ALL if held[x]]
        if kind != "buy" and owned and aim < 6:
            s = owned[aim % len(owned)]
        try:
            if kind == "buy":
                ledger.buy(s, today, action[2], action[3])
                held[s] += action[2]
                books.cash -= action[2] * action[3]
            elif kind == "sell":
                q = min(action[2], held[s])
                ledger.sell(s, today, q, action[3], method=Method.FIFO if fifo else action[4])
                held[s] -= q
                books.cash += q * action[3]
            elif kind == "split":
                ledger.split(s, today, action[2])
                held[s] *= action[2]
            elif kind == "stock_dividend":
                ledger.stock_dividend(s, today, action[2])
                held[s] *= 1 + action[2]
            elif kind == "dividend":
                ledger.dividend(s, today, action[2])
                books.cash += held[s] * action[2]
                books.dividends += held[s] * action[2]
            elif kind == "return_of_capital":
                ledger.return_of_capital(s, today, action[2])
                books.cash += held[s] * action[2]
            elif kind in ("cash_merger", "delist"):
                getattr(ledger, kind)(s, today, action[2])
                books.cash += held[s] * action[2]
                held[s] = ZERO
            elif kind == "worthless":
                ledger.worthless(s, today)
                held[s] = ZERO
            elif kind in ("stock_merger", "mixed_merger"):
                into, ratio, lieu = action[2], action[3], action[-1]
                paid, worth = (action[4], action[5]) if kind == "mixed_merger" else (ZERO, None)
                ledger.stock_merger(
                    s, today, into, ratio, cash=paid, into_price=worth, cash_in_lieu=lieu
                )
                got = held[s] * ratio
                books.cash += held[s] * paid
                if lieu is not None:
                    books.cash += (got % 1) * lieu
                    got -= got % 1
                held[into] += got
                held[s] = ZERO
            elif kind == "spin_off":
                ledger.spin_off(s, today, action[2], action[3], action[4])
                held[action[2]] += held[s] * action[3]
            else:
                ledger.rename(s, today, action[2])
                held[action[2]], held[s] = held[s], ZERO
        except LedgerError:
            pass  # refused: neither the ledger nor the books moved
        if check is not None:
            check(ledger, books)
    return ledger, books


def conserved(ledger: Ledger, books: Books) -> None:
    reals = ledger.realizations
    for symbol in ALL:
        assert ledger.position(symbol) == books.shares[symbol]
    disallowed = total(r.disallowed for r in reals)
    # Every dollar paid is in an open lot, in a sold lot, or came back as a
    # return of capital; disallowed losses were added on top.
    assert (
        ledger.basis() + total(r.basis for r in reals)
        == ledger.cost_paid + disallowed - ledger.capital_returned
    )
    assert total(r.proceeds for r in reals) == ledger.proceeds_received
    assert total(i.amount for i in ledger.income) == ledger.income_received == books.dividends
    # All the cash that moved is accounted for under exactly one heading.
    assert (
        ledger.proceeds_received
        + ledger.capital_returned
        + ledger.income_received
        - ledger.cost_paid
        == books.cash
    )
    # Recognized results differ from cash results, dividends aside, only by what is still open.
    assert (
        total(r.recognized for r in reals)
        == ledger.proceeds_received + ledger.capital_returned - ledger.cost_paid + ledger.basis()
    )


@settings(max_examples=examples(400), deadline=None)
@given(events)
def test_every_event_conserves_shares_basis_and_cash(sequence):
    play(sequence, check=conserved)


def bounded(ledger: Ledger, books: Books) -> None:
    for r in ledger.realizations:
        assert r.qty > 0 and r.proceeds >= 0 and r.basis >= 0
        assert 0 <= r.wash_qty <= r.qty
        assert r.holding_start <= r.acquired <= r.sold
        if r.gain >= 0:
            assert r.disallowed == 0 and r.wash_qty == 0
        else:
            assert r.disallowed == -r.gain * r.wash_qty / r.qty
        if not r.kind.closes_shares:
            assert r.basis == 0 and r.gain > 0
    for symbol in ALL:
        lots = ledger.lots(symbol)
        # Date order is what FIFO and the wash-sale queries rely on.
        assert [lot.acquired for lot in lots] == sorted(lot.acquired for lot in lots)
        for lot in lots:
            assert lot.symbol == symbol and lot.qty > 0
            assert 0 <= lot.wash_adj <= lot.basis
            assert lot.holding_start <= lot.acquired
            assert (lot.wash_adj > 0) <= lot.is_replacement
            if not lot.is_replacement:
                assert lot.holding_start == lot.acquired


@settings(max_examples=examples(300), deadline=None)
@given(events)
def test_bounds_hold_after_every_event(sequence):
    play(sequence, check=bounded)


@settings(max_examples=examples(300), deadline=None)
@given(events)
def test_deferred_losses_come_back_once_everything_is_closed(sequence):
    """Close every position, wait, and the recognized total is the cash profit."""
    ledger, _ = play(sequence)
    end = START + timedelta(days=30 * 400)
    for n, symbol in enumerate(ledger.symbols()):
        # A sale, a cash merger and a write-off all have to release the deferral.
        (ledger.cash_merger, ledger.delist, lambda s, on, _: ledger.worthless(s, on))[n % 3](
            symbol, end, 7
        )
    assert ledger.basis() == 0 and ledger.lots() == []
    recognized = total(r.recognized for r in ledger.realizations)
    assert recognized == ledger.proceeds_received + ledger.capital_returned - ledger.cost_paid


@settings(max_examples=examples(300), deadline=None)
@given(events)
def test_wash_rule_only_defers_under_every_event(sequence):
    """With FIFO a ledger with the rule and one without sell the same shares.

    They then differ by exactly the disallowed losses still sitting in open
    lots: in basis, and in what has been recognized so far. Cash is the same.
    """

    def compare(pair: list[Ledger]) -> None:
        washed, plain = pair
        deferred = total(lot.wash_adj for lot in washed.lots())
        assert washed.basis() - plain.basis() == deferred
        assert (
            total(r.recognized for r in washed.realizations)
            - total(r.recognized for r in plain.realizations)
            == deferred
        )
        assert all(r.disallowed == 0 for r in plain.realizations)
        for name in ("cost_paid", "income_received"):
            assert getattr(washed, name) == getattr(plain, name)
        # A deferred loss shelters cash from being gain, so the split of cash
        # between proceeds and returned capital may differ; the sum may not.
        assert (
            washed.proceeds_received + washed.capital_returned
            == plain.proceeds_received + plain.capital_returned
        )

    washed, books = play(sequence, fifo=True)
    plain, plain_books = play(sequence, fifo=True, wash_sales=False)
    # A ticker change onto a symbol with a loss still inside its window is
    # refused, and only the ledger with the rule knows about such a loss. The
    # two then hold different things and there is nothing to compare.
    assume(books.shares == plain_books.shares)
    compare([washed, plain])


@settings(max_examples=examples(150), deadline=None)
@given(events, st.fractions(min_value=Fraction(1, 4), max_value=9, max_denominator=4))
def test_scaling_every_dollar_scales_every_result(sequence, k):
    def scaled(action):
        kind = action[0]
        if kind in ("buy", "sell"):
            return (*action[:3], action[3] * k, *action[4:])
        if kind in ("dividend", "return_of_capital", "cash_merger", "delist"):
            return (*action[:2], action[2] * k)
        if kind == "stock_merger":
            return (*action[:4], None if action[4] is None else action[4] * k)
        if kind == "mixed_merger":
            lieu = None if action[6] is None else action[6] * k
            return (*action[:4], action[4] * k, action[5] * k, lieu)
        return action

    base, _ = play(sequence)
    big, _ = play([(gap, aim, scaled(a)) for gap, aim, a in sequence])
    assert big.basis() == k * base.basis()
    assert [r.recognized for r in big.realizations] == [k * r.recognized for r in base.realizations]
    assert [r.kind for r in big.realizations] == [r.kind for r in base.realizations]
    assert big.income_received == k * base.income_received
    assert big.capital_returned == k * base.capital_returned
    assert [(lot.qty, lot.holding_start) for lot in big.lots()] == [
        (lot.qty, lot.holding_start) for lot in base.lots()
    ]
