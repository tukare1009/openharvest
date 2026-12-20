"""The tax path of a run, pinned.

Two kinds of test. Worked examples, one for each rule a change to the tax
code could break without any other test noticing. And a differential test:
runs over several tax years (settlements, long-term lots, carryforwards, both
conventions, rates that are all different) whose every tax figure is worked
out again here, from the run's own realization, dividend and lot tables, by a
calculation that shares no code with the engine.
"""

from __future__ import annotations

from datetime import date
from fractions import Fraction
from typing import Any

import numpy as np
import polars as pl
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from openharvest.backtest import strategies, synth
from openharvest.backtest.engine import ConservationError, Engine, Result, flow_schedule
from openharvest.backtest.spec import Flow, Recurring, RunConfig, StrategySpec, TaxConfig
from openharvest.backtest.taxes import chain, liquidation, year_tax
from openharvest.ledger import Ledger
from openharvest.schemas import SOLVE_STATUS
from tests.backtest_fixtures import D, Scripted, action, engine_for, hand_market, row, run_hand

ZERO = Fraction(0)

# Every rate different, so that using the wrong one shows.
RATES = {
    "short_term": Fraction(40, 100),
    "long_term": Fraction(20, 100),
    "ordinary": Fraction(35, 100),
    "dividend": Fraction(15, 100),
    "loss_cap": Fraction(3000),
}
NETTED = TaxConfig(convention="netted", **RATES)  # type: ignore[arg-type]
UNLIMITED = TaxConfig(convention="unlimited", **RATES)  # type: ignore[arg-type]


# ------------------------------------------------------------ worked examples

YEARS = [
    D("2023-01-03"),
    D("2023-06-01"),
    D("2024-02-01"),
    D("2024-04-15"),
    D("2024-06-03"),
    D("2025-04-15"),
    D("2025-06-02"),
]


def two_year_run(tax: TaxConfig, **config: Any) -> Result:
    # 2023: 1,000 A bought at 100; 2.00 a share paid in June; nothing sold.
    # 2024: A sold on 1 Feb at 110, long-term: gain 10,000. 1,000 B bought the
    #       same day at 50 and sold on 3 Jun at 44: short-term loss 6,000.
    hand = hand_market(
        YEARS,
        {1: [100, 100, 110, 110, 110, 110, 110], 2: [50, 50, 50, 50, 44, 44, 44]},
        actions=[action(1, 1, YEARS[1], "cash_dividend", cash=2.0)],
        weights={0: {1: 0.5, 2: 0.5}},
    )
    script = Scripted(
        {
            YEARS[0]: {"buy": {"1": 1000}},
            YEARS[2]: {"sell": {"1": 1000}, "buy": {"2": 1000}},
            YEARS[4]: {"sell": {"2": 1000}},
        }
    )
    return run_hand(hand, script, tax=tax, decide="daily", initial_cash=100_000, **config)


def test_dividends_are_taxed_at_their_own_rate_under_both_conventions() -> None:
    # 2023 holds only the dividend: 2,000 at 15% = 300, whatever the convention.
    # (At the long-term rate it would be 400; dropped, it would be 0.)
    for tax in (NETTED, UNLIMITED):
        result = two_year_run(tax)
        y23 = row(result, "tax_year", year=2023)
        assert (y23["dividends"], y23["tax"]) == (2000.0, 300.0), tax.convention
        assert y23["settled"] == YEARS[3] and y23["from_account"] is True
        assert result.tables["daily"]["tax_paid"][3] == 300.0


def test_netting_a_long_gain_against_a_short_loss() -> None:
    # 2024 netted: +10,000 long and -6,000 short leave 4,000, taxed as the long
    # gain it is: 800. Unlimited: 10,000 x 20% - 6,000 x 40% = -400.
    netted = row(two_year_run(NETTED), "tax_year", year=2024)
    assert (netted["long_term"], netted["short_term"], netted["tax"]) == (10_000.0, -6000.0, 800.0)
    assert row(two_year_run(UNLIMITED), "tax_year", year=2024)["tax"] == -400.0


def test_booked_tax_uses_each_lots_own_rate() -> None:
    # The decision on 1 Feb 2024 realizes a long-term gain of 10,000: 2,000 of
    # tax at 20% (4,000 if the short-term rate were used for everything). The
    # one on 3 Jun realizes a short-term loss of 6,000: -2,400.
    daily = two_year_run(UNLIMITED).tables["daily"]
    assert daily["booked_tax"][2] == 2000.0 and daily["booked_tax"][4] == -2400.0


def test_a_carryforward_reaches_the_next_years_and_the_liquidation() -> None:
    # 2023: 1,000 A at 100 sold at 80: short loss 20,000. 3,000 used against
    #   ordinary income at 35% (-1,050), 17,000 carried.
    # 2024: 1,000 B at 50 sold at 55: short gain 5,000, all offset; another
    #   3,000 of the 12,000 left is used (-1,050), 9,000 carried.
    # 2025: nothing sold; 1,000 C bought at 10 and worth 14 at the end.
    days = [D("2023-01-03"), D("2023-06-01"), D("2024-06-03"), D("2025-02-03"), D("2025-06-02")]
    hand = hand_market(
        days,
        {
            1: [100, 80, 80, 80, 80],
            2: [50, 50, 55, 55, 55],
            3: [10, 10, 10, 10, 14],
        },
        weights={0: {1: 0.4, 2: 0.3, 3: 0.3}},
    )
    script = Scripted(
        {
            days[0]: {"buy": {"1": 1000}},
            days[1]: {"sell": {"1": 1000}, "buy": {"2": 1000}},
            days[2]: {"sell": {"2": 1000}},
            days[3]: {"buy": {"3": 1000}},
        }
    )
    result = run_hand(hand, script, tax=NETTED, decide="daily", initial_cash=200_000)

    rows = result.tables["tax_year"].sort("year").to_dicts()
    assert [(r["year"], r["tax"], r["carry_in_short"], r["carry_out_short"]) for r in rows] == [
        (2023, -1050.0, 0.0, 17_000.0),
        (2024, -1050.0, 17_000.0, 9000.0),
        (2025, -1050.0, 9000.0, 6000.0),
    ]
    # Each year starts with what the year before left.
    for before, after in zip(rows, rows[1:], strict=False):
        assert after["carry_in_short"] == before["carry_out_short"]
        assert after["carry_in_long"] == before["carry_out_long"]
    # What is left at the end is reported on the last year and nowhere valued.
    assert [r["carry_left"] for r in rows] == [0.0, 0.0, 6000.0]
    s = result.summary
    assert s["carry_left"] == 6000.0
    # 2023 and 2024 settled on the first days on or after 15 April (3 Jun 2024,
    # 3 Feb... no: 2 Jun 2025); 2025 is owed.
    assert s["taxes_paid"] == -2100.0 and s["tax_due"] == -1050.0
    # Selling everything: C's gain of 4,000 is short-term and meets the 9,000
    # carried into 2025. 5,000 of loss is left: 3,000 used (-1,050), 2,000 on.
    # Ignoring the carryforward, the gain would cost 1,600.
    assert s["liquidation_tax"] == -1050.0
    assert s["carry_left_after_liquidation"] == 2000.0
    assert s["liquidation_value"] == s["cash"] + 14_000 + 1050.0
    # Under the other convention nothing is carried, ever.
    other = run_hand(hand, script, tax=UNLIMITED, decide="daily", initial_cash=200_000)
    carried = other.tables["tax_year"].select(
        "carry_in_short", "carry_in_long", "carry_out_short", "carry_out_long", "carry_left"
    )
    assert carried.to_numpy().sum() == 0.0 and other.summary["carry_left"] == 0.0


def test_chain_carries_each_year_into_the_next() -> None:
    f = Fraction
    results = {
        2020: (f(-10_000), f(0), f(0)),
        2021: (f(1000), f(0), f(0)),
        2022: (f(0), f(0), f(0)),
    }
    rows = chain(NETTED, range(2020, 2023), results, {}, f(0), f(0))
    assert [(r.carry_in_short, r.carry_out_short, r.tax) for r in rows] == [
        (0, 7000, -1050),
        (7000, 3000, -1050),  # 1,000 - 7,000 = -6,000: 3,000 used, 3,000 on
        (3000, 0, -1050),
    ]
    # A long-term carryforward keeps its character.
    rows = chain(NETTED, range(2020, 2022), {2020: (f(0), f(-5000), f(0))}, {}, f(0), f(0))
    assert (rows[0].carry_out_long, rows[1].carry_in_long, rows[1].carry_out_long) == (
        2000,
        2000,
        0,
    )


def test_one_year_of_tax_in_each_case() -> None:
    def tax(cfg: TaxConfig, short: int, long: int, dividends: int = 0) -> Fraction:
        z = Fraction(0)
        return year_tax(
            cfg, 2024, Fraction(short), Fraction(long), z, Fraction(dividends), z, z
        ).tax

    assert tax(NETTED, 1000, 2000) == 400 + 400
    assert tax(NETTED, -1000, 2000) == 200  # net 1,000 long
    assert tax(NETTED, 2000, -1000) == 400  # net 1,000 short
    assert tax(NETTED, -2000, -2000) == -1050  # capped at 3,000
    assert tax(NETTED, 0, 0, 1000) == 150
    assert tax(NETTED, -2000, -2000, 1000) == -1050 + 150
    assert tax(UNLIMITED, -2000, -2000, 1000) == -800 - 400 + 150


def test_liquidation_separates_long_from_short_and_takes_costs() -> None:
    ledger = Ledger()
    ledger.buy("1", D("2023-01-03"), 10, 100)
    ledger.buy("1", D("2024-06-03"), 10, 100)
    ledger.buy("2", D("2024-06-03"), 10, 50)  # no price: worth nothing
    proceeds, short, long = liquidation(
        ledger.lots(), {"1": Fraction(120)}, D("2024-12-02"), Fraction(1, 100)
    )
    assert proceeds == 2 * 1188
    assert long == 1188 - 1000 and short == (1188 - 1000) + (0 - 500)


# ------------------------------------------------------- rules around the tax


def test_the_index_level_starts_at_one_on_the_runs_first_day() -> None:
    days = [D(f"2024-01-{d:02d}") for d in (2, 3, 4, 5, 8)]
    hand = hand_market(days, {1: [100, 110, 121, 121, 133.1]})
    result = run_hand(hand, "no_harvest", decide="daily", start=days[2])
    daily = result.tables["daily"]
    assert daily["date"][0] == days[2]
    assert daily["index_level"].to_list() == pytest.approx([1.0, 1.0, 1.1])
    assert hand.index.level[2] == pytest.approx(1.21)  # the market's own level is not 1 there


def test_no_harvest_does_not_buy_into_a_wash_sale() -> None:
    # A withdrawal forces a sale at a loss; cash arrives two days later. The
    # strategy buys the other stock and leaves the one it just sold at a loss,
    # so nothing is disallowed.
    days = [D(f"2024-01-{d:02d}") for d in (2, 3, 4, 5, 8)]
    hand = hand_market(
        days, {1: [100, 90, 90, 90, 90], 2: [50] * 5}, weights={0: {1: 1.0}, 2: {1: 0.5, 2: 0.5}}
    )
    result = run_hand(
        hand,
        "no_harvest",
        decide="daily",
        initial_cash=10_000,
        flows=(Flow(days[1], Fraction(-4500)), Flow(days[3], Fraction(4500))),
    )
    assert result.summary["losses_recognized"] == pytest.approx(500.0, abs=0.01)
    assert result.summary["disallowed"] == 0.0
    buys = result.tables["trade"].filter((pl.col("shares") > 0) & (pl.col("date") >= days[1]))
    assert set(buys["sid"].to_list()) == {2}


def test_a_merger_into_a_security_the_market_lacks_pays_the_last_close() -> None:
    days = [D(f"2024-01-{d:02d}") for d in (2, 3, 4, 5)]
    hand = hand_market(
        days,
        {1: [40, 42, None, None], 2: [5] * 4},
        actions=[action(1, 1, days[2], "merger_stock", ratio=3.0, other_sid=99)],
    )
    result = run_hand(
        hand, Scripted({days[0]: {"buy": {"1": 10}}}), decide="daily", initial_cash=400
    )
    paid = row(result, "realization")
    assert (paid["proceeds"], paid["basis"]) == (420.0, 400.0)
    assert result.tables["daily"]["value"].to_list() == [400, 420, 420, 420]
    assert hand.panel.total_return[2, 0] == 0.0


def test_a_flagged_return_of_capital_is_not_applied() -> None:
    days = [D(f"2024-01-{d:02d}") for d in (2, 3, 4, 5)]
    hand = hand_market(
        days,
        {1: [100, 100, 100, 100]},
        actions=[
            action(1, 1, days[2], "return_of_capital", cash=30.0, source="v:suspect_distribution")
        ],
    )
    result = run_hand(
        hand, Scripted({days[0]: {"buy": {"1": 10}}}), decide="daily", initial_cash=1000
    )
    (lot,) = result.ledger.lots("1")
    assert (lot.qty, lot.basis) == (10, 1000)
    assert result.tables["daily"]["cash"].to_list() == [0.0] * 4
    assert result.ledger.capital_returned == 0


def test_a_recurring_flow_on_the_last_day_is_paid() -> None:
    # The run ends on the first trading day of March: that month's flow counts.
    days = [D("2024-01-30"), D("2024-01-31"), D("2024-02-01"), D("2024-02-29"), D("2024-03-01")]
    hand = hand_market(days, {1: [10] * 5})
    cfg = RunConfig(recurring=(Recurring(Fraction(100)),))
    assert flow_schedule(hand.panel, cfg) == {2: 100, 4: 100}
    result = run_hand(hand, "no_harvest", decide="daily", recurring=(Recurring(Fraction(100)),))
    assert result.tables["daily"]["flow"].to_list() == [0, 0, 100, 0, 100]
    assert result.summary["flows_in"] == 200.0


def test_a_spin_off_basis_split_by_value_counts_the_ratio() -> None:
    # Parent 80, child 40, a quarter of a child per share: the child is worth
    # 10 a parent share, 1/9 of the two together. Not 40/120.
    days = [D(f"2024-01-{d:02d}") for d in (2, 3, 4, 5)]
    hand = hand_market(
        days,
        {1: [90, 90, 80, 80], 2: [None, None, 40, 40]},
        actions=[action(1, 1, days[2], "spin_off", ratio=0.25, other_sid=2)],
    )
    result = run_hand(
        hand, Scripted({days[0]: {"buy": {"1": 36}}}), decide="daily", initial_cash=3240
    )
    parent, child = result.ledger.lots("1")[0], result.ledger.lots("2")[0]
    assert child.qty == 9 and parent.basis + child.basis == 3240
    assert float(child.basis) == pytest.approx(360.0, rel=1e-12)


# -------------------------------------------- the ties between cash, records and tax


def two_stock_engine(**config: Any) -> Engine:
    days = [D(f"2024-01-{d:02d}") for d in (2, 3, 4, 5, 8, 9)]
    hand = hand_market(
        days,
        {1: [10, 11, 12, 11, 12, 13], 2: [20, 20, 21, 22, 21, 20]},
        actions=[action(1, 1, days[3], "cash_dividend", cash=0.25)],
        weights={0: {1: 0.5, 2: 0.5}},
    )
    script = Scripted(
        {
            days[0]: {"buy": {"1": 500, "2": 250}},
            days[2]: {"sell": {"1": 200}},
            days[4]: {"sell": {"2": 100}},
        }
    )
    return engine_for(hand, script, decide="daily", initial_cash=10_000, **config)


def test_proceeds_the_ledger_received_are_the_proceeds_its_records_show(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The ledger credits the right cash but writes 90% of it into the
    # realization record, which is what tax is computed from. Cash, shares and
    # basis all still agree; the proceeds do not.
    real_close = Ledger._close

    def short_record(self: Ledger, *args: Any, **kwargs: Any) -> Any:
        before = len(self._realizations)
        out = real_close(self, *args, **kwargs)
        for r in self._realizations[before:]:
            r.proceeds = r.proceeds * Fraction(9, 10)
        return out

    engine = two_stock_engine()
    monkeypatch.setattr(Ledger, "_close", short_record)
    with pytest.raises(ConservationError, match="proceeds do not reconcile"):
        engine.run()


def test_proceeds_are_tied_to_the_engines_own_flows() -> None:
    engine = two_stock_engine()

    def lose(done: int, last: int) -> None:
        if done == 2:
            engine.state.proceeds -= 1

    with pytest.raises(ConservationError, match="proceeds do not reconcile"):
        engine.run(progress=lose)


def test_a_years_dividends_are_checked_against_the_ledgers_income_records() -> None:
    # The engine's running dividend total is what the tax uses. Put 100 into it
    # that the ledger never recorded: the year's settlement finds it...
    days = [D("2023-06-01"), D("2023-06-02"), D("2024-04-15"), D("2024-04-16")]
    hand = hand_market(
        days, {1: [10] * 4}, actions=[action(1, 1, days[1], "cash_dividend", cash=0.5)]
    )
    engine = engine_for(hand, "no_harvest", decide="daily")

    def add(done: int, last: int) -> None:
        if done == 1:
            engine.state.dividends[2023] += 100

    with pytest.raises(ConservationError, match="dividends for 2023 differ"):
        engine.run(progress=add)
    # ...and when the run ends before the settlement, the final check does.
    engine = engine_for(hand, "no_harvest", decide="daily", end=days[1])
    with pytest.raises(ConservationError, match="tax inputs for 2023 do not reconcile"):
        engine.run(progress=lambda done, last: add(done, last))


def test_a_years_results_are_checked_against_the_realization_records() -> None:
    engine = two_stock_engine()

    def tilt(done: int, last: int) -> None:
        if done == last:
            sums = engine.state.mirror.year[2024]
            sums[0] += 5
            sums[1] -= 5  # short and long swapped by 5: totals unchanged

    with pytest.raises(ConservationError, match="tax inputs for 2024 do not reconcile"):
        engine.run(progress=tilt)


# ------------------------------------------- several years against a second opinion


def reference_year(
    short: Fraction, long: Fraction, carry_s: Fraction, carry_l: Fraction, convention: str
) -> tuple[Fraction, Fraction, Fraction]:
    """Tax on one year's results, and the two carryforwards out. Written from
    the rule, not from the code: carried losses join their own kind; a loss of
    one kind first absorbs a gain of the other; what is left of losses is
    deductible up to the cap, short-term first, and the rest carries."""
    r = RATES
    if convention == "unlimited":
        return short * r["short_term"] + long * r["long_term"], Fraction(0), Fraction(0)
    s, lg = short - carry_s, long - carry_l
    if s < 0 < lg:
        moved = min(-s, lg)
        s, lg = s + moved, lg - moved
    elif lg < 0 < s:
        moved = min(-lg, s)
        s, lg = s - moved, lg + moved
    if s >= 0 and lg >= 0:
        return s * r["short_term"] + lg * r["long_term"], Fraction(0), Fraction(0)
    loss_s, loss_l = max(-s, Fraction(0)), max(-lg, Fraction(0))
    use_s = min(loss_s, r["loss_cap"])
    use_l = min(loss_l, r["loss_cap"] - use_s)
    return -(use_s + use_l) * r["ordinary"], loss_s - use_s, loss_l - use_l


def after_one_year(start: date, sold: date) -> bool:
    try:
        anniversary = start.replace(year=start.year + 1)
    except ValueError:
        anniversary = date(start.year + 1, 3, 1)
    return sold > anniversary


def second_opinion(market: synth.SynthMarket, result: Result, tax: TaxConfig) -> dict[str, Any]:
    """Every tax figure of a run, from its tables and the closes alone."""
    f = Fraction
    reals = result.tables["realization"]
    income = result.tables["dividend_income"]
    daily = result.tables["daily"]
    first, last = daily["date"][0], daily["date"][-1]
    by_year: dict[int, list[Fraction]] = {
        y: [f(0), f(0), f(0)] for y in range(first.year, last.year + 1)
    }
    for r in reals.iter_rows(named=True):
        recognized = f(r["proceeds"]) - f(r["basis"]) + f(r["disallowed"])
        by_year[r["sold"].year][1 if r["long_term"] else 0] += recognized
    for r in income.iter_rows(named=True):
        by_year[r["date"].year][2] += f(r["amount"])

    def bills(extra_short: Fraction = ZERO, extra_long: Fraction = ZERO) -> list[dict[str, Any]]:
        out = []
        carry_s = carry_l = f(0)
        for year in sorted(by_year):
            short, long, dividends = by_year[year]
            if year == last.year:
                short, long = short + extra_short, long + extra_long
            gains, out_s, out_l = reference_year(short, long, carry_s, carry_l, tax.convention)
            out.append(
                {
                    "year": year,
                    "tax": gains + dividends * RATES["dividend"],
                    "carry_in": (carry_s, carry_l),
                    "carry_out": (out_s, out_l),
                }
            )
            carry_s, carry_l = out_s, out_l
        return out

    # Selling every open lot at the last usable close, after costs.
    close = market.panel.close
    column = {int(s): j for j, s in enumerate(market.panel.symbols)}
    lots = result.tables["lot_snapshot"].filter(pl.col("date") == last)
    rate = f(5, 10000)
    proceeds = extra_s = extra_l = f(0)
    for lot in lots.iter_rows(named=True):
        series = close[: len(daily) + market.panel.dates.index(first), column[lot["sid"]]]
        seen = series[np.isfinite(series)]
        worth = f(lot["shares"]) * f(float(seen[-1]) if len(seen) else 0.0) * (1 - rate)
        proceeds += worth
        if after_one_year(lot["holding_start"], last):
            extra_l += worth - f(lot["basis"])
        else:
            extra_s += worth - f(lot["basis"])
    return {
        "years": bills(),
        "sold": bills(extra_s, extra_l),
        "proceeds": proceeds,
    }


def multi_year(
    seed: int, strategy: str, convention: str, withdraw: int
) -> tuple[Any, Result, TaxConfig]:
    spec = synth.SynthSpec(n_index=12, n_days=860, seed=seed, rebuild_every=42)
    market = synth.make(spec)
    tax = TaxConfig(convention=convention, **RATES)  # type: ignore[arg-type]
    days = market.panel.dates
    cfg = RunConfig(
        cost_rate=Fraction(5, 10000),
        initial_cash=Fraction(300_000),
        flows=(Flow(days[500], Fraction(-withdraw)),) if withdraw else (),
        checkpoint_every=0,
    )
    optimizer = strategies.make(
        StrategySpec(strategy), tax=tax, cost_rate=cfg.cost_rate, min_trade=cfg.min_trade
    )
    return market, Engine(market.panel, market.index, market.risk, optimizer, tax, cfg).run(), tax


def agree(market: Any, result: Result, tax: TaxConfig) -> dict[str, bool]:
    want = second_opinion(market, result, tax)
    rows = result.tables["tax_year"].sort("year").to_dicts()
    daily = result.tables["daily"]
    assert [r["year"] for r in rows] == [y["year"] for y in want["years"]]
    near = lambda x: pytest.approx(float(x), rel=1e-9, abs=1e-6)  # noqa: E731
    settled = 0.0
    for got, ref in zip(rows, want["years"], strict=True):
        assert got["tax"] == near(ref["tax"]), got["year"]
        assert (got["carry_in_short"], got["carry_in_long"]) == tuple(map(near, ref["carry_in"]))
        assert (got["carry_out_short"], got["carry_out_long"]) == tuple(map(near, ref["carry_out"]))
        if got["settled"] is not None:
            paid = daily.filter(pl.col("date") == got["settled"])["tax_paid"][0]
            assert paid == near(ref["tax"])
            assert got["settled"] >= date(got["year"] + 1, 4, 15) and got["from_account"]
            settled += float(ref["tax"])
    s = result.summary
    owed = sum(
        float(y["tax"])
        for y, got in zip(want["years"], rows, strict=True)
        if got["settled"] is None
    )
    assert s["taxes_paid"] == near(settled) and daily["tax_paid"].sum() == near(settled)
    assert s["tax_due"] == near(owed) and daily["tax_due"][-1] == near(owed)
    assert s["value_after_tax_due"] == near(s["value"] - owed)
    sold = sum(
        float(y["tax"]) for y, got in zip(want["sold"], rows, strict=True) if got["settled"] is None
    )
    assert s["liquidation_tax"] == near(sold)
    assert s["liquidation_value"] == near(s["cash"] + float(want["proceeds"]) - sold)
    last_out = want["years"][-1]["carry_out"]
    assert s["carry_left"] == near(sum(last_out)) == near(rows[-1]["carry_left"])
    # The contract's own statements.
    assert daily["index_level"][0] == 1.0
    assert set(daily["status"].drop_nulls().unique().to_list()) <= set(SOLVE_STATUS)
    reals = result.tables["realization"]
    return {
        "settlements": sum(r["settled"] is not None for r in rows) >= 2,
        "long_term": bool(reals["long_term"].any()),
        "carried": any(sum(y["carry_out"]) > 0 for y in want["years"]),
    }


@pytest.mark.parametrize("convention", ["netted", "unlimited"])
@pytest.mark.parametrize("strategy", ["threshold", "index_tracker", "tax_aware"])
def test_three_tax_years_agree_with_a_second_opinion(strategy: str, convention: str) -> None:
    seen = agree(*multi_year(3, strategy, convention, withdraw=120_000))
    assert seen["settlements"] and seen["long_term"]
    # A harvester on its own carries losses forward; with unlimited outside
    # gains nothing is ever carried.
    if strategy == "threshold":
        assert seen["carried"] is (convention == "netted")


@pytest.mark.slow
@settings(
    max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow], derandomize=True
)
@given(
    seed=st.integers(0, 500),
    strategy=st.sampled_from(["threshold", "index_tracker", "no_harvest", "tax_aware"]),
    convention=st.sampled_from(["netted", "unlimited"]),
    withdraw=st.sampled_from([0, 60_000, 200_000]),
)
def test_tax_years_agree_with_a_second_opinion_many(
    seed: int, strategy: str, convention: str, withdraw: int
) -> None:
    agree(*multi_year(seed, strategy, convention, withdraw))
