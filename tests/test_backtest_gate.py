"""The M6 gate for one backtest: tracking with tax off, the never-sell baseline, reproduction.

Each test states its tolerance and where it comes from. Markets are synthetic.
"""

from __future__ import annotations

import json
from datetime import date
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from openharvest.backtest import strategies, synth
from openharvest.backtest.engine import Engine, Result
from openharvest.backtest.run import (
    CHECKPOINT,
    COMPLETE,
    build_sources,
    execute,
    load_tables,
    read_manifest,
    verify,
)
from openharvest.backtest.spec import (
    ZERO_TAX,
    Flow,
    MarketSpec,
    RunConfig,
    RunSpec,
    StrategySpec,
    TaxConfig,
)
from openharvest.backtest.tables import REPRODUCIBLE

# Thirty index names, about nineteen months, every kind of corporate action.
BUSY = synth.SynthSpec(n_index=30, n_days=400, seed=3)


@pytest.fixture(scope="module")
def busy() -> synth.SynthMarket:
    return synth.make(BUSY)


def run(
    market: synth.SynthMarket,
    name: str,
    params: dict[str, Any] | None = None,
    *,
    tax: TaxConfig = ZERO_TAX,
    **config: Any,
) -> Result:
    params = dict(params or {})
    if "min_trade" in params:  # the floor is the run's, for every strategy alike
        config["min_trade"] = params.pop("min_trade")
    cfg = RunConfig(**config)
    optimizer = strategies.make(
        StrategySpec(name, params), tax=tax, cost_rate=cfg.cost_rate, min_trade=cfg.min_trade
    )
    return Engine(market.panel, market.index, market.risk, optimizer, tax, cfg).run()


# ------------------------------------------------------------- zero-tax tracking


def explained(result: Result) -> tuple[float, float, float]:
    """Sum over days of the account's return less the index's, and the two
    parts of it that are not a difference in holdings: trading cost, and the
    index return not earned on yesterday's cash.
    """
    d = result.tables["daily"]
    value, cash = d["value"].to_numpy(), d["cash"].to_numpy()
    excess = float((d["ret"].to_numpy() - d["index_ret"].to_numpy())[1:].sum())
    costs = float((d["cost"].to_numpy()[1:] / value[:-1]).sum())
    drag = float((cash[:-1] / value[:-1] * d["index_ret"].to_numpy()[1:]).sum())
    return excess, costs, drag


def test_with_tax_off_and_free_daily_trading_the_account_is_the_index(
    busy: synth.SynthMarket,
) -> None:
    # No cost, no minimum trade, a decision every day: the account holds the
    # index weights at every close, through every action and rebuild. What is
    # left is the share grid (a millionth of a share on 30 names) and float
    # rounding: under 1e-7 of growth over the run and 1e-7 of tracking error.
    result = run(busy, "index_tracker", {"min_trade": 0.0}, decide="daily")
    s = result.summary
    assert abs(s["tracking_difference"]) < 1e-7
    assert s["tracking_error_realized"] < 1e-7
    assert s["forecast_te_mean"] < 1e-6
    assert result.tables["daily"]["cash"].max() < 1.0  # type: ignore[operator]
    assert s["tax_due"] == 0.0 and s["liquidation_tax"] == 0.0
    assert s["liquidation_value"] == pytest.approx(s["value"])


def test_with_costs_the_shortfall_is_the_costs(busy: synth.SynthMarket) -> None:
    # Daily decisions at 5 bp a trade: the account trails the index by its
    # costs and by nothing else. Bound: 1e-6 summed over 400 days.
    result = run(
        busy, "index_tracker", {"min_trade": 0.0}, decide="daily", cost_rate=Fraction(5, 10000)
    )
    excess, costs, drag = explained(result)
    assert costs > 1e-4  # there is something to explain
    assert excess == pytest.approx(-costs - drag, abs=1e-6)
    assert result.summary["costs"] == pytest.approx(
        float(result.tables["trade"]["cost"].sum()), rel=1e-12
    )


@pytest.mark.parametrize("name", ["index_tracker", "tax_aware"])
def test_weekly_zero_tax_runs_track_within_a_stated_bound(
    busy: synth.SynthMarket, name: str
) -> None:
    # Weekly decisions at 5 bp. Between decisions dividends wait in cash and
    # weights drift after actions and rebuilds, so costs and cash drag no
    # longer explain everything. Bound on the rest: 20 bp a year (measured:
    # 6 bp for the tracker, 9 bp for the optimizer with every rate at zero);
    # realized tracking error under 25 bp (measured 8 and 9 bp).
    result = run(busy, name, cost_rate=Fraction(5, 10000))
    excess, costs, drag = explained(result)
    years = (len(result.tables["daily"]) - 1) / 252
    assert abs(excess + costs + drag) / years < 0.0020
    assert result.summary["tracking_error_realized"] < 0.0025
    assert result.statuses == {"ok": result.counters["decisions"]}
    assert result.summary["tax_due"] == 0.0


@pytest.mark.slow
def test_over_many_markets_nothing_leaks_between_decisions() -> None:
    # One market's unexplained shortfall is mostly luck: holdings differ a
    # little from the index between weekly decisions, and that difference
    # earns or loses a few basis points. A leak would show as a mean. Over 24
    # markets the mean is known to about 0.4 bp a year (measured: -0.6, with
    # a standard deviation of 2.0 across markets), so a steady loss or gain
    # of 3 bp a year anywhere in the bookkeeping fails this.
    rest = []
    for seed in range(24):
        market = synth.make(synth.SynthSpec(n_index=30, n_days=400, seed=seed))
        result = run(market, "index_tracker", cost_rate=Fraction(5, 10000))
        excess, costs, drag = explained(result)
        rest.append((excess + costs + drag) / (399 / 252))
    mean, spread = float(np.mean(rest)), float(np.std(rest, ddof=1))
    assert spread / np.sqrt(len(rest)) < 0.00008  # the yardstick is as fine as claimed
    assert abs(mean) < 0.00020, (mean, spread)


@pytest.mark.parametrize(
    ("name", "low", "high"), [("no_harvest", 0.85, 1.15), ("index_tracker", 0.85, 1.35)]
)
def test_realized_tracking_error_is_the_root_mean_square_of_the_forecasts(
    name: str, low: float, high: float
) -> None:
    # The synthetic market's risk model is the one its returns were drawn
    # from, so forecasts are right, and realized tracking error over a run is
    # the square root of the mean forecast *variance*. It is above the mean
    # forecast whenever the forecast changes over the run, as it does for an
    # account that drifts from the index year by year. (Measured here, realized
    # over root mean square: 0.98 and 0.99 for the never-sell account; 1.10
    # and 1.15 for the tracker, whose forecasts are taken right after it has
    # traded back to the index and miss the drift of the days in between.)
    for seed in (0, 1):
        market = synth.make(synth.SynthSpec(n_index=100, n_days=1260, seed=seed))
        tax = ZERO_TAX if name == "index_tracker" else TaxConfig()
        s = run(market, name, tax=tax, cost_rate=Fraction(5, 10000)).summary
        assert low < s["tracking_error_realized"] / s["forecast_te_rms"] < high
        assert s["forecast_te_mean"] < s["forecast_te_rms"]
    if name == "no_harvest":
        assert s["forecast_te_rms"] > 1.05 * s["forecast_te_mean"]


# ------------------------------------------------------------ never-sell baseline


def test_no_harvest_on_a_static_index_is_the_index_in_closed_form() -> None:
    # No actions, one index build, no flows: buying the index on the first
    # day and never trading again holds the index for good. Growth equals
    # the index's up to the cash the share grid leaves unspent on the first
    # day (25 names x a millionth of a share: under 5e-8 of the account),
    # nothing is realized, and selling
    # out costs exactly the tax on each lot's gain, worked out here from the
    # first-day trades and the last prices.
    spec = synth.plain(25, 420, seed=5, rebuild_every=100_000)
    market = synth.make(spec)
    tax = TaxConfig()
    result = run(market, "no_harvest", tax=tax, initial_cash=Fraction(250_000))

    s = result.summary
    assert s["growth"] == pytest.approx(s["index_growth"], rel=5e-8)
    assert result.tables["daily"]["cash"][0] < 250_000 * 5e-8
    assert s["realizations"] == 0 and s["tax_due"] == 0.0
    trades = result.tables["trade"]
    assert trades["date"].unique().to_list() == [market.panel.dates[0]]
    last = market.panel.close[-1]
    col = {int(sym): j for j, sym in enumerate(market.panel.symbols)}
    held_days = (market.panel.dates[-1] - market.panel.dates[0]).days
    rate = float(tax.long_term) if held_days > 365 else float(tax.short_term)
    assert rate == float(tax.long_term)  # 420 trading days is over a year
    gain = sum(
        shares * (last[col[sid]] - price)
        for sid, shares, price in zip(trades["sid"], trades["shares"], trades["price"], strict=True)
    )
    assert s["liquidation_tax"] == pytest.approx(rate * gain, rel=1e-9)
    assert s["liquidation_value"] == pytest.approx(s["value"] - rate * gain, rel=1e-9)
    assert s["value_after_tax_due"] == s["value"]


def never_sell_reference(
    market: synth.SynthMarket,
    *,
    initial: float,
    flows: dict[date, float],
    dividend_rate: float,
) -> dict[str, list[float]]:
    """A never-sell account, simulated the slow way in plain floats.

    Written without the engine, the ledger or the strategy: a dictionary of
    share counts, a cash number and a loop over days. The index is a basket
    of notional shares fixed on the first day (restated by splits); the
    account buys toward it with whatever cash it has at the end of each week
    and on days cash arrives.
    """
    panel = market.panel
    dates = panel.dates
    names = list(panel.symbols)
    first_weights = market.index.weights(0)
    basket = {
        s: first_weights[j] / panel.close[0, j] for j, s in enumerate(names) if first_weights[j] > 0
    }
    shares = dict.fromkeys(basket, 0.0)
    column = {s: j for j, s in enumerate(names)}
    actions: dict[date, list[tuple[str, str, float]]] = {}
    for a in market.panel.action_table.iter_rows(named=True):
        amount = a["ratio"] if a["kind"] in ("split", "stock_dividend") else a["cash"]
        actions.setdefault(a["ex_date"], []).append((str(a["sid"]), a["kind"], amount))
    cash, dividends = initial, 0.0
    out: dict[str, list[float]] = {"value": [], "cash": [], "tax_owed": []}
    for t, day in enumerate(dates):
        for symbol, kind, amount in actions.get(day, []):
            if symbol not in shares:
                continue
            if kind in ("split", "stock_dividend"):
                shares[symbol] *= amount
                basket[symbol] *= amount
            elif kind == "cash_dividend":
                cash += shares[symbol] * amount
                dividends += shares[symbol] * amount
            else:
                raise AssertionError(f"the reference does not model {kind}")
        cash += flows.get(day, 0.0)
        price = {s: float(panel.close[t, column[s]]) for s in shares}
        week_ends = t + 1 == len(dates) or dates[t + 1].isocalendar()[:2] != day.isocalendar()[:2]
        if t == 0 or week_ends or day in flows:
            value = cash + sum(shares[s] * price[s] for s in shares)
            index_value = sum(basket[s] * price[s] for s in shares)
            short = {
                s: max(basket[s] * price[s] / index_value * value - shares[s] * price[s], 0.0)
                for s in shares
            }
            total = sum(short.values())
            if total > 0 and cash > 0:
                scale = min(1.0, cash * (1 - 1e-9) / total)
                for s in shares:
                    bought = np.floor(short[s] * scale / price[s] * 1e6) / 1e6
                    shares[s] += bought
                    cash -= bought * price[s]
        out["value"].append(cash + sum(shares[s] * price[s] for s in shares))
        out["cash"].append(cash)
        out["tax_owed"].append(dividends * dividend_rate)
    return out


def test_no_harvest_matches_a_brute_force_never_sell_account() -> None:
    # Dividends, splits and stock dividends, monthly contributions, tax on
    # the dividends kept outside the account. Tolerance 1e-9 of value on
    # every one of 300 days: both sides round purchases down to a millionth
    # of a share, so only float summation order separates them.
    spec = synth.plain(
        12,
        300,
        seed=11,
        rebuild_every=100_000,
        dividend_payers=0.8,
        dividend_yield=0.03,
        splits=25.0,
        stock_dividends=10.0,
    )
    market = synth.make(spec)
    kinds = set(market.panel.action_table["kind"].to_list())
    assert kinds == {"cash_dividend", "split", "stock_dividend"}
    days = market.panel.dates
    flows = {days[40]: 20_000.0, days[111]: 35_000.0, days[222]: 5_000.0}
    tax = TaxConfig(pay_from_account=False)
    result = run(
        market,
        "no_harvest",
        {"min_trade": 0.0},
        tax=tax,
        initial_cash=Fraction(100_000),
        flows=tuple(Flow(d, Fraction(a)) for d, a in flows.items()),
    )
    reference = never_sell_reference(market, initial=100_000.0, flows=flows, dividend_rate=0.238)

    daily = result.tables["daily"]
    np.testing.assert_allclose(daily["value"].to_numpy(), reference["value"], rtol=1e-9)
    np.testing.assert_allclose(daily["cash"].to_numpy(), reference["cash"], rtol=1e-6, atol=1e-4)
    np.testing.assert_allclose(daily["tax_due"].to_numpy(), reference["tax_owed"], rtol=1e-9)
    assert result.summary["realizations"] == 0
    assert result.summary["value_after_tax_due"] == pytest.approx(
        reference["value"][-1] - reference["tax_owed"][-1], rel=1e-9
    )
    assert result.counters["actions_applied"] > 20


def test_small_purchases_are_gathered_into_few_names() -> None:
    spend = np.array([40.0, 0.0, 25.0, 20.0, 15.0])
    # 100 to spend, nothing under 30: three names would leave the third with
    # 20 x 100/85 = 23.5, so two share it in proportion to what they wanted.
    out = strategies.concentrate(spend, 30.0)
    assert out.tolist() == pytest.approx([100 * 40 / 65, 0.0, 100 * 25 / 65, 0.0, 0.0])
    # Nothing under 50: two names would leave the second with 38.5, so one.
    assert strategies.concentrate(spend, 50.0).tolist() == [100.0, 0.0, 0.0, 0.0, 0.0]
    assert strategies.concentrate(spend, 0.0) is spend
    assert strategies.concentrate(spend, 101.0).tolist() == [0.0] * 5
    assert strategies.concentrate(spend, 10.0).tolist() == spend.tolist()


# ------------------------------------------------------------------ reproduction


def spec_for(name: str = "threshold", **run_changes: Any) -> RunSpec:
    return RunSpec(
        market=MarketSpec(synth=synth.SynthSpec(n_index=15, n_days=160, seed=2)),
        strategy=StrategySpec(name),
        run=RunConfig(cost_rate=Fraction(5, 10000), checkpoint_every=50, **run_changes),
    )


def same_tables(a: dict[str, pl.DataFrame], b: dict[str, pl.DataFrame]) -> None:
    for table in REPRODUCIBLE:
        assert a[table].equals(b[table]), table


def test_a_run_is_reproduced_from_its_manifest(tmp_path: Path) -> None:
    first = execute(spec_for(), tmp_path / "a")
    manifest = json.loads((first.folder / "manifest.json").read_text(encoding="utf-8"))
    again = execute(RunSpec.from_json(manifest["spec"]), tmp_path / "b")

    assert again.run_id == first.run_id
    assert again.manifest["inputs"] == manifest["inputs"]
    same_tables(load_tables(first.folder), load_tables(again.folder))
    # Everything a reader needs to do that is in the manifest.
    for key in ("code", "spec", "seed", "inputs", "versions", "statuses", "counters", "seconds"):
        assert key in manifest, key
    assert set(manifest["code"]) >= {"git_sha", "dirty"}
    assert manifest["versions"]["python"] and manifest["versions"]["clarabel"]
    assert manifest["peak_rss_mb"] > 0
    assert manifest["rows"]["daily"] == 160
    assert manifest["optimizer"] is None
    assert execute(spec_for("tax_aware"), tmp_path / "c").manifest["optimizer"]["calls"] > 0


def test_a_different_parameter_is_a_different_run() -> None:
    assert spec_for().run_id() != spec_for(initial_cash=Fraction(2_000_000)).run_id()
    assert spec_for().run_id() != spec_for("no_harvest").run_id()
    assert spec_for().run_id() == RunSpec.from_json(json.loads(spec_for().canonical())).run_id()


@pytest.mark.parametrize("name", ["threshold", pytest.param("tax_aware", marks=pytest.mark.slow)])
def test_a_run_stopped_and_resumed_equals_one_that_ran_through(tmp_path: Path, name: str) -> None:
    spec = spec_for(name)
    straight = execute(spec, tmp_path / "straight")

    class Stop(Exception):
        pass

    def stop(day: int, last: int) -> None:
        if day == 120:
            raise Stop

    with pytest.raises(Stop):
        execute(spec, tmp_path / "stopped", progress=stop)
    partial = tmp_path / "stopped" / f"{spec.run_id()}.partial"
    assert (partial / CHECKPOINT).exists() and (partial / "FAILED.json").exists()
    assert verify(partial) is not None
    assert not (tmp_path / "stopped" / spec.run_id()).exists()

    resumed = execute(spec, tmp_path / "stopped")
    assert resumed.state == "resumed"
    # Checkpoints fall every 50 days: day 100 was the last one before the stop.
    days = build_sources(spec.market).market.dates
    assert resumed.manifest["resumed_at"] == [days[100].isoformat()]
    same_tables(load_tables(straight.folder), load_tables(resumed.folder))
    assert resumed.manifest["summary"] == straight.manifest["summary"]
    assert not (resumed.folder / CHECKPOINT).exists()
    assert not (resumed.folder / "FAILED.json").exists()


def test_a_checkpoint_from_another_run_is_not_picked_up(tmp_path: Path) -> None:
    spec, other = spec_for(), spec_for(initial_cash=Fraction(2_000_000))

    def stop(day: int, last: int) -> None:
        if day == 60:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        execute(other, tmp_path, progress=stop)
    theirs = tmp_path / f"{other.run_id()}.partial" / CHECKPOINT
    mine = tmp_path / f"{spec.run_id()}.partial"
    mine.mkdir()
    (mine / CHECKPOINT).write_bytes(theirs.read_bytes())
    outcome = execute(spec, tmp_path)
    assert outcome.state == "ran" and outcome.manifest["resumed_at"] == []
    # A checkpoint cut short on disk is ignored the same way.
    theirs.write_bytes(theirs.read_bytes()[:1000])
    assert execute(other, tmp_path).state == "ran"


def test_a_finished_run_is_kept_and_a_damaged_one_is_redone(tmp_path: Path) -> None:
    spec = spec_for("no_harvest")
    first = execute(spec, tmp_path)
    assert first.state == "ran" and verify(first.folder) is None
    kept = execute(spec, tmp_path)
    assert kept.state == "kept" and kept.result is None
    assert kept.manifest["started"] == first.manifest["started"]

    # A table changed after the run finished: found by its hash.
    path = first.folder / "trade.parquet"
    path.write_bytes(path.read_bytes()[:-20])
    assert verify(first.folder) == "trade.parquet does not match its recorded hash"
    redone = execute(spec, tmp_path)
    assert redone.state == "ran" and verify(redone.folder) is None
    assert redone.manifest["started"] != first.manifest["started"]

    # A folder with tables but no completion record is not a finished run.
    (redone.folder / COMPLETE).unlink()
    assert verify(redone.folder) == f"no readable {COMPLETE}"
    with pytest.raises(Exception, match="not a finished run"):
        load_tables(redone.folder)
    assert execute(spec, tmp_path).state == "ran"
    (redone.folder / "daily.parquet").unlink()
    assert verify(redone.folder) == "daily.parquet is missing"


def test_a_failed_run_says_why_and_leaves_nothing_that_looks_finished(tmp_path: Path) -> None:
    spec = RunSpec(
        market=MarketSpec(synth=synth.SynthSpec(n_index=15, n_days=160, seed=2)),
        strategy=StrategySpec("threshold", {"no_such_parameter": 1}),
    )
    with pytest.raises(TypeError):
        execute(spec, tmp_path)
    failed = json.loads(
        (tmp_path / f"{spec.run_id()}.partial" / "FAILED.json").read_text(encoding="utf-8")
    )
    assert "no_such_parameter" in failed["error"] and "Traceback" in failed["traceback"]
    assert not (tmp_path / spec.run_id()).exists()


def test_run_tables_meet_their_contracts_and_agree_with_each_other(tmp_path: Path) -> None:
    outcome = execute(spec_for("tax_aware", snapshots="year_end"), tmp_path)
    tables = load_tables(outcome.folder)  # validates each against its contract
    manifest = read_manifest(outcome.folder)
    daily, trade, real = tables["daily"], tables["trade"], tables["realization"]
    assert tables["run"]["run_id"].to_list() == [outcome.run_id]
    assert tables["run"]["params"][0] == spec_for("tax_aware", snapshots="year_end").canonical()
    # Every sale in the trade table is a realization of the same lot and size.
    sold = trade.filter(pl.col("shares") < 0)
    sales = real.filter(pl.col("kind") == "sale")
    assert len(sold) == len(sales)
    assert -sold["shares"].sum() == pytest.approx(sales["shares"].sum(), rel=1e-12)
    assert set(sold["lot_id"]) == set(sales["lot_id"])
    assert daily["cost"].sum() == pytest.approx(trade["cost"].sum(), rel=1e-9)
    assert daily["dividends"].sum() == pytest.approx(
        tables["dividend_income"]["amount"].sum(), rel=1e-9
    )
    # The last snapshot is the open lots at the end: it carries the end value.
    snap = tables["lot_snapshot"]
    assert snap["date"].max() == daily["date"][-1]
    assert manifest["summary"]["open_lots"] == len(
        snap.filter(pl.col("date") == snap["date"].max())
    )


def test_the_command_line_runs_checks_and_reruns_from_a_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from openharvest.backtest import __main__ as cli

    args = ["--strategy", "threshold", "--stocks", "10", "--days", "90", "--cost", "0.0005"]
    assert cli.main(["run", "--out", str(tmp_path / "a"), *args]) == 0
    out = capsys.readouterr().out
    # The three end values are named in words, and the caveat is printed.
    assert "less tax owed on what is realized" in out and "if everything were sold" in out
    assert "Synthetic prices" in out
    (folder,) = (tmp_path / "a").iterdir()
    assert cli.main(["check", str(folder)]) == 0
    capsys.readouterr()
    assert cli.main(["spec", *args]) == 0
    assert RunSpec.from_json(json.loads(capsys.readouterr().out)).run_id() == folder.name

    manifest = str(folder / "manifest.json")
    assert cli.main(["run", "--out", str(tmp_path / "b"), "--manifest", manifest]) == 0
    same_tables(load_tables(folder), load_tables(tmp_path / "b" / folder.name))
    (folder / "daily.parquet").unlink()
    assert cli.main(["check", str(folder)]) == 1
    assert "daily.parquet is missing" in capsys.readouterr().err
