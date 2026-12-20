"""Compute endpoints against the run's own tables, the ledger and the optimizer.

The account behind them is the run replayed through the engine; these tests
hold the replay to what the run recorded and the answers to independent sums.
"""

from __future__ import annotations

import pickle
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from openharvest.api import Store, compute
from openharvest.backtest.run import load_tables, read_manifest
from openharvest.interfaces import TradeList
from openharvest.lotbook import apply_trades, export_lots
from tests.test_api_support import case, get, request, run_id, runs_folder

EPOCH = date(1970, 1, 1).toordinal()


def tables(name: str) -> dict[str, pl.DataFrame]:
    return load_tables(runs_folder() / run_id(name))


@pytest.mark.parametrize("name", ["main", "threshold", "withdrawal", "many_lots", "quiet"])
def test_the_replayed_book_is_the_runs_own_final_lot_snapshot(name: str) -> None:
    run = run_id(name)
    snap = tables(name)["lot_snapshot"]
    last = snap.filter(pl.col("date") == snap["date"].max()).sort("lot_id")
    lots = get(f"/api/runs/{run}/lots")
    order = np.argsort(lots["lot_id"])
    assert np.array(lots["lot_id"])[order].tolist() == last["lot_id"].to_list()
    assert np.array(lots["sid"])[order].tolist() == last["sid"].to_list()
    assert np.array(lots["shares"])[order].tolist() == last["shares"].to_list()
    assert np.array(lots["basis"])[order].tolist() == last["basis"].to_list()
    assert np.array(lots["wash_adj"])[order].tolist() == last["wash_adj"].to_list()
    acquired = [d.toordinal() - EPOCH for d in last["acquired"]]
    assert np.array(lots["acquired"])[order].tolist() == acquired
    assert lots["day"] == str(snap["date"].max()) and lots["n"] == len(last)


def test_a_chosen_day_is_replayed_to_that_days_own_snapshot_and_value() -> None:
    run = run_id("main")
    t = tables("main")
    year_end = t["lot_snapshot"]["date"].min()  # the first year-end snapshot
    snap = t["lot_snapshot"].filter(pl.col("date") == year_end)
    lots = get(f"/api/runs/{run}/lots", day=str(year_end))
    assert sorted(lots["lot_id"]) == sorted(snap["lot_id"].to_list())
    assert sum(lots["basis"]) == pytest.approx(float(snap["basis"].sum()), rel=1e-12)
    row = t["daily"].filter(pl.col("date") == year_end).row(0, named=True)
    summary = get(f"/api/runs/{run}/summary", day=str(year_end))
    assert summary["value"] == pytest.approx(row["value"], rel=1e-9)
    assert summary["cash"] == pytest.approx(row["cash"], abs=0.01)
    assert summary["tax_saved"] is None  # only on the last day, when every year is in


def test_the_summary_agrees_with_the_manifest_and_the_tables() -> None:
    run = run_id("main")
    s = read_manifest(runs_folder() / run)["summary"]
    t = tables("main")
    got = get(f"/api/runs/{run}/summary")
    assert got["value"] == pytest.approx(s["value"], rel=1e-9)
    assert got["growth"] == pytest.approx(s["growth"] - 1) and got["names"] == s["names"]
    assert got["relative"] == pytest.approx(s["growth"] / s["index_growth"] - 1)
    assert got["tracking_error_realized"] == pytest.approx(s["tracking_error_realized"])
    assert got["lots"] == s["open_lots"] and got["dividends"] == pytest.approx(s["dividends"])
    net = got["realized_short"] + got["realized_long"]
    assert net == pytest.approx(s["gains_recognized"] - s["losses_recognized"])
    assert got["tax_paid"] == pytest.approx(s["taxes_paid"]) and got["costs"] == pytest.approx(
        s["costs"]
    )
    years = t["tax_year"]
    saved = float(years["dividends"].sum()) * 0.238 - float(years["tax"].sum())
    assert got["tax_saved"] == pytest.approx(saved) and got["carry_left"] == pytest.approx(
        s["carry_left"]
    )
    lots = get(f"/api/runs/{run}/lots")
    unrealized = sum(g for g in lots["gain"] if g is not None)
    assert got["unrealized_short"] + got["unrealized_long"] == pytest.approx(unrealized)
    assert got["value"] - got["cash"] == pytest.approx(sum(v for v in lots["value"] if v))


def test_lots_carry_term_gain_and_wash_status() -> None:
    lots = get(f"/api/runs/{run_id('main')}/lots")
    n = lots["n"]
    columns = [k for k, v in lots.items() if isinstance(v, list) and k != "sectors"]
    assert all(len(lots[c]) == n for c in columns), "columnar: every column has one entry a lot"
    for i in range(n):
        assert lots["long_term"][i] == (lots["days_to_long_term"][i] == 0)
        assert lots["gain"][i] == pytest.approx(lots["value"][i] - lots["basis"][i])
        assert lots["value"][i] == pytest.approx(lots["shares"][i] * lots["price"][i])
        assert 0 <= lots["sector"][i] < len(lots["sectors"])
        if lots["wash_if_sold"][i]:
            assert lots["wash_clear"][i] > lots["acquired"][i]
    assert lots["totals"]["at_loss"] == sum(g < 0 for g in lots["gain"])
    assert any(lots["wash_if_sold"]) and not all(lots["wash_if_sold"])


def test_a_held_security_with_no_price_is_carried_at_its_mark_and_said_to_be_stale() -> None:
    found = case("missing_price")
    lots = get(f"/api/runs/{found['run']}/lots", day=found["day"])
    stale = [i for i in range(lots["n"]) if lots["stale"][i]]
    assert stale and lots["totals"]["stale"] == len(stale)
    assert all(lots["price"][i] is not None and lots["value"][i] > 0 for i in stale)
    harvest = get(f"/api/runs/{found['run']}/harvest", day=found["day"])
    sids = {lots["sid"][i] for i in stale}
    marked = [b for s, b in zip(harvest["sid"], harvest["blocks"], strict=True) if s in sids]
    assert all(b & compute.NO_PRICE for b in marked)
    summary = get(f"/api/runs/{found['run']}/summary", day=found["day"])
    assert summary["stale_lots"] == len(stale)


def test_harvest_candidates_are_ranked_by_tax_value_with_their_blocks() -> None:
    run = run_id("main")
    h = get(f"/api/runs/{run}/harvest")
    lots = get(f"/api/runs/{run}/lots")
    assert h["n"] == h["totals"]["lots"] > 0
    assert h["tax_value"] == sorted(h["tax_value"], reverse=True)
    by_id = {lot: i for i, lot in enumerate(lots["lot_id"])}
    kappa = h["cost_rate"]
    for k, lot in enumerate(h["lot_id"]):
        i = by_id[lot]
        loss = lots["basis"][i] - lots["value"][i] * (1 - kappa)
        assert h["loss"][k] == pytest.approx(loss) and loss > 0
        rate = h["rates"]["long_term" if h["long_term"][k] else "short_term"]
        assert h["tax_value"][k] == pytest.approx(loss * rate)
        washed = bool(h["blocks"][k] & (compute.RECENT_PURCHASE | compute.GROUP_PURCHASE))
        assert washed == lots["wash_if_sold"][i] == (h["washing_shares"][k] > 0)
        assert (h["clear"][k] > 0) == washed
    free = [k for k in range(h["n"]) if h["blocks"][k] == 0]
    totals = h["totals"]
    assert totals["available"] == len(free) and totals["blocked"] == h["n"] - len(free)
    assert totals["tax_value_available"] == pytest.approx(sum(h["tax_value"][k] for k in free))
    assert 0 < len(free) < h["n"], "this run has both free and blocked candidates"


def test_the_wash_blocks_are_the_ledgers_own_verdict() -> None:
    """Selling a blocked lot in a copy of the ledger disallows the loss; a free one does not."""
    store = Store(runs_folder())
    account = store.account(run_id("main"))
    h = compute.harvest(account)
    book = account.book
    where = {int(lot): j for j, lot in enumerate(book.lot_id)}
    wash = compute.RECENT_PURCHASE | compute.GROUP_PURCHASE
    blocked = [int(lot) for lot, b in zip(h["lot_id"], h["blocks"], strict=True) if b & wash]
    free = [int(lot) for lot, b in zip(h["lot_id"], h["blocks"], strict=True) if b == 0]
    assert blocked and free
    for lots, washes in ((blocked[:5], True), (free[:5], False)):
        for lot in lots:
            ledger = pickle.loads(pickle.dumps(account.ledger))
            copy = export_lots(ledger, account.symbols, account.on)
            sells = np.zeros(copy.n_lots)
            sells[where[lot]] = copy.shares[where[lot]]
            order = TradeList(account.on, np.zeros(len(account.symbols)), sells, 0.0, 0.0)
            seen = ledger.n_realizations
            apply_trades(ledger, copy, order, np.nan_to_num(account.mark), cash=0)
            disallowed = sum(r.disallowed for r in ledger.realizations_since(seen))
            assert (disallowed > 0) == washes, (lot, washes, disallowed)


def test_when_every_loss_is_inside_a_wash_window_the_list_says_so() -> None:
    found = case("all_blocked")
    h = get(f"/api/runs/{found['run']}/harvest", day=found["day"])
    totals = h["totals"]
    assert totals["lots"] == found["lots"] > 0 and totals["available"] == 0
    assert totals["tax_value_available"] == 0 and totals["tax_value_blocked"] > 0
    assert totals["by_block"]["recent_purchase"]["lots"] == totals["lots"]
    assert totals["first_clear"] > found["day"]


def test_a_proposal_shows_before_and_after_and_adds_up() -> None:
    run = run_id("main")
    same = get(f"/api/runs/{run}/rebalance")
    # The run traded on its last day with these settings: there is nothing left to do.
    assert same["status"] == "ok" and same["trades"]["n"] == 0 and same["after"] == same["before"]
    r = get(f"/api/runs/{run}/rebalance", risk_aversion=2000)
    assert r["status"] == "ok" and r["reason"] == "" and r["trades"]["n"] > 0
    assert r["after"]["tracking_error"] < r["before"]["tracking_error"]
    drift = get(f"/api/runs/{run}/drift")
    assert r["before"]["tracking_error"] == pytest.approx(drift["tracking_error"])
    trades, lots = r["trades"], r["lots"]
    assert sum(trades["tax"]) == pytest.approx(r["tax"]["total"], abs=1e-6)
    assert sum(lots["tax"]) == pytest.approx(r["tax"]["total"], abs=1e-6)
    assert r["tax"]["short_term"] + r["tax"]["long_term"] == pytest.approx(r["tax"]["total"])
    assert sum(trades["cost"]) == pytest.approx(r["cost"])
    assert sum(trades["value"]) == pytest.approx(r["bought"] - r["sold"])
    cash = r["before"]["cash"] + r["sold"] - r["bought"] - r["cost"]
    assert r["after"]["cash"] == pytest.approx(cash)
    assert r["after"]["value"] == pytest.approx(r["before"]["value"] - r["cost"])
    assert r["turnover"] == pytest.approx((r["sold"] + r["bought"]) / r["before"]["value"])
    assert sum(trades["lots_sold"]) == lots["n"]
    assert r["objective"]["total"] <= r["objective"]["hold"] + 1e-12
    again = request(f"/api/runs/{run}/rebalance", {"risk_aversion": 2000})
    assert again.json() == r, "the same request gives the same answer"


def test_a_proposal_books_through_the_ledger_for_the_tax_it_predicted() -> None:
    store = Store(runs_folder())
    account = store.account(run_id("main"))
    r = compute.rebalance(account, {"risk_aversion": 2000.0})
    assert r["lots"]["n"] > 0 and r["bought"] > 0
    ledger = pickle.loads(pickle.dumps(account.ledger))
    book = export_lots(ledger, account.symbols, account.on)
    where = {int(lot): j for j, lot in enumerate(book.lot_id)}
    col = {int(s): i for i, s in enumerate(account.sid)}
    sells, buys = np.zeros(book.n_lots), np.zeros(len(account.symbols))
    for lot, shares in zip(r["lots"]["lot_id"], r["lots"]["shares"], strict=True):
        sells[where[int(lot)]] = shares
    for sid, shares in zip(r["trades"]["sid"], r["trades"]["bought"], strict=True):
        buys[col[int(sid)]] = shares
    order = TradeList(account.on, buys, sells, 0.0, 0.0)
    seen = ledger.n_realizations
    rate = account.spec.run.cost_rate
    change = apply_trades(ledger, book, order, account.prices, cash=account.cash, cost_rate=rate)
    booked = ledger.realizations_since(seen)
    tax = account.spec.tax
    paid = sum(
        float(x.recognized * (tax.long_term if x.long_term else tax.short_term)) for x in booked
    )
    assert paid == pytest.approx(r["tax"]["total"], abs=0.01)
    assert sum(float(x.disallowed) for x in booked) == 0
    assert account.cash + float(change) == pytest.approx(r["after"]["cash"], abs=0.01)


@pytest.mark.parametrize("status", ["relaxed", "fallback", "hold"])
def test_a_proposal_that_is_not_ok_says_why(status: str) -> None:
    found = case(status)
    r = get(f"/api/runs/{found['run']}/rebalance", day=found["day"], **found["settings"])
    assert r["status"] == status and r["reason"] == found["reason"] != ""
    for name, value in found["settings"].items():
        assert r["settings"][name] == value
    if status == "hold":
        assert r["trades"]["n"] == 0 and r["after"] == r["before"] | {"lots": r["after"]["lots"]}
    if status == "relaxed":
        assert r["relaxed"] and r["after"]["names"] < r["before"]["names"]


def test_negative_cash_is_reported_and_a_proposal_only_raises_cash() -> None:
    found = case("negative_cash")
    summary = get(f"/api/runs/{found['run']}/summary", day=found["day"])
    assert summary["cash"] == pytest.approx(found["cash"]) and summary["cash"] < 0
    r = get(f"/api/runs/{found['run']}/rebalance", day=found["day"])
    assert r["before"]["cash"] < 0 <= r["after"]["cash"]
    assert r["bought"] == 0 and r["sold"] > -found["cash"]


def test_drift_decomposes_the_forecast_tracking_variance() -> None:
    store = Store(runs_folder())
    account = store.account(run_id("main"))
    d = get(f"/api/runs/{run_id('main')}/drift")
    te = account.risk.tracking_error(account.weights, account.target)
    assert d["tracking_error"] == pytest.approx(te, rel=1e-9)
    assert d["tracking_error"] ** 2 == pytest.approx(d["tracking_variance"])
    assert sum(d["factors"]["share"]) + d["specific_share"] == pytest.approx(1.0)
    assert d["factor_share"] == pytest.approx(sum(d["factors"]["share"]))
    assert sum(d["names"]["share"]) == pytest.approx(1.0)
    assert sum(d["names"]["specific_share"]) == pytest.approx(d["specific_share"])
    assert d["factors"]["name"][0] == "market" and len(d["sectors"]["name"]) == 8
    active = np.array(d["factors"]["exposure"]) - np.array(d["factors"]["target"])
    assert np.allclose(active, d["factors"]["active"])
    # Sector weights are a partition of the stocks; cash is the rest.
    assert sum(d["sectors"]["weight"]) + d["cash_weight"] == pytest.approx(1.0)
    assert sum(d["sectors"]["target"]) == pytest.approx(1.0)
    shares = np.abs(d["names"]["share"])
    assert (np.diff(shares) <= 1e-15).all(), "largest contribution first"


def test_a_replayed_account_is_cached_and_a_damaged_cache_is_not_trusted(tmp_path: Path) -> None:
    run = run_id("threshold")
    first = Store(runs_folder(), tmp_path).account(run)
    assert first.how == "replayed"
    files = list(tmp_path.rglob("*.account"))
    assert len(files) == 1
    second = Store(runs_folder(), tmp_path).account(run)
    assert second.how == "cache" and second.value == first.value
    assert second.book.lot_id.tolist() == first.book.lot_id.tolist()
    raw = bytearray(files[0].read_bytes())
    raw[-10] ^= 1
    files[0].write_bytes(bytes(raw))
    third = Store(runs_folder(), tmp_path).account(run)
    assert third.how == "replayed" and third.value == first.value


def test_a_run_that_cannot_be_reproduced_is_refused_not_served(tmp_path: Path) -> None:
    import shutil

    run = run_id("threshold")
    shutil.copytree(runs_folder() / run, tmp_path / run)
    path = tmp_path / run / "daily.parquet"
    daily = pl.read_parquet(path)
    daily.with_columns(pl.col("value") + 5.0).write_parquet(path)
    from openharvest.api import create_app

    served = create_app(tmp_path)
    # The changed file no longer matches the hash recorded for it.
    response = request(f"/api/runs/{run}/lots", on=served)
    assert response.status_code == 409 and response.json()["error"]["code"] == "run_damaged"
