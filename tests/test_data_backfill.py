"""The resumable price backfill, reconciliation and the quality report, end to end
on a tiny invented market with a scripted vendor. No network."""

from __future__ import annotations

import gzip
import json
from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from openharvest.data import backfill, build, http, lock, reconcile, report, tiingo
from openharvest.data.master import CompanyLinks, Registry, primary_sid
from openharvest.data.paths import Layout
from openharvest.data.tradingdays import is_trading_day
from openharvest.schemas import (
    CORPORATE_ACTION,
    FUNDAMENTAL_PIT,
    PRICE_DAILY,
    SECURITY,
    TICKER_HISTORY,
)
from tests.data_fixtures import D, companies_frame, company, filing, filings_frame

BIG, SMALL, DEAD, REUSED = 1000, 2000, 3000, 4000
NOW = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)
TODAY = date(2026, 12, 18)


def price_csv(
    first: date,
    last: date,
    *,
    level: float = 50.0,
    split_on: date | None = None,
    dividend_on: date | None = None,
) -> bytes:
    lines = ["date,open,high,low,close,volume,divCash,splitFactor"]
    day, price = first, level
    while day <= last:
        if is_trading_day(day):
            split = 2.0 if day == split_on else 1.0
            price = price / split
            cash = 0.25 if day == dividend_on else 0.0
            lines.append(f"{day},{price},{price + 1},{price - 1},{price},1000,{cash},{split}")
            price += 0.01
        day += timedelta(days=1)
    return ("\n".join(lines) + "\n").encode()


def float_fact(cik: int, year: int, value: float, concept: str = "PublicFloat") -> tuple:
    end = date(year, 6, 30)
    accepted = datetime(year + 1, 2, 20, 21, 0, tzinfo=UTC)
    return (
        primary_sid(cik),
        concept,
        end,
        end,
        accepted,
        f"{cik:010d}-{year % 100 + 1:02d}-000001",
        date(year + 1, 2, 22),
        value,
        "USD" if concept != "SharesOutstanding" else "shares",
        "10-K",
        False,
    )


@pytest.fixture
def market(tmp_path):
    """A data root with a master, fundamentals and a vendor list for four companies."""
    layout = Layout(tmp_path)
    layout.master.mkdir(parents=True)
    layout.fundamentals.mkdir(parents=True)
    layout.sec_cache.mkdir(parents=True)
    security = pl.DataFrame(
        [
            (
                primary_sid(BIG),
                BIG,
                None,
                "Big Corp",
                "common",
                3570,
                "NYSE",
                D("2010-01-04"),
                None,
                None,
            ),
            (
                primary_sid(SMALL),
                SMALL,
                None,
                "Small Corp",
                "common",
                3570,
                "NYSE",
                D("2010-01-04"),
                None,
                None,
            ),
            (
                primary_sid(DEAD),
                DEAD,
                None,
                "Dead Corp",
                "common",
                3570,
                "NYSE",
                D("2010-01-04"),
                D("2015-06-30"),
                "acquired",
            ),
            (
                primary_sid(REUSED),
                REUSED,
                None,
                "Reused Corp",
                "common",
                3570,
                "NYSE",
                D("2010-01-04"),
                D("2014-03-31"),
                "acquired",
            ),
            (
                primary_sid(BIG) + 1,
                BIG,
                None,
                "Big Corp",
                "preferred",
                3570,
                "NYSE",
                None,
                None,
                None,
            ),
        ],
        schema=SECURITY.schema(),
        orient="row",
    )
    SECURITY.conform(security).write_parquet(layout.master / "security.parquet")
    links = [
        (primary_sid(BIG), "BIG", "BIG", D("2010-01-04"), TODAY, "snapshot", "confirmed", False),
        (primary_sid(SMALL), "SML", "SML", D("2010-01-04"), TODAY, "snapshot", "confirmed", False),
        (
            primary_sid(DEAD),
            "DEAD",
            "DEAD",
            D("2010-01-04"),
            D("2015-06-30"),
            "instance_prefix",
            "provisional",
            False,
        ),
        (
            primary_sid(REUSED),
            "RUSE",
            "RUSE",
            D("2010-01-04"),
            D("2014-03-31"),
            "instance_prefix",
            "provisional",
            False,
        ),
        (
            primary_sid(BIG) + 1,
            "BIG-PA",
            "BIG-P-A",
            D("2012-01-04"),
            TODAY,
            "snapshot",
            "confirmed",
            False,
        ),
        (
            primary_sid(SMALL),
            "OLDS",
            "OLDS",
            D("1999-01-04"),
            D("2009-12-31"),
            "former_ticker",
            "provisional",
            True,
        ),
    ]
    from openharvest.data.master import TICKER_MAP_SCHEMA

    pl.DataFrame(links, schema=TICKER_MAP_SCHEMA, orient="row").write_parquet(
        layout.master / "ticker_map.parquet"
    )
    history = pl.DataFrame(
        [
            ("BIG", D("2010-01-04"), None, primary_sid(BIG), "snapshot"),
            ("SML", D("2010-01-04"), None, primary_sid(SMALL), "snapshot"),
            ("DEAD", D("2010-01-04"), D("2015-06-30"), primary_sid(DEAD), "provisional"),
        ],
        schema=TICKER_HISTORY.schema(),
        orient="row",
    )
    TICKER_HISTORY.conform(history).write_parquet(layout.master / "ticker_history.parquet")
    (layout.master / "stats.json").write_text("{}", encoding="utf-8")
    pl.DataFrame(
        schema={"old_cik": pl.Int64(), "new_cik": pl.Int64(), "ticker": pl.String()}
    ).write_parquet(layout.master / "successor_candidates.parquet")
    facts = [
        float_fact(BIG, 2012, 9e9),
        float_fact(BIG, 2013, 9.5e9),
        float_fact(SMALL, 2012, 1e8),
        float_fact(SMALL, 2013, 1.1e8),
        float_fact(DEAD, 2012, 5e9),
        float_fact(DEAD, 2013, 5.2e9),
        float_fact(REUSED, 2012, 2e9),
        float_fact(REUSED, 2013, 2e9),
        float_fact(BIG, 2012, 2e8, "SharesOutstanding"),
        float_fact(BIG, 2013, 2e8, "SharesOutstanding"),
        float_fact(BIG, 2012, 4e10, "Assets"),
    ]
    FUNDAMENTAL_PIT.conform(
        pl.DataFrame(facts, schema=FUNDAMENTAL_PIT.schema(), orient="row")
    ).write_parquet(layout.fundamentals / "fundamental_pit.parquet")
    (layout.fundamentals / "stats.json").write_text("{}", encoding="utf-8")
    companies_frame(
        [
            company(BIG, "Big Corp", last_filed="2026-11-01"),
            company(SMALL, "Small Corp", last_filed="2026-11-01"),
            company(DEAD, "Dead Corp", last_filed="2015-07-10"),
            company(REUSED, "Reused Corp", last_filed="2014-04-10"),
        ]
    ).write_parquet(layout.sec_cache / "companies.parquet")
    return layout


class Vendor:
    """A scripted price vendor: knows a few symbols, counts what it was asked."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.refuse_after: int | None = None
        self.refusal: tuple[int, bytes] = (429, b"Too Many Requests")
        self.prices = {
            "BIG": price_csv(
                D("2012-01-03"),
                D("2013-12-31"),
                split_on=D("2012-06-11"),
                dividend_on=D("2012-03-01"),
            ),
            "SML": price_csv(D("2012-01-03"), D("2013-12-31"), level=5.0),
            "DEAD": price_csv(D("2012-01-03"), D("2015-06-30"), level=20.0),
            # The ticker now belongs to someone else: a history that starts after ours ended.
            "RUSE": price_csv(D("2021-03-16"), D("2022-12-23"), level=9.8),
        }
        self.names = {"DEAD": "Dead Corp", "RUSE": "Ruse Acquisition Corp - Class A"}

    def __call__(self, url: str, headers, timeout) -> http.Response:
        self.calls.append(url)
        if self.refuse_after is not None and len(self.calls) > self.refuse_after:
            status, said = self.refusal
            return http.Response(status, {}, said, len(said))
        symbol = url.split("/daily/")[1].split("/")[0].split("?")[0]
        if "/prices" in url:
            body = self.prices.get(symbol)
        else:
            body = (
                json.dumps({"ticker": symbol, "name": self.names[symbol]}).encode()
                if symbol in self.names
                else None
            )
        if body is None:
            return http.Response(404, {}, b'{"detail":"Not found."}', 23)
        return http.Response(200, {}, body, len(body))


def make_client(layout: Layout, transport, budget: tiingo.Budget | None = None) -> tiingo.Client:
    ledger = tiingo.Ledger(layout.tiingo, budget or tiingo.Budget(per_hour=100), now=lambda: NOW)
    return tiingo.Client(
        layout.tiingo, "test-token", ledger, transport=transport, today=lambda: TODAY
    )


def tasks(layout: Layout) -> list[backfill.Task]:
    return [
        # The fixture's "listed" histories end in 2013; treat them as ended rows.
        backfill.Task(
            t.sid,
            t.symbol,
            max(t.vendor_start, D("2012-01-03")),
            D("2013-12-31") if t.live else t.vendor_end,
            t.status,
            False,
            t.rank,
        )
        for t in backfill.load_plan(layout)
    ]


NAMES = {BIG: ["Big Corp"], SMALL: ["Small Corp"], DEAD: ["Dead Corp"], REUSED: ["Reused Corp"]}
START = D("2012-01-01")


def run(layout, client, todo, **kwargs):
    return backfill.run(layout, client, todo, NAMES, start=START, say=lambda _: None, **kwargs)


def test_largest_companies_come_first_dead_ones_included(market):
    planned = backfill.load_plan(market)
    # Ended symbols of the largest companies first, then the listed ones.
    assert [t.symbol for t in planned] == ["DEAD", "RUSE", "BIG", "SML"]
    # Not planned: the preferred share, and the row hidden behind a reused ticker.
    assert [t.rank for t in planned] == [2, 3, 1, 4]
    first = backfill.load_plan(market, first_ciks=(SMALL,))
    assert [t.symbol for t in first][0] == "SML"


def test_every_company_once_among_the_largest_comes_before_all_others(monkeypatch):
    """Six companies; "the 500 largest" is scaled down to the 2 largest and the
    margin to the 3 largest. ``once`` was second-largest in a single old year
    and small afterwards: the old order (second-best year) put it last."""
    monkeypatch.setattr(backfill, "TIERS", (2, 3))
    top, lately, once, margin, plain, never = 11, 12, 13, 14, 15, 16
    floats = {
        2010: {top: 9e9, once: 8e9, lately: 7e9, margin: 6e9, plain: 5e9},
        2011: {top: 9e9, lately: 8e9, margin: 7e9, plain: 6e9, once: 1e9},
        2012: {top: 9e9, lately: 8e9, margin: 7e9, plain: 6e9, once: 1e9},
        2008: {plain: 5e10},  # before the index begins: does not count
    }
    facts = FUNDAMENTAL_PIT.conform(
        pl.DataFrame(
            [float_fact(c, y, v) for y, row in floats.items() for c, v in row.items()],
            schema=FUNDAMENTAL_PIT.schema(),
            orient="row",
        )
    )
    ciks = [top, lately, once, margin, plain, never]
    ticker_map = pl.DataFrame(
        [
            {
                "sid": primary_sid(c),
                "ticker": f"T{c}",
                "symbol": f"T{c}",
                "vendor_start": D("2005-01-03"),
                "vendor_end": D("2015-06-30") if c == once else TODAY,
                "method": "snapshot",
                "status": "confirmed",
                "shadowed": False,
            }
            for c in ciks
        ]
    )
    security = pl.DataFrame(
        {"sid": [primary_sid(c) for c in ciks], "security_type": ["common"] * len(ciks)}
    )
    planned = backfill.plan(ticker_map, security, facts)
    order = [t.sid // 100 for t in planned]
    # ``once`` has ended: a backtest without it holds only survivors, so it is
    # fetched before the listed ones. Those follow by how much of the index
    # they were, over the years they were in it.
    assert order == [once, top, lately, margin, plain, never]
    assert [t.tier for t in planned] == [0, 0, 0, 1, 2, 2]
    tiers = [t.tier for t in planned]
    assert tiers == sorted(tiers)  # nothing outside a tier precedes anything inside it
    # Asking for some companies first still works, and moves nothing else.
    assert [
        t.sid // 100 for t in backfill.plan(ticker_map, security, facts, first_ciks=(never,))
    ] == [
        never,
        once,
        top,
        lately,
        margin,
        plain,
    ]
    # A security that a recorded stock merger pays out in comes before all of
    # them, however small its company.
    paid_in = backfill.plan(ticker_map, security, facts, acquirers=(primary_sid(plain),))
    assert [t.sid // 100 for t in paid_in] == [plain, once, top, lately, margin, never]
    weights = dict(backfill.float_ranks(facts).select("cik", "weight_years").iter_rows())
    assert weights[top] == pytest.approx(9 / 17 + 9 / 17 + 9 / 17)
    assert weights[once] == pytest.approx(8 / 17) and weights[plain] == 0.0


def test_a_misreported_float_does_not_jump_the_queue():
    rows = [float_fact(BIG, y, 9e9) for y in (2012, 2013, 2014)]
    rows += [
        float_fact(SMALL, 2012, 1e8),
        float_fact(SMALL, 2013, 1e11),
        float_fact(SMALL, 2014, 1.2e8),
    ]
    table = FUNDAMENTAL_PIT.conform(
        pl.DataFrame(rows, schema=FUNDAMENTAL_PIT.schema(), orient="row")
    )
    cleaned = backfill.clean_floats(table)
    fixed = cleaned.filter((pl.col("cik") == SMALL) & (pl.col("year") == 2013)).row(0, named=True)
    assert fixed["value"] == 1e8 and fixed["suspect"]
    ranks = dict(backfill.float_ranks(table).select("cik", "rank").iter_rows())
    assert ranks == {BIG: 1, SMALL: 2}


def test_a_run_fetches_checks_and_records_each_symbol(market):
    vendor_ = Vendor()
    result = run(market, make_client(market, vendor_), tasks(market), max_requests=50)
    assert result["stopped"] == "nothing left to fetch or update"
    assert result["outcomes"] == {"ok": 3, "name_mismatch": 1}
    log = backfill.SymbolLog(market.tiingo)
    outcome = {r["symbol"]: r["outcome"] for r in log.records}
    assert outcome == {"BIG": "ok", "DEAD": "ok", "RUSE": "name_mismatch", "SML": "ok"}
    # The unconfirmed links cost one name lookup each; the mismatch cost no price request.
    kinds = [("prices" if "/prices" in u else "meta") for u in vendor_.calls]
    assert kinds == ["meta", "prices", "meta", "prices", "prices"]
    assert result["requests_this_run"] == 5
    assert tiingo.latest_raw(market.tiingo, "prices", "RUSE") is None


def test_a_reused_ticker_served_for_its_new_owner_is_kept_out(market):
    vendor_ = Vendor()
    vendor_.names["RUSE"] = "Reused Corp"  # the name check passes; the dates give it away
    run(market, make_client(market, vendor_), tasks(market), max_requests=50)
    log = backfill.SymbolLog(market.tiingo)
    assert {r["symbol"]: r["outcome"] for r in log.records}["RUSE"] == "wrong_security"
    stats = backfill.compact(market)
    assert stats["symbols"] == 3
    assert primary_sid(REUSED) not in set(backfill.load_prices(market)["sid"])
    # The raw file was paid for and is kept, but nothing is built from it.
    assert tiingo.latest_raw(market.tiingo, "prices", "RUSE") is not None


def test_a_run_stops_at_its_slice_and_the_next_one_resumes(market):
    vendor_ = Vendor()
    first = run(market, make_client(market, vendor_), tasks(market), max_requests=2)
    assert first["stopped"] == "slice of 2 requests used" and first["requests_this_run"] == 2
    second = run(market, make_client(market, vendor_), tasks(market), max_requests=50)
    assert second["stopped"] == "nothing left to fetch or update"
    price_calls = [u for u in vendor_.calls if "/prices" in u]
    assert len(price_calls) == len(set(price_calls)) == 3  # nothing fetched twice
    third = run(market, make_client(market, vendor_), tasks(market), max_requests=50)
    assert third["requests_this_run"] == 0


def test_a_refusal_stops_the_run_and_blocks_the_next(market):
    vendor_ = Vendor()
    vendor_.refuse_after = 1
    result = run(market, make_client(market, vendor_), tasks(market), max_requests=50)
    assert result["stopped"].startswith("refused by the vendor")
    assert len(vendor_.calls) == 2  # the refused request was the last one sent
    again = run(market, make_client(market, vendor_), tasks(market), max_requests=50)
    assert again["stopped"].startswith("budget: cooling off") and len(vendor_.calls) == 2


def test_the_monthly_symbol_allowance_stops_new_symbols_until_the_month_turns(market):
    """The vendor's refusal of a 501st symbol is not a rate limit: asking again
    in an hour gets the same answer. Nothing more is sent for a new symbol
    until the first of the next month; a symbol already served this month
    can still be updated; the run says when new symbols resume."""
    vendor_ = Vendor()
    vendor_.refuse_after = 2  # DEAD's name and prices are served; RUSE is refused
    vendor_.refusal = (
        200,
        b'{"detail": "You have run over your 500 symbol look up for this month. Please upgrade."}',
    )
    result = run(market, make_client(market, vendor_), tasks(market), max_requests=50)
    assert (
        result["stopped"] == "monthly symbol allowance used; new symbols resume on 2027-01-01 UTC"
    )
    assert result["new_symbols_resume"] == "2027-01-01"
    assert len(vendor_.calls) == 3
    # An hour later, and three weeks later: no request at all, and no cool-off.
    for later in (NOW + timedelta(hours=1), NOW.replace(day=28)):
        ledger = tiingo.Ledger(market.tiingo, tiingo.Budget(per_hour=100), now=lambda at=later: at)
        client = tiingo.Client(market.tiingo, "test-token", ledger, transport=vendor_)
        again = backfill.run(
            market,
            client,
            tasks(market),
            NAMES,
            max_requests=50,
            start=START,
            say=lambda _: None,
            now=lambda at=later: at,
        )
        assert again["stopped"].startswith("monthly symbol allowance used")
        assert again["requests_this_run"] == 0 and len(vendor_.calls) == 3
        assert ledger.usage().refused_until is None
        ledger.check(0)  # other work is not blocked
        ledger.check(0, "DEAD")  # served this month: may be asked again
        with pytest.raises(tiingo.SymbolAllowanceUsed):
            ledger.check(0, "SML")
    # On the first of the next month new symbols are asked for again.
    turned = datetime(2027, 1, 1, 0, 5, tzinfo=UTC)
    ledger = tiingo.Ledger(market.tiingo, tiingo.Budget(per_hour=100), now=lambda: turned)
    assert ledger.usage().symbols_until is None
    ledger.check(0, "SML")
    assert tiingo.next_month(datetime(2015, 12, 31, 23, 59, tzinfo=UTC)) == datetime(
        2016, 1, 1, tzinfo=UTC
    )


def test_the_budget_stops_a_run_before_it_sends(market):
    vendor_ = Vendor()
    client = make_client(market, vendor_, tiingo.Budget(per_hour=1))
    result = run(market, client, tasks(market), max_requests=50)
    assert result["stopped"].startswith("budget: hourly limit") and len(vendor_.calls) == 1


def test_errors_are_retried_on_later_runs_then_given_up(market):
    def broken(url, headers, timeout):
        raise OSError("reset")

    todo = [t for t in tasks(market) if t.symbol == "BIG"]
    for _ in range(backfill.MAX_ERRORS_PER_SYMBOL):
        result = run(market, make_client(market, broken), todo, max_requests=50)
        assert result["outcomes"] == {"error": 1}
    assert run(market, make_client(market, broken), todo, max_requests=50)["requests_this_run"] == 0


def test_compaction_writes_contract_tables_and_a_delisting(market):
    run(market, make_client(market, Vendor()), tasks(market), max_requests=50)
    stats = backfill.compact(market)
    prices = backfill.load_prices(market)
    PRICE_DAILY.validate(prices)
    actions = backfill.load_actions(market)
    assert stats["priced_securities"] == 3 and stats["price_rows"] == prices.height
    # Prices, events and quarantined rows of one build live in one folder.
    assert sorted(p.name for p in backfill.current_prices_dir(market).iterdir()) == [
        "action_provenance.parquet",
        "corporate_action.parquet",
        "last.parquet",
        "manifest.json",
        "quarantine.parquet",
        "year=2012.parquet",
        "year=2013.parquet",
        "year=2014.parquet",
        "year=2015.parquet",
    ]
    kinds = {(r["sid"], r["kind"]): r for r in actions.iter_rows(named=True)}
    assert kinds[(primary_sid(BIG), "split")]["ratio"] == 2.0
    assert kinds[(primary_sid(BIG), "cash_dividend")]["cash"] == 0.25
    gone = kinds[(primary_sid(DEAD), "delisting")]
    last_close = prices.filter(pl.col("sid") == primary_sid(DEAD)).sort("date")["close"][-1]
    assert gone["ex_date"] == date(2015, 7, 1) and gone["cash"] == last_close
    assert gone["source"] == "derived:last_close"
    assert stats["delistings_derived"] == 1

    fast = backfill.scan_prices(market).collect().sort(PRICE_DAILY.order)
    assert fast.equals(prices)
    assert backfill.scan_prices(Layout(market.root / "nowhere")).collect().is_empty()

    # Rebuilding gives the same tables without parsing anything again, and
    # keeps the version before for a reader that had it open. Never more.
    again = backfill.compact(market)
    assert again == {**stats, "securities_parsed": 0, "securities_carried_over": 3}
    assert backfill.load_prices(market).equals(prices)
    assert backfill.load_actions(market).equals(actions)
    assert len(list(market.prices.glob("v-*"))) == 2
    assert backfill.compact(market, full=True) == stats
    assert backfill.load_prices(market).equals(prices)
    assert backfill.load_actions(market).equals(actions)
    assert len(list(market.prices.glob("v-*"))) == 2


def test_an_exit_read_from_a_filing_replaces_the_derived_delisting(market):
    from openharvest.data import curated

    run(market, make_client(market, Vendor()), tasks(market), max_requests=50)
    before = backfill.compact(market)
    sid = primary_sid(DEAD)
    last = backfill.load_prices(market).filter(pl.col("sid") == sid)["date"].max()
    book = curated.Curation()
    book.add(
        "terminal",
        {
            "sid": sid,
            "ex_date": str(last),  # the vendor's last row is a stale quote after the close
            "kind": "merger_cash",
            "cash": 12.5,
            "form": "8-K",
            "accession": "0000-15-000009",
            "url": None,
            "note": "Each share was converted into the right to receive $12.50 in cash.",
            "verified": True,
        },
    )
    book.save(market.curated)
    stats = backfill.compact(market)
    # Only the security the decision is about is parsed again.
    assert stats["securities_parsed"] == 1 and stats["securities_carried_over"] == 2
    assert stats["exits_from_filings"] == 1 and stats["delistings_derived"] == 0
    # The stale row has volume: it is kept and flagged, never dropped.
    assert stats["rows_dropped_after_exit"] == 0 and stats["rows_flagged_after_exit"] == 1
    assert stats["price_rows"] == before["price_rows"]
    actions = backfill.load_actions(market).filter(pl.col("sid") == sid)
    exits = actions.filter(pl.col("kind").is_in(["merger_cash", "delisting"]))
    assert exits.select("kind", "cash", "source").rows() == [("merger_cash", 12.5, "sec:8-K")]
    notes = backfill.load_provenance(market)
    assert notes["action_id"].to_list() == exits["action_id"].to_list()
    assert notes["accession"].to_list() == ["0000-15-000009"]
    prices = backfill.load_prices(market)
    kept = prices.filter((pl.col("sid") == sid) & (pl.col("date") == last))
    assert kept["source"].to_list() == [curated.SUSPECT_PRICE]
    # Running again changes nothing and parses nothing.
    again = backfill.compact(market)
    assert again["securities_parsed"] == 0 and again["exits_from_filings"] == 1
    assert backfill.load_prices(market).equals(prices)
    assert backfill.load_actions(market).filter(pl.col("sid") == sid).equals(actions)
    assert backfill.load_provenance(market).equals(notes)


def test_a_failed_compaction_leaves_the_old_tables_in_place(market, monkeypatch):
    run(market, make_client(market, Vendor()), tasks(market), max_requests=50)
    backfill.compact(market)
    before = backfill.load_prices(market)
    pointer = (market.prices / "CURRENT").read_text("utf-8")

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(backfill, "write_table", fail)
    with pytest.raises(OSError):
        backfill.compact(market)
    assert (market.prices / "CURRENT").read_text("utf-8") == pointer
    assert backfill.load_prices(market).equals(before)
    assert len(list(market.prices.glob("v-*"))) == 1  # the half-built version is gone


def test_two_symbols_for_one_security_are_stitched_without_double_days():
    def frame(first: str, last: str, close: float) -> pl.DataFrame:
        return tiingo.parse_prices(price_csv(D(first), D(last), level=close), 7).prices

    # The same history filed under two symbols: closes agree to within 2%.
    old, new = frame("2012-01-03", "2012-03-30", 30.0), frame("2012-03-01", "2012-06-29", 30.5)
    joined, dropped, disagreed = backfill.stitch([(D("2012-03-30"), old), (D("2012-06-29"), new)])
    PRICE_DAILY.conform(joined)
    assert dropped == 22 and disagreed == 0  # trading days in March 2012
    march = joined.filter(pl.col("date") == D("2012-03-15"))["close"][0]
    theirs = new.filter(pl.col("date") == D("2012-03-15"))["close"][0]
    assert march == theirs  # the later symbol wins where both have the day


def test_symbols_that_disagree_keep_the_earlier_symbol_through_its_end():
    def frame(first: str, last: str, close: float) -> pl.DataFrame:
        return tiingo.parse_prices(price_csv(D(first), D(last), level=close), 7).prices

    # The later symbol carried another company's shares before the handover.
    old, new = frame("2012-01-03", "2012-03-30", 10.0), frame("2012-03-01", "2012-06-29", 30.0)
    joined, dropped, disagreed = backfill.stitch([(D("2012-03-30"), old), (D("2012-06-29"), new)])
    PRICE_DAILY.conform(joined)
    assert dropped == 22 and disagreed == 22
    assert joined.filter(pl.col("date") == D("2012-03-15"))["close"][0] < 11
    assert joined.filter(pl.col("date") == D("2012-04-02"))["close"][0] > 29
    assert joined["date"].n_unique() == joined.height


def test_the_line_between_agreeing_and_disagreeing_symbols():
    def frame(first: str, last: str, close: float) -> pl.DataFrame:
        return tiingo.parse_prices(price_csv(D(first), D(last), level=close), 7).prices

    def conflict(later_level: float) -> int:
        old, new = (
            frame("2012-01-03", "2012-03-30", 30.0),
            frame("2012-03-01", "2012-06-29", later_level),
        )
        return backfill.stitch([(D("2012-03-30"), old), (D("2012-06-29"), new)])[2]

    # Ten percent apart is two securities, not one filed twice: a rule that
    # let it pass would splice another company's prices in. One percent is
    # rounding between two copies of the same history, and must not fire.
    assert conflict(33.0) == 22 and conflict(27.0) == 22
    assert conflict(30.7) == 0 and conflict(30.1) == 0  # the older file is at 30.4 by March
    assert 0.015 < backfill.STITCH_AGREE < 0.05
    # Symbols that do not overlap are simply joined.
    apart = backfill.stitch(
        [
            (D("2012-02-29"), frame("2012-01-03", "2012-02-29", 30.0)),
            (D("2012-06-29"), frame("2012-03-01", "2012-06-29", 90.0)),
        ]
    )
    assert apart[1:] == (0, 0)


def test_one_vendor_file_that_holds_two_securities_is_cut_by_date(tmp_path):
    """Shares cancelled under a symbol the new shares kept: the master gives
    the old shares the days to the cancellation and the new shares the rest."""
    layout = Layout(tmp_path)
    stored(
        layout, 700, "DEEP", price_csv(D("2012-01-03"), D("2012-06-29"), level=3.0), "2012-06-29"
    )
    layout.master.mkdir(parents=True, exist_ok=True)
    row = {"ticker": "DEEP", "symbol": "DEEP", "status": "confirmed", "shadowed": False}
    pl.DataFrame(
        [
            {
                **row,
                "sid": 701,
                "vendor_start": D("2012-01-03"),
                "vendor_end": D("2012-03-30"),
                "method": "old_shares",
            },
            {
                **row,
                "sid": 700,
                "vendor_start": D("2012-03-31"),
                "vendor_end": D("2012-06-29"),
                "method": "snapshot",
            },
        ]
    ).cast({"sid": pl.Int32}).write_parquet(layout.master / "ticker_map.parquet")
    stats = backfill.compact(layout)
    prices = backfill.load_prices(layout)
    spans = {
        sid: (rows["date"].min(), rows["date"].max()) for (sid,), rows in prices.group_by("sid")
    }
    assert spans == {
        701: (D("2012-01-03"), D("2012-03-30")),
        700: (D("2012-04-02"), D("2012-06-29")),
    }
    assert (
        stats["priced_securities"] == 2 and prices.height == prices.unique(["sid", "date"]).height
    )


def test_the_stale_tail_of_an_ended_security_is_dropped_and_dates_its_exit(tmp_path):
    """The vendor repeats the last close with no volume after trading stops.
    For a security the master says has ended those rows go, and the derived
    delisting falls on the trading day after the last day with volume. A
    listed security's quiet days are left alone."""
    body = price_csv(D("2015-06-01"), D("2015-06-30"), level=20.0)
    lines = body.decode().splitlines()
    quiet = [",".join([*ln.split(",")[:5], "0", *ln.split(",")[6:]]) for ln in lines[-3:]]
    body = ("\n".join([*lines[:-3], *quiet]) + "\n").encode()
    layout = Layout(tmp_path)
    stored(layout, 700, "GONE", body, "2015-06-30")
    stored(layout, 800, "HERE", body, "2015-06-30")
    layout.master.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {"sid": [700, 800], "delisted": [D("2015-06-30"), None]},
        schema={"sid": pl.Int32, "delisted": pl.Date},
    ).write_parquet(layout.master / "security.parquet")
    stats = backfill.compact(layout)
    prices = backfill.load_prices(layout)
    last = {sid: rows["date"].max() for (sid,), rows in prices.group_by("sid")}
    assert last == {700: D("2015-06-25"), 800: D("2015-06-30")}
    assert stats["stale_rows_dropped_at_the_end"] == 3
    gone = backfill.load_actions(layout).filter(pl.col("kind") == "delisting")
    assert gone.select("sid", "ex_date").rows() == [(700, D("2015-06-26"))]


def test_dates_match_rule():
    task = backfill.Task(1, "X", D("2005-02-09"), D("2020-10-16"), "provisional", False, 1)
    start = D("2000-01-01")
    assert backfill.dates_match(task, D("2005-02-09"), D("2020-10-16"), start)
    assert not backfill.dates_match(task, D("2021-03-16"), D("2022-12-23"), start)
    assert not backfill.dates_match(task, D("2005-02-09"), D("2026-12-18"), start)
    old = backfill.Task(1, "X", D("1987-11-05"), D("2021-12-13"), "provisional", False, 1)
    assert backfill.dates_match(old, D("2000-01-03"), D("2021-12-13"), start)
    live = backfill.Task(1, "X", D("1987-11-05"), D("2026-12-18"), "confirmed", True, 1)
    assert backfill.dates_match(live, D("2000-01-03"), D("2027-01-15"), start)


# --- second source and reconciliation ----------------------------------------------


def yahoo_chart(days: list[date], closes: list[float], *, splits=(), dividends=()) -> bytes:
    def stamp(day: date) -> int:
        return int(datetime(day.year, day.month, day.day, 14, 30, tzinfo=UTC).timestamp())

    return json.dumps(
        {
            "chart": {
                "error": None,
                "result": [
                    {
                        "timestamp": [stamp(d) for d in days],
                        "events": {
                            "splits": {
                                str(stamp(d)): {"date": stamp(d), "numerator": n, "denominator": m}
                                for d, n, m in splits
                            },
                            "dividends": {
                                str(stamp(d)): {"date": stamp(d), "amount": a} for d, a in dividends
                            },
                        },
                        "indicators": {
                            "quote": [
                                {
                                    "open": closes,
                                    "high": [c * 1.01 for c in closes],
                                    "low": [c * 0.99 for c in closes],
                                    "close": closes,
                                    "volume": [1000] * len(closes),
                                }
                            ]
                        },
                    }
                ],
            }
        }
    ).encode()


def test_second_source_prices_are_unadjusted_with_its_own_splits():
    days = [D("2012-06-07"), D("2012-06-08"), D("2012-06-11"), D("2012-06-12")]
    # Split-adjusted closes, as the source reports them: 2-for-1 on the 11th.
    body = yahoo_chart(
        days,
        [25.0, 25.5, 26.0, 26.5],
        splits=[(D("2012-06-11"), 2, 1)],
        dividends=[(D("2012-06-08"), 0.125)],
    )
    prices, actions = reconcile.parse_yahoo(body, 7)
    PRICE_DAILY.validate(prices)
    CORPORATE_ACTION.validate(actions)
    assert prices["close"].to_list() == [50.0, 51.0, 26.0, 26.5]
    assert prices["volume"].to_list() == [500.0, 500.0, 1000.0, 1000.0]
    events = {r["kind"]: r for r in actions.iter_rows(named=True)}
    assert events["split"]["ratio"] == 2.0 and events["split"]["ex_date"] == D("2012-06-11")
    assert events["cash_dividend"]["cash"] == 0.25  # un-adjusted for the later split
    with pytest.raises(ValueError):
        reconcile.parse_yahoo(b'{"chart": {"result": null, "error": {"code": "Not Found"}}}', 7)


def one_source(
    source: str, closes: dict[date, float], events=()
) -> tuple[pl.DataFrame, pl.DataFrame]:
    prices = PRICE_DAILY.conform(
        pl.DataFrame(
            [(7, d, source, None, None, None, c, None) for d, c in closes.items()],
            schema=PRICE_DAILY.schema(),
            orient="row",
        )
    )
    actions = CORPORATE_ACTION.conform(
        pl.DataFrame(
            [
                (
                    i,
                    7,
                    d,
                    None,
                    kind,
                    value if kind == "split" else None,
                    value if kind == "cash_dividend" else None,
                    None,
                    None,
                    None,
                    source,
                )
                for i, (d, kind, value) in enumerate(events)
            ],
            schema=CORPORATE_ACTION.schema(),
            orient="row",
        )
    )
    return prices, actions


def test_reconciliation_counts_disagreements_and_names_them():
    days = [D("2012-06-04") + timedelta(days=i) for i in range(5)]
    a_prices, a_actions = one_source(
        "a",
        dict(zip(days, [10.0, 10.0, 10.0, 10.0, 10.0], strict=True)),
        [(days[1], "split", 2.0), (days[2], "cash_dividend", 0.5), (days[3], "cash_dividend", 0.1)],
    )
    b_prices, b_actions = one_source(
        "b",
        dict(zip(days[:4], [10.0, 10.02, 10.2, 20.0], strict=True)),
        [(days[1], "split", 2.0), (days[2], "cash_dividend", 0.52)],
    )
    result = reconcile.reconcile(a_prices, b_prices, a_actions, b_actions)
    s = result.summary
    assert s["securities_compared"] == 1 and s["days_compared"] == 4
    assert s["days_disagree"] == 2 and s["days_gross"] == 1  # 2% off, and half the price
    assert s["days_disagree_rate"] == 0.5
    assert s["days_only_a"] == 0  # the fifth day is outside the common range, not a gap
    assert result.close_breaks["date"].to_list() == [days[2], days[3]]
    assert s["split_events"] == 1 and s["split_disagree"] == 0
    assert s["cash_dividend_disagree"] == 2 and s["cash_dividend_only_a"] == 1
    assert result.event_breaks.sort("ex_date").select("ex_date", "value_a", "value_b").rows() == [
        (days[2], 0.5, 0.52),
        (days[3], 0.1, None),
    ]


def test_identical_sources_reconcile_clean_and_disjoint_ones_compare_nothing():
    days = [D("2012-06-04") + timedelta(days=i) for i in range(3)]
    a, a_actions = one_source("a", dict.fromkeys(days, 10.0))
    b, b_actions = one_source("b", dict.fromkeys(days, 10.0))
    clean = reconcile.reconcile(a, b, a_actions, b_actions).summary
    assert clean["days_compared"] == 3 and clean["days_disagree"] == 0
    other = b.with_columns(pl.lit(8, pl.Int32).alias("sid"))
    nothing = reconcile.reconcile(a, other, a_actions, b_actions).summary
    assert nothing["securities_compared"] == 0 and nothing["days_disagree_rate"] is None


def test_second_source_fetch_stores_once_and_stops_on_refusal(tmp_path):
    layout = Layout(tmp_path)
    body = yahoo_chart([D("2012-06-07")], [25.0])
    calls: list[str] = []

    def transport(url, headers, timeout):
        calls.append(url)
        assert "openharvest" in headers["User-Agent"]  # an honest client name, no browser disguise
        return http.Response(429 if "BAD" in url else 200, {}, body, len(body))

    quick = http.Throttle(0.0)
    done = reconcile.fetch_yahoo(
        layout, [(7, "AAA"), (8, "BBB")], limit=5, transport=transport, throttle=quick, today=TODAY
    )
    assert done == {"fetched": 2, "already_stored": 0, "failed": 0}
    again = reconcile.fetch_yahoo(
        layout, [(7, "AAA"), (8, "BBB")], limit=5, transport=transport, throttle=quick, today=TODAY
    )
    assert again["already_stored"] == 2 and len(calls) == 2
    with pytest.raises(reconcile.SecondSourceRefused):
        reconcile.fetch_yahoo(
            layout,
            [(9, "BAD"), (10, "CCC")],
            limit=5,
            transport=transport,
            throttle=quick,
            today=TODAY,
        )
    assert len(calls) == 3  # nothing was asked after the refusal
    prices, _, unreadable = reconcile.load_yahoo(layout)
    assert set(prices["sid"]) == {7, 8} and unreadable == []


def test_float_check_flags_prices_of_the_wrong_size(market):
    run(market, make_client(market, Vendor()), tasks(market), max_requests=50)
    backfill.compact(market)
    prices = backfill.load_prices(market)
    fundamentals = pl.read_parquet(market.fundamentals / "fundamental_pit.parquet")
    summary, detail = reconcile.float_check(prices, fundamentals)
    # BIG: float 9e9 against a close near 25 (after its split) times 2e8 shares = 5e9.
    assert summary["float_facts_checked"] == 2 and summary["securities_checked"] == 1
    assert detail["flagged"].to_list() == [True, True]
    in_band, _ = reconcile.float_check(prices, fundamentals, band=(0.5, 3.0))
    assert in_band["flagged"] == 0


# --- the quality report ------------------------------------------------------------


def test_exit_checks_catch_a_wrong_date_a_wrong_acquirer_and_a_wrong_value(tmp_path):
    """Each of the three exit invariants reads zero on a right exit and one
    on the mistake it is there to catch."""
    layout = Layout(tmp_path)
    layout.master.mkdir(parents=True)
    pl.DataFrame(
        {
            "sid": [700, 800, 900],
            "listed": [D("2010-01-04")] * 2 + [D("2016-01-04")],
            "delisted": [D("2015-06-30"), None, None],
        },
        schema={"sid": pl.Int32, "listed": pl.Date, "delisted": pl.Date},
    ).write_parquet(layout.master / "security.parquet")
    days = [D("2015-06-26"), D("2015-06-29"), D("2015-06-30")]
    prices = pl.DataFrame(
        {
            "sid": [700] * 3 + [800] * 3,
            "date": days * 2,
            "close": [39.0, 39.5, 40.0, 19.0, 19.6, 20.0],
            "volume": [1000, 1000, 1000, 5000, 5000, 5000],
            "source": ["tiingo"] * 6,
        },
        schema_overrides={"sid": pl.Int32},
    ).lazy()

    def exits(day: str, other: int, ratio: float) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "sid": [700],
                "kind": ["merger_stock"],
                "ex_date": [D(day)],
                "ratio": [ratio],
                "cash": [10.0],
                "other_sid": [other],
            },
            schema_overrides={"sid": pl.Int32, "other_sid": pl.Int32},
        )

    def read(day: str = "2015-07-01", other: int = 800, ratio: float = 1.5) -> dict:
        return report.exit_checks(layout, prices, exits(day, other, ratio))

    right = read()  # 1.5 x 20 + 10 = 40, the day after the last traded day
    assert right["exits_whose_date_disagrees_with_the_last_traded_day"] == 0
    assert right["stock_mergers_outside_the_band"] == 0
    assert right["stock_mergers_valued"][0]["paid_over_close"] == 1.0
    # No filing names the acquirer in this fixture: that alone is a failure.
    assert right["wrong_or_unnamed_acquirer"] == 1
    assert read(day="2015-07-10")["exits_whose_date_disagrees_with_the_last_traded_day"] == 1
    assert read(ratio=2.0)["stock_mergers_outside_the_band"] == 1
    late = read(other=900)  # a security that did not exist on the day
    assert late["acquirer_failures"][0]["other_sid"] == 900
    assert late["stock_mergers_with_an_unpriced_acquirer"][0]["other_sid"] == 900


def test_report_validates_every_table_and_counts_what_is_there(market):
    run(market, make_client(market, Vendor()), tasks(market), max_requests=50)
    backfill.compact(market)
    result = report.build(market)
    assert all(r["valid"] for r in result["contracts"].values())
    assert set(result["contracts"]) == {
        "security",
        "ticker_history",
        "price_daily",
        "corporate_action",
        "action_provenance",
        "fundamental_pit",
    }
    # The follow-up sections are computed from the same tables.
    ended = {r["how"]: r["securities"] for r in result["events"]["ended_by_how"]}
    # The fixture's two listed histories stop in 2013 with no exit recorded.
    assert ended == {"no exit row": 2}
    assert sum(ended.values()) == result["events"]["ended_securities"]
    assert result["events"]["unexplained_moves"] == 0
    assert result["shares"] == {"present": False}  # not built in this fixture
    assert "Decisions from filings" in report.to_markdown(result)
    assert result["prices"]["securities"] == 3
    assert result["actions"]["by_kind"] == {"cash_dividend": 1, "delisting": 1, "split": 1}
    assert result["actions"]["large_cash_dividends"] == 0  # 0.25 on a price near 50
    assert result["prices"]["securities_with_missing_trading_days"] == 0
    line = next(r for r in result["universe"]["by_year"] if r["year"] == 2012)
    assert line["top500"] == 4 and line["top500_priced"] == 3 and line["top500_gone_since"] == 2
    assert result["tiingo"]["requests_total"] == 5 and result["tiingo"]["price_files"] == 3
    assert result["tiingo"]["symbol_outcomes"] == {"name_mismatch": 1, "ok": 3}
    text = report.to_markdown(result)
    assert "## Contract validation" in text and "## Coverage of the largest companies" in text


def test_report_finds_gaps_stale_runs_and_broken_contracts(market):
    vendor_ = Vendor()
    lines = vendor_.prices["SML"].decode().splitlines()
    kept = [line for line in lines if not line.startswith(("2012-02-1", "2012-02-2"))]  # a hole
    flat = [
        ",".join([*line.split(",")[:1], "5,5,5,5,0,0.0,1.0"])
        if line.startswith("2013-03")
        else line
        for line in kept
    ]
    vendor_.prices["SML"] = ("\n".join(flat) + "\n").encode()
    run(market, make_client(market, vendor_), tasks(market), max_requests=50)
    backfill.compact(market)
    result = report.build(market)["prices"]
    assert result["securities_with_missing_trading_days"] == 1
    assert result["missing_trading_days"] == 13
    assert result["worst_gaps"][0]["sid"] == primary_sid(SMALL)
    assert result["stale_runs"] == 1 and result["stale_days"] == 19
    # At full size the per-security passes run in slices; the answer is the same.
    whole = report.build(market)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(report, "ROWS_PER_PASS", 1_000)
        sliced = report.build(market)
        assert len(list(report.by_security_group(backfill.scan_prices(market), 5_000))) == 5
    assert sliced["prices"] == whole["prices"] and sliced["actions"] == whole["actions"]

    # A table that breaks its contract is reported as invalid, not skipped.
    bad = pl.read_parquet(market.master / "ticker_history.parquet").with_columns(
        pl.lit(D("2000-01-03")).alias("end")
    )
    bad.write_parquet(market.master / "ticker_history.parquet")
    checked = report.validate_file(TICKER_HISTORY, market.master / "ticker_history.parquet")
    assert checked["valid"] is False and "end is not before start" in checked["error"]


def test_validate_file_in_batches_catches_disorder_across_a_boundary(tmp_path):
    rows = [(1, d, "s", None, None, None, 1.0, None) for d in (D("2020-01-02"), D("2020-01-03"))]
    rows += [
        (1, D("2020-01-03"), "s", None, None, None, 1.0, None),
        (1, D("2020-01-06"), "s", None, None, None, 1.0, None),
    ]
    frame = pl.DataFrame(rows, schema=PRICE_DAILY.schema(), orient="row")
    path = tmp_path / "p.parquet"
    frame.write_parquet(path)
    assert (
        report.validate_file(PRICE_DAILY, path, batch=2)["valid"] is False
    )  # duplicate key across batches
    frame.unique(maintain_order=True).write_parquet(path)
    assert report.validate_file(PRICE_DAILY, path, batch=2) == {
        "present": True,
        "rows": 3,
        "valid": True,
    }
    assert report.validate_file(PRICE_DAILY, tmp_path / "none.parquet") == {"present": False}


def test_master_build_step_writes_valid_tables_from_collected_snapshots(
    tmp_path, monkeypatch, capsys
):
    """The build command end to end: snapshots and cached filings in, tables out."""
    layout = Layout(tmp_path)
    day = "2026-12-18"
    sec_dir = layout.collected / "sec_tickers" / "2026"
    sec_dir.mkdir(parents=True)
    (sec_dir / f"{day}_company_tickers_exchange.json").write_text(
        json.dumps(
            {
                "fields": ["cik", "name", "ticker", "exchange"],
                "data": [[BIG, "Big Corp", "BIG", "NYSE"]],
            }
        ),
        encoding="utf-8",
    )
    from tests.data_fixtures import write_zip

    write_zip(
        layout.collected / "tiingo_tickers" / "2026" / f"{day}_supported_tickers.zip",
        {
            "supported_tickers.csv": "ticker,exchange,assetType,priceCurrency,startDate,endDate\n"
            "BIG,NYSE,Stock,USD,2010-01-04,2026-12-18\n"
            "DEAD,NYSE,Stock,USD,2010-01-04,2015-06-30\n"
            "NODATES,NYSE,Stock,USD,,\n"
        },
    )
    other = layout.collected / "other_listed" / "2026"
    other.mkdir(parents=True)
    (other / f"{day}_otherlisted.txt").write_text(
        "ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol\n"
        "BIG|Big Corp Common Stock|N|BIG|N|100|N|BIG\n"
        "File Creation Time: 1218202621:30|||||||\n",
        encoding="utf-8",
    )
    layout.sec_cache.mkdir(parents=True)
    companies_frame(
        [
            company(BIG, "Big Corp", last_filed="2026-11-01"),
            company(DEAD, "Dead Corp", last_filed="2015-07-10"),
        ]
    ).write_parquet(layout.sec_cache / "companies.parquet")
    filed = filings_frame(
        [
            filing(DEAD, "10-Q", "2015-05-05", prefix="DEAD"),
            filing(DEAD, "8-K", "2015-06-30", items="2.01,5.01"),
            filing(DEAD, "25-NSE", "2015-06-30"),
        ]
    )
    filed.write_parquet(layout.sec_cache / "filings.parquet")
    from openharvest.data.filings import instance_prefixes

    instance_prefixes(filed, None).write_parquet(layout.sec_cache / "prefixes.parquet")
    stats = build.step_master(layout)
    assert stats["securities"] == 2 and stats["new_ids"] == 2
    security = SECURITY.validate(pl.read_parquet(layout.master / "security.parquet"))
    TICKER_HISTORY.validate(pl.read_parquet(layout.master / "ticker_history.parquet"))
    dead = security.filter(pl.col("cik") == DEAD).row(0, named=True)
    assert dead["delisted"] == D("2015-06-30") and dead["delist_reason"] == "acquired"
    assert len(Registry.load(layout.master / "sid_registry.json")) == 2
    assert build.step_master(layout)["new_ids"] == 0  # a rebuild hands out nothing new
    assert (layout.master / "company_links.json").exists()
    history = pl.read_parquet(layout.master / "ticker_history.parquet")
    assert history.filter(pl.col("ticker") == "BIG")["link"].to_list() == ["confirmed", "snapshot"]

    # Tables without the registry that numbered them: refuse, unless told to renumber.
    (layout.master / "sid_registry.json").unlink()
    with pytest.raises(build.RegistryMissing, match="--new-registry"):
        build.step_master(layout)
    monkeypatch.setenv("OPENHARVEST_DATA", str(tmp_path))
    assert build.main(["master"]) == 2
    assert not (layout.master / "sid_registry.json").exists()
    assert build.main(["master", "--new-registry"]) == 0
    assert len(Registry.load(layout.master / "sid_registry.json")) == 2

    # A build started while the backfill holds the lock leaves without touching anything.
    stamp = (layout.master / "security.parquet").stat().st_mtime_ns
    with lock.exclusive(build.pipeline_lock(layout), "backfill run"):
        assert build.main(["master"]) == 0
    assert (layout.master / "security.parquet").stat().st_mtime_ns == stamp
    assert "not started: backfill run" in capsys.readouterr().out


def test_a_ticker_that_left_the_exchange_lists_keeps_its_description(tmp_path):
    layout = Layout(tmp_path)
    header = "Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF\n"
    tail = "|Q|N|N|100|N\n"
    days = {
        "2026-12-17": f"OLDP|Old Co 6% Preferred Stock{tail}STAY|Stay Co Common Stock{tail}",
        "2026-12-18": f"STAY|Stay Co Class A Common Stock{tail}",
    }
    for day, rows in days.items():
        folder = layout.collected / "nasdaq_listed" / "2026"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{day}_nasdaqlisted.txt").write_text(
            header + rows + "File Creation Time: 1218202621:30||||||\n", encoding="utf-8"
        )
    listings = build.all_listings(layout)
    assert listings["OLDP"].name == "Old Co 6% Preferred Stock"
    assert listings["STAY"].name == "Stay Co Class A Common Stock"  # the latest wording


# --- what the review of the first version found ------------------------------------


def test_prices_and_events_switch_together_or_not_at_all(market, monkeypatch):
    """Events used to be written in place before the price pointer moved, so a
    failure in between left new events beside old prices."""
    todo = tasks(market)
    only_small = [t for t in todo if t.symbol == "SML"]
    run(market, make_client(market, Vendor()), only_small, max_requests=9)
    backfill.compact(market)
    prices, actions = backfill.load_prices(market), backfill.load_actions(market)
    assert actions.is_empty()
    run(market, make_client(market, Vendor()), todo, max_requests=50)  # BIG, with a split

    def fail(path, text):
        raise OSError("crash at the switch")

    monkeypatch.setattr(backfill, "write_text", fail)
    with pytest.raises(OSError):
        backfill.compact(market)
    # Everything was built, nothing was switched: both tables are the old ones.
    assert backfill.load_prices(market).equals(prices)
    assert backfill.load_actions(market).equals(actions)
    monkeypatch.undo()
    backfill.compact(market)
    assert backfill.load_actions(market).height == 3
    assert set(backfill.load_prices(market)["sid"]) > set(prices["sid"])
    assert len(list(market.prices.glob("v-*"))) == 2


def stored(layout: Layout, sid: int, symbol: str, body: bytes, last: str) -> None:
    """Put a raw price file and its outcome line in place, as a run would."""
    http.save_once(tiingo.raw_path(layout.tiingo, "prices", symbol, TODAY), gzip.compress(body))
    backfill.SymbolLog(layout.tiingo).add(
        {"sid": sid, "symbol": symbol, "outcome": "ok", "last": last, "at": NOW.isoformat()}
    )


def test_an_event_two_symbols_report_differently_is_taken_from_the_later_one(tmp_path):
    """One security, its history filed under an old and a new symbol. Both
    report a dividend on a shared day, with different amounts. The answer must
    not depend on the order the symbols were fetched in."""
    old = price_csv(D("2012-01-03"), D("2012-03-30"), dividend_on=D("2012-03-01"))
    new = price_csv(D("2012-03-01"), D("2012-06-29"), dividend_on=D("2012-03-01"))
    new = new.replace(b",0.25,", b",0.4,")
    for order in (("OLDX", "NEWX"), ("NEWX", "OLDX")):
        root = Layout(tmp_path / "-".join(order))
        for symbol in order:
            body, last = (old, "2012-03-30") if symbol == "OLDX" else (new, "2012-06-29")
            stored(root, 700, symbol, body, last)
        stats = backfill.compact(root)
        assert backfill.load_actions(root).select("ex_date", "cash").rows() == [
            (D("2012-03-01"), 0.4)
        ]
        assert stats["overlap_days_dropped"] == 22 and stats["priced_securities"] == 1


def test_compaction_reads_securities_in_batches(tmp_path):
    """Many securities, a batch of two: the same tables as one batch."""
    tables = []
    for batch in (2, 100):
        layout = Layout(tmp_path / str(batch))
        for n in range(7):
            body = price_csv(D("2012-11-01"), D("2013-02-28"), level=10.0 + n)
            stored(layout, 100 * (n + 1), f"S{n}", body, "2013-02-28")
        stats = backfill.compact(layout, batch=batch)
        assert stats["priced_securities"] == 7 and stats["securities_parsed"] == 7
        tables.append(backfill.load_prices(layout))
        assert not list(layout.prices.glob("v-*/.work"))
    assert tables[0].equals(tables[1]) and tables[0]["sid"].n_unique() == 7


# --- keeping listed symbols current ------------------------------------------------


def listed(market: Layout) -> list[backfill.Task]:
    """BIG as a symbol still listed, its stored history ending in 2013."""
    return [
        backfill.Task(t.sid, t.symbol, t.vendor_start, t.vendor_end, t.status, True, t.rank)
        for t in tasks(market)
        if t.symbol == "BIG"
    ]


def test_listed_symbols_are_updated_once_nothing_is_left_to_fetch(market):
    vendor_ = Vendor()
    at_noon = {"max_requests": 9, "now": lambda: NOW}
    first = run(market, make_client(market, vendor_), listed(market), **at_noon)
    assert first["outcomes"] == {"ok": 1} and len(vendor_.calls) == 1
    # Checked a moment ago: nothing is asked.
    soon = run(market, make_client(market, vendor_), listed(market), **at_noon)
    assert soon["requests_this_run"] == 0 and len(vendor_.calls) == 1
    backfill.compact(market)
    before = backfill.load_prices(market)

    # A week on, the vendor has two more days, the second with a large payout.
    vendor_.prices["BIG"] = (
        b"date,open,high,low,close,volume,divCash,splitFactor\n"
        b"2014-01-02,30,31,29,30,1000,0.0,1.0\n"
        b"2014-01-03,20,21,19,20,1000,10.0,1.0\n"
    )
    later = NOW + timedelta(days=backfill.REFRESH_AFTER_DAYS, minutes=1)
    update = run(
        market, make_client(market, vendor_), listed(market), max_requests=9, now=lambda: later
    )
    assert update["outcomes"] == {"update": 1}
    assert "startDate=2014-01-01" in vendor_.calls[-1]  # the day after the last stored one
    log = backfill.SymbolLog(market.tiingo)
    assert log.last_day(primary_sid(BIG), "BIG") == D("2014-01-03")
    assert log.latest_outcomes() == {"ok": 1}  # an update is not a new first fetch

    stats = backfill.compact(market)
    after = backfill.load_prices(market)
    assert after.height == before.height + 2 and after["date"].max() == D("2014-01-03")
    assert stats["securities_parsed"] == 1
    # The payout is judged against the close stored before the update began:
    # a third of the price, so not an ordinary dividend. The close fell by
    # the amount, so value did leave the share (see ``curated``).
    assert stats["suspect_distributions"] == 0
    assert stats["distributions_confirmed_by_price"] == 1
    actions = backfill.load_actions(market)
    payout = actions.filter(pl.col("ex_date") == D("2014-01-03"))
    assert payout["source"].to_list() == ["tiingo:distribution_confirmed"]
    assert payout["kind"].to_list() == ["return_of_capital"]
    # Built step by step or all at once, the tables are the same.
    backfill.compact(market, full=True)
    assert backfill.load_prices(market).equals(after)
    assert backfill.load_actions(market).equals(actions)


def test_first_fetches_come_before_updates_and_the_stalest_update_first(market):
    log = backfill.SymbolLog(market.tiingo)
    todo = [
        backfill.Task(1, "AAA", D("2012-01-03"), TODAY, "confirmed", True, 5),
        backfill.Task(2, "BBB", D("2012-01-03"), TODAY, "confirmed", True, 1),
        backfill.Task(3, "CCC", D("2012-01-03"), D("2015-06-30"), "confirmed", False, 2),
        backfill.Task(4, "DDD", D("2012-01-03"), TODAY, "confirmed", True, 3),
    ]
    for sid, symbol, days_ago in ((1, "AAA", 30), (2, "BBB", 9), (3, "CCC", 30), (4, "DDD", 2)):
        at = (NOW - timedelta(days=days_ago)).isoformat()
        log.add({"sid": sid, "symbol": symbol, "outcome": "ok", "last": "2026-11-18", "at": at})
    due = backfill.stale_first(todo, backfill.SymbolLog(market.tiingo), NOW)
    # Not the delisted one, not the one checked two days ago.
    assert [(t.symbol, last) for t, last in due] == [
        ("AAA", D("2026-11-18")),
        ("BBB", D("2026-11-18")),
    ]
    # While a first fetch is still waiting, no update is asked for.
    todo.append(backfill.Task(5, "DEAD", D("2012-01-03"), D("2015-06-30"), "confirmed", False, 9))
    vendor_ = Vendor()
    result = run(market, make_client(market, vendor_), todo, max_requests=1)
    assert result["outcomes"] == {"ok": 1} and [u.split("/")[5] for u in vendor_.calls] == ["DEAD"]


def test_a_failed_update_keeps_the_history_and_is_tried_again_later(market):
    vendor_ = Vendor()
    run(market, make_client(market, vendor_), listed(market), max_requests=9, now=lambda: NOW)
    del vendor_.prices["BIG"]  # the vendor no longer knows the symbol
    later = NOW + timedelta(days=8)
    result = run(
        market, make_client(market, vendor_), listed(market), max_requests=9, now=lambda: later
    )
    assert result["outcomes"] == {"update": 1}
    log = backfill.SymbolLog(market.tiingo)
    assert log.finished(primary_sid(BIG), "BIG")
    assert log.last_day(primary_sid(BIG), "BIG") == D("2013-12-31")
    assert backfill.stale_first(listed(market), log, later + timedelta(days=1)) == []
    assert len(backfill.stale_first(listed(market), log, later + timedelta(days=8))) == 1


# --- the outcome log ---------------------------------------------------------------


def test_a_torn_last_line_in_the_outcome_log_is_dropped_not_fatal(tmp_path):
    """A crash mid-write used to make every later run fail to start."""
    path = tmp_path / "symbols.jsonl"
    path.write_bytes(b'{"sid":1,"symbol":"A","outcome":"ok"}\n{"sid":2,"sym')
    log = backfill.SymbolLog(tmp_path)
    assert [r["symbol"] for r in log.records] == ["A"] and log.finished(1, "A")
    log.add({"sid": 2, "symbol": "B", "outcome": "not_found"})
    assert path.read_text("utf-8").splitlines() == [
        '{"sid":1,"symbol":"A","outcome":"ok"}',
        '{"outcome": "not_found", "sid": 2, "symbol": "B"}',
    ]
    assert [r["symbol"] for r in backfill.SymbolLog(tmp_path).records] == ["A", "B"]


def test_a_whole_last_line_without_its_line_end_is_kept(tmp_path):
    path = tmp_path / "symbols.jsonl"
    path.write_bytes(b'{"sid":1,"symbol":"A","outcome":"ok"}')
    backfill.SymbolLog(tmp_path).add({"sid": 2, "symbol": "B", "outcome": "ok"})
    assert [r["symbol"] for r in backfill.SymbolLog(tmp_path).records] == ["A", "B"]


def test_an_edited_outcome_log_is_refused(tmp_path):
    path = tmp_path / "symbols.jsonl"
    path.write_bytes(b'{"sid":1,"symb\n{"sid":2,"symbol":"B","outcome":"ok"}\n')
    with pytest.raises(ValueError, match="unreadable outcome line"):
        backfill.SymbolLog(tmp_path)


def test_finished_is_looked_up_not_searched(tmp_path):
    log = backfill.SymbolLog(tmp_path)
    for n in range(3):
        log.add({"sid": 9, "symbol": "ERR", "outcome": "error"})
        assert log.finished(9, "ERR") is (n == 2)
    assert not log.finished(9, "OTHER") and log.of(9, "OTHER") == []
    assert log.has(9, "ERR", "error") and not log.has(9, "ERR", "ok")


# --- a run nobody watches ----------------------------------------------------------


def run_lines(layout: Layout) -> list[dict]:
    path = layout.reports / "runs.jsonl"
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def unreachable(url, headers, timeout):
    pytest.fail("a request was sent")


def test_a_run_started_while_another_holds_the_lock_leaves_at_once(tmp_path):
    layout = Layout(tmp_path)  # no master, no plan: it must not get that far
    with lock.exclusive(build.pipeline_lock(layout), "backfill run"):
        assert backfill.run_once(layout, max_requests=40, transport=unreachable) == 0
    lines = run_lines(layout)
    assert len(lines) == 1 and lines[0]["stopped"].startswith("not started: backfill run")
    assert not layout.tiingo.exists() and not layout.master.exists()


def test_a_run_with_the_budget_spent_leaves_at_once(tmp_path):
    layout = Layout(tmp_path)
    tiingo.Budget(per_hour=1).save(layout.tiingo / "budget.json")
    ledger = tiingo.Ledger(layout.tiingo)
    ledger.close_request(
        ledger.open_request("prices", "X", 1), status=200, wire_bytes=1, body_bytes=1, outcome="ok"
    )
    before = (layout.tiingo / "ledger.jsonl").read_bytes()
    assert backfill.run_once(layout, max_requests=40, transport=unreachable) == 0
    lines = run_lines(layout)
    assert len(lines) == 1 and lines[0]["stopped"].startswith("budget: hourly limit")
    assert (layout.tiingo / "ledger.jsonl").read_bytes() == before
    assert not build.pipeline_lock(layout).exists()  # released on the way out
    assert not layout.master.exists()  # nothing was read or rebuilt


def test_status_and_the_report_read_while_a_run_is_appending(market):
    run(market, make_client(market, Vendor()), tasks(market), max_requests=50)
    path = market.tiingo / "ledger.jsonl"
    with open(path, "ab") as handle:
        handle.write(b'{"event": "request", "id": 99, "at": "2026-12-19T12')
    before = path.read_bytes()
    status = backfill.status(market)
    assert status["outcomes"] == {"name_mismatch": 1, "ok": 3}
    # Progress through the index names: every planned symbol here was once
    # among the 500 largest; the one whose name did not match is still open.
    assert status["progress"]["top500"] == {"symbols": 4, "fetched": 3, "remaining": 1}
    assert (
        status["progress"]["top1000"] == status["progress"]["all"] == status["progress"]["top500"]
    )
    assert report.tiingo_section(market)["requests_total"] == 6  # the torn one counts
    assert path.read_bytes() == before


def test_a_company_that_changed_cik_answers_to_all_its_names():
    companies = companies_frame(
        [
            company(10, "Mouse Entertainment Co", last_filed="2026-11-01"),
            company(5, "TWDC Enterprises 18 Corp", former=("Mouse Co",), last_filed="2026-02-01"),
            company(7, "Other Co", last_filed="2026-02-01"),
        ]
    )
    links = CompanyLinks([(5, 1000, "MSE", D("2019-05-08"), "before")])
    names = backfill.company_names(companies, links)
    assert names[10] == ["Mouse Entertainment Co", "TWDC Enterprises 18 Corp", "Mouse Co"]
    assert names[7] == ["Other Co"]


def test_the_report_counts_listed_symbols_that_have_fallen_behind(market):
    run(market, make_client(market, Vendor()), tasks(market), max_requests=50)
    backfill.compact(market)
    fresh = report.build(market)["prices"]
    # BIG and SML are listed; their stored histories end in 2013, the vendor's list in 2026.
    assert fresh["listed_symbols_stored"] == 2 and fresh["listed_symbols_stale"] == 2
    assert fresh["listed_symbols_days_behind_max"] > 4000
    assert fresh["vendor_list_last_day"] == "2026-12-18"
