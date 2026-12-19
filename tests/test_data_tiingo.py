"""The price client: budget ledger, refusal handling, and parsing of splits and dividends.

The price file below is hand-made in the vendor's shape; no vendor data is in the repo.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from openharvest.data import http, tiingo
from openharvest.schemas import CORPORATE_ACTION, PRICE_DAILY

T0 = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)

PRICES = b"""date,open,high,low,close,volume,divCash,splitFactor
2020-08-26,504.0,507.0,500.0,506.0,1000,0.0,1.0
2020-08-27,508.0,509.0,495.0,500.0,1200,0.82,1.0
2020-08-28,504.0,505.0,498.0,499.0,900,0.0,1.0
2020-08-31,127.0,131.0,126.0,129.0,5000,0.0,4.0
2020-09-01,0.0,0.0,0.0,134.0,0,0.0,1.0
2020-09-02,137.0,138.0,127.0,0.0,700,0.0,1.0
2020-09-03,126.0,129.0,120.0,131.0,800,0.0,1.0
2020-09-04,120.0,123.0,110.0,121.0,-5,0.0,0.1
"""


class Clock:
    def __init__(self, now: datetime = T0) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs: float) -> None:
        self.now += timedelta(**kwargs)


def spend(ledger: tiingo.Ledger, n: int = 1, size: int = 1000, outcome: str = "ok") -> None:
    for _ in range(n):
        request_id = ledger.open_request("prices", "X", size)
        ledger.close_request(
            request_id, status=200, wire_bytes=size, body_bytes=size, outcome=outcome
        )


# --- the ledger --------------------------------------------------------------------


def test_hourly_limit_holds_and_reopens_as_requests_age(tmp_path):
    clock = Clock()
    ledger = tiingo.Ledger(tmp_path, tiingo.Budget(per_hour=3), now=clock)
    spend(ledger, 3)
    with pytest.raises(tiingo.BudgetExhausted, match="hourly"):
        ledger.check(1)
    clock.advance(minutes=59)
    with pytest.raises(tiingo.BudgetExhausted):
        ledger.check(1)
    clock.advance(minutes=2)
    ledger.check(1)


def test_daily_and_byte_limits(tmp_path):
    clock = Clock()
    budget = tiingo.Budget(per_hour=100, per_day=4, bytes_per_30d=10_000)
    ledger = tiingo.Ledger(tmp_path, budget, now=clock)
    spend(ledger, 2, size=4000)
    with pytest.raises(tiingo.BudgetExhausted, match="byte"):
        ledger.check(2001)  # 8,000 used; 2,001 more would pass 10,000
    ledger.check(2000)
    spend(ledger, 2, size=10)
    with pytest.raises(tiingo.BudgetExhausted, match="daily"):
        ledger.check(1)
    clock.advance(days=1, minutes=1)
    ledger.check(1)
    clock.advance(days=30)
    assert ledger.usage().bytes_30d == 0 and ledger.usage().bytes_total == 8020


def test_the_ledger_survives_a_restart(tmp_path):
    clock = Clock()
    spend(tiingo.Ledger(tmp_path, tiingo.Budget(per_hour=2), now=clock), 2)
    reopened = tiingo.Ledger(tmp_path, tiingo.Budget(per_hour=2), now=clock)
    assert reopened.usage().requests_hour == 2
    with pytest.raises(tiingo.BudgetExhausted):
        reopened.open_request("prices", "Y", 1)
    assert reopened.usage().requests_total == 2  # the refused request was not recorded


def test_a_request_that_never_finished_still_counts(tmp_path):
    clock = Clock()
    budget = tiingo.Budget(per_hour=5, bytes_per_30d=5_000_000, unfinished_bytes=2_000_000)
    tiingo.Ledger(tmp_path, budget, now=clock).open_request("prices", "X", 1)  # then a crash
    reopened = tiingo.Ledger(tmp_path, budget, now=clock)
    usage = reopened.usage()
    assert usage.requests_hour == 1 and usage.bytes_30d == 2_000_000


def test_a_torn_last_line_is_counted_and_repaired(tmp_path):
    clock = Clock()
    ledger = tiingo.Ledger(tmp_path, tiingo.Budget(), now=clock)
    spend(ledger, 1)
    with open(ledger.path, "ab") as handle:
        handle.write(b'{"event": "request", "id": 1, "at": "2026-12-19T1')  # cut short
    reopened = tiingo.Ledger(tmp_path, tiingo.Budget(), now=clock)
    assert reopened.usage().requests_total == 2
    assert reopened.entries[1].kind == "torn"
    spend(reopened, 1)  # appending after the repair keeps the file readable
    lines = ledger.path.read_text("utf-8").splitlines()
    assert all(json.loads(line) for line in lines)
    assert tiingo.Ledger(tmp_path, tiingo.Budget(), now=clock).usage().requests_total == 3


def test_two_ledgers_on_one_file_share_one_allowance(tmp_path):
    """Found in review: two ledgers each counted only their own requests, so
    together they sent twice the hourly limit and gave two requests one id."""
    budget = tiingo.Budget(per_hour=2)
    first = tiingo.Ledger(tmp_path, budget, now=Clock())
    second = tiingo.Ledger(tmp_path, budget, now=Clock())
    sent = 0
    for ledger in (first, second, first, second, first, second):
        try:
            spend(ledger)
            sent += 1
        except tiingo.BudgetExhausted:
            pass
    assert sent == 2
    reloaded = tiingo.Ledger(tmp_path, budget, now=Clock())
    assert reloaded.usage().requests_hour == 2 and sorted(reloaded.entries) == [0, 1]
    lines = (tmp_path / "ledger.jsonl").read_text("utf-8").splitlines()
    assert len(lines) == 4  # a request line and a result line for each


def test_a_read_only_ledger_counts_a_torn_line_and_writes_nothing(tmp_path):
    """Status and the report may run while the backfill is appending."""
    spend(tiingo.Ledger(tmp_path, tiingo.Budget(), now=Clock()), 2)
    path = tmp_path / "ledger.jsonl"
    with open(path, "ab") as handle:
        handle.write(b'{"event": "request", "id": 2, "at": "2026-12-19T1')
    before = path.read_bytes()
    reader = tiingo.Ledger(tmp_path, tiingo.Budget(), now=Clock(), read_only=True)
    assert reader.usage().requests_total == 3  # the torn request is counted
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]
    with pytest.raises(RuntimeError, match="read-only"):
        reader.open_request("prices", "X", 1)
    # The next writer repairs it, as before.
    assert tiingo.Ledger(tmp_path, tiingo.Budget(), now=Clock()).usage().requests_total == 3
    assert path.read_bytes() != before


def test_an_edited_ledger_is_refused(tmp_path):
    (tmp_path / "ledger.jsonl").write_text('not json\n{"event": "x"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="unreadable"):
        tiingo.Ledger(tmp_path, tiingo.Budget())


def test_a_refusal_starts_a_cooloff_that_doubles(tmp_path):
    clock = Clock()
    ledger = tiingo.Ledger(tmp_path, tiingo.Budget(per_hour=100, cooloff_minutes=60), now=clock)
    spend(ledger, 1, outcome="refused")
    with pytest.raises(tiingo.BudgetExhausted, match="cooling off"):
        ledger.check(1)
    clock.advance(minutes=61)
    spend(ledger, 1, outcome="refused")  # allowed again, refused again
    clock.advance(minutes=61)
    with pytest.raises(tiingo.BudgetExhausted, match="cooling off"):
        ledger.check(1)  # second refusal in a row: two hours
    clock.advance(minutes=60)
    spend(ledger, 1)  # a success ends the streak
    assert ledger.usage().refused_until is None


def test_budget_file_round_trip_and_unknown_fields(tmp_path):
    tiingo.Budget(per_hour=7, per_day=9).save(tmp_path / "budget.json")
    assert tiingo.Ledger(tmp_path).budget == tiingo.Budget(per_hour=7, per_day=9)
    (tmp_path / "budget.json").write_text('{"per_week": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match="unknown"):
        tiingo.Budget.load(tmp_path / "budget.json")


@settings(max_examples=40, deadline=None)
@given(st.lists(st.tuples(st.integers(0, 50), st.integers(0, 5000)), max_size=60))
def test_no_sequence_of_requests_exceeds_the_budget(tmp_path_factory, steps):
    """Whatever the timing and sizes, the hourly count and 30-day bytes stay in budget."""
    clock = Clock()
    budget = tiingo.Budget(per_hour=5, per_day=20, bytes_per_30d=30_000)
    ledger = tiingo.Ledger(tmp_path_factory.mktemp("ledger"), budget, now=clock)
    for minutes, size in steps:
        clock.advance(minutes=minutes)
        try:
            request_id = ledger.open_request("prices", "X", size)
        except tiingo.BudgetExhausted:
            continue
        ledger.close_request(request_id, status=200, wire_bytes=size, body_bytes=size, outcome="ok")
        usage = ledger.usage()
        assert usage.requests_hour <= budget.per_hour
        assert usage.requests_day <= budget.per_day
        assert usage.bytes_30d <= budget.bytes_per_30d


# --- refusals ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "body", "expect_csv", "outcome"),
    [
        (200, PRICES, True, "ok"),
        (429, b"Too Many Requests", True, "refused"),
        (
            200,
            b'{"detail":"Error: You have run over your hourly request allocation."}',
            True,
            "refused",
        ),
        (200, b"Error: You have run over your monthly bandwidth allocation.", True, "refused"),
        (404, b'{"detail":"Not found."}', True, "not_found"),
        (401, b'{"detail":"Invalid token."}', True, "auth"),
        (200, b"open,high\n1,2\n", True, "bad"),
        (500, b"oops", True, "bad"),
        (200, b'{"ticker":"abc","name":"ABC Corp"}', False, "ok"),
        (200, b"<html>", False, "bad"),
        # Found in review: words of refusal inside the data itself are not a refusal.
        (
            200,
            b'{"ticker":"abc","name":"ABC Holdings Limited",'
            b'"description":"ABC provides detailed engineering services"}',
            False,
            "ok",
        ),
        (
            200,
            b'{"ticker":"xyz","name":"XYZ Corp",'
            b'"description":"Maker of error-correction chips; exceeded 1bn in sales"}',
            False,
            "ok",
        ),
        (200, b'{"ticker":"q","description":"Company not found in most indexes"}', False, "ok"),
        (200, b'{"name":"No ticker key"}', False, "bad"),
        (200, b'{"detail":"You have exceeded your limit."}', False, "refused"),
        (200, b'{"detail":"Not found."}', False, "not_found"),
        (403, b'{"detail":"You have run over your allocation."}', False, "refused"),
        (200, b'[{"ticker":"abc"}]', False, "bad"),
        (200, b"date,close\n", True, "ok"),  # an update with no new days
    ],
)
def test_classify(status, body, expect_csv, outcome):
    assert tiingo.classify(status, body, expect_csv=expect_csv)[0] == outcome


def client(tmp_path, transport, budget=None, clock=None):
    ledger = tiingo.Ledger(tmp_path, budget or tiingo.Budget(), now=clock or Clock())
    return tiingo.Client(
        tmp_path, "test-token", ledger, transport=transport, today=lambda: date(2026, 12, 19)
    )


def test_a_good_response_is_kept_raw_and_charged(tmp_path):
    seen = {}

    def transport(url, headers, timeout):
        seen.update(url=url, headers=dict(headers))
        return http.Response(200, {}, PRICES, len(PRICES))

    c = client(tmp_path, transport)
    assert c.prices_csv("CON") == PRICES
    assert "format=csv" in seen["url"] and "columns=date,open,high,low,close,volume" in seen["url"]
    assert "test-token" not in seen["url"]  # the key travels in a header, never in the URL
    raw = tiingo.latest_raw(tmp_path, "prices", "CON")
    assert raw is not None and raw.name == "t_CON.2026-12-19.csv.gz"  # CON is reserved on Windows
    assert tiingo.read_raw(raw) == PRICES
    assert c.ledger.usage().bytes_total == len(PRICES)
    assert tiingo.latest_raw(tmp_path, "prices", "CO") is None


def test_a_refusal_stops_cleanly_and_later_calls_send_nothing(tmp_path):
    calls = []

    def transport(url, headers, timeout):
        calls.append(url)
        return http.Response(429, {}, b"Too Many Requests", 17)

    c = client(tmp_path, transport)
    with pytest.raises(tiingo.Refused):
        c.prices_csv("AAA")
    with pytest.raises(tiingo.BudgetExhausted, match="cooling off"):
        c.prices_csv("BBB")
    assert len(calls) == 1  # no retry, no second request
    assert tiingo.latest_raw(tmp_path, "prices", "AAA") is None
    assert c.ledger.outcomes("prices") == {"AAA": ["refused"]}


def test_a_refusal_in_the_body_of_a_200_is_still_a_refusal(tmp_path):
    body = b'{"detail":"Error: You have run over your 500 symbol look up for this month."}'
    c = client(tmp_path, lambda u, h, t: http.Response(200, {}, body, len(body)))
    with pytest.raises(tiingo.Refused):
        c.prices_csv("AAA")


def test_network_errors_are_charged_once_and_not_retried(tmp_path):
    calls = []

    def transport(url, headers, timeout):
        calls.append(url)
        raise OSError("reset")

    c = client(tmp_path, transport)
    with pytest.raises(OSError):
        c.prices_csv("AAA")
    assert len(calls) == 1 and c.ledger.usage().requests_total == 1


def test_nothing_is_sent_when_the_budget_is_spent(tmp_path):
    c = client(tmp_path, lambda *a: pytest.fail("sent a request"), tiingo.Budget(per_hour=0))
    with pytest.raises(tiingo.BudgetExhausted):
        c.meta("AAA")


def test_unknown_symbol_and_metadata(tmp_path):
    replies = iter(
        [
            http.Response(404, {}, b'{"detail":"Not found."}', 23),
            http.Response(200, {}, b'{"ticker":"abc","name":"ABC Corp"}', 34),
        ]
    )
    c = client(tmp_path, lambda u, h, t: next(replies))
    with pytest.raises(LookupError):
        c.prices_csv("NOPE")
    assert c.meta("ABC")["name"] == "ABC Corp"


# --- parsing -----------------------------------------------------------------------


def test_split_and_dividend_become_events_on_their_ex_dates():
    parsed = tiingo.parse_prices(PRICES, sid=32019300)
    assert PRICE_DAILY.validate(parsed.prices) is parsed.prices
    assert CORPORATE_ACTION.validate(parsed.actions) is parsed.actions
    events = {(r["ex_date"], r["kind"]): r for r in parsed.actions.iter_rows(named=True)}
    split = events[(date(2020, 8, 31), "split")]
    assert split["ratio"] == 4.0 and split["cash"] is None
    dividend = events[(date(2020, 8, 27), "cash_dividend")]
    assert dividend["cash"] == 0.82 and dividend["ratio"] is None
    reverse = events[(date(2020, 9, 4), "split")]
    assert reverse["ratio"] == 0.1
    assert len(events) == 3
    assert set(parsed.actions["source"]) == {"tiingo"}
    # Prices are raw: the close falls by the split ratio and is not smoothed.
    closes = dict(zip(parsed.prices["date"], parsed.prices["close"], strict=True))
    assert closes[date(2020, 8, 28)] == 499.0 and closes[date(2020, 8, 31)] == 129.0


def test_unusable_rows_are_quarantined_with_a_reason_not_dropped():
    parsed = tiingo.parse_prices(PRICES, sid=1)
    assert parsed.quarantined.select("date", "reason").rows() == [
        (date(2020, 9, 2), "close not positive"),
        (date(2020, 9, 3), "close outside the day's range"),
    ]
    assert parsed.prices.height + parsed.quarantined.height == 8
    row = parsed.prices.filter(pl.col("date") == date(2020, 9, 1)).row(0, named=True)
    assert row["open"] is None and row["high"] is None and row["close"] == 134.0
    negative_volume = parsed.prices.filter(pl.col("date") == date(2020, 9, 4)).row(0, named=True)
    assert negative_volume["volume"] is None


def test_a_nonsense_split_or_dividend_is_quarantined_not_ignored():
    body = (
        b"date,open,high,low,close,volume,divCash,splitFactor\n"
        b"2020-01-02,1,2,1,1.5,10,-0.5,1\n"
        b"2020-01-03,1,2,1,1.5,10,0,0\n"
        b"2020-01-06,1,2,1,1.5,10,0,-2\n"
        b"2020-01-07,1,2,1,1.5,10,0.01,1\n"
    )
    parsed = tiingo.parse_prices(body, 100)
    assert parsed.quarantined.select("date", "reason").rows() == [
        (date(2020, 1, 2), "cash amount negative"),
        (date(2020, 1, 3), "split factor not positive"),
        (date(2020, 1, 6), "split factor not positive"),
    ]
    assert parsed.prices["date"].to_list() == [date(2020, 1, 7)]
    assert parsed.actions.select("ex_date", "kind", "cash").rows() == [
        (date(2020, 1, 7), "cash_dividend", 0.01)
    ]


def test_a_distribution_too_large_to_be_a_dividend_is_marked():
    """A spin-off the vendor writes as cash: 30 a share on a price near 100."""
    body = (
        b"date,open,high,low,close,volume,divCash,splitFactor\n"
        b"2014-03-31,100,101,99,100,10,0,1\n"
        b"2014-04-01,100,101,99,100,10,0.5,1\n"
        b"2014-04-02,100,101,99,100,10,0,1\n"
        b"2014-04-03,70,71,69,70,10,30.0,1\n"
    )
    actions = tiingo.parse_prices(body, 5).actions.sort("ex_date")
    CORPORATE_ACTION.validate(actions)
    assert actions.select("ex_date", "cash", "source").rows() == [
        (date(2014, 4, 1), 0.5, "tiingo"),
        (date(2014, 4, 3), 30.0, "tiingo:suspect_distribution"),
    ]
    # The first row of a file that continues a stored history is judged against
    # the close before it, which the caller supplies.
    first_row = (
        b"date,open,high,low,close,volume,divCash,splitFactor\n2014-04-03,70,71,69,70,10,30,1\n"
    )
    assert tiingo.parse_prices(first_row, 5).actions["source"].to_list() == ["tiingo"]
    assert tiingo.parse_prices(first_row, 5, prior_close=100.0).actions["source"].to_list() == [
        "tiingo:suspect_distribution"
    ]


def test_action_ids_are_stable_and_distinct():
    first = tiingo.parse_prices(PRICES, sid=7).actions
    again = tiingo.parse_prices(PRICES, sid=7).actions
    other = tiingo.parse_prices(PRICES, sid=8).actions
    assert first.equals(again)
    assert not set(first["action_id"]) & set(other["action_id"])
    assert first["action_id"].n_unique() == first.height


def test_malformed_files_are_errors():
    with pytest.raises(ValueError, match="lacks columns"):
        tiingo.parse_prices(b"date,close\n2020-01-02,1.0\n", 1)
    doubled = PRICES + b"2020-09-04,1,1,1,1,1,0.0,1.0\n"
    with pytest.raises(ValueError, match="repeats a date"):
        tiingo.parse_prices(doubled, 1)


def test_an_empty_history_parses_to_empty_contract_tables():
    parsed = tiingo.parse_prices(b"date,open,high,low,close,volume,divCash,splitFactor\n", 1)
    assert parsed.prices.is_empty() and parsed.actions.is_empty()
    PRICE_DAILY.validate(parsed.prices)
    CORPORATE_ACTION.validate(parsed.actions)
