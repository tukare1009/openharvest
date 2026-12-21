"""Atomic writes, HTTP retries and the trading calendar: the plumbing under the data stream."""

from __future__ import annotations

import io
import os
import random
import zipfile
from datetime import UTC, date, datetime, timedelta
from http.client import IncompleteRead

import pytest
from hypothesis import given
from hypothesis import strategies as st

from openharvest.data import http, lock, tradingdays
from openharvest.data.atomic import atomic_open, sweep_temp, write_bytes, write_json
from openharvest.data.store import read_table, write_table
from openharvest.schemas import SECURITY, ContractError


def reply(status: int, body: bytes = b"ok") -> http.Response:
    return http.Response(status, {}, body, len(body))


def scripted(*steps):
    """A transport that plays back responses or raises exceptions, in order."""
    calls: list[str] = []
    queue = list(steps)

    def transport(url, headers, timeout):
        calls.append(url)
        step = queue.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    return transport, calls


# --- atomic writes ---------------------------------------------------------------


def test_a_failed_write_leaves_the_old_file_and_no_temporary(tmp_path):
    target = tmp_path / "t.bin"
    write_bytes(target, b"old")
    with pytest.raises(RuntimeError), atomic_open(target) as handle:
        handle.write(b"half of the new conte")
        raise RuntimeError("disk pulled")
    assert target.read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == ["t.bin"]


def test_a_failed_first_write_leaves_nothing(tmp_path):
    target = tmp_path / "deep" / "t.bin"
    with pytest.raises(RuntimeError), atomic_open(target) as handle:
        handle.write(b"partial")
        raise RuntimeError
    assert not target.exists() and list(target.parent.iterdir()) == []


def test_no_overwrite_refuses_and_keeps_the_original(tmp_path):
    target = tmp_path / "raw.csv"
    write_bytes(target, b"first", overwrite=False)
    with pytest.raises(FileExistsError):
        write_bytes(target, b"second", overwrite=False)
    assert target.read_bytes() == b"first"
    assert [p.name for p in tmp_path.iterdir()] == ["raw.csv"]


def test_only_a_durable_write_is_flushed_to_disk(tmp_path, monkeypatch):
    synced: list[int] = []
    monkeypatch.setattr(os, "fsync", lambda fd: synced.append(fd))
    with atomic_open(tmp_path / "kept.bin") as handle:
        handle.write(b"a")
    assert len(synced) == 1
    with atomic_open(tmp_path / "derived.bin", durable=False) as handle:
        handle.write(b"b")
    assert len(synced) == 1
    assert (tmp_path / "derived.bin").read_bytes() == b"b"
    assert not list(tmp_path.glob(".*.tmp"))


def test_risk_month_tables_are_written_without_a_flush(tmp_path, monkeypatch):
    from datetime import date as day

    import polars as pl

    from openharvest.risk.store import TableWriter
    from openharvest.schemas import SPECIFIC_RISK

    synced: list[int] = []
    monkeypatch.setattr(os, "fsync", lambda fd: synced.append(fd))
    frame = SPECIFIC_RISK.conform(
        pl.DataFrame({"model": ["m"], "date": [day(2020, 1, 2)], "sid": [1], "variance": [0.01]})
    )
    writer = TableWriter(tmp_path)
    writer.add({"specific_risk": frame})
    writer.close()
    assert writer.rows_written == {"specific_risk": 1}
    assert synced == []


def test_sweep_removes_only_stray_temporaries(tmp_path):
    write_json(tmp_path / "keep.json", {"a": 1})
    (tmp_path / ".keep.json.deadbeef.tmp").write_bytes(b"x")
    assert sweep_temp(tmp_path) == 1
    assert [p.name for p in tmp_path.iterdir()] == ["keep.json"]


def test_write_table_refuses_a_table_that_breaks_its_contract(tmp_path):
    bad = SECURITY.empty().with_columns()  # right columns
    good = write_table(tmp_path / "s.parquet", SECURITY, bad)
    assert read_table(tmp_path / "s.parquet", SECURITY).equals(good)
    with pytest.raises(ContractError):
        write_table(tmp_path / "x.parquet", SECURITY, bad.drop("sid"))
    assert not (tmp_path / "x.parquet").exists()


# --- retries -----------------------------------------------------------------------


def test_transient_failures_are_retried_with_bounded_jittered_waits():
    transport, calls = scripted(OSError("reset"), reply(503), TimeoutError(), reply(200, b"data"))
    waits: list[float] = []
    policy = http.RetryPolicy(attempts=4, base=1.0, cap=3.0)
    got = http.get(
        "http://x", policy=policy, transport=transport, sleep=waits.append, rng=random.Random(1)
    )
    assert got.body == b"data" and len(calls) == 4
    assert len(waits) == 3
    assert all(0 <= w <= limit for w, limit in zip(waits, (1.0, 2.0, 3.0), strict=True))


def test_gives_up_after_the_last_attempt():
    transport, calls = scripted(*[OSError("down")] * 3)
    with pytest.raises(http.TransientError, match="3 attempts"):
        http.get(
            "http://x",
            policy=http.RetryPolicy(attempts=3),
            transport=transport,
            sleep=lambda _: None,
        )
    assert len(calls) == 3


def test_a_body_cut_short_is_a_transient_failure_like_any_other():
    """Found in review: ``IncompleteRead`` is not an OSError and went straight
    through the retry loop and the callers that expect ``TransientError``."""
    transport, calls = scripted(IncompleteRead(b"x"), reply(200, b"whole"))
    assert http.get("http://x", transport=transport, sleep=lambda _: None).body == b"whole"
    assert len(calls) == 2
    always, _ = scripted(*[IncompleteRead(b"x")] * 2)
    with pytest.raises(http.TransientError, match="IncompleteRead"):
        http.get(
            "http://x", policy=http.RetryPolicy(attempts=2), transport=always, sleep=lambda _: None
        )


@pytest.mark.parametrize("status", [400, 401, 403, 404, 429])
def test_a_refusal_is_returned_at_once_and_never_retried(status):
    transport, calls = scripted(reply(status, b"no"))
    got = http.get("http://x", transport=transport, sleep=lambda _: pytest.fail("slept"))
    assert got.status == status and len(calls) == 1


@given(st.integers(0, 12), st.integers(0, 2**32))
def test_backoff_never_exceeds_its_cap(retry, seed):
    policy = http.RetryPolicy(base=0.5, cap=8.0)
    assert 0 <= policy.wait(retry, random.Random(seed)) <= min(8.0, 0.5 * 2**retry)


def test_throttle_spaces_calls():
    now = [100.0]
    slept: list[float] = []

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    throttle = http.Throttle(0.5, clock=lambda: now[0], sleep=sleep)
    throttle.wait()
    now[0] += 0.2
    throttle.wait()
    now[0] += 2.0
    throttle.wait()
    assert slept == [pytest.approx(0.3)]


class FakeStream:
    def __init__(
        self,
        status: int,
        body: bytes,
        *,
        total: int | None = None,
        die_after=None,
        etag: str | None = '"v1"',
        error: Exception | None = None,
    ):
        self.status = status
        self.headers = {"content-length": str(total if total is not None else len(body))}
        if etag:
            self.headers["etag"] = etag
        self._body, self._die_after, self._sent = body, die_after, 0
        self._error = error or OSError("connection lost")

    def read(self, n: int) -> bytes:
        if self._die_after is not None and self._sent >= self._die_after:
            raise self._error
        chunk = self._body[self._sent : self._sent + n]
        self._sent += len(chunk)
        return chunk

    def close(self) -> None:
        pass


def test_download_resumes_a_partial_file_and_only_then_names_it(tmp_path):
    body = bytes(range(256)) * 40
    asked: list[dict[str, str]] = []

    def opener(url, headers, timeout):
        asked.append(dict(headers))
        if "Range" not in headers:
            # The first try dies mid-body, with the error urllib raises for that.
            return FakeStream(200, body, die_after=4096, error=IncompleteRead(b"", 100))
        start = int(headers["Range"].removeprefix("bytes=").rstrip("-"))
        return FakeStream(206, body[start:])

    dest = tmp_path / "big.zip"
    size = http.download("http://x/big.zip", dest, opener=opener, sleep=lambda _: None, chunk=1024)
    assert size == len(body) and dest.read_bytes() == body
    assert "Range" not in asked[0] and asked[1]["Range"] == "bytes=4096-"
    assert asked[1]["If-Range"] == '"v1"'  # only as the same version of the file
    assert sorted(p.name for p in tmp_path.iterdir()) == ["big.zip"]
    # A second call does not touch the network.
    assert http.download("http://x/big.zip", dest, opener=lambda *a: pytest.fail("fetched")) == size


def test_a_file_republished_between_tries_is_fetched_whole_not_spliced(tmp_path):
    """Found in review: half of the old file plus half of the new one."""
    old, new = b"A" * 6000, b"B" * 7000
    served = [FakeStream(200, old, die_after=4096, etag='"old"')]

    def opener(url, headers, timeout):
        if served:
            return served.pop()
        # The server no longer has the version asked for: it ignores the range.
        assert headers.get("If-Range") == '"old"'
        return FakeStream(200, new, etag='"new"')

    dest = tmp_path / "big.zip"
    http.download("http://x", dest, opener=opener, sleep=lambda _: None, chunk=1024)
    assert dest.read_bytes() == new


def test_a_partial_file_of_unknown_version_is_not_resumed(tmp_path):
    dest = tmp_path / "big.zip"
    dest.with_name("big.zip.part").write_bytes(b"left by an older run")
    asked = []

    def opener(url, headers, timeout):
        asked.append(dict(headers))
        return FakeStream(200, b"whole file", etag=None)

    http.download("http://x", dest, opener=opener, sleep=lambda _: None)
    assert dest.read_bytes() == b"whole file" and "Range" not in asked[0]


def zip_bytes(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def test_a_corrupt_archive_is_rejected_before_it_gets_its_name(tmp_path):
    good = zip_bytes({"a.json": b"x" * 500, "b.json": b"y" * 500})
    bad = bytearray(good)
    bad[good.index(b"x" * 500) + 10] ^= 0xFF  # one flipped byte inside a member
    served = [FakeStream(200, good), FakeStream(200, bytes(bad))]
    dest = tmp_path / "facts.zip"
    size = http.download(
        "http://x",
        dest,
        opener=lambda *a: served.pop(),
        sleep=lambda _: None,
        verify=http.zip_is_whole,
    )
    assert size == len(good) and dest.read_bytes() == good and not served
    # If every try is bad, no file is left under the final name or as a partial.
    dest.unlink()
    with pytest.raises(http.TransientError, match="rejected"):
        http.download(
            "http://x",
            dest,
            opener=lambda *a: FakeStream(200, b"not a zip at all"),
            sleep=lambda _: None,
            policy=http.RetryPolicy(attempts=2),
            verify=http.zip_is_whole,
        )
    assert list(tmp_path.iterdir()) == []


def test_download_that_keeps_failing_leaves_no_finished_file(tmp_path):
    def opener(url, headers, timeout):
        raise OSError("no route")

    dest = tmp_path / "big.zip"
    with pytest.raises(http.TransientError):
        http.download(
            "http://x",
            dest,
            opener=opener,
            sleep=lambda _: None,
            policy=http.RetryPolicy(attempts=2),
        )
    assert not dest.exists()


# --- trading days ------------------------------------------------------------------


def test_known_market_holidays():
    closed = [
        date(2012, 10, 29),  # Hurricane Sandy
        date(2015, 4, 3),  # Good Friday
        date(2021, 7, 5),  # Independence Day observed on Monday
        date(2022, 6, 20),  # Juneteenth observed
        date(2023, 1, 2),  # New Year's Day observed
        date(2024, 11, 28),  # Thanksgiving
        date(2026, 12, 25),
    ]
    assert not any(tradingdays.is_trading_day(d) for d in closed)
    # New Year's Day on a Saturday is not observed on the Friday before.
    assert tradingdays.is_trading_day(date(2021, 12, 31))
    assert tradingdays.is_trading_day(date(2021, 6, 18))  # before the exchange adopted Juneteenth
    # 252 trading days in an ordinary year.
    days_2019 = sum(
        tradingdays.is_trading_day(date(2019, 1, 1) + timedelta(days=i)) for i in range(365)
    )
    assert days_2019 == 252


def at(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


def test_available_date_follows_the_close_in_new_york():
    # 15:59 New York (summer, UTC-4) on a Thursday: public that day.
    assert tradingdays.available_date(at("2023-08-03T19:59:59")) == date(2023, 8, 3)
    # 16:00 exactly is not before the close.
    assert tradingdays.available_date(at("2023-08-03T20:00:00")) == date(2023, 8, 4)
    # Friday evening rolls to Monday; a holiday Monday rolls to Tuesday.
    assert tradingdays.available_date(at("2023-08-04T22:08:27")) == date(2023, 8, 7)
    assert tradingdays.available_date(at("2023-09-01T21:30:00")) == date(2023, 9, 5)
    # Winter time: 20:30 UTC is 15:30 in New York.
    assert tradingdays.available_date(at("2023-12-07T20:30:00")) == date(2023, 12, 7)
    # A filing accepted on a Saturday.
    assert tradingdays.available_date(at("2023-08-05T15:00:00")) == date(2023, 8, 7)
    with pytest.raises(ValueError):
        tradingdays.available_date(datetime(2023, 8, 3, 12, 0))


@given(st.dates(date(2000, 1, 1), date(2035, 12, 31)))
def test_next_trading_day_is_the_first_one_after(day):
    nxt = tradingdays.next_trading_day(day)
    assert nxt > day and tradingdays.is_trading_day(nxt)
    assert not any(
        tradingdays.is_trading_day(day + timedelta(days=i)) for i in range(1, (nxt - day).days)
    )
    assert tradingdays.trading_days_between(day, nxt) == 1
    assert tradingdays.previous_trading_day(nxt) <= day


# --- one writer at a time ---------------------------------------------------------


def test_a_second_holder_is_turned_away_and_the_lock_is_released_after(tmp_path):
    path = tmp_path / "locks" / "pipeline.lock"
    with lock.exclusive(path, "backfill run"):
        with pytest.raises(lock.LockHeld, match="backfill run"), lock.exclusive(path, "build"):
            pytest.fail("two holders at once")
        assert path.exists()  # the refused attempt did not remove the holder's lock
    assert not path.exists()
    with lock.exclusive(path, "build"):
        pass


def test_a_lock_is_released_when_the_job_fails(tmp_path):
    path = tmp_path / "pipeline.lock"
    with pytest.raises(RuntimeError), lock.exclusive(path, "job"):
        raise RuntimeError("crashed inside")
    assert not path.exists()


def test_a_lock_left_by_a_dead_process_is_taken_over(tmp_path):
    path = tmp_path / "pipeline.lock"
    write_json(path, {"pid": 4_000_000_000, "at": datetime.now(UTC).isoformat(), "what": "old"})
    with lock.exclusive(path, "new", alive=lambda pid: False):
        assert f'"pid": {os.getpid()}' in path.read_text("utf-8")
    assert sorted(p.name for p in tmp_path.iterdir()) == []


def test_a_lock_held_too_long_is_taken_over_and_not_removed_by_its_old_owner(tmp_path):
    path = tmp_path / "pipeline.lock"
    start = datetime(2026, 12, 19, 8, 0, tzinfo=UTC)
    clock = [start]
    with lock.exclusive(path, "hung job", now=lambda: clock[0], alive=lambda pid: True):
        clock[0] = start + timedelta(hours=5)
        again = lock.exclusive(path, "next", now=lambda: clock[0], alive=lambda pid: True)
        with pytest.raises(lock.LockHeld), again:  # alive and not yet too old
            pass
        clock[0] = start + timedelta(hours=7)
        with lock.exclusive(path, "next", now=lambda: clock[0], alive=lambda pid: True):
            assert '"what": "next"' in path.read_text("utf-8")
    assert not path.exists()


def test_a_torn_lock_file_is_stale_only_once_it_is_old(tmp_path):
    path = tmp_path / "pipeline.lock"
    path.write_text('{"pid": 12', encoding="utf-8")  # being written, or left by a crash
    with pytest.raises(lock.LockHeld), lock.exclusive(path, "job"):
        pass
    old = datetime.now(UTC).timestamp() - 3600
    os.utime(path, (old, old))
    with lock.exclusive(path, "job"):
        pass


def test_this_process_is_alive_and_a_made_up_one_is_not():
    assert lock.pid_alive(os.getpid())
    assert not lock.pid_alive(0) and not lock.pid_alive(4_000_000_000)
