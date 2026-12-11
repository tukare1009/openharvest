"""The collector stores each day's files once, untouched, and records what happened."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime

import pytest

from openharvest.collect import Source, parse_symbol_directory, snapshot, verify

DAY = date(2026, 12, 11)
NOW = lambda: datetime(2026, 12, 11, 23, 0, tzinfo=UTC)  # noqa: E731
SOURCES = [Source("a", "http://x/a", "a.txt"), Source("b", "http://x/b", "b.txt", min_bytes=5)]


def fetcher(bodies: dict[str, bytes | Exception]):
    calls: list[str] = []

    def fetch(url: str) -> bytes:
        calls.append(url)
        body = bodies[url]
        if isinstance(body, Exception):
            raise body
        return body

    return fetch, calls


def manifest(root):
    return [json.loads(x) for x in (root / "manifest.jsonl").read_text("utf-8").splitlines()]


def test_snapshot_stores_bytes_and_hashes(tmp_path):
    fetch, _ = fetcher({"http://x/a": b"alpha", "http://x/b": b"bravo!"})
    records = snapshot(tmp_path, DAY, sources=SOURCES, fetch=fetch, now=NOW)
    assert [r["ok"] for r in records] == [True, True]
    stored = tmp_path / "a" / "2026" / "2026-12-11_a.txt"
    assert stored.read_bytes() == b"alpha"
    assert records[0]["sha256"] == hashlib.sha256(b"alpha").hexdigest()
    assert records[0]["path"] == "a/2026/2026-12-11_a.txt"
    assert manifest(tmp_path) == records
    assert verify(tmp_path) == []


def test_second_run_fetches_nothing_and_never_overwrites(tmp_path):
    fetch, _ = fetcher({"http://x/a": b"alpha", "http://x/b": b"bravo!"})
    snapshot(tmp_path, DAY, sources=SOURCES, fetch=fetch, now=NOW)
    fetch2, calls = fetcher({"http://x/a": b"CHANGED", "http://x/b": b"CHANGED"})
    assert snapshot(tmp_path, DAY, sources=SOURCES, fetch=fetch2, now=NOW) == []
    assert calls == []
    assert (tmp_path / "a" / "2026" / "2026-12-11_a.txt").read_bytes() == b"alpha"
    assert len(manifest(tmp_path)) == 2


def test_a_failure_is_recorded_and_retried_later(tmp_path):
    fetch, _ = fetcher({"http://x/a": OSError("down"), "http://x/b": b"tiny"})
    records = snapshot(tmp_path, DAY, sources=SOURCES, fetch=fetch, now=NOW)
    assert [r["ok"] for r in records] == [False, False]
    assert "down" in records[0]["error"] and "too small" in records[1]["error"]
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()

    fetch, _ = fetcher({"http://x/a": b"alpha", "http://x/b": b"bravo!"})
    again = snapshot(tmp_path, DAY, sources=SOURCES, fetch=fetch, now=NOW)
    assert [r["ok"] for r in again] == [True, True]
    assert len(manifest(tmp_path)) == 4


def test_verify_reports_changed_and_missing_files(tmp_path):
    fetch, _ = fetcher({"http://x/a": b"alpha", "http://x/b": b"bravo!"})
    snapshot(tmp_path, DAY, sources=SOURCES, fetch=fetch, now=NOW)
    (tmp_path / "a" / "2026" / "2026-12-11_a.txt").write_bytes(b"edited")
    (tmp_path / "b" / "2026" / "2026-12-11_b.txt").unlink()
    assert verify(tmp_path) == [
        "changed: a/2026/2026-12-11_a.txt",
        "missing: b/2026/2026-12-11_b.txt",
    ]


def test_parse_symbol_directory():
    text = (
        "Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size"
        "|ETF|NextShares\n"
        "AAPL|Apple Inc. - Common Stock|Q|N|N|100|N|N\n"
        "ZVZZT|NASDAQ TEST STOCK|G|Y|N|100|N|N\n"
        "File Creation Time: 1211202616:01|||||||\n"
    )
    rows = parse_symbol_directory(text)
    assert [r["Symbol"] for r in rows] == ["AAPL", "ZVZZT"]
    assert rows[0]["Security Name"] == "Apple Inc. - Common Stock" and rows[1]["Test Issue"] == "Y"
    with pytest.raises(ValueError):
        parse_symbol_directory("A|B\n1|2|3\n")
