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


# --- hardening: retries, atomic writes, staleness, backup ---------------------------


def test_download_retries_transient_failures_then_succeeds():
    from openharvest import collect
    from openharvest.data import http

    steps = [OSError("reset"), http.Response(503, {}, b"", 0), http.Response(200, {}, b"body", 4)]
    waits: list[float] = []

    def transport(url, headers, timeout):
        assert timeout == collect.TIMEOUT_SECONDS and headers["User-Agent"]
        step = steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    assert collect.http_get("http://x/a", transport=transport, sleep=waits.append) == b"body"
    assert len(waits) == 2 and all(0 <= w <= collect.RETRY.cap for w in waits)


def test_download_does_not_retry_a_refusal():
    from openharvest import collect
    from openharvest.data import http

    calls = []

    def transport(url, headers, timeout):
        calls.append(url)
        return http.Response(403, {}, b"no", 2)

    with pytest.raises(OSError, match="HTTP 403"):
        collect.http_get("http://x/a", transport=transport, sleep=lambda _: None)
    assert len(calls) == 1


def test_a_write_that_fails_leaves_no_partial_file_and_is_retried_next_run(tmp_path, monkeypatch):
    import os

    fetch, _ = fetcher({"http://x/a": b"alpha", "http://x/b": b"bravo!"})
    real = os.fsync

    def failing_fsync(fd):
        raise OSError("disk full")

    monkeypatch.setattr(os, "fsync", failing_fsync)
    failed = snapshot(tmp_path, DAY, sources=SOURCES, fetch=fetch, now=NOW)
    assert [r["ok"] for r in failed] == [False, False] and "disk full" in failed[0]["error"]
    monkeypatch.setattr(os, "fsync", real)
    assert not list(tmp_path.rglob("*.txt")) and not list(tmp_path.rglob("*.tmp"))
    records = snapshot(tmp_path, DAY, sources=SOURCES, fetch=fetch, now=NOW)
    assert [r["ok"] for r in records] == [True, True] and verify(tmp_path) == []


def test_staleness_counts_trading_days_not_calendar_days(tmp_path):
    from openharvest.collect import latest_days, stale_sources

    friday = date(2026, 12, 11)
    fetch, _ = fetcher({"http://x/a": b"alpha", "http://x/b": b"bravo!"})
    snapshot(tmp_path, friday, sources=SOURCES, fetch=fetch, now=NOW)
    assert latest_days(tmp_path, SOURCES) == {"a": friday, "b": friday}
    assert stale_sources(tmp_path, date(2026, 12, 13), 1, SOURCES) == []  # Sunday: nothing missed
    assert stale_sources(tmp_path, date(2026, 12, 14), 1, SOURCES) == []  # Monday before the run
    late = stale_sources(tmp_path, date(2026, 12, 15), 1, SOURCES)  # Monday night was missed
    assert len(late) == 2 and "2 trading days old" in late[0]
    # One source falling behind is an alarm on its own.
    snapshot(tmp_path, date(2026, 12, 15), sources=SOURCES[:1], fetch=fetch, now=NOW)
    assert [p.split(":")[0] for p in stale_sources(tmp_path, date(2026, 12, 15), 1, SOURCES)] == [
        "b"
    ]
    assert stale_sources(tmp_path / "empty", friday, 1, SOURCES) == [
        "a: no snapshot at all",
        "b: no snapshot at all",
    ]


def test_check_stale_command_exit_codes(tmp_path):
    from openharvest import collect

    assert collect.main(["--root", str(tmp_path), "--check-stale", "1"]) == 1
    for source in collect.SOURCES:
        folder = tmp_path / source.name / "2026"
        folder.mkdir(parents=True)
        (folder / f"{collect.market_day().isoformat()}_{source.filename}").write_bytes(b"x")
    assert collect.main(["--root", str(tmp_path), "--check-stale", "1"]) == 0


def test_backup_copies_verifies_and_is_incremental(tmp_path):
    from openharvest.collect import backup

    root, dest = tmp_path / "collected", tmp_path / "copy"
    fetch, _ = fetcher({"http://x/a": b"alpha", "http://x/b": b"bravo!"})
    snapshot(root, DAY, sources=SOURCES, fetch=fetch, now=NOW)
    (root / "collect.log").write_text("line\n", encoding="utf-8")
    copied, problems = backup(root, dest)
    assert copied == 4 and problems == []  # two files, the manifest, the log
    assert (dest / "a" / "2026" / "2026-12-11_a.txt").read_bytes() == b"alpha"
    again, problems = backup(root, dest)
    assert again == 2 and problems == []  # only the manifest and log are refreshed
    # A copy that has rotted is reported, and the original is never written to.
    (dest / "a" / "2026" / "2026-12-11_a.txt").write_bytes(b"alphX")
    _, problems = backup(root, dest)
    assert problems == ["changed: a/2026/2026-12-11_a.txt"]
    assert verify(root) == []


def test_the_scheduled_command_line_still_parses(tmp_path, monkeypatch):
    """The nightly task calls ``-m openharvest.collect --root <path>``; keep that working."""
    from openharvest import collect

    monkeypatch.setattr(collect, "SOURCES", [])
    monkeypatch.setattr(collect, "load_env", lambda: None)
    assert collect.main(["--root", str(tmp_path / "collected")]) == 0
    log = (tmp_path / "collected" / "collect.log").read_text("utf-8")
    assert "nothing to do" in log


def test_backup_keeps_the_id_registry_and_never_replaces_it_with_a_smaller_one(tmp_path):
    from openharvest.collect import backup_identity, main

    root, dest = tmp_path / "data" / "collected", tmp_path / "bak" / "collected"
    master, copy = tmp_path / "data" / "master", tmp_path / "bak" / "master"
    root.mkdir(parents=True)
    assert backup_identity(master, copy) == (0, [])  # nothing built yet: nothing to do
    master.mkdir()
    (master / "sid_registry.json").write_text('{"a": 1}', encoding="utf-8")
    (master / "company_links.json").write_text("[]", encoding="utf-8")
    assert main(["--root", str(root), "--backup", str(dest)]) == 0
    assert (copy / "sid_registry.json").read_text(encoding="utf-8") == '{"a": 1}'
    assert backup_identity(master, copy) == (0, [])  # unchanged: not copied again
    (master / "sid_registry.json").write_text('{"a": 1, "b": 2}', encoding="utf-8")
    assert backup_identity(master, copy) == (1, [])  # it grew: the copy follows
    # A registry that shrank or vanished was lost or rebuilt: the copy is kept.
    (master / "sid_registry.json").write_text("{}", encoding="utf-8")
    (master / "company_links.json").unlink()
    assert backup_identity(master, copy) == (
        0,
        [
            "shrunk: master/sid_registry.json (the backup copy is kept)",
            "missing: master/company_links.json (the backup copy is kept)",
        ],
    )
    assert (copy / "sid_registry.json").read_text(encoding="utf-8") == '{"a": 1, "b": 2}'
    assert main(["--root", str(root), "--backup", str(dest)]) == 1


def test_backup_takes_the_curated_decisions_and_checks_them_by_hash(tmp_path):
    from openharvest.collect import CURATED_PATHS, backup_curated, main

    data, bak = tmp_path / "data", tmp_path / "bak"
    assert backup_curated(data, bak) == (0, [])  # nothing there yet: nothing to do
    files = {
        "curated/terminal.json": b'[{"sid": 1}]',
        "curated/notes/price_rules.json": b"{}",
        "master/cancelled_shares.json": b"[1]",
        "master/continued_listings.json": b"[2]",
        "sec/cache/cover_counts.parquet": b"PAR1" + bytes(range(256)) * 40 + b"PAR1",
    }
    for name, body in files.items():
        (data / name).parent.mkdir(parents=True, exist_ok=True)
        (data / name).write_bytes(body)
    (data / "master" / "security.parquet").write_bytes(b"rebuilt from sources: not copied")
    (data / "collected").mkdir()
    assert main(["--root", str(data / "collected"), "--backup", str(bak / "collected")]) == 0
    for name, body in files.items():
        assert (bak / name).read_bytes() == body, name
    assert not (bak / "master" / "security.parquet").exists()
    assert set(CURATED_PATHS) == {"curated", *(n for n in files if not n.startswith("curated"))}
    assert backup_curated(data, bak) == (0, [])  # same hashes: nothing copied
    # Same size, different bytes: a size check would miss it, the hash does not.
    (data / "master" / "cancelled_shares.json").write_bytes(b"[9]")
    assert backup_curated(data, bak) == (1, [])
    assert (bak / "master" / "cancelled_shares.json").read_bytes() == b"[9]"
    assert (bak / "master" / "cancelled_shares.json.prev").read_bytes() == b"[1]"
    # A copy that has rotted is replaced from the original the next night.
    (bak / "curated" / "terminal.json").write_bytes(b'[{"sid": 7}]')
    assert backup_curated(data, bak) == (1, [])
    assert (bak / "curated" / "terminal.json").read_bytes() == files["curated/terminal.json"]
    # A file that has gone from the data root is reported and its copy kept.
    (data / "curated" / "terminal.json").unlink()
    (data / "sec" / "cache" / "cover_counts.parquet").unlink()
    assert backup_curated(data, bak) == (
        0,
        [
            "missing: curated/terminal.json (the backup copy is kept)",
            "missing: sec/cache/cover_counts.parquet (the backup copy is kept)",
        ],
    )
    assert (bak / "curated" / "terminal.json").exists()
    assert main(["--root", str(data / "collected"), "--backup", str(bak / "collected")]) == 1


def test_a_damaged_original_never_replaces_a_good_backup_copy(tmp_path, monkeypatch):
    from openharvest import collect
    from openharvest.collect import backup_curated

    data, bak = tmp_path / "data", tmp_path / "bak"
    good = {
        "curated/terminal.json": json.dumps([{"sid": n} for n in range(40)]).encode(),
        "master/cancelled_shares.json": b"[1, 2, 3]",
        "sec/cache/cover_counts.parquet": b"PAR1" + b"x" * 500 + b"PAR1",
    }
    for name, body in good.items():
        (data / name).parent.mkdir(parents=True, exist_ok=True)
        (data / name).write_bytes(body)
    assert backup_curated(data, bak) == (3, [])

    def copies_are_good():
        return all((bak / name).read_bytes() == body for name, body in good.items())

    # Empty, cut short in the middle, and a parquet file without its end.
    (data / "curated" / "terminal.json").write_bytes(b"")
    (data / "master" / "cancelled_shares.json").write_bytes(b"[1, 2")
    (data / "sec" / "cache" / "cover_counts.parquet").write_bytes(b"PAR1" + b"x" * 300)
    copied, problems = backup_curated(data, bak)
    assert copied == 0 and copies_are_good()
    assert problems == [
        "not whole: curated/terminal.json is empty (the backup copy is kept)",
        "not whole: master/cancelled_shares.json is truncated or not JSON "
        "(the backup copy is kept)",
        "not whole: sec/cache/cover_counts.parquet is truncated or not parquet "
        "(the backup copy is kept)",
    ]
    # Whole, but under half of what was there: most of it has been lost.
    (data / "curated" / "terminal.json").write_bytes(b'[{"sid": 1}]')
    (data / "master" / "cancelled_shares.json").write_bytes(b"[1, 2, 3]")
    (data / "sec" / "cache" / "cover_counts.parquet").write_bytes(
        good["sec/cache/cover_counts.parquet"]
    )
    copied, problems = backup_curated(data, bak)
    assert copied == 0 and copies_are_good()
    assert problems == [
        "not whole: curated/terminal.json is under half the size of its copy "
        "(the backup copy is kept)"
    ]
    # An edit that removes a few entries is an edit.
    smaller = json.dumps([{"sid": n} for n in range(30)]).encode()
    (data / "curated" / "terminal.json").write_bytes(smaller)
    assert backup_curated(data, bak) == (1, [])
    assert (bak / "curated" / "terminal.json").read_bytes() == smaller
    good["curated/terminal.json"] = smaller
    # A copy that does not arrive whole leaves the old copy where it was.
    (data / "master" / "cancelled_shares.json").write_bytes(b"[1, 2, 3, 4]")
    real = collect.shutil.copyfileobj

    def half(source, target, *args):
        target.write(source.read()[:5])

    monkeypatch.setattr(collect.shutil, "copyfileobj", half)
    copied, problems = backup_curated(data, bak)
    assert copied == 0 and copies_are_good()
    assert problems == [
        "changed: master/cancelled_shares.json could not be copied whole; "
        "the backup copy is as it was"
    ]
    assert not list(bak.rglob("*.new"))

    def fails(source, target, *args):
        raise OSError("the drive is full")

    monkeypatch.setattr(collect.shutil, "copyfileobj", fails)
    copied, problems = backup_curated(data, bak)
    assert copied == 0 and copies_are_good() and "(OSError)" in problems[0]
    monkeypatch.setattr(collect.shutil, "copyfileobj", real)
    assert backup_curated(data, bak) == (1, [])
    # A first copy of a damaged original is not made at all.
    (data / "master" / "continued_listings.json").write_bytes(b"")
    assert backup_curated(data, bak) == (
        0,
        ["not whole: master/continued_listings.json is empty (not copied)"],
    )
    assert not (bak / "master" / "continued_listings.json").exists()
