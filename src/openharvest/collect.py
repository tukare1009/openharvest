"""The forward collector: dated, never-revised snapshots of public market files.

Free historical data has survivorship gaps that cannot be repaired afterwards.
Data collected from today onward has none, provided each day's files are kept
exactly as they were published. This module does only that: fetch each source
once a day, store the bytes untouched, and record a hash in a manifest.

    uv run python -m openharvest.collect            # snapshot today
    uv run python -m openharvest.collect --root D:/somewhere

Layout under the root (default ``data/collected``, which is git-ignored)::

    <source>/<year>/<YYYY-MM-DD>_<filename>
    manifest.jsonl          one line per attempt, successful or not

A file that already exists is never overwritten, so running twice in a day is
harmless. The day is the calendar date in New York, where the markets are.
Every run also appends to ``collect.log``, so it can run with no console.

Each download has a timeout and a few retries with jittered backoff; a file is
written under a temporary name and renamed, so a killed run leaves no partial
file. Three more commands keep watch over the collection::

    uv run python -m openharvest.collect --verify            # hashes match the manifest
    uv run python -m openharvest.collect --check-stale 1     # exit 1 if a night was missed
    uv run python -m openharvest.collect --backup E:/backup  # copy, then verify the copy

Only lists of securities are collected so far. Daily prices for the whole
market need a source that allows it (see docs/data.md).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

from ._env import load_env, require
from .data import http
from .data.atomic import atomic_open, sweep_temp
from .data.tradingdays import trading_days_between

USER_AGENT = "openharvest-collector/0.1"
DEFAULT_ROOT = Path("data") / "collected"
TIMEOUT_SECONDS = 60.0
RETRY = http.RetryPolicy(attempts=4, base=2.0, cap=30.0)
MIN_FREE_BYTES = 500_000_000

Fetch = Callable[[str], bytes]


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    filename: str
    min_bytes: int = 1  # smaller responses are treated as failures, not stored


SOURCES = [
    # Every Nasdaq-listed symbol, and every symbol listed on the other US exchanges.
    Source(
        "nasdaq_listed",
        "https://www.nasdaqtrader.com/dynamic/symdir/nasdaqlisted.txt",
        "nasdaqlisted.txt",
        min_bytes=10_000,
    ),
    Source(
        "other_listed",
        "https://www.nasdaqtrader.com/dynamic/symdir/otherlisted.txt",
        "otherlisted.txt",
        min_bytes=10_000,
    ),
    # Tiingo's public list of tickers with first and last price dates. No key needed.
    Source(
        "tiingo_tickers",
        "https://apimedia.tiingo.com/docs/tiingo/daily/supported_tickers.zip",
        "supported_tickers.zip",
        min_bytes=100_000,
    ),
    # The SEC's current map of company number (CIK) to ticker and exchange. It only
    # lists live companies, so yesterday's copy is the record of what has since left.
    Source(
        "sec_tickers",
        "https://www.sec.gov/files/company_tickers_exchange.json",
        "company_tickers_exchange.json",
        min_bytes=100_000,
    ),
]


def market_day() -> date:
    """Today's date in New York."""
    return datetime.now(ZoneInfo("America/New_York")).date()


def http_get(
    url: str,
    *,
    transport: http.Transport = http.urllib_transport,
    sleep: Callable[[float], None] = time.sleep,
) -> bytes:
    """Download one file: a timeout on every try, up to four tries with jittered
    backoff on network errors and 5xx. Any other status is an error at once."""
    agent = USER_AGENT
    if urlparse(url).hostname == "www.sec.gov":
        # The SEC's main site refuses clients that do not declare a contact.
        agent = require("OPENHARVEST_SEC_UA")
    reply = http.get(
        url,
        {"User-Agent": agent},
        timeout=TIMEOUT_SECONDS,
        policy=RETRY,
        transport=transport,
        sleep=sleep,
    )
    if reply.status != 200:
        raise OSError(f"HTTP {reply.status}")
    return reply.body


def snapshot(
    root: Path,
    day: date,
    *,
    sources: list[Source] | None = None,
    fetch: Fetch = http_get,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> list[dict[str, object]]:
    """Fetch every source once for ``day``. Returns the manifest records written.

    One source failing does not stop the others; the failure is recorded.
    """
    root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for source in sources if sources is not None else SOURCES:
        target = root / source.name / f"{day.year}" / f"{day.isoformat()}_{source.filename}"
        record: dict[str, object] = {
            "day": day.isoformat(),
            "source": source.name,
            "url": source.url,
        }
        if target.exists():
            continue
        try:
            body = fetch(source.url)
            if len(body) < source.min_bytes:
                raise ValueError(f"response too small: {len(body)} bytes")
            # Temporary name, then rename: a killed run leaves no partial file,
            # and an existing file is refused, never overwritten.
            with atomic_open(target, overwrite=False) as handle:
                handle.write(body)
        except Exception as err:  # noqa: BLE001 - any failure is recorded and the run goes on
            record |= {"ok": False, "error": f"{type(err).__name__}: {err}"}
        else:
            record |= {
                "ok": True,
                "path": target.relative_to(root).as_posix(),
                "bytes": len(body),
                "sha256": hashlib.sha256(body).hexdigest(),
            }
        record["fetched_at"] = now().isoformat(timespec="seconds")
        records.append(record)
    if records:
        with open(root / "manifest.jsonl", "a", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")
    return records


def verify(root: Path) -> list[str]:
    """Check every stored file against its manifest hash. Returns the problems found."""
    problems: list[str] = []
    manifest = root / "manifest.jsonl"
    if not manifest.exists():
        return problems
    for line in manifest.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if not record.get("ok"):
            continue
        path = root / record["path"]
        if not path.exists():
            problems.append(f"missing: {record['path']}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            problems.append(f"changed: {record['path']}")
    return problems


def parse_symbol_directory(text: str) -> list[dict[str, str]]:
    """Rows of a Nasdaq Trader symbol directory file (pipe-delimited with a footer)."""
    lines = [line for line in text.splitlines() if line.strip()]
    header = lines[0].split("|")
    rows = []
    for line in lines[1:]:
        if line.startswith("File Creation Time"):
            continue
        cells = line.split("|")
        if len(cells) != len(header):
            raise ValueError(f"unexpected row: {line!r}")
        rows.append(dict(zip(header, cells, strict=True)))
    return rows


def latest_days(root: Path, sources: list[Source] | None = None) -> dict[str, date | None]:
    """The most recent day stored for each source (None if it has no file)."""
    out: dict[str, date | None] = {}
    for source in sources if sources is not None else SOURCES:
        days = []
        for path in (root / source.name).glob("*/*"):
            try:
                days.append(date.fromisoformat(path.name[:10]))
            except ValueError:
                continue
        out[source.name] = max(days, default=None)
    return out


def stale_sources(
    root: Path, today: date, max_trading_days: int, sources: list[Source] | None = None
) -> list[str]:
    """Sources whose latest snapshot is more than ``max_trading_days`` trading
    days old. Weekends and exchange holidays do not count, so a quiet weekend
    is not an alarm but a missed weeknight is."""
    problems = []
    for name, day in latest_days(root, sources).items():
        if day is None:
            problems.append(f"{name}: no snapshot at all")
        else:
            age = trading_days_between(day, today)
            if age > max_trading_days:
                problems.append(f"{name}: latest snapshot {day} is {age} trading days old")
    return problems


def backup(root: Path, dest: Path) -> tuple[int, list[str]]:
    """Copy the collection to ``dest`` and verify the copy against the manifest.

    Files already present with the same size are left alone, so a rerun copies
    only what is new. The manifest and log are always refreshed. Returns the
    number of files copied and any problem ``verify`` finds in the copy.
    """
    copied = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        target = dest / path.relative_to(root)
        mutable = path.parent == root  # manifest.jsonl and collect.log grow
        if not mutable and target.exists() and target.stat().st_size == path.stat().st_size:
            continue
        with atomic_open(target) as handle, open(path, "rb") as source:
            shutil.copyfileobj(source, handle)
        copied += 1
    return copied, verify(dest)


# Small files beside the collection that cannot be rebuilt: the record of
# which security id means what, and of companies that changed SEC number.
IDENTITY_FILES = ("sid_registry.json", "company_links.json")


def backup_identity(master: Path, dest: Path) -> tuple[int, list[str]]:
    """Copy the id registry and company links from ``master`` to ``dest``.

    Both files only ever grow. A source smaller than the copy means the
    original was lost or rebuilt, so the copy is kept and the problem reported.
    """
    copied, problems = 0, []
    for name in IDENTITY_FILES:
        path, target = master / name, dest / name
        if not path.exists():
            if target.exists():
                problems.append(f"missing: master/{name} (the backup copy is kept)")
            continue
        body = path.read_bytes()
        if target.exists():
            if target.read_bytes() == body:
                continue
            if len(body) < target.stat().st_size:
                problems.append(f"shrunk: master/{name} (the backup copy is kept)")
                continue
        with atomic_open(target) as handle:
            handle.write(body)
        copied += 1
    return copied, problems


# Decisions made by hand or read from filings one at a time, and the cache of
# cover-page share counts: small, and slow or impossible to make again. Paths
# under the data root; a folder means every file in it.
CURATED_PATHS = (
    "curated",
    "master/cancelled_shares.json",
    "master/continued_listings.json",
    "sec/cache/cover_counts.parquet",
)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _not_whole(path: Path) -> str | None:
    """Why a curated file must not replace its backup copy, or None.

    These files are edited, so a smaller one can be right; an empty one, a
    JSON file that does not parse or a parquet file without its closing
    marker cannot be.
    """
    size = path.stat().st_size
    if size == 0:
        return "empty"
    if path.suffix == ".json":
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError):
            return "truncated or not JSON"
    if path.suffix == ".parquet":
        with open(path, "rb") as handle:
            head = handle.read(4)
            handle.seek(max(size - 4, 0))
            if size < 12 or head != b"PAR1" or handle.read(4) != b"PAR1":
                return "truncated or not parquet"
    return None


def backup_curated(data_root: Path, dest_root: Path) -> tuple[int, list[str]]:
    """Copy ``CURATED_PATHS`` from the data root to ``dest_root``, verified by hash.

    A file whose copy has the same SHA-256 is left alone. One that differs is
    written beside the copy, read back and its hash compared with the
    original's; only then does it take the copy's place, and the copy it
    replaces is kept as ``<name>.prev`` (these files are edited, so unlike the
    id registry a change is normal; one earlier version is kept in case the
    change was damage). The copy stays as it is, and the problem is reported,
    when the original is gone, is empty or cut short (:func:`_not_whole`), is
    under half the copy's size, or cannot be copied whole.
    Returns the number of files copied and the problems.
    """
    copied, problems = 0, []
    for entry in CURATED_PATHS:
        source = data_root / entry
        files = sorted(p for p in source.rglob("*") if p.is_file()) if source.is_dir() else [source]
        have = {p.relative_to(data_root).as_posix() for p in files if p.is_file()}
        kept = dest_root / entry
        copies = sorted(p for p in kept.rglob("*") if p.is_file()) if kept.is_dir() else [kept]
        for copy in copies:
            name = copy.relative_to(dest_root).as_posix()
            if copy.is_file() and not name.endswith((".prev", ".new")) and name not in have:
                problems.append(f"missing: {name} (the backup copy is kept)")
        for path in files:
            if not path.is_file() or path.name.startswith("."):
                continue
            name = path.relative_to(data_root).as_posix()
            target = dest_root / name
            digest = _file_sha256(path)
            had = target.exists()
            if had and _file_sha256(target) == digest:
                continue
            why = _not_whole(path)
            if why is None and had and path.stat().st_size * 2 < target.stat().st_size:
                why = "under half the size of its copy"
            if why is not None:
                kept_note = " (the backup copy is kept)" if had else " (not copied)"
                problems.append(f"not whole: {name} is {why}{kept_note}")
                continue
            fresh = target.with_name(target.name + ".new")
            try:
                with atomic_open(fresh) as handle, open(path, "rb") as body:
                    shutil.copyfileobj(body, handle)
                arrived = _file_sha256(fresh) == digest
            except OSError as err:
                arrived = False
                why = type(err).__name__
            if not arrived:
                fresh.unlink(missing_ok=True)
                problems.append(
                    f"changed: {name} could not be copied whole"
                    f"{f' ({why})' if why else ''}; the backup copy is as it was"
                )
                continue
            if had:
                target.replace(target.with_name(target.name + ".prev"))
            fresh.replace(target)
            copied += 1
    return copied, problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Snapshot today's public market files.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--verify", action="store_true", help="check stored files against hashes")
    parser.add_argument(
        "--check-stale",
        type=int,
        metavar="N",
        help="exit 1 if any source's latest snapshot is more than N trading days old",
    )
    parser.add_argument(
        "--backup",
        type=Path,
        metavar="DEST",
        help="copy the collection to DEST and verify it; the id registry and company "
        "links in the sibling master folder go to DEST's sibling master folder, and the "
        "curated decisions and cover-page counts beside them, verified by hash",
    )
    args = parser.parse_args(argv)
    if args.verify:
        problems = verify(args.root)
        print("\n".join(problems) if problems else "all stored files match the manifest")
        return 1 if problems else 0
    if args.check_stale is not None:
        problems = stale_sources(args.root, market_day(), args.check_stale)
        print("\n".join(problems) if problems else "every source is fresh")
        return 1 if problems else 0
    if args.backup is not None:
        copied, problems = backup(args.root, args.backup)
        more, id_problems = backup_identity(
            args.root.parent / "master", args.backup.parent / "master"
        )
        extra, curated_problems = backup_curated(args.root.parent, args.backup.parent)
        copied = copied + more + extra
        problems = problems + id_problems + curated_problems
        print(f"copied {copied} files to {args.backup}")
        print("\n".join(problems) if problems else "the copy matches the manifest")
        return 1 if problems else 0
    load_env()
    args.root.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    try:
        strays = sweep_temp(args.root)
        if strays:
            lines.append(f"removed {strays} partial files left by an interrupted run")
        free = shutil.disk_usage(args.root).free
        records = snapshot(args.root, market_day())
        for record in records:
            detail = f"{record['bytes']:,} bytes" if record["ok"] else record["error"]
            lines.append(f"{'ok  ' if record['ok'] else 'FAIL'} {record['source']:<16} {detail}")
        if not records:
            lines.append("nothing to do: today's files are already stored")
        code = 0 if all(r["ok"] for r in records) else 1
        if free < MIN_FREE_BYTES:
            lines.append(f"FAIL low disk space: {free / 1e6:,.0f} MB free")
            code = 1
    except Exception:  # noqa: BLE001 - a scheduled run has no console to show a crash
        lines.append("CRASH " + " | ".join(traceback.format_exc().splitlines()))
        code = 2
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    with open(args.root / "collect.log", "a", encoding="utf-8", newline="\n") as handle:
        handle.writelines(f"{stamp} {line}\n" for line in lines)
    if sys.stdout is not None:  # pythonw has no stdout
        print("\n".join(lines))
    return code


if __name__ == "__main__":
    sys.exit(main())
