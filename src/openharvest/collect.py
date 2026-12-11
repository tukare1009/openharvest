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
harmless. Only sources that need no key are here so far; daily prices are
added once a price source and key are chosen (see docs/data.md).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

USER_AGENT = "openharvest-collector/0.1"
DEFAULT_ROOT = Path("data") / "collected"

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
]


def http_get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def snapshot(
    root: Path,
    day: date,
    *,
    sources: list[Source] | None = None,
    fetch: Fetch = http_get,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> list[dict]:
    """Fetch every source once for ``day``. Returns the manifest records written.

    One source failing does not stop the others; the failure is recorded.
    """
    root.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    for source in sources if sources is not None else SOURCES:
        target = root / source.name / f"{day.year}" / f"{day.isoformat()}_{source.filename}"
        record = {"day": day.isoformat(), "source": source.name, "url": source.url}
        if target.exists():
            continue
        try:
            body = fetch(source.url)
            if len(body) < source.min_bytes:
                raise ValueError(f"response too small: {len(body)} bytes")
        except Exception as err:  # noqa: BLE001 - any failure is recorded and the run goes on
            record |= {"ok": False, "error": f"{type(err).__name__}: {err}"}
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "xb") as handle:  # "x": refuse to overwrite
                handle.write(body)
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Snapshot today's public market files.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--verify", action="store_true", help="check stored files against hashes")
    args = parser.parse_args(argv)
    if args.verify:
        problems = verify(args.root)
        print("\n".join(problems) if problems else "all stored files match the manifest")
        return 1 if problems else 0
    records = snapshot(args.root, datetime.now(UTC).date())
    for record in records:
        detail = f"{record['bytes']:,} bytes" if record["ok"] else record["error"]
        print(f"{'ok  ' if record['ok'] else 'FAIL'} {record['source']:<16} {detail}")
    if not records:
        print("nothing to do: today's files are already stored")
    return 0 if all(r["ok"] for r in records) else 1


if __name__ == "__main__":
    sys.exit(main())
