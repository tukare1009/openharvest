"""SEC EDGAR bulk files: download, and low-memory readers.

Two nightly bulk archives carry everything needed, so no per-company calls:

- ``companyfacts.zip``: one JSON per company with every XBRL fact it filed.
- ``submissions.zip``: one JSON per filer with SIC code, names, current
  tickers and its filing list (form, filing date, acceptance time).

    uv run python -m openharvest.data.sec fetch      # resumable; skips files present
    uv run python -m openharvest.data.sec fsds       # filing lists of the quarterly data sets

The archives are read one member at a time and never unpacked to disk, so peak
memory is one company's JSON (tens of MB at most), not the archive.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import zipfile
from collections.abc import Callable, Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .._env import require
from . import http
from .paths import Layout, load_secrets
from .store import write_bytes, write_json

BULK_URLS = {
    "companyfacts.zip": "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip",
    "submissions.zip": "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip",
}


def sec_headers() -> dict[str, str]:
    """Headers for www.sec.gov, which refuses clients with no declared contact."""
    return {"User-Agent": require("OPENHARVEST_SEC_UA"), "Accept-Encoding": "identity"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def _progress_printer(name: str) -> Callable[[int, int | None], None]:
    last = [0]

    def progress(have: int, total: int | None) -> None:
        if have - last[0] >= 100 << 20:
            last[0] = have
            of = f" of {total / 1e6:,.0f}" if total else ""
            print(f"{name}: {have / 1e6:,.0f}{of} MB", flush=True)

    return progress


def fetch_bulk(layout: Layout, names: Iterable[str] = tuple(BULK_URLS)) -> list[Path]:
    """Download the bulk archives that are not already present. Resumable."""
    done: list[Path] = []
    for name in names:
        dest = layout.sec_bulk / name
        if not dest.exists():
            progress = _progress_printer(name)
            size = http.download(
                BULK_URLS[name],
                dest,
                sec_headers(),
                progress=progress,
                verify=http.zip_is_whole if name.endswith(".zip") else None,
            )
            write_json(
                dest.with_name(name + ".meta.json"),
                {
                    "url": BULK_URLS[name],
                    "bytes": size,
                    "sha256": file_sha256(dest),
                    "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
                },
            )
            print(f"{name}: done, {size / 1e6:,.0f} MB", flush=True)
        done.append(dest)
    return done


def member_cik(name: str) -> int | None:
    """``CIK0000320193.json`` -> 320193; None for anything else, overflow files included."""
    if name.startswith("CIK") and name.endswith(".json") and name[3:-5].isdigit():
        return int(name[3:-5])
    return None


def overflow_cik(name: str) -> int | None:
    """``CIK0000320193-submissions-001.json`` -> 320193."""
    head, sep, _ = name.partition("-submissions-")
    if sep and head.startswith("CIK") and head[3:].isdigit() and name.endswith(".json"):
        return int(head[3:])
    return None


def archive_ciks(path: Path) -> list[int]:
    """Company ids that have a member in a bulk archive, from its directory alone."""
    with zipfile.ZipFile(path) as archive:
        return sorted(c for n in archive.namelist() if (c := member_cik(n)) is not None)


def iter_members(
    path: Path, wanted: set[int] | None = None, *, overflow: bool = False
) -> Iterator[tuple[int, str, Any]]:
    """Yield ``(cik, member name, parsed JSON)`` one member at a time.

    ``wanted`` limits the read to those companies. With ``overflow`` the older
    filing lists of ``submissions.zip`` are yielded too. A member that is not
    valid JSON raises: a damaged archive must not pass as a short one.
    """
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            cik = member_cik(name)
            if cik is None and overflow:
                cik = overflow_cik(name)
            if cik is None or (wanted is not None and cik not in wanted):
                continue
            yield cik, name, json.loads(archive.read(name))


FSDS_URL = "https://www.sec.gov/files/dera/data/financial-statement-data-sets/{quarter}.zip"


class RemoteFile(io.RawIOBase):
    """A read-only seekable view of a remote file through HTTP Range requests.

    Lets ``zipfile`` pull one small member out of a large remote archive
    without downloading the rest. Each read is one throttled request.
    """

    def __init__(
        self,
        url: str,
        headers: dict[str, str],
        *,
        transport: http.Transport = http.urllib_transport,
        throttle: http.Throttle | None = None,
    ) -> None:
        self.url, self.headers = url, headers
        self.transport, self.throttle = transport, throttle
        self.requests = 0
        self.pos = 0
        tail = self._range("bytes=-65536")
        total = tail.headers.get("content-range", "").rpartition("/")[2]
        if tail.status != 206 or not total.isdigit():
            raise OSError(f"{url}: server did not honour a Range request (HTTP {tail.status})")
        self.size = int(total)
        self._tail, self._tail_start = tail.body, self.size - len(tail.body)

    def _range(self, spec: str) -> http.Response:
        if self.throttle:
            self.throttle.wait()
        self.requests += 1
        return http.get(self.url, {**self.headers, "Range": spec}, transport=self.transport)

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        end = self.size if n < 0 else min(self.size, self.pos + n)
        if end <= self.pos:
            return b""
        if self.pos >= self._tail_start:
            data = self._tail[self.pos - self._tail_start : end - self._tail_start]
        else:
            reply = self._range(f"bytes={self.pos}-{end - 1}")
            if reply.status != 206 or len(reply.body) != end - self.pos:
                raise OSError(f"{self.url}: bad range reply (HTTP {reply.status})")
            data = reply.body
        self.pos = end
        return data

    def readinto(self, buffer: Any) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def quarters(first: str, last: str) -> list[str]:
    """``2009q2`` .. ``2026q3`` inclusive."""
    out = []
    year, q = int(first[:4]), int(first[5])
    while (year, q) <= (int(last[:4]), int(last[5])):
        out.append(f"{year}q{q}")
        year, q = (year + 1, 1) if q == 4 else (year, q + 1)
    return out


def fetch_fsds_subs(
    layout: Layout,
    wanted: Iterable[str],
    *,
    transport: http.Transport = http.urllib_transport,
    throttle: http.Throttle | None = None,
) -> list[Path]:
    """Store ``sub.txt`` (the filing list) of each quarterly Financial Statement
    Data Set, pulled out of the remote archive by range requests. Skips quarters
    already stored; a quarter the SEC has not published (HTTP 404) is skipped."""
    throttle = throttle or http.Throttle(0.25)
    stored = []
    for quarter in wanted:
        dest = layout.sec_cache / "fsds" / f"{quarter}_sub.txt"
        if not dest.exists():
            try:
                remote = RemoteFile(
                    FSDS_URL.format(quarter=quarter),
                    sec_headers(),
                    transport=transport,
                    throttle=throttle,
                )
            except OSError as err:
                print(f"{quarter}: skipped ({err})", flush=True)
                continue
            with zipfile.ZipFile(io.BufferedReader(remote, buffer_size=1 << 20)) as archive:
                body = archive.read("sub.txt")
            write_bytes(dest, body)
            print(f"{quarter}: {len(body) / 1e6:.1f} MB in {remote.requests} requests", flush=True)
        stored.append(dest)
    return stored


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SEC bulk files.")
    parser.add_argument("command", choices=["fetch", "fsds"])
    parser.add_argument("--first", default="2009q2", help="first quarter for fsds")
    parser.add_argument("--last", default=None, help="last quarter for fsds (default: last one)")
    args = parser.parse_args(argv)
    load_secrets()
    if args.command == "fetch":
        fetch_bulk(Layout())
    else:
        today = datetime.now(UTC).date()
        last = args.last or f"{today.year}q{(today.month - 1) // 3 + 1}"
        fetch_fsds_subs(Layout(), quarters(args.first, last))
    return 0


if __name__ == "__main__":
    sys.exit(main())
