"""HTTP with timeouts, bounded retries and jittered backoff. Standard library only.

A refusal (HTTP 4xx, including 429) is returned to the caller and never
retried here: the caller decides what a refusal means. Only failures that are
plausibly transient (network errors, timeouts, 5xx) are retried, a bounded
number of times, with exponential backoff and full jitter.
"""

from __future__ import annotations

import gzip
import http.client
import json
import random
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .atomic import atomic_open


@dataclass(frozen=True)
class Response:
    status: int
    headers: Mapping[str, str]
    body: bytes  # decoded (gunzipped) body
    wire_bytes: int  # body bytes as sent over the network, before decoding

    def text(self) -> str:
        return self.body.decode("utf-8", "replace")


Transport = Callable[[str, Mapping[str, str], float], Response]
"""``(url, headers, timeout_seconds) -> Response``. Raises ``OSError`` or
``http.client.HTTPException`` when no whole HTTP response was received;
returns a Response for every HTTP status."""

# A connection that dies mid-body raises ``http.client.IncompleteRead``, which
# is not an OSError. Both mean "no whole response; it may work later".
NETWORK_ERRORS = (OSError, http.client.HTTPException)


def urllib_transport(url: str, headers: Mapping[str, str], timeout: float) -> Response:
    request = urllib.request.Request(url, headers=dict(headers))
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            status, got, raw = reply.status, dict(reply.headers.items()), reply.read()
    except urllib.error.HTTPError as err:
        status, got, raw = err.code, dict(err.headers.items()), err.read()
    lowered = {k.lower(): v for k, v in got.items()}
    body = gzip.decompress(raw) if lowered.get("content-encoding") == "gzip" else raw
    return Response(status, lowered, body, len(raw))


@dataclass(frozen=True)
class RetryPolicy:
    attempts: int = 4  # total tries, including the first
    base: float = 1.0  # seconds; the wait before retry n is uniform in [0, base * 2**n]
    cap: float = 30.0
    retry_status: tuple[int, ...] = (500, 502, 503, 504)

    def wait(self, retry: int, rng: random.Random) -> float:
        """Seconds to wait before retry number ``retry`` (0 for the first retry)."""
        return rng.uniform(0.0, min(self.cap, self.base * 2.0**retry))


class TransientError(OSError):
    """Every attempt failed in a way that might have worked later."""


def get(
    url: str,
    headers: Mapping[str, str] | None = None,
    *,
    timeout: float = 60.0,
    policy: RetryPolicy = RetryPolicy(),
    transport: Transport = urllib_transport,
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
    on_attempt: Callable[[], None] | None = None,
) -> Response:
    """GET ``url``. Retries transient failures; returns refusals untouched.

    ``on_attempt`` is called before every try, so a caller that pays per
    request can count retries too.
    """
    rng = rng or random.Random()
    last = "no attempt made"
    for attempt in range(policy.attempts):
        if attempt:
            sleep(policy.wait(attempt - 1, rng))
        if on_attempt:
            on_attempt()
        try:
            reply = transport(url, headers or {}, timeout)
        except NETWORK_ERRORS as err:  # URLError, timeouts, resets, a body cut short
            last = f"{type(err).__name__}: {err}"
            continue
        if reply.status in policy.retry_status:
            last = f"HTTP {reply.status}"
            continue
        return reply
    raise TransientError(f"{policy.attempts} attempts failed, last: {last}")


@dataclass
class Throttle:
    """At most one call per ``interval`` seconds."""

    interval: float
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    _last: float | None = field(default=None, repr=False)

    def wait(self) -> None:
        now = self.clock()
        if self._last is not None and now - self._last < self.interval:
            self.sleep(self.interval - (now - self._last))
            now = self.clock()
        self._last = now


class Stream(Protocol):
    status: int
    headers: Mapping[str, str]

    def read(self, n: int) -> bytes: ...
    def close(self) -> None: ...


StreamOpener = Callable[[str, Mapping[str, str], float], Stream]


class _UrllibStream:
    def __init__(self, url: str, headers: Mapping[str, str], timeout: float) -> None:
        request = urllib.request.Request(url, headers=dict(headers))
        self._reply = urllib.request.urlopen(request, timeout=timeout)
        self.status: int = self._reply.status
        self.headers: Mapping[str, str] = {k.lower(): v for k, v in self._reply.headers.items()}

    def read(self, n: int) -> bytes:
        chunk: bytes = self._reply.read(n)
        return chunk

    def close(self) -> None:
        self._reply.close()


def zip_is_whole(path: Path) -> None:
    """Raise ``ValueError`` unless ``path`` is a zip archive whose every member
    passes its checksum."""
    try:
        with zipfile.ZipFile(path) as archive:
            broken = archive.testzip()
    except (zipfile.BadZipFile, OSError) as err:
        raise ValueError(f"{path.name} is not a readable zip archive: {err}") from err
    if broken is not None:
        raise ValueError(f"{path.name}: member {broken} fails its checksum")


def _validator(headers: Mapping[str, str]) -> str | None:
    """What identifies this exact version of the file to the server: a strong
    ETag, else the Last-Modified date. A weak ETag cannot be used to resume."""
    etag = headers.get("etag")
    if etag and not etag.startswith("W/"):
        return etag
    return headers.get("last-modified")


def download(
    url: str,
    dest: Path,
    headers: Mapping[str, str] | None = None,
    *,
    timeout: float = 120.0,
    policy: RetryPolicy = RetryPolicy(attempts=6),
    opener: StreamOpener = _UrllibStream,
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
    chunk: int = 1 << 20,
    progress: Callable[[int, int | None], None] | None = None,
    verify: Callable[[Path], None] | None = None,
) -> int:
    """Download a large file to ``dest``, resuming a partial one. Returns its size.

    Bytes go to ``<dest>.part`` and are renamed when complete, so ``dest``
    either does not exist or is whole. A rerun continues the partial file with
    a Range request, but only as the same version of the file: the ETag or
    Last-Modified seen with the first bytes is kept beside the partial file
    and sent back as ``If-Range``, so a file republished in between is
    fetched again from the start, never spliced onto the old half. A partial
    file with no such mark is not resumed. ``verify`` (for example
    ``zip_is_whole``) is run on the complete file before the rename and
    raises ``ValueError`` to reject it; a rejected file is deleted and fetched
    again.
    """
    rng = rng or random.Random()
    if dest.exists():
        return dest.stat().st_size
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    mark_path = dest.with_name(dest.name + ".part.mark")

    def forget() -> None:
        part.unlink(missing_ok=True)
        mark_path.unlink(missing_ok=True)

    def finish(size: int) -> int:
        if verify is not None:
            verify(part)
        part.replace(dest)
        mark_path.unlink(missing_ok=True)
        return size

    last = "no attempt made"
    for attempt in range(policy.attempts):
        if attempt:
            sleep(policy.wait(attempt - 1, rng))
        have = part.stat().st_size if part.exists() else 0
        mark: str | None = None
        if have and mark_path.exists():
            try:
                mark = json.loads(mark_path.read_text(encoding="utf-8")).get("validator")
            except (ValueError, OSError, AttributeError):
                mark = None
        if have and not mark:
            forget()  # nothing says which version these bytes are from
            have = 0
        asked = dict(headers or {})
        if have and mark:
            asked["Range"] = f"bytes={have}-"
            asked["If-Range"] = mark
        try:
            try:
                stream = opener(url, asked, timeout)
            except urllib.error.HTTPError as err:
                if err.code == 416 and have:  # the partial file is already the whole file
                    return finish(have)
                if err.code not in policy.retry_status:
                    raise
                last = f"HTTP {err.code}"
                continue
            except NETWORK_ERRORS as err:
                last = f"{type(err).__name__}: {err}"
                continue
            try:
                resumed = stream.status == 206
                total: int | None = None
                length = stream.headers.get("content-length")
                if length is not None:
                    total = int(length) + (have if resumed else 0)
                if not resumed:
                    forget()
                    seen = _validator(stream.headers)
                    if seen:
                        mark_path.write_text(json.dumps({"validator": seen}), encoding="utf-8")
                with open(part, "ab" if resumed else "wb") as handle:
                    done = have if resumed else 0
                    while True:
                        block = stream.read(chunk)
                        if not block:
                            break
                        handle.write(block)
                        done += len(block)
                        if progress:
                            progress(done, total)
                if total is not None and done != total:
                    last = f"short read: {done} of {total} bytes"
                    continue
            except NETWORK_ERRORS as err:
                last = f"{type(err).__name__}: {err}"
                continue
            finally:
                stream.close()
            return finish(done)
        except ValueError as err:  # from ``verify``: the complete file is bad
            forget()
            last = f"rejected: {err}"
    raise TransientError(f"download of {url} failed after {policy.attempts} attempts: {last}")


def save_once(path: Path, body: bytes) -> None:
    """Store a raw response exactly once; an existing file is never replaced."""
    with atomic_open(path, overwrite=False) as handle:
        handle.write(body)
