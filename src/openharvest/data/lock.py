"""One writer at a time: an exclusive lock file for jobs that change shared state.

The price backfill is scheduled hourly and unattended. Two copies running at
once would each read the request ledger, each see room in the budget, and
together overspend it; they would also rebuild the same tables on top of each
other. A job takes this lock for its whole run and a second copy leaves at
once.

The lock is a file created with ``O_EXCL``, holding the owner's process id and
start time. A lock whose process is gone, or which is older than
``stale_after`` (a hung job), is moved aside by an atomic rename, which only
one contender can win, and then taken in the normal way.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

STALE_AFTER = timedelta(hours=6)


class LockHeld(Exception):  # noqa: N818 - a state, not an error
    """Another process holds the lock."""


def pid_alive(pid: int) -> bool:
    """Whether a process with this id exists (it may be a different program
    that was given the same id; the age limit covers that)."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        query_limited, still_active = 0x1000, 259
        handle = kernel.OpenProcess(query_limited, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == still_active
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, OverflowError):  # no such process, or no such id
        return False
    except PermissionError:
        return True
    return True


def _read(path: Path) -> dict[str, object] | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) else None


def _is_stale(
    path: Path, now: datetime, stale_after: timedelta, alive: Callable[[int], bool]
) -> bool:
    owner = _read(path)
    if owner is None:
        # Unreadable: either being written this instant or left torn by a crash.
        # Its age decides, from the file's own timestamp.
        try:
            age = now.timestamp() - path.stat().st_mtime
        except OSError:
            return False
        return age > 60
    try:
        started = datetime.fromisoformat(str(owner["at"]))
        pid = int(str(owner["pid"]))
    except (KeyError, ValueError):
        return True
    return now - started > stale_after or not alive(pid)


@contextlib.contextmanager
def exclusive(
    path: Path,
    what: str,
    *,
    stale_after: timedelta = STALE_AFTER,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    alive: Callable[[int], bool] = pid_alive,
) -> Iterator[None]:
    """Hold the lock at ``path`` for the body, or raise ``LockHeld`` at once."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps({"pid": os.getpid(), "at": now().isoformat(), "what": what})
    for attempt in (0, 1):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if attempt == 1 or not _is_stale(path, now(), stale_after, alive):
                owner = _read(path) or {}
                raise LockHeld(
                    f"{owner.get('what', 'another job')} (pid {owner.get('pid', '?')}) "
                    f"has held {path.name} since {owner.get('at', 'an unknown time')}"
                ) from None
            aside = path.with_name(f"{path.name}.stale-{os.getpid()}")
            try:
                os.rename(path, aside)  # only one contender wins this
            except OSError:
                continue  # someone else moved it; try to take the lock once more
            with contextlib.suppress(OSError):
                aside.unlink()
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        break
    try:
        yield
    finally:
        # Remove only our own lock: after a takeover of a hung job the file is not ours.
        mine = _read(path)
        if mine is not None and mine.get("pid") == os.getpid():
            with contextlib.suppress(OSError):
                path.unlink()
