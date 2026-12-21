"""Atomic file writes: a reader never sees a half-written file.

Standard library only, so the nightly collector can use it without loading
the table libraries.

Write to a temporary name in the same folder, flush to disk, then rename over
the target. ``os.replace`` is atomic on one volume on Windows and POSIX. If
anything fails, the temporary file is removed and the target is untouched.
"""

from __future__ import annotations

import contextlib
import json
import os
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import BinaryIO


@contextlib.contextmanager
def atomic_open(path: Path, *, overwrite: bool = True, durable: bool = True) -> Iterator[BinaryIO]:
    """Open a temporary file that becomes ``path`` only if the block succeeds.

    With ``overwrite=False`` an existing target is an error and is left as is
    (raw downloads are immutable once written).

    ``durable=False`` skips the flush to disk before the rename. A reader still
    never sees a half-written file while the machine stays up; only a power
    loss can leave a damaged file under the final name. Use it only for files
    that can be rebuilt from others (derived tables), never for collected
    data or a state that marks work as done.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and path.exists():
        raise FileExistsError(path)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(temp, "xb") as handle:
            yield handle
            handle.flush()
            if durable:
                os.fsync(handle.fileno())
        if overwrite:
            os.replace(temp, path)
        elif os.name == "nt":
            os.rename(temp, path)  # on Windows a rename refuses an existing target
        else:
            os.link(temp, path)  # a hard link refuses an existing target; rename would not
    finally:
        with contextlib.suppress(FileNotFoundError):
            temp.unlink()


def write_bytes(path: Path, data: bytes, *, overwrite: bool = True) -> None:
    with atomic_open(path, overwrite=overwrite) as handle:
        handle.write(data)


def write_text(path: Path, text: str) -> None:
    write_bytes(path, text.encode("utf-8"))


def write_json(path: Path, value: object) -> None:
    write_text(path, json.dumps(value, indent=1, sort_keys=True) + "\n")


def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def sweep_temp(folder: Path, *, log: Callable[[str], None] | None = None) -> int:
    """Remove temporary files left by a killed run. Returns how many."""
    count = 0
    if folder.is_dir():
        for stray in folder.rglob(".*.tmp"):
            stray.unlink()
            count += 1
            if log:
                log(f"removed stray temporary file {stray.name}")
    return count
