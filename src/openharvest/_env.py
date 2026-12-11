"""Read keys and contact details from a local ``.env`` file.

The file is git-ignored. Values already set in the environment win.
"""

from __future__ import annotations

import os
from pathlib import Path


def load_env(start: Path | None = None) -> None:
    """Load ``KEY=value`` lines from the nearest ``.env`` at or above ``start``."""
    here = (start or Path.cwd()).resolve()
    for folder in (here, *here.parents):
        path = folder / ".env"
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                key, sep, value = line.partition("=")
                if sep and key.strip() and not key.lstrip().startswith("#"):
                    os.environ.setdefault(key.strip(), value.strip())
            return


def require(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} is not set. Put it in .env (see docs/data.md).")
    return value
