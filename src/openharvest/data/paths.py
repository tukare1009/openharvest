"""Where data and secrets live.

The data root is ``OPENHARVEST_DATA`` if set, else ``data/`` at the repo root.
Secrets come from the file named by ``OPENHARVEST_ENV`` if set, else from the
nearest ``.env`` at or above the working directory. A git worktree has neither
of its own, so both variables point it at the main checkout.
"""

from __future__ import annotations

import os
from pathlib import Path

from .._env import load_env

REPO_ROOT = Path(__file__).resolve().parents[3]


def data_root() -> Path:
    """The folder all downloaded and derived data lives under."""
    override = os.environ.get("OPENHARVEST_DATA")
    return Path(override) if override else REPO_ROOT / "data"


def load_secrets() -> None:
    """Load keys and the SEC contact into the environment. Never prints them."""
    override = os.environ.get("OPENHARVEST_ENV")
    if not override:
        load_env()
        return
    path = Path(override)
    if not path.is_file():
        raise FileNotFoundError(f"OPENHARVEST_ENV names a file that does not exist: {path}")
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() and not key.lstrip().startswith("#"):
            os.environ.setdefault(key.strip(), value.strip())


class Layout:
    """Paths under one data root. Nothing here creates a folder."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = root if root is not None else data_root()

    @property
    def collected(self) -> Path:
        """Nightly snapshots. Read-only for everything except the collector."""
        return self.root / "collected"

    @property
    def sec_bulk(self) -> Path:
        return self.root / "sec" / "bulk"

    @property
    def sec_cache(self) -> Path:
        return self.root / "sec" / "cache"

    @property
    def master(self) -> Path:
        return self.root / "master"

    @property
    def fundamentals(self) -> Path:
        return self.root / "fundamentals"

    @property
    def shares(self) -> Path:
        """``share_count`` and its side files (``data.shares``)."""
        return self.root / "shares"

    @property
    def curated(self) -> Path:
        """Hand-checked decisions with their evidence (``data.curated``).
        Append-only, like the id registry: back it up with the master."""
        return self.root / "curated"

    @property
    def tiingo(self) -> Path:
        return self.root / "tiingo"

    @property
    def prices(self) -> Path:
        return self.root / "prices"

    @property
    def actions(self) -> Path:
        return self.root / "actions"

    @property
    def second_source(self) -> Path:
        return self.root / "second_source"

    @property
    def reports(self) -> Path:
        return self.root / "reports"
