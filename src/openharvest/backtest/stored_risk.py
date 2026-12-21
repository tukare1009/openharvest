"""The stored risk forecasts (``risk.store``) behind the ``RiskSource`` seam of a backtest.

``risk.store.StoredRiskSource`` does the reading. This adds what a backtest
needs around it: a check that the store's days match the market's, a
fingerprint of the stored files for the run manifest, a rule for the first
day, and counts of every forecast row that had to be made up.

Rules, all counted in the run manifest:

- ``risk(day)`` is the forecast made at the close of ``dates[day - lag]``
  (``lag`` is 1 by default: only data from before the day).
- The first day has no day before it: its own forecast is used
  (``risk_first_day``).
- A security the forecast does not hold gets the store's stand-in row, its
  ``fill`` option (``risk_rows_filled``).
- A market day inside the store's span with no forecast is an error when the
  source is built, not a silent carry.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from ..interfaces import FactorRisk
from ..risk.store import TABLES, RiskStore, StoredRiskSource
from .market import BacktestError


def _files(folder: Path) -> list[Path]:
    out = [folder / "meta.json", folder / "securities.parquet"]
    for table in sorted(TABLES):
        out += sorted((folder / table).glob("year=*/month=*.parquet"))
    return [p for p in out if p.is_file()]


def listing(folder: Path) -> str:
    """A hash of the names, sizes and modification times of the forecast files. Cheap."""
    h = hashlib.sha256()
    for path in _files(folder):
        stat = path.stat()
        h.update(
            f"{path.relative_to(folder).as_posix()}|{stat.st_size}|{stat.st_mtime_ns}\n".encode()
        )
    return h.hexdigest()[:16]


def content_hash(folder: Path) -> str:
    """A hash of the forecast files' names and bytes."""
    h = hashlib.sha256()
    for path in _files(folder):
        h.update(path.relative_to(folder).as_posix().encode())
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()[:16]


@dataclass
class StoredRisk:
    """A ``RiskSource`` over a stored model, aligned to a market's calendar."""

    folder: Path
    dates: tuple[date, ...]
    sids: tuple[int, ...]
    lag: int = 1
    fill: bool = True
    fingerprint: str = ""
    # Set by the last call of :meth:`risk`, for the engine's counters.
    last_filled: int = 0
    last_filled_sids: tuple[int, ...] = ()
    last_first_day: bool = False
    _source: StoredRiskSource | None = field(default=None, repr=False)
    _lagless: StoredRiskSource | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.lag not in (0, 1):
            raise ValueError("the risk lag must be 0 or 1 trading days")
        if not self.fingerprint:
            self.fingerprint = content_hash(self.folder)
        store = RiskStore(self.folder)
        stored = store.dates()
        if not stored:
            raise BacktestError(f"{self.folder} holds no risk forecasts")
        have = set(stored)
        gaps = [d for d in self.dates if stored[0] <= d <= stored[-1] and d not in have]
        if gaps:
            raise BacktestError(
                f"the risk store has no forecast for {len(gaps)} market days inside its "
                f"span ({stored[0]} to {stored[-1]}), the first on {gaps[0]}: its calendar "
                "is not the market's"
            )
        dates = list(self.dates)
        self._source = StoredRiskSource(store, dates, self.sids, lag=self.lag, fill=self.fill)
        self._lagless = StoredRiskSource(store, dates, self.sids, lag=0, fill=self.fill)

    def risk(self, day: int) -> FactorRisk:
        assert self._source is not None and self._lagless is not None
        store = self._source.store
        before = len(store.filled)
        self.last_first_day = day - self.lag < 0
        out = (self._lagless if self.last_first_day else self._source).risk(day)
        self.last_filled = len(store.filled) - before
        self.last_filled_sids = tuple(int(row[1]) for row in store.filled[before:])
        del store.filled[:]  # counted; the list would otherwise grow for the whole run
        return out

    def describe(self) -> dict[str, Any]:
        return {
            "kind": "stored",
            "folder": str(self.folder),
            "lag": self.lag,
            "fill": self.fill,
            "fingerprint": self.fingerprint,
            "listing": listing(self.folder),
        }

    def __getstate__(self) -> dict[str, Any]:
        raise TypeError("a stored risk source is opened by each process, not pickled")


def from_description(raw: dict[str, Any], dates: Sequence[date], sids: Sequence[int]) -> StoredRisk:
    """Open the source a ``describe()`` names, checking the files have not changed since."""
    folder = Path(raw["folder"])
    if listing(folder) != raw["listing"] and content_hash(folder) != raw["fingerprint"]:
        raise BacktestError(
            f"the risk forecasts under {folder} have changed since this market was prepared"
        )
    return StoredRisk(
        folder, tuple(dates), tuple(sids), raw["lag"], raw["fill"], raw["fingerprint"]
    )
