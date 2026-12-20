"""Reduce a daily series to what a chart of a given width can show.

The method keeps, for every bucket of consecutive rows, the first row, the
last row, and for each series the rows holding its first value, its last
value, its minimum and its maximum in the bucket (the "M4" reduction, taken
over all the series at once so that they stay on one shared axis). A series
may have gaps (NaN): its first and last *values* in a bucket are then not on
the bucket's first and last rows, and they are kept all the same, so a line
enters and leaves every bucket where the full series does. A chart drawn from
the result at ``buckets`` pixels wide is
the same picture as one drawn from every row: no peak or trough is lost. In
particular the global minimum, maximum, first and last value of every series
are kept exactly.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]


def keep(series: Sequence[Floats], buckets: int) -> Ints:
    """Row numbers to keep, ascending, for ``series`` that share one axis.

    Each series has one value per row; NaN means "no value on this row" and
    is never chosen. At most ``2 + 4 * len(series)`` rows are
    kept per bucket. With no more rows than that allows, every row is kept.
    """
    if buckets < 1:
        raise ValueError("buckets must be at least one")
    if not series:
        raise ValueError("at least one series is needed")
    n = int(series[0].shape[0])
    if any(s.shape != (n,) for s in series):
        raise ValueError("every series must have one value per row")
    per_bucket = 2 + 4 * len(series)
    if n <= buckets * per_bucket:
        return np.arange(n, dtype=np.int64)
    width = -(-n // buckets)  # rows per bucket, rounded up
    full = -(-n // width)  # buckets actually used
    pad = full * width - n
    starts = np.arange(full, dtype=np.int64) * width
    chosen = [starts, np.minimum(starts + width - 1, n - 1)]
    for s in series:
        grid = np.concatenate((s, np.full(pad, np.nan))).reshape(full, width)
        missing = np.isnan(grid)
        some = ~missing.all(axis=1)
        low = np.where(missing, np.inf, grid).argmin(axis=1)
        high = np.where(missing, -np.inf, grid).argmax(axis=1)
        opens = (~missing).argmax(axis=1)
        closes = width - 1 - (~missing)[:, ::-1].argmax(axis=1)
        for at in (low, high, opens, closes):
            chosen.append((starts + at)[some])
    out: Ints = np.unique(np.concatenate(chosen))
    return out
