"""The series reduction keeps what a chart shows: extremes, ends, order."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from openharvest.api.downsample import keep
from tests.examples import examples

values = st.floats(-1e9, 1e9, allow_nan=False, allow_infinity=False, width=64)


@st.composite
def cases(draw: st.DrawFn) -> tuple[list[np.ndarray], int]:
    n = draw(st.integers(1, 600))
    k = draw(st.integers(1, 3))
    series = [draw(hnp.arrays(np.float64, n, elements=values)) for _ in range(k)]
    if draw(st.booleans()):
        # Some rows have no value, as forecast columns do between decisions.
        gaps = draw(hnp.arrays(np.bool_, n))
        series[-1] = np.where(gaps, np.nan, series[-1])
    return series, draw(st.integers(1, 80))


@settings(max_examples=examples(300), deadline=None)
@given(cases())
def test_first_last_minimum_and_maximum_of_every_series_survive(
    case: tuple[list[np.ndarray], int],
) -> None:
    series, buckets = case
    rows = keep(series, buckets)
    n = len(series[0])
    assert rows[0] == 0 and rows[-1] == n - 1
    assert (np.diff(rows) > 0).all(), "rows must be ascending with no repeats"
    for s in series:
        kept = s[rows]
        assert kept[0] == s[0] or (np.isnan(kept[0]) and np.isnan(s[0]))
        assert kept[-1] == s[-1] or (np.isnan(kept[-1]) and np.isnan(s[-1]))
        if not np.isnan(s).all():
            assert np.nanmin(kept) == np.nanmin(s)
            assert np.nanmax(kept) == np.nanmax(s)


@settings(max_examples=examples(200), deadline=None)
@given(cases())
def test_every_bucket_keeps_its_own_extremes_and_the_size_is_bounded(
    case: tuple[list[np.ndarray], int],
) -> None:
    series, buckets = case
    rows = keep(series, buckets)
    n = len(series[0])
    per_bucket = 2 + 4 * len(series)
    assert len(rows) <= max(buckets * per_bucket, min(n, buckets * per_bucket))
    if n <= buckets * per_bucket:
        assert len(rows) == n
        return
    width = -(-n // buckets)
    chosen = set(rows.tolist())
    for start in range(0, n, width):
        stop = min(start + width, n)
        assert start in chosen and stop - 1 in chosen
        for s in series:
            part = s[start:stop]
            if np.isnan(part).all():
                continue
            kept = [s[i] for i in range(start, stop) if i in chosen and not np.isnan(s[i])]
            assert min(kept) == np.nanmin(part) and max(kept) == np.nanmax(part)
            # A series with gaps keeps the rows of its first and last value in
            # the bucket, wherever in the bucket they fall.
            finite = [i for i in range(start, stop) if not np.isnan(s[i])]
            assert finite[0] in chosen and finite[-1] in chosen


def test_a_spike_one_row_wide_is_kept_at_any_width() -> None:
    s = np.zeros(4000)
    s[1234], s[2777] = 9.0, -7.0
    for buckets in (1, 3, 50, 399):
        rows = keep([s], buckets)
        assert 1234 in rows and 2777 in rows
        assert len(rows) <= 4 * buckets


def test_bad_requests_are_refused() -> None:
    with pytest.raises(ValueError, match="buckets"):
        keep([np.zeros(3)], 0)
    with pytest.raises(ValueError, match="one value per row"):
        keep([np.zeros(3), np.zeros(4)], 2)
    with pytest.raises(ValueError, match="at least one"):
        keep([], 2)
