"""Intervals across independent markets, as ``docs/study.md`` section 2.5 defines them."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats as sps

BOOT = 10_000
LEVEL = 0.95
NEGLIGIBLE = 5.0  # bp a year: an interval inside plus or minus this is negligible


def interval(values: Any, *, boot: int = BOOT, seed: int = 0) -> dict[str, Any]:
    """Mean of independent values with a 95% t-interval and a percentile bootstrap.

    ``values`` are one number per market (already averaged within a market).
    NaN values are dropped and counted. With fewer than two values there is
    no interval and its ends are None.
    """
    x = np.asarray(values, dtype=np.float64)
    dropped = int((~np.isfinite(x)).sum())
    x = x[np.isfinite(x)]
    n = len(x)
    out: dict[str, Any] = {
        "n": n,
        "dropped": dropped,
        "mean": float(x.mean()) if n else None,
        "sd": None,
        "se": None,
        "lo": None,
        "hi": None,
        "boot_lo": None,
        "boot_hi": None,
        "ahead": int((x > 0).sum()),
        "behind": int((x < 0).sum()),
        "min": float(x.min()) if n else None,
        "max": float(x.max()) if n else None,
    }
    if n < 2:
        return out
    sd = float(x.std(ddof=1))
    se = sd / math.sqrt(n)
    q = float(sps.t.ppf(0.5 + LEVEL / 2, n - 1))
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, n, (boot, n))].mean(axis=1)
    out.update(
        sd=sd,
        se=se,
        lo=float(x.mean() - q * se),
        hi=float(x.mean() + q * se),
        boot_lo=float(np.quantile(means, (1 - LEVEL) / 2)),
        boot_hi=float(np.quantile(means, 1 - (1 - LEVEL) / 2)),
    )
    return out


def fragility(values: Any) -> dict[str, Any]:
    """How far a mean over markets is from being indistinguishable from zero.

    ``p``: two-sided p-value of the t-test behind :func:`interval`.
    ``drops``: how many single markets, left out one at a time, leave an
    interval that contains zero.
    """
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return {"p": None, "drops": None}
    se = float(x.std(ddof=1)) / math.sqrt(n)
    p = float(2 * sps.t.sf(abs(float(x.mean())) / se, n - 1)) if se > 0 else 0.0
    drops = 0
    for i in range(n):
        iv = interval(np.delete(x, i), boot=1)
        drops += int(iv["lo"] <= 0 <= iv["hi"])
    return {"p": p, "drops": drops}


def perfect_bias(days: int) -> float:
    """The mean bias statistic of a perfect forecast over ``days`` normal returns.

    The statistic is a standard deviation about the sample mean, so it reads
    slightly below one on average even when the forecast is exact.
    """
    return math.sqrt(2.0 / days) * math.exp(math.lgamma(days / 2) - math.lgamma((days - 1) / 2))


def verdict(iv: dict[str, Any], negligible: float = NEGLIGIBLE) -> str:
    """The pre-registered reading of an interval in basis points a year.

    ``negligible`` when the whole interval is inside +-``negligible``; ``zero``
    when it contains zero; otherwise ``positive`` or ``negative``.
    """
    lo, hi = iv.get("lo"), iv.get("hi")
    if lo is None or hi is None:
        return "no interval"
    if -negligible < lo and hi < negligible:
        return "negligible"
    if lo <= 0 <= hi:
        return "zero"
    return "positive" if lo > 0 else "negative"


def bias_band(days: int, level: float = LEVEL) -> tuple[float, float]:
    """Where the bias statistic of a correct forecast falls ``level`` of the time.

    For ``days`` independent standardized returns the sample root mean square
    is about normal with mean 1 and standard deviation ``1 / sqrt(2 days)``.
    """
    z = float(sps.norm.ppf(0.5 + level / 2))
    half = z / math.sqrt(2.0 * days)
    return 1.0 - half, 1.0 + half
