"""Risk models behind the ``RiskSource`` seam. See ``docs/risk-model.md``."""

from __future__ import annotations

import os
import sys


def configure_threads(polars_threads: int = 4) -> bool:
    """Cap polars' thread pool for this process. Returns whether it took effect.

    polars reads ``POLARS_MAX_THREADS`` once, at its first import, so this
    must run before anything imports polars; afterwards it changes nothing
    and returns False. The fit entry points in :mod:`openharvest.risk.pipeline`
    report the pool size they ran with and warn when it is above what they
    were asked for.
    """
    if "polars" in sys.modules:
        return False
    os.environ["POLARS_MAX_THREADS"] = str(int(polars_threads))
    return True
