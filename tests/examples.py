"""How many examples a property test draws.

A local run (`uv run pytest`) draws a tenth of each test's full count, at
least 25, so the default suite stays quick. CI sets
``OPENHARVEST_FULL_EXAMPLES=1`` and draws the full count, so nothing is
checked less often where it counts. Use it for counts of 100 or more:

    @settings(max_examples=examples(300), deadline=None)
"""

from __future__ import annotations

import os

FULL = os.environ.get("OPENHARVEST_FULL_EXAMPLES") == "1"


def examples(full: int) -> int:
    """The example count for a test whose full count is ``full``."""
    return full if FULL else min(full, max(25, full // 10))
