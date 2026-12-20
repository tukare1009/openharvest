"""The read and compute API over finished backtest runs, for the workbench.

    uv run python -m openharvest.api --runs <folder>

``docs/agent/app.md`` describes the endpoints, how an account is rebuilt for
the compute endpoints, and what was measured. The pieces: ``store`` (runs on
disk, verified and held in memory), ``state`` (a run's exact book on a day,
by replay), ``compute`` (lots, harvest candidates, a proposed rebalance,
drift), ``downsample`` (series reduced to the pixels asked for), ``models``
(the response contract), ``app`` (HTTP), ``fixtures`` (the runs the workbench
is built and tested on).
"""

from .app import create_app
from .errors import ApiError
from .store import Store

__all__ = ["ApiError", "Store", "create_app"]
