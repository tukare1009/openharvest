"""The study runner: a grid of backtests across processes, resumable.

uv run python -m openharvest.study --help
"""

from .grid import PRESETS, StudySpec, representative, small
from .runner import StudyError, collect, run_study, status

__all__ = [
    "PRESETS",
    "StudyError",
    "StudySpec",
    "collect",
    "representative",
    "run_study",
    "small",
    "status",
]
