"""The backtester: one account, one strategy, a market, day by day.

    uv run python -m openharvest.backtest --help

``docs/backtest.md`` describes a simulated day, every rule and what is not
modelled. The pieces: ``spec`` (what defines a run), ``market`` (what a run
reads), ``synth`` and ``real`` (where markets come from), ``strategies``,
``engine`` (the loop and its checks), ``taxes``, ``run`` (writing a run so a
partial one never looks finished).
"""

from .engine import ConservationError, Engine, Result
from .market import BacktestError, IndexSource, MarketPanel, MarketSource, TableIndex
from .run import Outcome, build_sources, execute, load_tables, verify
from .spec import (
    ZERO_TAX,
    Flow,
    MarketSpec,
    Recurring,
    RunConfig,
    RunSpec,
    StrategySpec,
    TaxConfig,
)
from .synth import SynthSpec

__all__ = [
    "ZERO_TAX",
    "BacktestError",
    "ConservationError",
    "Engine",
    "Flow",
    "IndexSource",
    "MarketPanel",
    "MarketSource",
    "MarketSpec",
    "Outcome",
    "Recurring",
    "Result",
    "RunConfig",
    "RunSpec",
    "StrategySpec",
    "SynthSpec",
    "TableIndex",
    "TaxConfig",
    "build_sources",
    "execute",
    "load_tables",
    "verify",
]
