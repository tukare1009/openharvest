"""The tables a backtest writes, all shared contracts from ``schemas.py``."""

from __future__ import annotations

from ..schemas import (
    DAILY,
    DIVIDEND_INCOME,
    LOT_SNAPSHOT,
    REALIZATION,
    RUN,
    TAX_YEAR,
    TRADE,
    Table,
)

__all__ = ["DAILY", "REPRODUCIBLE", "RUN_TABLES", "TAX_YEAR"]

# Written by every run, in this order.
RUN_TABLES: tuple[Table, ...] = (
    RUN,
    TRADE,
    LOT_SNAPSHOT,
    REALIZATION,
    DIVIDEND_INCOME,
    DAILY,
    TAX_YEAR,
)
# What a rerun must reproduce exactly. ``run`` holds wall-clock times.
REPRODUCIBLE: tuple[str, ...] = tuple(t.name for t in RUN_TABLES if t is not RUN)
