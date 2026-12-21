"""Table files: parquet written atomically and validated against its contract."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from ..schemas import Table
from .atomic import (
    atomic_open,
    read_json,
    sweep_temp,
    write_bytes,
    write_json,
    write_text,
)

__all__ = [
    "atomic_open",
    "read_json",
    "read_table",
    "sweep_temp",
    "write_bytes",
    "write_json",
    "write_parquet",
    "write_table",
    "write_text",
]


def write_parquet(path: Path, df: pl.DataFrame, *, durable: bool = True) -> None:
    with atomic_open(path, durable=durable) as handle:
        df.write_parquet(handle, compression="zstd", statistics=True)


def write_table(path: Path, table: Table, df: pl.DataFrame) -> pl.DataFrame:
    """Conform ``df`` to its contract, then write it. Returns what was written."""
    out = table.conform(df)
    write_parquet(path, out)
    return out


def read_table(path: Path, table: Table) -> pl.DataFrame:
    """Read a table and validate it against its contract."""
    return table.validate(pl.read_parquet(path))
