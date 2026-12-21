"""Risk outputs on disk: the four contract tables, the model state, and a loader.

Layout under ``<data root>/risk/<model>/``::

    meta.json                          model name, factor order, parameters
    state.npz                          the fundamental model's carried state
    exposure/year=YYYY/month=MM.parquet
    factor_return/year=YYYY/month=MM.parquet
    factor_cov/year=YYYY/month=MM.parquet
    specific_risk/year=YYYY/month=MM.parquet
    coverage/year=YYYY/month=MM.parquet       side table: fallback stock-days
    diagnostics/year=YYYY/month=MM.parquet    side table: one row a day
    held_returns/year=YYYY/month=MM.parquet   side table: returns left out
    securities.parquet                        every security the model knows, with its sector

The four contract tables hold a row for every covered stock-day, fallback or
not. Whether a stock-day was covered by a fallback rule, and which, is in
``coverage`` (:data:`SIDE_TABLES` has the columns); a stock-day absent from it
was covered by the normal rules.

Every file is written to a temporary name and renamed, and every table is
validated against its contract before it is written. A month file is the unit
of update: a one-day update rewrites the month it lands in.

A sector exposure of zero is not stored: a stock has a row for the market,
for each style, and for the one sector it belongs to. A reader fills absent
exposures with zero; :func:`load_risk` does.
"""

from __future__ import annotations

import io
import json
import shutil
import zipfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ..data.atomic import atomic_open, read_json, write_json
from ..data.store import write_parquet
from ..interfaces import FactorRisk
from ..schemas import EXPOSURE, FACTOR_COV, FACTOR_RETURN, SPECIFIC_RISK, Table
from .fundamental import (
    FALLBACK_NAMES,
    STATE_VERSION,
    Chunk,
    FundamentalParams,
    State,
    expected_shapes,
)
from .stats import Bools, Floats, Ints

TABLES: dict[str, Table] = {
    "exposure": EXPOSURE,
    "factor_return": FACTOR_RETURN,
    "factor_cov": FACTOR_COV,
    "specific_risk": SPECIFIC_RISK,
}
# Tables that are this package's own and not part of the contract.
SIDE_TABLES: dict[str, dict[str, pl.DataType]] = {
    # A covered stock-day that departs from the normal rules. kind is
    # "carried_shares" (cap from a share count older than the normal limit;
    # otherwise treated as any stock) or "no_cap" (no usable share count:
    # market, sector and price-based styles only, no regression weight).
    "coverage": {"date": pl.Date(), "sid": pl.Int32(), "kind": pl.String()},
    "diagnostics": {
        "date": pl.Date(),
        "market_vol": pl.Float64(),  # forecast volatility, cap-weighted covered stocks
        "covered": pl.Int32(),
        "with_forecast": pl.Int32(),
        "carried_shares": pl.Int32(),
        "no_cap": pl.Int32(),
        "regression_names": pl.Int32(),
        "returns_held": pl.Int32(),
        "returns_clipped": pl.Int32(),
    },
    "held_returns": {
        "date": pl.Date(),
        "sid": pl.Int32(),
        "value": pl.Float64(),
        "reason": pl.String(),
    },
}
EPOCH = date(1970, 1, 1).toordinal()


class StateMismatch(RuntimeError):
    """The saved state cannot be continued with what it was given: refit from
    the start. The message names the cause."""


def model_dir(root: Path, model: str) -> Path:
    return root / "risk" / model


# --- state --------------------------------------------------------------------------


def save_state(folder: Path, state: State) -> None:
    """Write the state as one file, atomically."""
    meta = {
        "version": STATE_VERSION,
        "params": asdict(state.params),
        "sector_names": list(state.sector_names),
        "raw_names": list(state.raw_names),
        "n_days": state.n_days,
        "last_date": state.last_date.isoformat() if state.last_date else None,
    }
    payload: dict[str, Any] = {
        "__meta__": np.array(json.dumps(meta)),
        "__sids__": state.sids,
        "__sector__": state.sector,
        **state.arrays,
    }
    buffer = io.BytesIO()
    np.savez(buffer, **payload)
    with atomic_open(folder / "state.npz") as handle:
        handle.write(buffer.getvalue())


def load_state(folder: Path, params: FundamentalParams | None = None) -> State:
    """Read a saved state. With ``params``, refuse one made with other settings.

    A file that cannot be read, or that does not hold the arrays a state of
    its size must hold, raises :class:`StateMismatch` asking for a refit.
    """
    path = folder / "state.npz"
    if not path.exists():
        raise FileNotFoundError(f"no saved state at {path}; run a full fit first")
    try:
        # The file is opened here, not by numpy: numpy leaves its own handle
        # open when the archive turns out to be damaged, and on Windows an
        # open file blocks the refit from replacing the folder.
        with open(path, "rb") as handle, np.load(handle, allow_pickle=False) as data:
            meta = json.loads(str(data["__meta__"]))
            version = meta["version"]
            if version != STATE_VERSION:
                raise StateMismatch(f"state version {version}, code expects {STATE_VERSION}: refit")
            saved = FundamentalParams(**meta["params"])
            arrays = {k: data[k] for k in data.files if not k.startswith("__")}
            state = State(
                params=saved if params is None else params,
                sids=data["__sids__"],
                sector=data["__sector__"],
                sector_names=tuple(meta["sector_names"]),
                raw_names=tuple(meta["raw_names"]),
                n_days=int(meta["n_days"]),
                last_date=date.fromisoformat(meta["last_date"]) if meta["last_date"] else None,
                arrays=arrays,
            )
    except StateMismatch:
        raise
    except (zipfile.BadZipFile, KeyError, ValueError, TypeError, OSError, EOFError) as error:
        raise StateMismatch(
            f"the state file {path} is damaged or incomplete "
            f"({type(error).__name__}: {error}): refit"
        ) from error
    if params is not None and params.fingerprint() != saved.fingerprint():
        raise StateMismatch("the saved state was fitted with different parameters: refit")
    want = expected_shapes(state)
    bad = [k for k, shape in want.items() if k not in arrays or arrays[k].shape != shape]
    if bad or len(state.sector) != len(state.sids):
        raise StateMismatch(
            f"the state file {path} does not hold what a state of its size must "
            f"(wrong or missing: {sorted(bad)[:6]}): refit"
        )
    return state


# --- tables -------------------------------------------------------------------------


def _date_series(ordinals: np.ndarray) -> pl.Series:
    return pl.Series("date", (ordinals - EPOCH).astype(np.int32)).cast(pl.Date)


def chunk_frames(
    model: str, sids: Ints, factors: tuple[str, ...], n_sectors: int, chunk: Chunk
) -> dict[str, pl.DataFrame]:
    """One block of outputs as the four long tables, already in contract order.

    ``sids`` must be ascending. Rows are generated in key order, so no sort is
    needed: at 3,000 stocks a year of exposures is about 8 million rows.
    """
    if (np.diff(sids) <= 0).any():
        raise ValueError("security ids must be ascending to write tables in key order")
    days = np.array([d.toordinal() for d in chunk.dates], dtype=np.int64)
    k = len(factors)
    order = np.argsort(np.array(factors))  # factor columns in name order
    names = pl.Series("factor", [factors[i] for i in order.tolist()])
    is_sector = (order >= 1) & (order < 1 + n_sectors)
    lit = pl.lit(model).alias("model")

    ti, ni = np.nonzero(chunk.member)
    block = chunk.exposures[ti, ni][:, order]  # (rows, k)
    keep = ~(is_sector[None, :] & (block == 0.0))
    code = np.broadcast_to(np.arange(k, dtype=np.uint32), block.shape)[keep]
    exposure = pl.DataFrame(
        {
            "date": _date_series(np.broadcast_to(days[ti][:, None], block.shape)[keep]),
            "sid": np.broadcast_to(sids[ni][:, None].astype(np.int32), block.shape)[keep],
            "factor": names.gather(code),
            "value": block[keep],
        }
    ).select(lit, "date", "sid", "factor", "value")

    est = np.flatnonzero(np.isfinite(chunk.factor_ret[:, 0]))
    factor_return = pl.DataFrame(
        {
            "date": _date_series(np.repeat(days[est], k)),
            "factor": names.gather(np.tile(np.arange(k, dtype=np.uint32), len(est))),
            "horizon_days": np.ones(len(est) * k, dtype=np.int32),
            "value": chunk.factor_ret[est][:, order].ravel(),
        }
    ).select(lit, "date", "factor", "horizon_days", "value")

    ready = np.flatnonzero(np.isfinite(chunk.factor_cov[:, 0, 0]))
    cov = chunk.factor_cov[ready][:, order][:, :, order]
    ii, jj = np.divmod(np.tile(np.arange(k * k, dtype=np.uint32), len(ready)), k)
    factor_cov = pl.DataFrame(
        {
            "date": _date_series(np.repeat(days[ready], k * k)),
            "factor_i": names.gather(ii.astype(np.uint32)).alias("factor_i"),
            "factor_j": names.gather(jj.astype(np.uint32)).alias("factor_j"),
            "value": cov.ravel(),
        }
    ).select(lit, "date", "factor_i", "factor_j", "value")

    si, sn = np.nonzero(np.isfinite(chunk.specific_var) & chunk.member)
    specific = pl.DataFrame(
        {
            "date": _date_series(days[si]),
            "sid": sids[sn].astype(np.int32),
            "variance": chunk.specific_var[si, sn],
        }
    ).select(lit, "date", "sid", "variance")
    return {
        "exposure": exposure,
        "factor_return": factor_return,
        "factor_cov": factor_cov,
        "specific_risk": specific,
    }


def side_frames(
    sids: Ints, chunk: Chunk, ret: Floats, flagged: Bools | None
) -> dict[str, pl.DataFrame]:
    """The side tables for one block: fallback stock-days, the daily record, and
    the returns left out. ``ret`` and ``flagged`` are the panel rows of the block."""
    days = np.array([d.toordinal() for d in chunk.dates], dtype=np.int64)
    ti, ni = np.nonzero(chunk.member & (chunk.fallback > 0))
    kinds = pl.Series(chunk.fallback[ti, ni].astype(np.int64)).replace_strict(
        FALLBACK_NAMES, return_dtype=pl.String
    )
    coverage = pl.DataFrame(
        {"date": _date_series(days[ti]), "sid": sids[ni].astype(np.int32), "kind": kinds}
    )
    has = chunk.member & np.isfinite(chunk.specific_var)
    diagnostics = pl.DataFrame(
        {
            "date": _date_series(days),
            "market_vol": pl.Series(chunk.market_vol).fill_nan(None),
            "covered": chunk.member.sum(axis=1).astype(np.int32),
            "with_forecast": has.sum(axis=1).astype(np.int32),
            "carried_shares": (chunk.member & (chunk.fallback == 1)).sum(axis=1).astype(np.int32),
            "no_cap": (chunk.member & (chunk.fallback == 2)).sum(axis=1).astype(np.int32),
            "regression_names": chunk.weighted.sum(axis=1).astype(np.int32),
            "returns_held": chunk.held.sum(axis=1).astype(np.int32),
            "returns_clipped": chunk.clipped.sum(axis=1).astype(np.int32),
        }
    )
    hi, hn = np.nonzero(chunk.held)
    by_data = np.zeros(len(hi), dtype=bool) if flagged is None else flagged[hi, hn]
    held = pl.DataFrame(
        {
            "date": _date_series(days[hi]),
            "sid": sids[hn].astype(np.int32),
            "value": ret[hi, hn],
            "reason": np.where(
                by_data,
                "flagged by the data layer",
                "large move with no corporate action on the day",
            ),
        },
        schema=SIDE_TABLES["held_returns"],
    )
    return {"coverage": coverage, "diagnostics": diagnostics, "held_returns": held}


def risk_frames(model: str, sids: Sequence[int], risk: FactorRisk) -> dict[str, pl.DataFrame]:
    """One forecast as exposure, covariance and specific-risk tables (any model).

    ``sids`` gives the security id behind each row of ``risk``. Every exposure
    is stored, zero or not.
    """
    n, k = risk.exposures.shape
    lit = pl.lit(model).alias("model")
    day = pl.lit(risk.as_of).alias("date")
    exposure = pl.DataFrame(
        {
            "sid": np.repeat(np.asarray(sids, dtype=np.int32), k),
            "factor": list(risk.factors) * n,
            "value": risk.exposures.ravel(),
        }
    ).select(lit, day, "sid", "factor", "value")
    cov = 0.5 * (risk.factor_cov + risk.factor_cov.T)
    factor_cov = pl.DataFrame(
        {
            "factor_i": np.repeat(np.array(risk.factors), k),
            "factor_j": list(risk.factors) * k,
            "value": cov.ravel(),
        }
    ).select(lit, day, "factor_i", "factor_j", "value")
    specific = pl.DataFrame(
        {"sid": np.asarray(sids, dtype=np.int32), "variance": risk.specific_var}
    ).select(lit, day, "sid", "variance")
    return {
        "exposure": EXPOSURE.conform(exposure),
        "factor_cov": FACTOR_COV.conform(factor_cov),
        "specific_risk": SPECIFIC_RISK.conform(specific),
    }


def _month_path(folder: Path, table: str, year: int, month: int) -> Path:
    return folder / table / f"year={year}" / f"month={month:02d}.parquet"


def _by_month(frame: pl.DataFrame) -> list[tuple[tuple[int, int], pl.DataFrame]]:
    """Split a frame by calendar month of its ``date`` column, rows in order.

    Rows arrive in date order, so each month is one run of rows and a slice
    (no copy). A frame out of date order is split by grouping instead.
    """
    dates = frame["date"]
    month = dates.dt.year().cast(pl.Int32) * 12 + dates.dt.month().cast(pl.Int32) - 1
    out: list[tuple[tuple[int, int], pl.DataFrame]] = []
    if not month.is_sorted():
        parts = frame.with_columns(month.alias("__m")).partition_by(
            "__m", as_dict=True, maintain_order=True
        )
        for (code,), part in parts.items():
            c = int(code)
            out.append(((c // 12, c % 12 + 1), part.drop("__m")))
        return out
    starts = [0, *(month.diff().fill_null(0) != 0).arg_true().to_list(), len(frame)]
    for lo, hi in zip(starts[:-1], starts[1:], strict=True):
        c = int(month[lo])
        out.append(((c // 12, c % 12 + 1), frame.slice(lo, hi - lo)))
    return out


@dataclass
class TableWriter:
    """Collects table rows by month and writes each month file once.

    Rows must arrive in date order. A month is written when a later month
    arrives or on :meth:`close`. If the month file already exists (an update),
    its rows before the first new day are kept and the rest replaced.
    """

    folder: Path
    rows_written: dict[str, int] = field(default_factory=dict)
    _pending: dict[str, dict[tuple[int, int], list[pl.DataFrame]]] = field(default_factory=dict)

    def add(self, frames: dict[str, pl.DataFrame]) -> None:
        for name, frame in frames.items():
            if frame.is_empty():
                continue
            pending = self._pending.setdefault(name, {})
            for key, part in _by_month(frame):
                pending.setdefault(key, []).append(part)
            newest = max(pending)
            for key in sorted(pending):
                if key < newest:
                    self._flush(name, key, pending.pop(key))

    def _flush(self, name: str, key: tuple[int, int], parts: list[pl.DataFrame]) -> None:
        new = pl.concat(parts)
        path = _month_path(self.folder, name, *key)
        if path.exists():
            first = new["date"].min()
            old = pl.read_parquet(path).filter(pl.col("date") < first)
            new = pl.concat([old, new])
        if name in TABLES:
            new = TABLES[name].validate(new)
        else:
            new = new.cast(SIDE_TABLES[name]).select(list(SIDE_TABLES[name]))  # type: ignore[arg-type]
        # Derived from the state and the inputs, so not flushed to disk one by
        # one: a power cut can damage a month file, which then fails to read
        # and is rebuilt by a refit. The state file and meta.json stay durable.
        write_parquet(path, new, durable=False)
        self.rows_written[name] = self.rows_written.get(name, 0) + len(new)

    def close(self) -> None:
        for name, pending in self._pending.items():
            for key in sorted(pending):
                self._flush(name, key, pending[key])
        self._pending.clear()


def write_meta(folder: Path, model: str, factors: Sequence[str], extra: dict[str, object]) -> None:
    write_json(folder / "meta.json", {"model": model, "factors": list(factors), **extra})


def write_securities(folder: Path, sids: Ints, sector: Ints, names: Sequence[str]) -> None:
    frame = pl.DataFrame(
        {"sid": sids.astype(np.int32), "sector": [names[int(i)] for i in sector.tolist()]}
    )
    write_parquet(folder / "securities.parquet", frame)


def clear_model(folder: Path) -> None:
    """Remove a model's own outputs. Touches nothing else in the folder."""
    for name in (*TABLES, *SIDE_TABLES):
        if (folder / name).is_dir():
            shutil.rmtree(folder / name)
    for name in ("state.npz", "meta.json", "securities.parquet"):
        (folder / name).unlink(missing_ok=True)


def staging_dir(folder: Path) -> Path:
    """An empty folder next to ``folder`` to build a replacement in."""
    stage = folder.with_name(folder.name + ".new")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    return stage


def swap_in(stage: Path, folder: Path) -> None:
    """Put a finished ``stage`` in the place of ``folder``.

    The old folder is moved aside first and removed last, so at every moment
    one complete model is on disk; if the second rename fails the old one is
    put back.
    """
    old = folder.with_name(folder.name + ".old")
    if old.exists():
        shutil.rmtree(old)
    if folder.exists():
        try:
            folder.rename(old)
        except OSError as error:
            raise OSError(
                f"the finished fit is complete in {stage}, but {folder} could not be moved aside "
                f"({error}); on Windows a reader with one of its files open prevents it. The old "
                "model is untouched. Close the reader and call swap_in(stage, folder)."
            ) from error
    try:
        stage.rename(folder)
    except OSError:
        if old.exists():
            old.rename(folder)
        raise
    if old.exists():
        shutil.rmtree(old)


# --- reading ------------------------------------------------------------------------


@dataclass
class RiskStore:
    """Reads forecasts back as :class:`FactorRisk`. Keeps the last month read,
    so a weekly loop touches each month file once."""

    folder: Path
    # Every forecast row made up by ``load(..., fill=True)``: (day, sid, how).
    filled: list[tuple[date, int, str]] = field(default_factory=list)
    _meta: dict[str, object] = field(default_factory=dict)
    _cache: dict[tuple[str, int, int], pl.DataFrame] = field(default_factory=dict)
    _sector: dict[int, str] | None = None

    @property
    def meta(self) -> dict[str, object]:
        if not self._meta:
            loaded = read_json(self.folder / "meta.json")
            assert isinstance(loaded, dict)
            self._meta = loaded
        return self._meta

    @property
    def factors(self) -> tuple[str, ...]:
        names = self.meta["factors"]
        assert isinstance(names, list)
        return tuple(str(x) for x in names)

    def _month(self, table: str, day: date) -> pl.DataFrame:
        key = (table, day.year, day.month)
        if key not in self._cache:
            for old in [k for k in self._cache if k[0] == table]:
                del self._cache[old]
            path = _month_path(self.folder, table, day.year, day.month)
            if not path.exists():
                raise LookupError(f"no {table} stored for {day:%Y-%m}")
            self._cache[key] = pl.read_parquet(path)
        return self._cache[key]

    def dates(self, table: str = "factor_cov") -> list[date]:
        """Every day that has a stored forecast."""
        files = sorted((self.folder / table).glob("year=*/month=*.parquet"))
        if not files:
            return []
        out = pl.scan_parquet(files).select(pl.col("date").unique()).collect()
        return sorted(out["date"].to_list())

    def sector_of(self) -> dict[int, str]:
        """Sector name by security id, for every security the model knows."""
        if self._sector is None:
            path = self.folder / "securities.parquet"
            frame = pl.read_parquet(path) if path.exists() else None
            self._sector = (
                {}
                if frame is None
                else dict(zip(frame["sid"].to_list(), frame["sector"].to_list(), strict=True))
            )
        return self._sector

    def side(self, table: str) -> pl.DataFrame:
        """A whole side table (see :data:`SIDE_TABLES`); empty if none was written."""
        files = sorted((self.folder / table).glob("year=*/month=*.parquet"))
        if not files:
            return pl.DataFrame(schema=SIDE_TABLES[table])
        return pl.read_parquet(files).sort(
            list(SIDE_TABLES[table])[: 2 if "sid" in SIDE_TABLES[table] else 1]
        )

    def fallback_kind(self, day: date) -> dict[int, str]:
        """Which securities were covered by a fallback rule on ``day``, and which rule."""
        path = _month_path(self.folder, "coverage", day.year, day.month)
        if not path.exists():
            return {}
        rows = pl.read_parquet(path).filter(pl.col("date") == day)
        return dict(zip(rows["sid"].to_list(), rows["kind"].to_list(), strict=True))

    def load(
        self, day: date, sids: Sequence[int] | None = None, *, fill: bool = False
    ) -> FactorRisk:
        """The forecast made at the close of ``day`` for ``sids`` (all stored if None).

        Raises ``LookupError`` if the day has no forecast. A security that is
        not in it raises too, unless ``fill`` is set: then it gets a stand-in
        row (exposure one to the market and to its sector if the model knows
        it and the sector has a factor that day, zero to every style, and the
        median specific variance of that sector's stocks that day, or of all
        stocks). Every stand-in is appended to :attr:`filled`.
        """
        factors = self.factors
        k = len(factors)
        col = {name: i for i, name in enumerate(factors)}
        spec = self._month("specific_risk", day).filter(pl.col("date") == day)
        cov = self._month("factor_cov", day).filter(pl.col("date") == day)
        if spec.is_empty() or cov.is_empty():
            raise LookupError(f"no forecast stored for {day}")
        have = spec["sid"].to_numpy().astype(np.int64)
        want = have if sids is None else np.asarray(sids, dtype=np.int64)
        at = np.searchsorted(have, want)
        at_safe = np.minimum(at, len(have) - 1)
        missing = have[at_safe] != want
        if missing.any() and not fill:
            raise LookupError(f"no forecast on {day} for securities {want[missing][:8].tolist()}")
        stored = spec["variance"].to_numpy()
        specific = stored[at_safe].astype(np.float64)
        f = np.zeros((k, k))
        fi = np.array([col[x] for x in cov["factor_i"].to_list()])
        fj = np.array([col[x] for x in cov["factor_j"].to_list()])
        f[fi, fj] = cov["value"].to_numpy()
        expo = self._month("exposure", day).filter(pl.col("date") == day)
        order = np.argsort(want, kind="stable")
        ranked = want[order]
        e_sid = expo["sid"].to_numpy().astype(np.int64)
        slot = np.minimum(np.searchsorted(ranked, e_sid), len(ranked) - 1)
        pick = ranked[slot] == e_sid
        target = order[slot]
        codes = expo["factor"].replace_strict(col, return_dtype=pl.Int64).to_numpy()
        x = np.zeros((len(want), k))
        x[target[pick], codes[pick]] = expo["value"].to_numpy()[pick]
        if missing.any():
            sector = self.sector_of()
            live = set(expo["factor"].unique().to_list())
            own = np.array([sector.get(int(s), "") for s in have.tolist()])
            for row in np.flatnonzero(missing).tolist():
                sid = int(want[row])
                name = sector.get(sid, "")
                x[row] = 0.0
                x[row, col["market"]] = 1.0 if "market" in col else 0.0
                peers = stored[own == name] if name and name in live else stored[:0]
                if len(peers):
                    x[row, col[name]] = 1.0
                    specific[row] = float(np.median(peers))
                    how = f"market and {name}; that sector's median specific variance"
                else:
                    specific[row] = float(np.median(stored))
                    how = "market only; the median specific variance of all stocks"
                self.filled.append((day, sid, how))
        return FactorRisk(
            as_of=day,
            symbols=tuple(str(s) for s in want.tolist()),
            factors=factors,
            exposures=x,
            factor_cov=0.5 * (f + f.T),
            specific_var=np.ascontiguousarray(specific, dtype=np.float64),
        )


def load_risk(root: Path, model: str, day: date, sids: Sequence[int] | None = None) -> FactorRisk:
    """One forecast from the tables under ``root``. For a loop, keep a :class:`RiskStore`."""
    return RiskStore(model_dir(root, model)).load(day, sids)


@dataclass
class StoredRiskSource:
    """A ``RiskSource`` over stored forecasts for a fixed universe and calendar.

    ``risk(day)`` is the forecast made at the close of ``dates[day - lag]``.
    With the default ``lag = 1`` it is built only from data before ``day``, as
    the seam asks; ``lag = 0`` is for a consumer that trades at the close.

    Every security asked for gets a row. One the forecast does not hold (a
    stock first priced on ``day`` itself, under ``lag = 1``) gets the stand-in
    of :meth:`RiskStore.load` with ``fill=True``; ``store.filled`` lists them.
    Pass ``fill=False`` to have a ``LookupError`` instead.
    """

    store: RiskStore
    dates: list[date]
    sids: Sequence[int]
    lag: int = 1
    fill: bool = True

    def risk(self, day: int) -> FactorRisk:
        if day - self.lag < 0:
            raise LookupError("no forecast before the first day")
        return self.store.load(self.dates[day - self.lag], self.sids, fill=self.fill)


def exposures_matrix(store: RiskStore, day: date) -> tuple[Ints, Floats]:
    """Security ids and the exposure matrix stored for ``day`` (factor order of the store)."""
    risk = store.load(day)
    return np.array([int(s) for s in risk.symbols], dtype=np.int64), risk.exposures
