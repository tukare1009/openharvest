"""The real price store as a backtest market. Read-only.

Prices come through ``data.backfill.scan_prices`` (never ``load_prices``: the
full table is too large to load whole) and corporate actions through
``data.backfill.load_actions``. Risk forecasts come from the stored models
(``risk.store``) through :mod:`.stored_risk`. Nothing here writes under the
data root or touches the network.

What is still missing for a real run is the real index (M3): until it lands,
:func:`sources` takes an ``index_membership`` parquet file by path. The panel
holds the index's members and every security a member can be exchanged into.

Rules a real run depends on, all decided in ``market`` and counted in the
manifest: a ``suspect_price`` close is never a mark or a price to trade at; a
vendor ``adjustment_factor`` row is value that left, not a split; a stock
merger into a security with no price is a cash-out; no new position under
``RunConfig.min_open_price``.

How an action row is read is decided in one place, ``market.resolve``, under
``market.PanelRules``. The one reading a real run may want to change is a
single option here: ``rules.dividends_per``. The vendor reports a cash
amount per share as quoted on the ex-date, so on the ex-date of a split it is
per share **after** the split (``post_split``, the default). ``pre_split``
takes it per share before the split instead. A pair for which the two
readings differ by more than ``rules.pair_band`` in the day's return is
counted (``ambiguous_pairs``) and listed in the run manifest, and so is every
security-day whose close the action table does not explain
(``inconsistent``; see ``market.check_actions``).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ..data.backfill import actions_path, current_prices_dir, load_actions, scan_prices
from ..data.paths import Layout
from ..interfaces import RiskSource
from ..risk.store import model_dir
from ..schemas import INDEX_MEMBERSHIP
from . import panels, stored_risk
from .market import (
    SUSPECT_PRICE_SUFFIX,
    BacktestError,
    MarketPanel,
    PanelRules,
    StaticRisk,
    build_index,
    build_panel,
    sids,
)
from .panels import Sources
from .spec import MarketSpec

# The label a run on the real store carries until the store is complete.
SURVIVOR_BIASED = (
    "survivor-biased: the price store is incomplete (securities chosen because they "
    "still exist), so this run supports no performance claim"
)


def load_market(
    layout: Layout,
    *,
    sids: Sequence[int] | None = None,
    start: date | None = None,
    end: date | None = None,
    source: str | None = None,
    rules: PanelRules | None = None,
) -> tuple[MarketPanel, dict[str, int]]:
    """A dense panel of closes and the actions on them, from the stored tables.

    The calendar is every day on which any chosen security has a price.
    Where a security has rows from several sources on one day, ``source``
    picks one; without it a row whose source ends in ``suspect_price`` loses
    to any that does not, then the first source in name order is used, and
    the extra rows are counted in the second return value.

    A close kept from a ``suspect_price`` row is not used: the panel carries
    the security's last mark that day and it cannot be traded
    (``market.build_panel``). Such a close after the security's exit, of
    which the store has several, then does nothing at all.
    """
    frame = scan_prices(layout).select("sid", "date", "source", "close")
    if sids is not None:
        frame = frame.filter(pl.col("sid").is_in(list(sids)))
    if start is not None:
        frame = frame.filter(pl.col("date") >= start)
    if end is not None:
        frame = frame.filter(pl.col("date") <= end)
    if source is not None:
        frame = frame.filter(pl.col("source") == source)
    marked = pl.col("source").str.ends_with(SUSPECT_PRICE_SUFFIX).alias("suspect")
    rows = frame.collect().with_columns(marked).sort("sid", "date", "suspect", "source")
    if rows.is_empty():
        raise BacktestError("the price store has no rows for the securities and days asked for")
    kept = rows.unique(subset=["sid", "date"], keep="first", maintain_order=True)
    dates = kept["date"].unique().sort().to_list()
    ids = sorted(kept["sid"].unique().to_list()) if sids is None else sorted(set(sids))
    day_of = {d: i for i, d in enumerate(dates)}
    column = {s: i for i, s in enumerate(ids)}
    close = np.full((len(dates), len(ids)), np.nan)
    at_day = np.array([day_of[d] for d in kept["date"].to_list()], dtype=np.int64)
    at_col = np.array([column[s] for s in kept["sid"].to_list()], dtype=np.int64)
    close[at_day, at_col] = kept["close"].to_numpy()
    suspect = np.zeros(close.shape, dtype=np.bool_)
    suspect[at_day, at_col] = kept["suspect"].to_numpy()
    actions = load_actions(layout)
    panel = build_panel(dates, [str(s) for s in ids], close, actions, rules=rules, suspect=suspect)
    return panel, {"price_rows": len(kept), "duplicate_source_rows": len(rows) - len(kept)}


def with_acquirers(layout: Layout, members: Sequence[int]) -> list[int]:
    """``members`` and every security one of them can turn into: the acquirer
    of a stock merger or the new id of a change of id, and theirs in turn.

    An index member that is exchanged for a security outside the index is
    still held afterwards, so the panel must carry that security's prices.
    One with no prices in the store is carried as an empty column and the
    merger into it becomes a cash-out (``market.resolve``).
    """
    rows = load_actions(layout).filter(
        pl.col("kind").is_in(["merger_stock", "ticker_change"]) & pl.col("other_sid").is_not_null()
    )
    into: dict[int, set[int]] = {}
    for sid, other in rows.select("sid", "other_sid").iter_rows():
        into.setdefault(int(sid), set()).add(int(other))
    seen = {int(s) for s in members}
    todo = list(seen)
    while todo:
        for other in into.get(todo.pop(), ()):
            if other not in seen:
                seen.add(other)
                todo.append(other)
    return sorted(seen)


def read_static_risk(path: Path, panel: MarketPanel) -> StaticRisk:
    """A stand-in risk file: an ``.npz`` with symbols, factors and the three arrays."""
    with np.load(path, allow_pickle=False) as raw:
        return StaticRisk(
            dates=panel.dates,
            symbols=tuple(str(s) for s in raw["symbols"]),
            factors=tuple(str(f) for f in raw["factors"]),
            exposures=np.asarray(raw["exposures"], dtype=np.float64),
            factor_cov=np.asarray(raw["factor_cov"], dtype=np.float64),
            specific_var=np.asarray(raw["specific_var"], dtype=np.float64),
        )


def _layout(market: MarketSpec) -> Layout:
    return Layout(Path(market.path)) if market.path else Layout()


def _risk_folder(market: MarketSpec) -> Path | None:
    options = market.options
    if "risk_folder" in options:
        return Path(options["risk_folder"])
    if "risk_model" in options:
        return model_dir(_layout(market).root, str(options["risk_model"]))
    return None


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def data_version(market: MarketSpec) -> str:
    """What names the data a ``real`` market spec reads, without reading the prices.

    The price store's current version name with the name, size and
    modification time of each of its files (hashing its bytes for every run
    would cost more than many runs); the bytes of the membership file and of
    a stand-in risk file; the file listing of a stored risk model. The
    market fingerprint in a run's manifest is of the closes and actions
    themselves.
    """
    options = market.options
    layout = _layout(market)
    h = hashlib.sha256()
    folder = current_prices_dir(layout)
    if folder is not None and folder.is_dir():
        h.update(folder.name.encode())
        for path in sorted(folder.glob("year=*.parquet")) + [actions_path(layout) or folder]:
            if path.is_file():
                stat = path.stat()
                h.update(f"{path.name}|{stat.st_size}|{stat.st_mtime_ns}\n".encode())
    for key in ("membership", "risk"):
        if key in options and Path(options[key]).is_file():
            h.update(_file_hash(Path(options[key])).encode())
    risk_folder = _risk_folder(market)
    if risk_folder is not None:
        h.update(stored_risk.listing(risk_folder).encode())
    return h.hexdigest()[:16]


def sources(market: MarketSpec) -> Sources:
    """Sources for a ``real`` market spec.

    Options:

    - ``membership``: path of an ``index_membership`` parquet file. Required.
    - risk, one of: ``risk_model`` (a stored model's name under the data
      root's ``risk`` folder), ``risk_folder`` (a stored model's folder), or
      ``risk`` (path of a stand-in ``.npz`` with one structure for all days).
      With a stored model, ``risk_lag`` (0 or 1 trading days, default 1).
    - ``rules``: a mapping of ``market.PanelRules`` fields, among them
      ``dividends_per`` (see the module note).
    - ``start``, ``end`` (ISO dates), ``source`` and ``index`` (the index
      name, when the file holds several).
    - ``store_complete``: true only when the store is known to hold every
      security that was ever a candidate for the index, the ones that died
      included. Anything else and the sources carry ``evidence_caveat``
      (:data:`SURVIVOR_BIASED`), which the run manifest repeats and the
      command prints.
    """
    options: dict[str, Any] = market.options
    risk_folder = _risk_folder(market)
    if "membership" not in options or (risk_folder is None and "risk" not in options):
        raise BacktestError(
            "a real market needs an index_membership file (the real index is not built "
            "yet) and a risk source: risk_model, risk_folder or a stand-in risk file"
        )
    layout = _layout(market)
    membership = INDEX_MEMBERSHIP.validate(pl.read_parquet(options["membership"]))
    start, end = options.get("start"), options.get("end")
    panel, counts = load_market(
        layout,
        sids=with_acquirers(layout, membership["sid"].unique().to_list()),
        start=date.fromisoformat(start) if start else None,
        end=date.fromisoformat(end) if end else None,
        source=options.get("source"),
        rules=PanelRules.from_json(options.get("rules", {})),
    )
    index = build_index(panel, membership, options.get("index"))
    risk: RiskSource
    if risk_folder is not None:
        risk = stored_risk.StoredRisk(
            risk_folder,
            panel.dates,
            tuple(sids(panel.symbols)),
            lag=int(options.get("risk_lag", 1)),
        )
    else:
        risk = read_static_risk(Path(options["risk"]), panel)
    info = panels.describe(panel, index, "real")
    info["prices"] = counts
    info["securities_outside_the_index"] = len(panel.symbols) - membership["sid"].n_unique()
    info["version"] = data_version(market)
    info["evidence_caveat"] = None if options.get("store_complete") is True else SURVIVOR_BIASED
    return Sources(panel, index, risk, info)
