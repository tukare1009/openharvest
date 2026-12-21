"""A market, its index and its risk model as files that processes can share.

Arrays are written once as ``.npy`` and opened memory-mapped and read-only, so
every worker of a study reads the same pages of the file cache instead of
holding its own copy. A store is written to a temporary folder and renamed
into place, so a reader never sees half of one.

A store is not trusted because it is there. ``meta.json`` lists the SHA-256 of
every other file and carries a hash of itself; :func:`load` checks both, then
derives the market's fingerprint again from the closes and the action table
and compares it with the one recorded. A store that fails any of this is
refused with a message that says what did not match.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ..interfaces import RiskSource
from ..schemas import CORPORATE_ACTION
from . import stored_risk
from .market import (
    BacktestError,
    MarketPanel,
    PanelRules,
    PanelStats,
    StaticRisk,
    TableIndex,
    panel_fingerprint,
    resolve,
    sids,
)
from .stored_risk import StoredRisk

ARRAYS = ("close", "total_return", "price_return", "weights", "level")
RISK_ARRAYS = ("exposures", "factor_cov", "specific_var")
META = "meta.json"


@dataclass(frozen=True)
class Sources:
    """Everything a run reads, with a description for its manifest."""

    market: MarketPanel
    index: TableIndex
    risk: RiskSource
    info: dict[str, Any]

    @property
    def inputs(self) -> dict[str, str]:
        """The fingerprint of each input. Every source must have one."""
        risk = getattr(self.risk, "fingerprint", None)
        if not risk:
            raise BacktestError(
                f"the risk source ({type(self.risk).__name__}) has no fingerprint: a run "
                "must be able to say exactly which forecasts it used"
            )
        return {
            "market": self.market.fingerprint,
            "index": self.index.fingerprint,
            "risk": str(risk),
        }


def describe(panel: MarketPanel, index: TableIndex, kind: str) -> dict[str, Any]:
    return {
        "kind": kind,
        "days": len(panel.dates),
        "first_day": panel.dates[0].isoformat(),
        "last_day": panel.dates[-1].isoformat(),
        "securities": len(panel.symbols),
        "rules": panel.rules.to_json(),
        "panel": panel.stats.as_dict(),
        # The security-days behind the counts that a reader may want to look at.
        "reports": panel.reports,
        "index": {
            "name": index.name,
            "rebuilds": len(index.rebuild_days),
            "members_dropped": index.dropped,
        },
    }


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _self_hash(meta: dict[str, Any]) -> str:
    body = {k: v for k, v in meta.items() if k != "check"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def save(folder: Path, panel: MarketPanel, index: TableIndex, risk: RiskSource) -> None:
    """Write a store. An existing one at ``folder`` is left alone.

    ``risk`` is a :class:`StaticRisk`, whose arrays are written, or a
    :class:`StoredRisk`, of which only the description is: each process opens
    the stored forecasts itself.
    """
    if (folder / META).exists():
        return
    folder.parent.mkdir(parents=True, exist_ok=True)
    temp = folder.with_name(f".{folder.name}.{uuid.uuid4().hex[:8]}.tmp")
    temp.mkdir()
    try:
        arrays: dict[str, np.ndarray] = {
            "close": panel.close,
            "total_return": panel.total_return,
            "price_return": panel.price_return,
            "weights": index.all_weights,
            "level": index.level,
        }
        if isinstance(risk, StaticRisk):
            arrays.update(
                exposures=risk.exposures, factor_cov=risk.factor_cov, specific_var=risk.specific_var
            )
            risk_meta: dict[str, Any] = {
                "kind": "static",
                "factors": list(risk.factors),
                "fingerprint": risk.fingerprint,
            }
        elif isinstance(risk, StoredRisk):
            risk_meta = risk.describe()
        else:
            raise BacktestError(f"a {type(risk).__name__} risk source cannot be written to a store")
        for name, array in arrays.items():
            np.save(temp / f"{name}.npy", np.ascontiguousarray(array, dtype=np.float64))
        panel.action_table.write_parquet(temp / "actions.parquet")
        meta: dict[str, Any] = {
            "dates": [d.isoformat() for d in panel.dates],
            "symbols": list(panel.symbols),
            "action_days": list(panel.action_days),
            "stats": panel.stats.as_dict(),
            "rules": panel.rules.to_json(),
            "groups": panel.groups,
            "market_fingerprint": panel.fingerprint,
            "index_name": index.name,
            "index_fingerprint": index.fingerprint,
            "index_dropped": index.dropped,
            "rebuild_days": sorted(index.rebuild_days),
            "risk": risk_meta,
            "reports": panel.reports,
            "suspect_days": {str(d): list(c) for d, c in sorted(panel.suspect_days.items())},
            "files": {p.name: _sha256(p) for p in sorted(temp.iterdir())},
        }
        meta["check"] = _self_hash(meta)
        (temp / META).write_text(json.dumps(meta), encoding="utf-8")
        try:
            os.replace(temp, folder)
        except OSError:
            if not (folder / META).exists():  # another process did not get there first
                raise
    finally:
        shutil.rmtree(temp, ignore_errors=True)


def _meta(folder: Path) -> dict[str, Any]:
    try:
        meta: dict[str, Any] = json.loads((folder / META).read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise BacktestError(f"{folder} is not a readable panel store: {err}") from err
    if not isinstance(meta, dict) or meta.get("check") != _self_hash(meta):
        raise BacktestError(f"{folder}: {META} does not match its own hash")
    return meta


def inputs_of(folder: Path) -> dict[str, str]:
    """The input fingerprints a store records, without opening its arrays."""
    meta = _meta(folder)
    return {
        "market": meta["market_fingerprint"],
        "index": meta["index_fingerprint"],
        "risk": str(meta["risk"]["fingerprint"]),
    }


def version(folder: Path) -> str:
    """What names the contents of a store: the hash ``meta.json`` carries of itself,
    which covers the hash of every other file."""
    return str(_meta(folder)["check"])[:16]


def load(folder: Path, *, mmap: bool = True) -> Sources:
    """Open a store, checking it. With ``mmap`` the arrays are read-only views of the files."""
    meta = _meta(folder)
    for name, digest in meta["files"].items():
        path = folder / name
        if not path.is_file():
            raise BacktestError(f"{folder}: {name} is missing")
        if _sha256(path) != digest:
            raise BacktestError(f"{folder}: {name} does not match its recorded hash")
    mode = "r" if mmap else None

    def array(name: str) -> np.ndarray:
        out: np.ndarray = np.load(folder / f"{name}.npy", mmap_mode=mode)  # type: ignore[arg-type]
        return out

    dates = tuple(date.fromisoformat(d) for d in meta["dates"])
    symbols = tuple(meta["symbols"])
    days = tuple(meta["action_days"])
    table = CORPORATE_ACTION.empty() if not days else pl.read_parquet(folder / "actions.parquet")
    rules = PanelRules.from_json(meta["rules"])
    groups = dict(meta["groups"])
    close = array("close")
    fingerprint = panel_fingerprint(dates, symbols, close, table, groups, rules)
    if fingerprint != meta["market_fingerprint"]:
        raise BacktestError(
            f"{folder}: the closes and actions give market fingerprint {fingerprint}, "
            f"the store records {meta['market_fingerprint']}"
        )
    resolved = resolve(close, symbols, dates, days, table, rules)
    panel = MarketPanel(
        dates=dates,
        symbols=symbols,
        close=close,
        total_return=array("total_return"),
        price_return=array("price_return"),
        action_table=table,
        action_days=days,
        stats=PanelStats(**meta["stats"]),
        fingerprint=fingerprint,
        groups=groups,
        rules=rules,
        steps=resolved.steps,
        no_trade=resolved.no_trade,
        reports=meta["reports"],
        suspect_days={int(d): tuple(c) for d, c in meta.get("suspect_days", {}).items()},
    )
    index = TableIndex(
        name=meta["index_name"],
        all_weights=array("weights"),
        level=array("level"),
        rebuild_days=frozenset(meta["rebuild_days"]),
        fingerprint=meta["index_fingerprint"],
        dropped=meta["index_dropped"],
    )
    raw = meta["risk"]
    risk: RiskSource
    if raw["kind"] == "static":
        risk = StaticRisk(
            dates=dates,
            symbols=symbols,
            factors=tuple(raw["factors"]),
            exposures=array("exposures"),
            factor_cov=array("factor_cov"),
            specific_var=array("specific_var"),
        )
        if risk.fingerprint != raw["fingerprint"]:
            raise BacktestError(f"{folder}: the risk arrays do not match their fingerprint")
    else:
        risk = stored_risk.from_description(raw, dates, sids(symbols))
    info = describe(panel, index, "store")
    info["version"] = str(meta["check"])[:16]
    return Sources(panel, index, risk, info)


def size_mb(folder: Path) -> float:
    return sum(p.stat().st_size for p in folder.iterdir() if p.is_file()) / 2**20
