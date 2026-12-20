"""Build the derived tables from the raw files. Every step can be re-run.

    uv run python -m openharvest.data.build filings       # from submissions.zip
    uv run python -m openharvest.data.build master        # security, ticker_history
    uv run python -m openharvest.data.build fundamentals  # fundamental_pit
    uv run python -m openharvest.data.build prices        # price_daily, corporate_action
    uv run python -m openharvest.data.build shares        # share_count (after prices: needs splits)
    uv run python -m openharvest.data.build all

Each step writes through a temporary file and a rename, validates what it
wrote against its contract, and appends a line to ``data/reports/runs.jsonl``
with timing, peak memory and row counts.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import polars as pl

from ..schemas import SECURITY, TICKER_HISTORY
from . import filings as filings_mod
from . import master as master_mod
from . import sec
from .lock import LockHeld, exclusive
from .paths import REPO_ROOT, Layout
from .store import read_json, write_json, write_parquet, write_table


def peak_rss_mb() -> float | None:
    """Peak resident memory of this process in MB, where the platform tells us."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(Counters),
            wintypes.DWORD,
        ]
        if not psapi.GetProcessMemoryInfo(
            kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            return None
        return float(counters.PeakWorkingSetSize) / 1e6
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e6 if sys.platform == "darwin" else peak / 1e3


def code_version() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def record_run(layout: Layout, step: str, started: float, detail: dict[str, object]) -> None:
    layout.reports.mkdir(parents=True, exist_ok=True)
    line = {
        "step": step,
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "seconds": round(time.perf_counter() - started, 2),
        "peak_rss_mb": peak_rss_mb(),
        "code": code_version(),
        **detail,
    }
    with open(layout.reports / "runs.jsonl", "a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(line) + "\n")
    print(json.dumps(line), flush=True)


def latest_snapshot(layout: Layout, source: str) -> Path | None:
    found = sorted((layout.collected / source).glob("*/*"))
    return found[-1] if found else None


def step_filings(layout: Layout) -> dict[str, object]:
    wanted = set(sec.archive_ciks(layout.sec_bulk / "companyfacts.zip"))
    for path in sorted((layout.collected / "sec_tickers").glob("*/*.json")):
        wanted |= {row[0] for row in master_mod.read_sec_map(path).rows}
    companies, filings = filings_mod.extract(layout.sec_bulk / "submissions.zip", wanted)
    write_parquet(layout.sec_cache / "companies.parquet", companies)
    write_parquet(layout.sec_cache / "filings.parquet", filings)
    subs = sorted((layout.sec_cache / "fsds").glob("*_sub.txt"))
    fsds = (
        pl.concat(
            [
                filings_mod.parse_fsds_sub(p.read_text(encoding="utf-8", errors="replace"))
                for p in subs
            ]
        )
        if subs
        else None
    )
    prefixes = filings_mod.instance_prefixes(filings, fsds)
    write_parquet(layout.sec_cache / "prefixes.parquet", prefixes)
    placeholder = filings.filter(filings_mod.placeholder_time(pl.col("accepted"))).height
    return {
        "companies": companies.height,
        "filings": filings.height,
        "fsds_quarters": len(subs),
        "prefix_rows": prefixes.height,
        "filings_with_placeholder_time": placeholder,
    }


def load_vendor_names(layout: Layout) -> dict[str, str]:
    path = layout.tiingo / "meta_names.json"
    if not path.exists():
        return {}
    raw = read_json(path)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected an object")
    return {str(k): str(v) for k, v in raw.items()}


def all_listings(layout: Layout) -> dict[str, master_mod.Listing]:
    """Each ticker's latest row across every stored day of the exchange
    directories, so a ticker that has left them keeps its description."""
    days: dict[str, dict[str, Path]] = {}
    for source in ("nasdaq_listed", "other_listed"):
        for path in (layout.collected / source).glob("*/*"):
            days.setdefault(path.name[:10], {})[source] = path
    out: dict[str, master_mod.Listing] = {}
    for day in sorted(days):
        nasdaq, other = days[day].get("nasdaq_listed"), days[day].get("other_listed")
        out.update(
            master_mod.read_listings(
                nasdaq.read_text(encoding="utf-8") if nasdaq else None,
                other.read_text(encoding="utf-8") if other else None,
            )
        )
    return out


def master_inputs(layout: Layout) -> master_mod.MasterInputs:
    vendor = latest_snapshot(layout, "tiingo_tickers")
    if vendor is None:
        raise FileNotFoundError("no vendor ticker list in data/collected/tiingo_tickers")
    return master_mod.MasterInputs(
        companies=pl.read_parquet(layout.sec_cache / "companies.parquet"),
        filings=pl.read_parquet(layout.sec_cache / "filings.parquet"),
        prefixes=pl.read_parquet(layout.sec_cache / "prefixes.parquet"),
        sec_maps=[
            master_mod.read_sec_map(p)
            for p in sorted((layout.collected / "sec_tickers").glob("*/*.json"))
        ],
        listings=all_listings(layout),
        vendor=master_mod.read_vendor_list(vendor),
        vendor_names=load_vendor_names(layout),
        cancelled=load_cancelled(layout),
        continued=load_continued(layout),
    )


def load_cancelled(layout: Layout) -> list[tuple[int, str, date, int | None]]:
    """``master/cancelled_shares.json``: vendor rows that hold two securities.
    ``cik``, ``symbol``, ``last_day`` and the filing that says the shares were
    cancelled; or, with ``earlier_sid``, that the symbol passed that day from
    that security to the company. Kept with the registry."""
    path = layout.master / "cancelled_shares.json"
    if not path.exists():
        return []
    entries: list[dict[str, Any]] = list(read_json(path))  # type: ignore[call-overload]
    return [
        (
            int(e["cik"]),
            str(e["symbol"]),
            date.fromisoformat(e["last_day"]),
            int(e["earlier_sid"]) if e.get("earlier_sid") else None,
        )
        for e in entries
    ]


def load_continued(
    layout: Layout,
) -> list[tuple[int, date | None, str, list[tuple[str, date, date]]]]:
    """``master/continued_listings.json``: securities that traded on after the
    last price row the vendor can serve, with the day they really ended, why,
    the tickers they used meanwhile and the filings that say so."""
    path = layout.master / "continued_listings.json"
    if not path.exists():
        return []
    entries: list[dict[str, Any]] = list(read_json(path))  # type: ignore[call-overload]
    day = date.fromisoformat
    return [
        (
            int(e["sid"]),
            day(e["delisted"]) if e.get("delisted") else None,
            str(e.get("delist_reason") or "other"),
            [(str(t), day(a), day(b)) for t, a, b in e.get("tickers", [])],
        )
        for e in entries
    ]


class RegistryMissing(RuntimeError):
    """Tables exist but the id registry that made them does not."""


def step_master(layout: Layout, *, new_registry: bool = False) -> dict[str, object]:
    registry_path = layout.master / "sid_registry.json"
    links_path = layout.master / "company_links.json"
    if (
        not registry_path.exists()
        and (layout.master / "security.parquet").exists()
        and not new_registry
    ):
        # Ids are promises to everything built on them. Without the registry a
        # rebuild may number securities differently and nobody would notice.
        raise RegistryMissing(
            f"{registry_path} is missing but security.parquet exists. Restore the "
            "registry from a backup, or pass --new-registry to renumber on purpose."
        )
    registry = master_mod.Registry.load(registry_path)
    links = master_mod.CompanyLinks.load(links_path)
    before = len(registry)
    built = master_mod.build(master_inputs(layout), registry, links)
    # The registry and links are saved first: ids handed out must survive a
    # crash that loses the tables, never the other way round.
    layout.master.mkdir(parents=True, exist_ok=True)
    registry.save(registry_path)
    links.save(links_path)
    write_table(layout.master / "security.parquet", SECURITY, built.security)
    write_table(layout.master / "ticker_history.parquet", TICKER_HISTORY, built.ticker_history)
    write_parquet(layout.master / "ticker_map.parquet", built.ticker_map)
    write_parquet(layout.master / "successor_candidates.parquet", built.successor_candidates)
    write_json(layout.master / "stats.json", built.stats)
    return {
        "securities": built.security.height,
        "ticker_intervals": built.ticker_history.height,
        "new_ids": len(registry) - before,
        "successor_candidates": built.successor_candidates.height,
        **built.stats,
    }


def step_fundamentals(layout: Layout) -> dict[str, object]:
    from . import fundamentals

    return fundamentals.build(layout)


def step_prices(layout: Layout) -> dict[str, object]:
    from . import backfill

    return backfill.compact(layout)


def step_shares(layout: Layout) -> dict[str, object]:
    from . import shares

    return shares.build(layout)


STEPS: dict[str, Callable[[Layout], dict[str, object]]] = {
    "filings": step_filings,
    "master": step_master,
    "fundamentals": step_fundamentals,
    "prices": step_prices,
    "shares": step_shares,
}


def pipeline_lock(layout: Layout) -> Path:
    """The one lock shared by every job that rewrites the master or the prices."""
    return layout.root / "locks" / "pipeline.lock"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build derived data tables.")
    parser.add_argument("step", choices=[*STEPS, "all"])
    parser.add_argument(
        "--new-registry",
        action="store_true",
        help="allow the master to renumber securities when the id registry is missing",
    )
    args = parser.parse_args(argv)
    layout = Layout()
    try:
        with exclusive(pipeline_lock(layout), f"build {args.step}"):
            for name in STEPS if args.step == "all" else [args.step]:
                started = time.perf_counter()
                if name == "master":
                    detail = step_master(layout, new_registry=args.new_registry)
                else:
                    detail = STEPS[name](layout)
                record_run(layout, name, started, detail)
    except LockHeld as held:
        print(f"not started: {held}", flush=True)
        return 0
    except RegistryMissing as missing:
        print(str(missing), file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
