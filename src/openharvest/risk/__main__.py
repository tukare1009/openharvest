"""Commands of the risk stream.

    uv run python -m openharvest.risk fit [--start 2009-01-02] [--end DATE]
    uv run python -m openharvest.risk update [--end DATE] [--refit-on-mismatch]
    uv run python -m openharvest.risk baselines [--every week]
    uv run python -m openharvest.risk validate [--quick] [--no-real] [--docs]
    uv run python -m openharvest.risk bench [--stocks 3000 --days 3780]

Every command takes ``--polars-threads N`` (default 4) before the command name.

``fit`` and ``update`` read the tables under the data root and write only
under ``<data root>/risk/``. They take no lock: they do not touch anything the
data pipeline writes, and they read prices through the ``CURRENT`` pointer.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

from . import configure_threads


def _threads_from(argv: list[str]) -> int:
    for i, arg in enumerate(argv):
        if arg == "--polars-threads" and i + 1 < len(argv):
            return int(argv[i + 1])
        if arg.startswith("--polars-threads="):
            return int(arg.split("=", 1)[1])
    return 4


# The table library keeps a buffer per worker thread. Writing a full history
# of tables with one thread per core (16 here) held 0.55 GB more than with
# four, for no gain in time (measured; see docs/agent/risk.md). The setting is
# read once, when the library is first imported, so it is made here, before
# anything below imports it.
THREADS = _threads_from(sys.argv[1:])
configure_threads(THREADS)

from ..data.paths import Layout  # noqa: E402
from . import pipeline, validate  # noqa: E402
from ._mem import peak_rss_mb  # noqa: E402
from .simulate import SimSpec, simulate  # noqa: E402
from .store import RiskStore  # noqa: E402


def bench(n_stocks: int, n_days: int) -> dict[str, float]:
    """Time the fundamental model at a given size, in a scratch folder.

    The panel has 12 sectors and 11 styles, like the real model. Memory is the
    process peak, which includes generating the panel.
    """
    spec = SimSpec(
        n_stocks=n_stocks,
        n_days=n_days,
        n_sectors=12,
        entry_frac=0.2,
        exit_frac=0.2,
        missing_raw=0.1,
        extra_raw=5,
        keep_truth=False,
    )
    panel = simulate(spec).panel
    gc.collect()
    out: dict[str, float] = {
        "panel_mb": sum(a.nbytes for a in (panel.ret, panel.cap, *panel.raw.values())) / 2**20,
        "polars_threads": float(pipeline.polars_threads_in_use(None)),
        "held_before_fit_mb": peak_rss_mb(current=True),
        "peak_before_fit_mb": peak_rss_mb(),
    }
    folder = Path(tempfile.mkdtemp(prefix="openharvest-risk-bench-"))
    try:
        began = time.perf_counter()
        pipeline.fit_to_store(panel.rows(0, n_days - 1), folder, tables=False)
        out["fit_no_tables_s"] = time.perf_counter() - began
        out["fit_no_tables_peak_mb"] = peak_rss_mb()
        began = time.perf_counter()
        summary = pipeline.fit_to_store(panel.rows(0, n_days - 1), folder)
        out["fit_with_tables_s"] = time.perf_counter() - began
        rows = summary["rows_written"]
        assert isinstance(rows, dict)
        out["table_rows"] = float(sum(rows.values()))
        began = time.perf_counter()
        pipeline.update_store(panel.rows(n_days - 300, n_days), folder)
        out["update_one_day_s"] = time.perf_counter() - began
        store = RiskStore(folder)
        days = store.dates()[-1300::5]
        last = store.load(days[-1])
        some = [int(s) for s in last.symbols[:500]]
        began = time.perf_counter()
        for day in days:
            store.load(day)
        out["load_all_ms"] = 1000 * (time.perf_counter() - began) / len(days)
        began = time.perf_counter()
        loaded = 0
        for day in days[-52:]:
            try:
                store.load(day, some)
                loaded += 1
            except LookupError:
                pass  # a stock of the last day was not listed a year earlier
        out["load_500_ms"] = 1000 * (time.perf_counter() - began) / max(loaded, 1)
        out["disk_mb"] = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) / 2**20
        out["peak_mb"] = peak_rss_mb()
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="openharvest.risk", description=__doc__.splitlines()[0])
    parser.add_argument(
        "--polars-threads",
        type=int,
        default=4,
        help="size of the table library's thread pool (memory rises with it)",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_fit = sub.add_parser("fit", help="full fit of the fundamental model on the stored tables")
    p_fit.add_argument("--start", type=date.fromisoformat, default=validate.REAL_START)
    p_fit.add_argument("--end", type=date.fromisoformat, default=None)
    p_up = sub.add_parser("update", help="add the days after the last fitted day")
    p_up.add_argument("--end", type=date.fromisoformat, default=None)
    p_up.add_argument(
        "--refit-on-mismatch",
        action="store_true",
        help="when the saved state cannot be continued, do a full fit into a new folder and "
        "swap it in instead of stopping",
    )
    p_up.add_argument(
        "--start",
        type=date.fromisoformat,
        default=validate.REAL_START,
        help="first day of a refit when the model's own record of it cannot be read",
    )
    p_base = sub.add_parser("baselines", help="store the two baselines on a schedule")
    p_base.add_argument("--start", type=date.fromisoformat, default=validate.REAL_START)
    p_base.add_argument(
        "--every", default="week", help="'week', 'month', or a number of trading days"
    )
    p_val = sub.add_parser("validate", help="run the validation harness and write its report")
    p_val.add_argument("--quick", action="store_true", help="small sizes; about a minute")
    p_val.add_argument("--no-real", action="store_true", help="skip the stored real tables")
    p_val.add_argument("--docs", action="store_true", help="also update docs/risk-model.md")
    p_bench = sub.add_parser("bench", help="time fit, update and load on a synthetic panel")
    p_bench.add_argument("--stocks", type=int, default=3000)
    p_bench.add_argument("--days", type=int, default=3780)
    args = parser.parse_args(argv)

    if args.command == "bench":
        for key, value in bench(args.stocks, args.days).items():
            print(f"{key:<24}{value:>14,.2f}")
        return 0
    layout = Layout()
    if args.command == "fit":
        out = pipeline.real_fit(
            layout, start=args.start, end=args.end, polars_threads=args.polars_threads
        )
        out.pop("coverage_by_year", None)
        print(json.dumps(out, indent=1, default=str))
        return 0
    if args.command == "update":
        out = pipeline.real_update(
            layout,
            end=args.end,
            refit_on_mismatch=args.refit_on_mismatch,
            start=args.start,
            polars_threads=args.polars_threads,
        )
        out.pop("coverage_by_year", None)
        print(json.dumps(out, indent=1, default=str))
        return 0
    if args.command == "baselines":
        every = int(args.every) if args.every.isdigit() else args.every
        out = pipeline.real_baselines(layout, start=args.start, every=every)
        print(json.dumps(out, indent=1, default=str))
        return 0
    report = validate.run(quick=args.quick, layout=layout, real=not args.no_real)
    for path in validate.write_report(report, layout, docs=args.docs):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
