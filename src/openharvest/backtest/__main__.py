"""Run, reproduce or check one backtest.

    uv run python -m openharvest.backtest run --out runs --strategy tax_aware
    uv run python -m openharvest.backtest run --out runs --spec my_spec.json
    uv run python -m openharvest.backtest run --out again --manifest runs/<id>/manifest.json
    uv run python -m openharvest.backtest check runs/<id>
    uv run python -m openharvest.backtest spec --strategy threshold > my_spec.json

``run`` keeps a finished run it finds in ``--out`` and resumes an unfinished
one from its checkpoint; ``--fresh`` starts over. Without ``--spec`` or
``--manifest`` the market is the synthetic one, sized by ``--stocks`` and
``--days``.

Run as a command, the process restarts itself once with one thread per
numerical library (``--threads``) unless it already has that, so a single
run is measured under the same settings as a study's workers.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import proc
from .run import execute, load_tables, read_manifest, verify
from .spec import MarketSpec, RunConfig, RunSpec, StrategySpec, TaxConfig
from .strategies import NAMES
from .synth import SynthSpec


def _spec(args: argparse.Namespace) -> RunSpec:
    if args.manifest:
        return RunSpec.from_json(read_manifest(Path(args.manifest).parent)["spec"])
    if args.spec:
        return RunSpec.from_json(json.loads(Path(args.spec).read_text(encoding="utf-8")))
    params: dict[str, Any] = json.loads(args.params) if args.params else {}
    return RunSpec(
        market=MarketSpec(synth=SynthSpec(n_index=args.stocks, n_days=args.days, seed=args.seed)),
        strategy=StrategySpec(args.strategy, params),
        tax=TaxConfig(convention=args.convention),
        run=RunConfig(
            decide=args.decide,
            cost_rate=args.cost,
            initial_cash=args.cash,
            min_trade=args.min_trade,
            fill_lag=args.fill_lag,
            refuse_flagged=args.refuse_flagged,
        ),
    )


def _report(manifest: dict[str, Any]) -> None:
    s = manifest["summary"]
    if manifest.get("evidence_caveat"):
        print(f"NOT A RESULT. {manifest['evidence_caveat']}.")
    print(f"run {manifest['run_id']}: {s['first_day']} to {s['last_day']}, {s['days']} days")
    print(
        f"  value ${s['value']:,.0f}; less tax owed on what is realized "
        f"${s['value_after_tax_due']:,.0f}; if everything were sold ${s['liquidation_value']:,.0f}"
    )
    print(
        f"  growth {s['growth'] - 1:+.2%} against the index {s['index_growth'] - 1:+.2%}; "
        f"realized tracking error {s['tracking_error_realized']:.2%}, "
        f"forecast {s['forecast_te_rms']:.2%} (root mean square over decisions)"
    )
    print(
        f"  losses recognized ${s['losses_recognized']:,.0f}, gains ${s['gains_recognized']:,.0f}, "
        f"disallowed ${s['disallowed']:,.0f}; tax settled ${s['taxes_paid']:,.0f}, "
        f"owed ${s['tax_due']:,.0f}"
    )
    if manifest["spec"]["tax"]["convention"] == "unlimited":
        print(
            "  Tax convention: unlimited outside gains assumed. An upper bound, not the headline."
        )
    elif s.get("carry_left"):
        print(f"  loss carried forward and given no value above: ${s['carry_left']:,.0f}")
    for name in ("redone", "checkpoint_not_used"):
        if manifest.get(name):
            print(f"  {name.replace('_', ' ')}: {manifest[name]}")
    if manifest.get("flagged"):
        print(f"  flagged distributions met: {len(manifest['flagged'])} (listed in the manifest)")
    print(f"  statuses {manifest['statuses']}")
    unusual = {k: v for k, v in manifest["counters"].items() if v}
    print(f"  counters {unusual}")
    print(f"  {manifest['seconds']['total']:.1f} s, peak memory {manifest['peak_rss_mb']:.0f} MB")
    if manifest["spec"]["market"]["kind"] == "synthetic":
        print("  Synthetic prices: these numbers show the mechanics only.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m openharvest.backtest", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "spec"):
        p = commands.add_parser(name)
        p.add_argument("--spec", help="a run spec as JSON")
        p.add_argument("--manifest", help="the manifest of a finished run, to run it again")
        p.add_argument("--strategy", choices=NAMES, default="tax_aware")
        p.add_argument("--params", help="strategy parameters as JSON")
        p.add_argument("--stocks", type=int, default=100, help="index size (synthetic market)")
        p.add_argument("--days", type=int, default=756, help="trading days (synthetic market)")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--decide", default="weekly")
        p.add_argument("--cost", default="0", help="trading cost as a fraction of value traded")
        p.add_argument("--cash", default="1000000", help="initial cash, USD")
        p.add_argument("--convention", choices=("netted", "unlimited"), default="netted")
        p.add_argument("--min-trade", type=float, default=100.0, help="smallest purchase, USD")
        p.add_argument("--fill-lag", type=int, default=0, choices=(0, 1))
        p.add_argument("--refuse-flagged", action="store_true")
        if name == "run":
            p.add_argument("--out", required=True, help="folder that holds runs")
            p.add_argument("--fresh", action="store_true", help="ignore earlier work on this run")
    check = commands.add_parser("check")
    check.add_argument("folder")
    args = parser.parse_args(argv)

    if args.command == "check":
        folder = Path(args.folder)
        reason = verify(folder)
        if reason:
            print(f"{folder} is not a finished run: {reason}", file=sys.stderr)
            return 1
        tables = load_tables(folder)
        print(f"{folder}: finished; " + ", ".join(f"{n} {len(t)}" for n, t in tables.items()))
        _report(read_manifest(folder))
        return 0
    if args.decide.isdigit():
        args.decide = int(args.decide)
    spec = _spec(args)
    if args.command == "spec":
        print(json.dumps(spec.to_json(), indent=1))
        return 0
    outcome = execute(spec, Path(args.out), fresh=args.fresh)
    print(f"{outcome.state}: {outcome.folder}")
    _report(outcome.manifest)
    return 0


def cli() -> int:
    """``main`` under an explicit thread cap: restart once with it if this process lacks it."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--threads", type=int, default=1)
    known, rest = parser.parse_known_args()
    if proc.capped(known.threads) or os.environ.get("OPENHARVEST_THREADS_SET"):
        return main(rest)
    env = {**os.environ, **proc.thread_env(known.threads), "OPENHARVEST_THREADS_SET": "1"}
    return subprocess.call([sys.executable, "-m", "openharvest.backtest", *sys.argv[1:]], env=env)


if __name__ == "__main__":
    raise SystemExit(cli())
