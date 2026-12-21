"""Start, resume, collect or check a study.

    uv run python -m openharvest.study run studies/demo --preset small
    uv run python -m openharvest.study run studies/mine --spec mine.json --workers 16
    uv run python -m openharvest.study run studies/mine          # resume what is there
    uv run python -m openharvest.study status studies/mine
    uv run python -m openharvest.study collect studies/mine
    uv run python -m openharvest.study spec --preset representative > mine.json

``run`` is the one command to start and to resume: finished runs are kept,
unfinished ones continue from their checkpoints, failed ones are tried again.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from ..backtest import proc
from . import commands as m8
from .grid import PRESETS, StudySpec
from .runner import StudyError, collect, load_spec, run_study, status


def _spec(args: argparse.Namespace, folder: Path | None) -> StudySpec:
    if args.spec:
        return StudySpec.from_json(json.loads(Path(args.spec).read_text(encoding="utf-8")))
    if args.preset:
        return PRESETS[args.preset]()
    if folder is not None and (folder / "study.json").exists():
        return load_spec(folder)
    raise StudyError("give --spec or --preset to start a study")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m openharvest.study", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="start or resume")
    run.add_argument("folder")
    run.add_argument(
        "--workers", type=int, help="processes; default one per physical core; 0 for none"
    )
    run.add_argument(
        "--threads", type=int, default=1, help="threads per worker for numerical libraries"
    )
    run.add_argument("--max-attempts", type=int, default=2)
    run.add_argument("--timeout", type=float, help="seconds a run may take before it is killed")
    run.add_argument("--limit", type=int, help="start at most this many runs now")
    show = commands.add_parser("spec", help="print a study spec")
    for p in (run, show):
        p.add_argument("--spec", help="a study spec as JSON")
        p.add_argument("--preset", choices=sorted(PRESETS))
    st = commands.add_parser("status")
    st.add_argument("folder")
    st.add_argument(
        "--no-check",
        action="store_true",
        help="do not hash the files of finished runs (fast; may miss a damaged run)",
    )
    st.add_argument("--json", action="store_true")
    co = commands.add_parser("collect", help="rebuild tables/ from the finished runs")
    co.add_argument("folder")
    co.add_argument(
        "--allow-partial",
        action="store_true",
        help="collect the finished runs even if others are missing, failed or damaged",
    )
    m8.add_commands(commands)
    args = parser.parse_args(argv)

    try:
        if m8.handles(args.command):
            return m8.main(args)
        if args.command == "spec":
            print(json.dumps(_spec(args, None).to_json(), indent=1))
            return 0
        folder = Path(args.folder)
        if args.command == "status":
            report = status(folder, check=not args.no_check)
            if args.json:
                print(json.dumps(report, indent=1))
            else:
                print(f"{report['study']} ({report['study_id']}): {report['total']} runs")
                print("  " + ", ".join(f"{k} {v}" for k, v in report["counts"].items()))
                for failure in report["failed"]:
                    print(f"  failed {failure['run_id']}: {failure['error']}")
                for bad in report["unusable"]:
                    print(f"  {bad['state']} {bad['run_id']}: {bad['why']}")
            return 0
        if args.command == "collect":
            print(json.dumps(collect(folder, allow_partial=args.allow_partial)))
            return 0
        manifest = run_study(
            _spec(args, folder),
            folder,
            workers=args.workers,
            threads=args.threads,
            max_attempts=args.max_attempts,
            run_timeout=args.timeout,
            limit=args.limit,
        )
    except StudyError as err:
        print(str(err), file=sys.stderr)
        return 2
    return 0 if manifest["complete"] or args.limit is not None else 1


def cli() -> int:
    """``main``; with ``--workers 0`` the runs happen here, so restart once under the cap."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--threads", type=int, default=1)
    known, _ = parser.parse_known_args()
    in_process = known.workers == 0 and "run" in sys.argv[1:2]
    if not in_process or proc.capped(known.threads) or os.environ.get("OPENHARVEST_THREADS_SET"):
        return main()
    env = {**os.environ, **proc.thread_env(known.threads), "OPENHARVEST_THREADS_SET": "1"}
    return subprocess.call([sys.executable, "-m", "openharvest.study", *sys.argv[1:]], env=env)


if __name__ == "__main__":
    raise SystemExit(cli())
