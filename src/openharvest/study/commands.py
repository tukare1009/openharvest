"""The M8 commands of ``python -m openharvest.study``.

    python -m openharvest.study build --preset quick --folder data/study/quick
    python -m openharvest.study build --preset full  --folder data/study/full --workers 6
    python -m openharvest.study tax-alpha --preset full --folder data/study/full
    python -m openharvest.study doc --preset full --folder data/study/full [--check]
    python -m openharvest.study site --preset full --folder data/study/full --out web/.study
    python -m openharvest.study verify --preset full --folder data/study/full

``build`` runs (or resumes) every run of the preset, then every figure, then
writes the site data. The same command on a finished folder only rebuilds the
figures. One figure: its own command (``calibration``, ``tax-alpha``,
``decay``, ``name-cap``, ``onboarding``, ``risk-accuracy``, ``sensitivity``),
which reads finished runs only and writes ``results/<name>/`` with a manifest
listing every run id it used. ``verify`` builds every figure again from the
runs, in memory, and compares it with ``results/``; ``doc --check`` compares
the write-up with ``results/`` only.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

from . import custom, design, report, results
from .catalog import Incomplete
from .runner import StudyError, run_study

FIGURES = tuple(results.BUILDERS)
EXTRA = ("build", "custom", "doc", "site", "verify")


def handles(command: str) -> bool:
    return command in FIGURES or command in EXTRA


def add_commands(commands: Any) -> None:
    for name in (*FIGURES, *EXTRA):
        p = commands.add_parser(name, help=_help(name))
        p.add_argument("--preset", choices=sorted(design.PRESETS), default="full")
        p.add_argument("--folder", help="the study folder; default data/study/<preset>")
        p.add_argument("--workers", type=int, default=6)
        p.add_argument(
            "--allow-partial",
            action="store_true",
            help="build from the finished runs even if some are missing",
        )
        if name in ("doc",):
            p.add_argument("--doc", default="docs/study.md")
            p.add_argument("--check", action="store_true", help="fail if the document has drifted")
        if name in ("site", "build"):
            p.add_argument("--out", help="where the site data goes (default web/.study)")
        if name == "build":
            p.add_argument(
                "--no-runs", action="store_true", help="build figures from what is there"
            )


def _help(name: str) -> str:
    return {
        "build": "run or resume every run of a preset, then every figure and the site data",
        "custom": "run or resume the custom runs (results 4 and 5b)",
        "doc": "write the generated parts of docs/study.md (or --check them)",
        "verify": "rebuild every figure from the runs and compare it with results/",
        "site": "write the study site's data from the figures",
    }.get(name, f"build the {name} figure and table from finished runs")


def _folder(args: argparse.Namespace) -> Path:
    return Path(args.folder or f"data/study/{args.preset}")


def main(args: argparse.Namespace) -> int:
    preset = design.PRESETS[args.preset]
    folder = _folder(args)
    command = " ".join(["python -m openharvest.study", *sys.argv[1:]])
    try:
        if args.command in FIGURES:
            m = results.build(
                args.command,
                folder,
                preset,
                allow_partial=args.allow_partial,
                workers=args.workers,
                command=command,
            )
            print(f"{m['name']}: {m['run_count']} runs -> {folder / 'results' / m['name']}")
            return 0
        if args.command == "custom":
            m = custom.run_custom(
                design.custom_runs(preset), folder / "custom", workers=args.workers
            )
            print(f"custom runs: {m['finished']} of {m['runs']} finished in {m['seconds']} s")
            return 0 if not m["failed"] else 1
        if args.command == "doc":
            drift = report.render_doc(folder, preset, Path(args.doc), check=args.check)
            if args.check and drift:
                print(
                    "docs/study.md differs from the outputs:\n  " + "\n  ".join(drift),
                    file=sys.stderr,
                )
                return 1
            return 0
        if args.command == "verify":
            wrong = results.verify_results(folder, preset, workers=args.workers)
            if wrong:
                print(
                    "results/ is not what the runs give:\n  " + "\n  ".join(wrong), file=sys.stderr
                )
                return 1
            print(f"{len(FIGURES)} figures rebuilt from the runs match {folder / 'results'}")
            return 0
        if args.command == "site":
            out = report.export_site(folder, preset, Path(args.out or "web/.study"))
            print(f"site data -> {out}")
            return 0
        return _build(args, preset, folder, command)
    except (StudyError, Incomplete, results.Mismatch) as err:
        print(str(err), file=sys.stderr)
        return 2


def _build(args: argparse.Namespace, preset: design.Preset, folder: Path, command: str) -> int:
    clock = time.perf_counter()
    if not args.no_runs:
        m = run_study(design.runner_spec(preset), folder, workers=args.workers)
        if not m["complete"]:
            print(
                "the study runner left runs unfinished; run the same command again", file=sys.stderr
            )
            return 1
        c = custom.run_custom(design.custom_runs(preset), folder / "custom", workers=args.workers)
        if c["failed"]:
            print(f"{len(c['failed'])} custom runs failed: {c['failed'][:3]}", file=sys.stderr)
            return 1
    for name in FIGURES:
        started = time.perf_counter()
        results.build(
            name,
            folder,
            preset,
            allow_partial=args.allow_partial,
            workers=args.workers,
            command=f"python -m openharvest.study {name} --preset {preset.name} --folder {folder}",
        )
        print(f"{name}: {time.perf_counter() - started:.1f} s")
    out = report.export_site(folder, preset, Path(args.out or "web/.study"))
    print(f"site data -> {out}; total {time.perf_counter() - clock:.0f} s")
    return 0
