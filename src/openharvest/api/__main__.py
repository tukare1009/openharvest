"""Serve the API, and the built workbench beside it, on this machine only.

    uv run python -m openharvest.api --runs runs
    uv run python -m openharvest.api --runs runs --web web/dist --port 8321
    uv run python -m openharvest.api --export-openapi web/openapi.json

The server binds to 127.0.0.1 and there is no option to bind elsewhere: it
has no authentication and is for the person at the keyboard.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

from .app import create_app
from .state import private_folder, user_cache_root

HOST = "127.0.0.1"


def default_cache(runs: Path) -> Path | None:
    """Where built accounts are kept between starts: this user's own cache folder.

    Never a shared temporary folder, where anyone on the machine could leave
    a file for the server to find. None (keep accounts in memory only) if a
    folder closed to other users cannot be had.
    """
    name = hashlib.sha256(str(runs.resolve()).encode()).hexdigest()[:12]
    return private_folder(user_cache_root() / name)


def export_openapi(path: Path) -> None:
    """Write the OpenAPI schema, formatted so that a diff of it is readable."""
    with tempfile.TemporaryDirectory() as empty:
        schema = create_app(Path(empty)).openapi()
    text = json.dumps(schema, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m openharvest.api", description=__doc__)
    parser.add_argument("--runs", help="folder of runs, a study folder, or a folder of studies")
    parser.add_argument("--port", type=int, default=8321)
    parser.add_argument("--web", help="a built workbench to serve at / (web/dist)")
    parser.add_argument(
        "--cache", help="folder for built accounts (default: your own cache folder)"
    )
    parser.add_argument("--no-cache", action="store_true", help="keep replayed accounts in memory")
    parser.add_argument(
        "--warm", action="store_true", help="replay every finished run's last day before serving"
    )
    parser.add_argument("--export-openapi", metavar="FILE", help="write the schema and exit")
    args = parser.parse_args(argv)

    if args.export_openapi:
        export_openapi(Path(args.export_openapi))
        return 0
    if not args.runs:
        parser.error("--runs is required")
    runs = Path(args.runs)
    if not runs.is_dir():
        print(
            f"{runs} is not a folder. Make runs with: python -m openharvest.backtest run "
            f"--out {runs}  (or python -m openharvest.api.fixtures --out {runs})",
            file=sys.stderr,
        )
        return 2
    if args.no_cache:
        cache = None
    elif args.cache:
        cache = private_folder(Path(args.cache))
        if cache is None:
            print(f"{args.cache} cannot be used as a private folder.", file=sys.stderr)
            return 2
    else:
        cache = default_cache(runs)
        if cache is None:
            print("No private cache folder: accounts are kept in memory only.", flush=True)
    app = create_app(runs, cache=cache, web=Path(args.web) if args.web else None)
    store = app.state.store
    entries = store.entries()
    print(f"{len(entries)} runs under {runs.resolve()}", flush=True)
    if args.warm:
        for entry in entries:
            if entry.status == "done":
                account = store.account(entry.run_id)
                print(
                    f"  {entry.run_id}: {account.how} in {account.seconds:.1f} s, "
                    f"{account.book.n_lots} lots",
                    flush=True,
                )
    import uvicorn

    print(f"http://{HOST}:{args.port}/" + ("" if args.web else "api/docs"), flush=True)
    uvicorn.run(app, host=HOST, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
