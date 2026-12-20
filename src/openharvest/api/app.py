"""The HTTP application: read endpoints over finished runs, compute endpoints on a run's book.

Every response carries an ``ETag`` made from the run's content hash and the
request, and a request that names it in ``If-None-Match`` gets ``304`` with no
body and no work done. Bodies are kept, serialized, in a bounded cache keyed
by that tag, so a repeat of a read costs a dictionary lookup.
"""

from __future__ import annotations

import hashlib
import json
import logging
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from datetime import date
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import orjson
import polars as pl
from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import Response
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.gzip import GZipMiddleware
from starlette.routing import Match
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import compute, models
from .downsample import keep
from .errors import ApiError, bad_request, not_found
from .store import Entry, Store

log = logging.getLogger("openharvest.api")
__version__ = version("openharvest")

# Part of every ETag: raise it when the shape of a payload changes.
PAYLOAD_VERSION = "1"
LOCAL_HOSTS = ("127.0.0.1", "localhost", "[::1]")
# Daily columns a series request may name, besides the derived ones.
DAILY_COLUMNS = (
    "value",
    "cash",
    "flow",
    "tax_paid",
    "tax_due",
    "dividends",
    "cost",
    "traded",
    "ret",
    "index_ret",
    "index_level",
    "forecast_te",
    "predicted_te",
    "names",
    "lots",
)
DERIVED_COLUMNS = ("growth", "relative")
MAX_PX = 4000
MAX_ROWS = 200_000
BODY_CACHE_BYTES = 96 * 1024 * 1024

ERRORS: dict[int | str, dict[str, Any]] = {
    400: {"model": models.ErrorResponse},
    404: {"model": models.ErrorResponse},
    409: {"model": models.ErrorResponse},
}


def _dumps(payload: Any) -> bytes:
    def fallback(o: Any) -> Any:
        if isinstance(o, np.ndarray):
            return np.ascontiguousarray(o).tolist()
        if isinstance(o, np.generic):
            return o.item()
        raise TypeError(type(o).__name__)

    return orjson.dumps(payload, default=fallback, option=orjson.OPT_SERIALIZE_NUMPY)


def _error(status: int, code: str, message: str, action: str) -> Response:
    body = {"error": {"code": code, "message": message, "action": action}}
    return Response(_dumps(body), status_code=status, media_type="application/json")


def _row(entry: Entry) -> dict[str, Any]:
    """The run as a row of the list. A run whose manifest cannot be read is listed as corrupt."""
    try:
        return _read_row(entry)
    except Exception as err:  # one damaged run must not take the list down
        out: dict[str, Any] = dict.fromkeys(models.RunRow.model_fields)
        out.update(
            run_id=entry.run_id,
            status="corrupt",
            study=entry.study,
            note=f"manifest.json cannot be used ({type(err).__name__}: {err}).",
        )
        return out


def _read_row(entry: Entry) -> dict[str, Any]:
    out: dict[str, Any] = dict.fromkeys(models.RunRow.model_fields)
    out.update(run_id=entry.run_id, status=entry.status, study=entry.study, note=entry.note)
    if entry.failure is not None:
        out["failed_at"] = entry.failure.get("at")
    m = entry.manifest
    if m is None:
        return out
    spec, s = m["spec"], m["summary"]
    synth = spec["market"].get("synth", {})
    statuses = m.get("statuses", {})
    counters = m.get("counters", {})
    unusual = sum(v for k, v in counters.items() if k not in ("actions_applied", "decisions"))
    out.update(
        strategy=spec["strategy"]["name"],
        strategy_params=spec["strategy"].get("params", {}),
        market=spec["market"]["kind"],
        seed=m.get("seed"),
        stocks=synth.get("n_index"),
        convention=spec["tax"]["convention"],
        decide=str(spec["run"]["decide"]),
        cost_rate=float(Fraction(spec["run"]["cost_rate"])),
        first_day=s["first_day"],
        last_day=s["last_day"],
        days=s["days"],
        started=m.get("started"),
        finished=m.get("finished"),
        seconds=m.get("seconds", {}).get("total"),
        git_sha=str(m.get("code", {}).get("git_sha", ""))[:12] or None,
        dirty=m.get("code", {}).get("dirty"),
        value=s["value"],
        growth=s["growth"] - 1.0,
        index_growth=s["index_growth"] - 1.0,
        tracking_error_realized=s["tracking_error_realized"],
        losses_recognized=s["losses_recognized"],
        gains_recognized=s["gains_recognized"],
        tax_paid=s["taxes_paid"],
        open_lots=s["open_lots"],
        trades=s["trades"],
        warnings=unusual + statuses.get("relaxed", 0),
        fallbacks=statuses.get("fallback", 0) + statuses.get("hold", 0),
        statuses=statuses,
    )
    return out


def _day(value: str | None, name: str = "day") -> date | None:
    if value is None or value == "":
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise bad_request(
            f"{name} must be a date written YYYY-MM-DD; got {value!r}.", "Correct the date."
        ) from None


class _Guard:
    """Refuse requests not addressed to localhost, and time the rest.

    Plain ASGI, not ``BaseHTTPMiddleware``: that one raises "No response
    returned" into the log whenever a browser abandons a request, which a
    table being filtered while it loads does all the time.
    """

    def __init__(self, app: ASGIApp, hosts: tuple[str, ...]) -> None:
        self.app, self.hosts = app, hosts

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        # HEAD is GET without the body, on every route.
        head = scope["method"] == "HEAD"
        if head:
            scope = {**scope, "method": "GET"}
        host = dict(scope["headers"]).get(b"host", b"").decode("latin-1")
        name = host.rsplit(":", 1)[0] or host
        if name not in self.hosts and host not in self.hosts:
            refused = _error(
                403,
                "host_refused",
                "This server answers only on localhost.",
                "Open it as http://127.0.0.1:<port>/.",
            )
            await refused(scope, receive, send)
            return
        started = time.perf_counter()

        async def timed(message: Message) -> None:
            if message["type"] == "http.response.start":
                took = (time.perf_counter() - started) * 1000.0
                timing = (b"server-timing", f"app;dur={took:.2f}".encode())
                message["headers"] = [*message.get("headers", []), timing]
            elif head and message["type"] == "http.response.body":
                message = {"type": "http.response.body", "body": b"", "more_body": False}
            await send(message)

        await self.app(scope, receive, timed)


class _Static(StaticFiles):
    """The built workbench. Hashed assets never change; pages are revalidated."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        hashed = path.replace("\\", "/").startswith(("_astro/", "fonts/"))
        response.headers["Cache-Control"] = (
            "public, max-age=31536000, immutable" if hashed else "no-cache"
        )
        return response


def create_app(
    runs: Path,
    *,
    cache: Path | None = None,
    web: Path | None = None,
    hosts: tuple[str, ...] = LOCAL_HOSTS,
) -> FastAPI:
    """The application over the runs under ``runs``.

    ``cache`` is where replayed accounts are kept between starts (None: in
    memory only). ``web`` is a built workbench to serve beside the API.
    ``hosts`` are the Host names answered; anything else is refused, so a web
    page on another origin cannot reach the server by a name that resolves to
    this machine.
    """
    store = Store(runs, cache)
    app = FastAPI(
        title="openharvest",
        version=__version__,
        description="Read and compute API over backtest runs. Local use only.",
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.store = store
    bodies: OrderedDict[str, bytes] = OrderedDict()
    held = [0]
    # Requests are answered on a pool of threads: the cache is read and
    # written under one lock. A body is built outside it, so a slow build
    # holds nobody else up; two threads may build the same body, and the
    # second to finish finds it there.
    guard = threading.Lock()

    def answer(request: Request, parts: tuple[Any, ...], build: Callable[[], Any]) -> Response:
        """Serve ``build()`` under an ETag made of ``parts``; 304 if the client has it."""
        key = json.dumps([PAYLOAD_VERSION, *parts], sort_keys=True, default=str)
        tag = '"' + hashlib.sha256(key.encode()).hexdigest()[:24] + '"'
        headers = {"ETag": tag, "Cache-Control": "private, no-cache"}
        asked = request.headers.get("if-none-match", "")
        if tag in {t.strip().removeprefix("W/") for t in asked.split(",")}:
            return Response(status_code=304, headers=headers)
        with guard:
            body = bodies.get(tag)
            if body is not None:
                bodies.move_to_end(tag)
        if body is None:
            built = _dumps(build())
            with guard:
                body = bodies.get(tag)
                if body is None:
                    body = bodies[tag] = built
                    held[0] += len(body)
                    while held[0] > BODY_CACHE_BYTES and len(bodies) > 1:
                        held[0] -= len(bodies.popitem(last=False)[1])
        return Response(body, media_type="application/json", headers=headers)

    app.add_middleware(_Guard, hosts=hosts)

    @app.exception_handler(ApiError)
    async def api_error(_: Request, err: ApiError) -> Response:
        return _error(err.status, err.code, err.message, err.action)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, err: RequestValidationError) -> Response:
        first = err.errors()[0] if err.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", ()) if p != "query")
        return _error(
            400,
            "bad_request",
            f"{where or 'The request'}: {first.get('msg', 'is not valid')}.",
            "Correct the parameter. The schema is at /api/openapi.json.",
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, err: StarletteHTTPException) -> Response:
        if err.status_code == 404:
            return _error(
                404,
                "not_found",
                f"Nothing is served at {request.url.path}.",
                "The API is under /api; its schema is at /api/openapi.json.",
            )
        return _error(err.status_code, "http_error", str(err.detail), "Check the request.")

    @app.exception_handler(Exception)
    async def unexpected(request: Request, err: Exception) -> Response:
        reference = secrets.token_hex(4)
        log.error("unexpected error %s on %s", reference, request.url.path, exc_info=err)
        return _error(
            500,
            "internal",
            f"The server hit an error it did not expect (reference {reference}).",
            "The server's log has the detail under that reference. The request can be retried.",
        )

    # ------------------------------------------------------------------ reads

    @app.get("/api/health", response_model=models.Health)
    def health() -> Response:
        body = {
            "status": "ok",
            "version": __version__,
            "runs_folder": str(store.root),
            "runs": len(store.entries()),
            "accounts_in_memory": store.accounts_in_memory,
        }
        return Response(_dumps(body), media_type="application/json")

    @app.get("/api/progress", response_model=models.Progress)
    def progress() -> Response:
        """Account rebuilds under way: how many days of each have been replayed."""
        return Response(_dumps({"rebuilding": store.progress()}), media_type="application/json")

    @app.get("/api/runs", response_model=models.RunList)
    def list_runs(request: Request) -> Response:
        """Every run under the folder, finished or not, newest first."""

        def build() -> dict[str, Any]:
            rows = [_row(e) for e in store.entries()]
            rows.sort(key=lambda r: r.get("finished") or r.get("failed_at") or "", reverse=True)
            return {"runs_folder": str(store.root), "runs": rows, "studies": store.studies()}

        return answer(request, ("runs", store.version()), build)

    @app.get("/api/runs/{run_id}", response_model=models.RunDetail, responses=ERRORS)
    def run_detail(request: Request, run_id: str, check: bool = False) -> Response:
        """A run with its manifest. ``check`` hashes every file again."""
        entry = store.entry(run_id)

        def build() -> dict[str, Any]:
            files = None
            if entry.status == "done":
                listed = json.loads((entry.folder / "COMPLETE.json").read_text(encoding="utf-8"))
                files = listed.get("files")
            return {
                "run": _row(entry),
                "manifest": entry.manifest,
                "error": entry.failure.get("error") if entry.failure else None,
                "files": files,
                "verified": store.verify(run_id) if check and entry.status == "done" else None,
            }

        if check:
            return Response(_dumps(build()), media_type="application/json")
        return answer(request, ("run", entry.digest, entry.status), build)

    @app.get("/api/runs/{run_id}/manifest", responses=ERRORS)
    def manifest(request: Request, run_id: str) -> Response:
        """The run's ``manifest.json`` as the backtester wrote it."""
        entry = store.finished(run_id)
        return answer(request, ("manifest", entry.digest), lambda: entry.manifest)

    @app.get("/api/runs/{run_id}/series", response_model=models.Series, responses=ERRORS)
    def series(
        request: Request,
        run_id: str,
        columns: Annotated[str, Query(description="Comma-separated column names.")] = "value",
        px: Annotated[int, Query(ge=1, le=MAX_PX, description="Width of the chart.")] = 800,
        start: str | None = None,
        end: str | None = None,
    ) -> Response:
        """Daily columns, reduced on the server to ``px`` buckets that keep every extreme."""
        entry = store.finished(run_id)
        names = [c for c in columns.split(",") if c]
        unknown = [c for c in names if c not in DAILY_COLUMNS + DERIVED_COLUMNS]
        if unknown or not names:
            raise bad_request(
                f"Unknown series column(s): {', '.join(unknown) or '(none given)'}.",
                f"Choose from: {', '.join(DAILY_COLUMNS + DERIVED_COLUMNS)}.",
            )
        lo, hi = _day(start, "start"), _day(end, "end")

        def build() -> dict[str, Any]:
            daily = store.tables(run_id)["daily"]
            data: dict[str, np.ndarray] = {}
            for name in names:
                if name == "growth":
                    data[name] = np.cumprod(1.0 + daily["ret"].to_numpy())
                elif name == "relative":
                    growth = np.cumprod(1.0 + daily["ret"].to_numpy())
                    data[name] = growth / daily["index_level"].to_numpy() - 1.0
                else:
                    data[name] = daily[name].cast(pl.Float64).to_numpy()
            dates = daily["date"]
            mask = np.ones(len(daily), dtype=np.bool_)
            if lo is not None:
                mask &= (dates >= lo).to_numpy()
            if hi is not None:
                mask &= (dates <= hi).to_numpy()
            rows = np.flatnonzero(mask)
            if not len(rows):
                raise bad_request(
                    f"No day of the run falls between {start} and {end}.",
                    f"The run covers {dates[0]} to {dates[-1]}.",
                )
            cut = {k: v[rows] for k, v in data.items()}
            kept = rows[keep(list(cut.values()), px)]
            t = compute.epoch_days(dates)
            return {
                "run_id": run_id,
                "rows": len(rows),
                "n": len(kept),
                "px": px,
                "first_day": dates[int(rows[0])].isoformat(),
                "last_day": dates[int(rows[-1])].isoformat(),
                "t": t[kept],
                "columns": {k: v[kept] for k, v in data.items()},
            }

        return answer(request, ("series", entry.digest, names, px, start, end), build)

    @app.get("/api/runs/{run_id}/tax-years", response_model=models.TaxYears, responses=ERRORS)
    def tax_years(request: Request, run_id: str) -> Response:
        """One row per calendar year: results, carryforwards, tax, when it was settled."""
        entry = store.finished(run_id)

        def build() -> dict[str, Any]:
            t = store.tables(run_id)["tax_year"]
            settled = t["settled"].cast(pl.Int32).to_list()
            return {
                "run_id": run_id,
                "convention": store.spec(run_id).tax.convention,
                "n": len(t),
                "year": t["year"].to_numpy(),
                "short_term": t["short_term"].to_numpy(),
                "long_term": t["long_term"].to_numpy(),
                "disallowed": t["disallowed"].to_numpy(),
                "dividends": t["dividends"].to_numpy(),
                "carry_in": (t["carry_in_short"] + t["carry_in_long"]).to_numpy(),
                "tax": t["tax"].to_numpy(),
                "carry_out": (t["carry_out_short"] + t["carry_out_long"]).to_numpy(),
                "settled": settled,
                "from_account": t["from_account"].fill_null(False).to_numpy(),
            }

        return answer(request, ("tax-years", entry.digest), build)

    def window(
        frame: pl.DataFrame, column: str, start: str | None, end: str | None, sid: int | None
    ) -> pl.DataFrame:
        lo, hi = _day(start, "start"), _day(end, "end")
        if lo is not None:
            frame = frame.filter(pl.col(column) >= lo)
        if hi is not None:
            frame = frame.filter(pl.col(column) <= hi)
        if sid is not None:
            frame = frame.filter(pl.col("sid") == sid)
        return frame

    @app.get(
        "/api/runs/{run_id}/realizations", response_model=models.Realizations, responses=ERRORS
    )
    def realizations(
        request: Request,
        run_id: str,
        start: str | None = None,
        end: str | None = None,
        sid: int | None = None,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=MAX_ROWS)] = 50_000,
    ) -> Response:
        """Closed lot pieces by sale date, most recent first."""
        entry = store.finished(run_id)

        def build() -> dict[str, Any]:
            r = window(store.tables(run_id)["realization"], "sold", start, end, sid)
            rows = len(r)
            r = r.sort(["sold", "realization_id"], descending=True).slice(offset, limit)
            return {
                "run_id": run_id,
                "rows": rows,
                "n": len(r),
                "realization_id": r["realization_id"].to_numpy(),
                "sid": r["sid"].to_numpy(),
                "lot_id": r["lot_id"].to_numpy(),
                "kind": r["kind"].to_list(),
                "sold": compute.epoch_days(r["sold"]),
                "acquired": compute.epoch_days(r["acquired"]),
                "shares": r["shares"].to_numpy(),
                "proceeds": r["proceeds"].to_numpy(),
                "basis": r["basis"].to_numpy(),
                "gain": (r["proceeds"] - r["basis"] + r["disallowed"]).to_numpy(),
                "long_term": r["long_term"].to_numpy(),
                "disallowed": r["disallowed"].to_numpy(),
                "final": r["final"].to_numpy(),
            }

        return answer(
            request, ("realizations", entry.digest, start, end, sid, offset, limit), build
        )

    @app.get("/api/runs/{run_id}/trades", response_model=models.Trades, responses=ERRORS)
    def trades(
        request: Request,
        run_id: str,
        start: str | None = None,
        end: str | None = None,
        sid: int | None = None,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=MAX_ROWS)] = 50_000,
    ) -> Response:
        """Booked trades, most recent first: one row per lot sold and per purchase."""
        entry = store.finished(run_id)

        def build() -> dict[str, Any]:
            t = window(store.tables(run_id)["trade"], "date", start, end, sid)
            rows = len(t)
            t = t.sort("trade_id", descending=True).slice(offset, limit)
            return {
                "run_id": run_id,
                "rows": rows,
                "n": len(t),
                "trade_id": t["trade_id"].to_numpy(),
                "date": compute.epoch_days(t["date"]),
                "sid": t["sid"].to_numpy(),
                "lot_id": t["lot_id"].to_list(),
                "shares": t["shares"].to_numpy(),
                "price": t["price"].to_numpy(),
                "cost": t["cost"].to_numpy(),
            }

        return answer(request, ("trades", entry.digest, start, end, sid, offset, limit), build)

    # ------------------------------------------------- on the account's book

    @app.get("/api/runs/{run_id}/summary", response_model=models.Summary, responses=ERRORS)
    def summary(request: Request, run_id: str, day: str | None = None) -> Response:
        """The account's headline figures after ``day`` (the run's last day by default)."""
        entry, on = store.finished(run_id), _day(day)
        return answer(
            request,
            ("summary", entry.digest, day),
            lambda: compute.summary(store.account(run_id, on), store.tables(run_id)),
        )

    @app.get("/api/runs/{run_id}/lots", response_model=models.Lots, responses=ERRORS)
    def lots(request: Request, run_id: str, day: str | None = None) -> Response:
        """Every open lot after ``day``, from the replayed ledger."""
        entry, on = store.finished(run_id), _day(day)
        return answer(
            request, ("lots", entry.digest, day), lambda: compute.lots(store.account(run_id, on))
        )

    @app.get("/api/runs/{run_id}/harvest", response_model=models.Harvest, responses=ERRORS)
    def harvest(request: Request, run_id: str, day: str | None = None) -> Response:
        """Lots at a loss ranked by tax value, with what blocks each one."""
        entry, on = store.finished(run_id), _day(day)
        return answer(
            request,
            ("harvest", entry.digest, day),
            lambda: compute.harvest(store.account(run_id, on)),
        )

    @app.get("/api/runs/{run_id}/drift", response_model=models.Drift, responses=ERRORS)
    def drift(request: Request, run_id: str, day: str | None = None) -> Response:
        """Active exposures, and each factor's and name's share of tracking variance."""
        entry, on = store.finished(run_id), _day(day)
        return answer(
            request, ("drift", entry.digest, day), lambda: compute.drift(store.account(run_id, on))
        )

    @app.get("/api/runs/{run_id}/rebalance", response_model=models.Rebalance, responses=ERRORS)
    def rebalance(
        request: Request,
        run_id: str,
        day: str | None = None,
        risk_aversion: float | None = None,
        tax_weight: float | None = None,
        cash_buffer: float | None = None,
        turnover_cap: float | None = None,
        active_bound: float | None = None,
        max_names: int | None = None,
        max_iterations: int | None = None,
        without: Annotated[
            str | None,
            Query(
                description="Comma-separated limits to switch off: "
                + ", ".join(compute.REBALANCE_OPTIONAL)
            ),
        ] = None,
    ) -> Response:
        """Trades the tax-aware optimizer proposes at ``day``'s closes; nothing is booked.

        Settings left out are the run's own (the optimizer's defaults for a
        run of another strategy); ``without`` switches a limit off altogether.
        The proposal starts from the account as the run left it at the close,
        so it comes on top of any trades the run itself booked that day. The
        same request gives the same answer and is served from memory the
        second time.
        """
        entry, on = store.finished(run_id), _day(day)
        changes: dict[str, float | None] = {
            "risk_aversion": risk_aversion,
            "tax_weight": tax_weight,
            "cash_buffer": cash_buffer,
            "turnover_cap": turnover_cap,
            "active_bound": active_bound,
            "max_names": max_names,
            "max_iterations": max_iterations,
        }
        off = tuple(sorted({name for name in (without or "").split(",") if name}))
        return answer(
            request,
            ("rebalance", entry.digest, day, changes, off),
            lambda: compute.rebalance(store.account(run_id, on), changes, off),
        )

    @app.get("/api/studies/{name}/runs", response_model=models.StudyRuns, responses=ERRORS)
    def study_runs(name: str) -> Response:
        """A study's collected ``runs`` table: one row per run, every parameter and figure."""
        folder = store.study_folder(name)
        path = folder / "tables" / "runs.parquet"
        if not path.is_file():
            body: dict[str, Any] = {"study": name, "collected": False, "n": 0, "columns": {}}
            return Response(_dumps(body), media_type="application/json")
        table = pl.read_parquet(path)
        cols = {
            c: (table[c].cast(pl.String) if table[c].dtype.is_temporal() else table[c]).to_list()
            for c in table.columns
        }
        body = {"study": name, "collected": True, "n": len(table), "columns": cols}
        return Response(_dumps(body), media_type="application/json")

    @app.api_route(
        "/api/{rest:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        include_in_schema=False,
    )
    def no_such_endpoint(request: Request, rest: str) -> Response:
        if request.method != "GET":
            # Every endpoint is read-only: say so rather than "not found".
            probe = {"type": "http", "path": request.url.path, "method": "GET"}
            known = any(
                route.matches(probe)[0] == Match.FULL
                for route in app.router.routes
                if getattr(route, "name", "") != "no_such_endpoint"
            )
            if known:
                refused = _error(
                    405,
                    "method_not_allowed",
                    f"{request.method} is not allowed on {request.url.path}.",
                    "The API is read-only: use GET (or HEAD).",
                )
                refused.headers["Allow"] = "GET, HEAD"
                return refused
        raise not_found(f"There is no endpoint /api/{rest}.", "The schema is at /api/openapi.json.")

    if web is not None:
        if not (web / "index.html").is_file():
            raise FileNotFoundError(
                f"{web} is not a built workbench (no index.html). Build it with: "
                "npm --prefix web run build"
            )
        app.mount("/", GZipMiddleware(_Static(directory=web, html=True), minimum_size=512))
    return app
