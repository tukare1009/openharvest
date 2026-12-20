"""Shared by the API tests: one small set of real runs, built once per session.

The runs are the ``small`` preset of ``openharvest.api.fixtures``: real
backtests on the synthetic market, a few seconds in all.
"""

from __future__ import annotations

import asyncio
import atexit
import functools
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI

from openharvest.api import create_app
from openharvest.api.fixtures import CASES, build


@functools.cache
def runs_folder() -> Path:
    """A folder holding the small fixture set."""
    root = Path(tempfile.mkdtemp(prefix="openharvest-api-"))
    atexit.register(shutil.rmtree, root, ignore_errors=True)
    build(root / "runs", "small", log=lambda _: None)
    return root / "runs"


@functools.cache
def cases() -> dict[str, Any]:
    out: dict[str, Any] = json.loads((runs_folder() / CASES).read_text(encoding="utf-8"))
    return out


def run_id(name: str) -> str:
    return str(cases()["runs"][name])


def case(name: str) -> dict[str, Any]:
    found: dict[str, Any] = cases()["cases"][name]
    assert found["found"], f"the fixture runs did not produce the case {name}"
    return found


@functools.cache
def app() -> FastAPI:
    """An app over the fixture runs, with no disk cache."""
    return create_app(runs_folder())


def request(
    path: str,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    *,
    on: FastAPI | None = None,
) -> httpx.Response:
    """One GET through the ASGI app, as a client on this machine would send it."""

    async def go() -> httpx.Response:
        transport = httpx.ASGITransport(app=on or app(), raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as c:
            return await c.get(path, params=params, headers=headers)

    return asyncio.run(go())


def get(path: str, **params: Any) -> Any:
    """GET a path that must succeed, and return its JSON."""
    response = request(path, {k: v for k, v in params.items() if v is not None})
    assert response.status_code == 200, response.text
    return response.json()


def test_the_fixture_runs_hold_every_hard_case() -> None:
    found = {name: c["found"] for name, c in cases()["cases"].items()}
    assert all(found.values()), found
    assert set(found) >= {
        "negative_cash",
        "missing_price",
        "all_blocked",
        "many_lots",
        "relaxed",
        "fallback",
        "hold",
    }
