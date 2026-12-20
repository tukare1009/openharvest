"""The response models are the contract: real payloads must fit them exactly.

Large payloads are serialized straight from arrays and never pass through the
models on the way out, so this is where a payload and its model are held
together. Unknown fields are forbidden, so a field added to one and not the
other fails here. The schema checked into ``web/openapi.json`` is what the
TypeScript types are generated from; it must be the schema the code gives.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from openharvest.api import models
from openharvest.api.__main__ import export_openapi
from tests.test_api_support import app, case, get, request, run_id

SCHEMA = Path(__file__).parent.parent / "web" / "openapi.json"


def endpoints() -> list[tuple[str, type[BaseModel], dict[str, Any]]]:
    main, many = run_id("main"), run_id("many_lots")
    blocked, stale, cash = case("all_blocked"), case("missing_price"), case("negative_cash")
    out: list[tuple[str, type[BaseModel], dict[str, Any]]] = [
        ("/api/health", models.Health, {}),
        ("/api/progress", models.Progress, {}),
        ("/api/runs", models.RunList, {}),
        (f"/api/runs/{main}", models.RunDetail, {}),
        (f"/api/runs/{run_id('failed')}", models.RunDetail, {}),
        (f"/api/runs/{main}/series", models.Series, {"columns": "value,forecast_te,relative"}),
        (f"/api/runs/{main}/summary", models.Summary, {}),
        (f"/api/runs/{cash['run']}/summary", models.Summary, {"day": cash["day"]}),
        (f"/api/runs/{main}/lots", models.Lots, {}),
        (f"/api/runs/{many}/lots", models.Lots, {}),
        (f"/api/runs/{stale['run']}/lots", models.Lots, {"day": stale["day"]}),
        (f"/api/runs/{main}/harvest", models.Harvest, {}),
        (f"/api/runs/{blocked['run']}/harvest", models.Harvest, {"day": blocked["day"]}),
        (f"/api/runs/{main}/drift", models.Drift, {}),
        (f"/api/runs/{main}/rebalance", models.Rebalance, {"risk_aversion": 2000}),
        (f"/api/runs/{main}/realizations", models.Realizations, {}),
        (f"/api/runs/{main}/trades", models.Trades, {}),
        (f"/api/runs/{main}/tax-years", models.TaxYears, {}),
    ]
    for status in ("relaxed", "fallback", "hold"):
        found = case(status)
        params = {"day": found["day"], **found["settings"]}
        out.append((f"/api/runs/{found['run']}/rebalance", models.Rebalance, params))
    return out


def test_every_payload_fits_its_model_with_no_field_left_over() -> None:
    for path, model, params in endpoints():
        body = get(path, **params)
        model.model_validate(body, strict=True)
        declared = set(model.model_fields)
        assert set(body) == declared, (path, set(body) ^ declared)


def test_every_documented_route_is_covered_here() -> None:
    schema = app().openapi()
    covered = set()
    for path, _, _ in endpoints():
        parts = path.split("/")
        if len(parts) > 3 and parts[2] == "runs":
            parts[3] = "{run_id}"
        covered.add("/".join(parts))
    covered |= {"/api/runs/{run_id}/manifest", "/api/studies/{name}/runs"}  # in test_api_read
    assert set(schema["paths"]) == covered


def test_errors_fit_the_error_model() -> None:
    response = request("/api/runs/bt-nope/lots")
    models.ErrorResponse.model_validate(response.json(), strict=True)


def test_the_schema_checked_in_is_the_schema_the_code_gives(tmp_path: Path) -> None:
    fresh = tmp_path / "openapi.json"
    export_openapi(fresh)
    assert json.loads(SCHEMA.read_text(encoding="utf-8")) == json.loads(
        fresh.read_text(encoding="utf-8")
    ), "run: uv run python -m openharvest.api --export-openapi web/openapi.json"


@pytest.mark.parametrize("name", ["Lots", "Harvest", "Rebalance", "Drift", "Series", "Summary"])
def test_the_schema_names_every_field_of_the_large_models(name: str) -> None:
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))["components"]["schemas"][name]
    model = getattr(models, name)
    assert set(schema["properties"]) == set(model.model_fields)
    assert schema.get("additionalProperties") is False
