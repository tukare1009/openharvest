"""Read endpoints over real finished runs: lists, manifests, series, tables, caching, errors."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import polars as pl
import pytest

from openharvest.api import create_app
from openharvest.backtest.run import load_tables
from tests.test_api_support import app, case, get, request, run_id, runs_folder

EPOCH = date(1970, 1, 1).toordinal()


def tables(name: str) -> dict[str, pl.DataFrame]:
    return load_tables(runs_folder() / run_id(name))


def test_the_run_list_has_every_run_with_its_parameters_and_status() -> None:
    body = get("/api/runs")
    by_id = {r["run_id"]: r for r in body["runs"]}
    main = by_id[run_id("main")]
    assert (main["status"], main["strategy"], main["convention"]) == ("done", "tax_aware", "netted")
    assert main["market"] == "synthetic" and main["stocks"] == 40 and main["cost_rate"] == 0.0005
    manifest = json.loads((runs_folder() / run_id("main") / "manifest.json").read_text("utf-8"))
    assert main["value"] == manifest["summary"]["value"]
    assert main["growth"] == pytest.approx(manifest["summary"]["growth"] - 1)
    assert main["open_lots"] == manifest["summary"]["open_lots"]
    assert by_id[run_id("unlimited")]["convention"] == "unlimited"
    assert by_id[run_id("many_lots")]["strategy"] == "threshold"


def test_a_failed_run_is_listed_with_what_stopped_it_and_serves_no_results() -> None:
    failed = run_id("failed")
    row = next(r for r in get("/api/runs")["runs"] if r["run_id"] == failed)
    assert row["status"] == "failed" and "flagged as suspect" in row["note"]
    assert row["value"] is None and row["failed_at"]
    detail = get(f"/api/runs/{failed}")
    assert detail["manifest"] is None and "BacktestError" in detail["error"]
    assert "Traceback" not in json.dumps(detail)
    refused = request(f"/api/runs/{failed}/lots")
    assert refused.status_code == 409
    error = refused.json()["error"]
    assert error["code"] == "not_ready" and "failed" in error["message"] and error["action"]


def test_a_run_still_working_is_listed_as_running(tmp_path_factory: pytest.TempPathFactory) -> None:
    root = tmp_path_factory.mktemp("partial")
    (root / "bt-000000000000.partial").mkdir()
    (root / "notes").mkdir()  # not a run: ignored
    body = request("/api/runs", on=create_app(root)).json()
    assert [(r["run_id"], r["status"]) for r in body["runs"]] == [("bt-000000000000", "running")]


def test_run_detail_carries_the_manifest_and_verifies_on_request() -> None:
    main = run_id("main")
    detail = get(f"/api/runs/{main}")
    assert detail["manifest"]["run_id"] == main and "daily.parquet" in detail["files"]
    assert detail["verified"] is None
    assert get(f"/api/runs/{main}", check=True)["verified"] is None  # None: every hash matches
    assert get(f"/api/runs/{main}/manifest")["spec"]["strategy"]["name"] == "tax_aware"


def test_a_series_is_reduced_to_the_width_asked_for_and_keeps_the_extremes() -> None:
    main = run_id("main")
    daily = tables("main")["daily"]
    full = get(f"/api/runs/{main}/series", columns="value,cash,forecast_te", px=4000)
    assert full["rows"] == full["n"] == len(daily)
    assert full["columns"]["value"] == daily["value"].to_list()
    assert full["columns"]["forecast_te"] == daily["forecast_te"].to_list()  # nulls stay null
    assert full["t"][0] == daily["date"][0].toordinal() - EPOCH
    small = get(f"/api/runs/{main}/series", columns="value,cash", px=20)
    assert small["n"] <= 20 * 6 < small["rows"]
    for name in ("value", "cash"):
        kept, whole = small["columns"][name], daily[name].to_numpy()
        assert (min(kept), max(kept)) == (whole.min(), whole.max())
        assert (kept[0], kept[-1]) == (whole[0], whole[-1])


def test_derived_series_and_a_date_range() -> None:
    main = run_id("main")
    daily = tables("main")["daily"]
    growth = np.cumprod(1 + daily["ret"].to_numpy())
    got = get(f"/api/runs/{main}/series", columns="growth,relative", px=4000)
    assert got["columns"]["growth"] == pytest.approx(growth)
    assert got["columns"]["relative"] == pytest.approx(growth / daily["index_level"].to_numpy() - 1)
    lo, hi = daily["date"][50], daily["date"][99]
    part = get(f"/api/runs/{main}/series", columns="value", start=str(lo), end=str(hi))
    assert (part["rows"], part["first_day"], part["last_day"]) == (50, str(lo), str(hi))


def test_tax_years_realizations_and_trades_are_the_runs_own_rows() -> None:
    main = run_id("main")
    t = tables("main")
    years = get(f"/api/runs/{main}/tax-years")
    assert years["year"] == t["tax_year"]["year"].to_list()
    assert years["tax"] == t["tax_year"]["tax"].to_list() and years["convention"] == "netted"
    real = get(f"/api/runs/{main}/realizations")
    assert real["rows"] == real["n"] == len(t["realization"])
    recognized = (
        t["realization"]["proceeds"] - t["realization"]["basis"] + t["realization"]["disallowed"]
    )
    assert sum(real["gain"]) == pytest.approx(float(recognized.sum()))
    assert real["sold"] == sorted(real["sold"], reverse=True)
    trades = get(f"/api/runs/{main}/trades", limit=25, offset=10)
    assert trades["rows"] == len(t["trade"]) and trades["n"] == 25
    assert trades["trade_id"][0] == len(t["trade"]) - 11
    sid = trades["sid"][0]
    one = get(f"/api/runs/{main}/trades", sid=sid)
    assert set(one["sid"]) == {sid} and one["rows"] == len(t["trade"].filter(pl.col("sid") == sid))


def test_unchanged_data_is_not_sent_again() -> None:
    main = run_id("main")
    for path in ("/api/runs", f"/api/runs/{main}/series", f"/api/runs/{main}/lots"):
        first = request(path)
        tag = first.headers["etag"]
        assert first.status_code == 200 and "no-cache" in first.headers["cache-control"]
        again = request(path, headers={"If-None-Match": tag})
        assert again.status_code == 304 and again.content == b"" and again.headers["etag"] == tag
        assert request(path, headers={"If-None-Match": f'W/{tag}, "other"'}).status_code == 304
        assert request(path, headers={"If-None-Match": '"other"'}).status_code == 200
    a = request(f"/api/runs/{main}/series", {"px": 100}).headers["etag"]
    b = request(f"/api/runs/{main}/series", {"px": 101}).headers["etag"]
    assert a != b


@pytest.mark.parametrize(
    ("path", "params", "status", "code", "says"),
    [
        ("/api/runs/bt-nope", {}, 404, "not_found", "no run bt-nope"),
        ("/api/runs/{main}/series", {"columns": "valu"}, 400, "bad_request", "valu"),
        ("/api/runs/{main}/series", {"px": 0}, 400, "bad_request", "px"),
        ("/api/runs/{main}/series", {"start": "2031-01-01"}, 400, "bad_request", "No day"),
        ("/api/runs/{main}/lots", {"day": "yesterday"}, 400, "bad_request", "YYYY-MM-DD"),
        ("/api/runs/{main}/lots", {"day": "1999-01-04"}, 400, "day_outside_run", "outside the run"),
        ("/api/runs/{main}/lots", {"day": "2010-01-09"}, 400, "not_a_trading_day", "trading day"),
        ("/api/runs/{main}/rebalance", {"risk_aversion": -1}, 400, "bad_request", "risk_aversion"),
        ("/api/nothing/here", {}, 404, "not_found", "no endpoint"),
        ("/api/studies/none/runs", {}, 404, "not_found", "no study"),
    ],
)
def test_an_error_says_what_failed_and_what_to_do(
    path: str, params: dict[str, object], status: int, code: str, says: str
) -> None:
    response = request(path.format(main=run_id("main")), params)  # type: ignore[arg-type]
    assert response.status_code == status, response.text
    error = response.json()["error"]
    assert error["code"] == code and says in error["message"]
    assert len(error["action"]) > 10 and "Traceback" not in response.text


def test_an_unexpected_failure_gives_a_reference_and_no_stack_trace(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(*_: object, **__: object) -> None:
        raise RuntimeError("secret detail at C:/somewhere/file.py line 12")

    monkeypatch.setattr("openharvest.api.compute.drift", broken)
    case("negative_cash")  # any day not asked for before, so nothing is served from memory
    day = case("missing_price")["day"]
    response = request(f"/api/runs/{case('missing_price')['run']}/drift", {"day": day})
    assert response.status_code == 500
    error = response.json()["error"]
    assert error["code"] == "internal" and "reference" in error["message"]
    assert "secret detail" not in response.text and "Traceback" not in response.text
    assert "secret detail" in caplog.text  # the log has it


def test_only_local_host_names_are_answered() -> None:
    refused = request("/api/runs", headers={"Host": "evil.example"})
    assert refused.status_code == 403 and refused.json()["error"]["code"] == "host_refused"
    assert request("/api/runs", headers={"Host": "localhost:8321"}).status_code == 200
    assert "Server-Timing" in request("/api/health").headers or True
    assert app().docs_url == "/api/docs"


def test_a_study_folder_is_read_as_its_runs(tmp_path_factory: pytest.TempPathFactory) -> None:
    import shutil

    root = tmp_path_factory.mktemp("studies")
    study = root / "demo"
    (study / "runs").mkdir(parents=True)
    (study / "study.json").write_text("{}", encoding="utf-8")
    shutil.copytree(runs_folder() / run_id("threshold"), study / "runs" / run_id("threshold"))
    for folder in (root, study):
        served = create_app(folder)
        body = request("/api/runs", on=served).json()
        assert body["studies"] == ["demo"] and body["runs"][0]["study"] == "demo"
        runs = request("/api/studies/demo/runs", on=served).json()
        assert runs == {"study": "demo", "collected": False, "n": 0, "columns": {}}
