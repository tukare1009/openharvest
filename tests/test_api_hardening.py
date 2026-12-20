"""The API under things going wrong: a planted cache file, damaged runs, many clients at once."""

from __future__ import annotations

import hashlib
import io
import json
import pickle
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from openharvest.api import compute, create_app, state
from openharvest.api.store import Store
from tests.test_api_support import app, get, request, run_id, runs_folder


class _Bomb:
    """A pickle that, loaded, leaves a file behind."""

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self) -> tuple[Any, ...]:
        return (Path.write_text, (self.marker, "executed"))


def _cache_file(folder: Path, run: str) -> Path:
    first = Store(runs_folder(), folder).account(run)
    assert first.how == "replayed"
    (path,) = folder.rglob("*.account")
    return path


def test_a_planted_pickle_in_the_cache_is_never_loaded(tmp_path: Path) -> None:
    """The attack on the first version: a pickle behind a checksum anyone can compute."""
    run = run_id("threshold")
    path = _cache_file(tmp_path / "cache", run)
    marker = tmp_path / "marker"
    payload = pickle.dumps(({"run_id": run}, _Bomb(marker)))
    for magic in (b"openharvest-api-account-1\n", state.MAGIC):
        path.write_bytes(magic + hashlib.sha256(payload).digest() + payload)
        account = Store(runs_folder(), tmp_path / "cache").account(run)
        assert account.how == "replayed"
        assert not marker.exists(), "the planted file was executed"


def test_arrays_that_carry_pickled_objects_are_refused(tmp_path: Path) -> None:
    """A well-formed file, right key and checksum, whose arrays hide an object."""
    run = run_id("threshold")
    path = _cache_file(tmp_path / "cache", run)
    raw = path.read_bytes()
    n = len(state.MAGIC)
    size = int.from_bytes(raw[n : n + 8], "big")
    header = json.loads(raw[n + 8 : n + 8 + size])
    with np.load(io.BytesIO(raw[n + 8 + size :]), allow_pickle=False) as packed:
        arrays = {name: packed[name] for name in packed.files}
    marker = tmp_path / "marker"
    arrays["sid"] = np.array([_Bomb(marker)], dtype=object)
    body = io.BytesIO()
    np.savez(body, **arrays)
    header["sha256"] = hashlib.sha256(body.getvalue()).hexdigest()
    head = json.dumps(header, sort_keys=True).encode()
    path.write_bytes(state.MAGIC + len(head).to_bytes(8, "big") + head + body.getvalue())
    account = Store(runs_folder(), tmp_path / "cache").account(run)
    assert account.how == "replayed" and not marker.exists()


def test_a_cache_file_for_another_run_day_or_code_version_is_not_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = run_id("threshold")
    _cache_file(tmp_path, run)
    assert Store(runs_folder(), tmp_path).account(run).how == "cache"
    monkeypatch.setattr(state, "FORMAT", state.FORMAT + 1)
    assert Store(runs_folder(), tmp_path).account(run).how == "replayed"


def test_an_account_from_the_cache_answers_exactly_as_the_replayed_one(tmp_path: Path) -> None:
    run = run_id("main")
    replayed = Store(runs_folder(), tmp_path).account(run)
    cached = Store(runs_folder(), tmp_path).account(run)
    assert replayed.how == "replayed" and cached.how == "cache" and cached.ledger is None
    for build in (compute.lots, compute.harvest, compute.drift):
        a, b = build(replayed), build(cached)
        assert json.dumps(a, default=_plain, sort_keys=True) == json.dumps(
            b, default=_plain, sort_keys=True
        )
    a = compute.rebalance(replayed, {"risk_aversion": 300.0})
    b = compute.rebalance(cached, {"risk_aversion": 300.0})
    a["solver"], b["solver"] = {}, {}
    assert json.dumps(a, default=_plain, sort_keys=True) == json.dumps(
        b, default=_plain, sort_keys=True
    )


def _plain(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o).__name__)


def test_a_private_cache_folder_is_closed_to_other_users(tmp_path: Path) -> None:
    made = state.private_folder(tmp_path / "a" / "b")
    assert made is not None and made.is_dir()
    if hasattr(made.stat(), "st_uid") and __import__("os").name == "posix":
        assert made.stat().st_mode & 0o077 == 0
    assert "tmp" not in state.user_cache_root().parts[-3:]


# ---------------------------------------------------------------- day changes


def test_any_day_reached_from_a_kept_state_is_the_day_replayed_from_the_start() -> None:
    """Days asked for in any order give the account a fresh replay to that day gives."""
    run = run_id("main")
    days = get(f"/api/runs/{run}/series", columns="value", px=4000)
    store = Store(runs_folder())
    t = days["t"]
    picks = [t[len(t) // 2], t[len(t) // 3], t[-1], t[5], t[len(t) // 2 + 1], t[state.MARK_EVERY]]
    from datetime import date, timedelta

    for epoch in picks:
        on = date(1970, 1, 1) + timedelta(days=int(epoch))
        stepped = store.account(run, on)
        fresh = Store(runs_folder()).account(run, on)
        assert stepped.value == fresh.value and stepped.cash == fresh.cash
        assert stepped.book.lot_id.tolist() == fresh.book.lot_id.tolist()
        assert stepped.book.exact_shares == fresh.book.exact_shares
        assert stepped.book.basis.tolist() == fresh.book.basis.tolist()
        assert stepped.blocked_until.tolist() == fresh.blocked_until.tolist()
    # Going back to a day already passed does not start again from day one.
    replayer = store._replayer(run, store.entry(run).digest)
    on = date(1970, 1, 1) + timedelta(days=int(t[len(t) // 2 + 2]))
    store.account(run, on)
    assert 0 < replayer.replayed_days <= state.MARK_EVERY


def test_progress_lists_nothing_when_no_account_is_being_rebuilt() -> None:
    assert get("/api/progress") == {"rebuilding": []}


# ---------------------------------------------------------------- damaged runs


def _damage(folder: Path, change: Any) -> None:
    path = folder / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    change(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")


DAMAGE = {
    "no market in the spec": lambda m: m["spec"].pop("market"),
    "no strategy name": lambda m: m["spec"]["strategy"].pop("name"),
    "summary is a list": lambda m: m.__setitem__("summary", []),
    "a figure is text": lambda m: m["summary"].__setitem__("value", "a lot"),
    "a figure is missing": lambda m: m["summary"].pop("growth"),
    "no last day": lambda m: m["summary"].pop("last_day"),
    "a cost rate that is not a number": lambda m: m["spec"]["run"].__setitem__("cost_rate", "x"),
    "no input hash": lambda m: m.pop("inputs"),
    "statuses is text": lambda m: m.__setitem__("statuses", "ok"),
    "spec is null": lambda m: m.__setitem__("spec", None),
}


@pytest.mark.parametrize("kind", sorted(DAMAGE))
def test_one_damaged_manifest_is_listed_as_corrupt_and_the_rest_still_load(
    kind: str, tmp_path: Path
) -> None:
    good, bad = run_id("main"), run_id("threshold")
    for run in (good, bad):
        shutil.copytree(runs_folder() / run, tmp_path / run)
    _damage(tmp_path / bad, DAMAGE[kind])
    served = create_app(tmp_path)
    response = request("/api/runs", on=served)
    assert response.status_code == 200, response.text
    rows = {r["run_id"]: r for r in response.json()["runs"]}
    assert rows[good]["status"] == "done" and rows[good]["value"] > 0
    assert rows[bad]["status"] == "corrupt" and "manifest.json" in rows[bad]["note"]
    for path in ("", "/summary", "/lots", "/series", "/rebalance"):
        answer = request(f"/api/runs/{bad}{path}", on=served)
        assert answer.status_code in (200, 409), (path, answer.text)
        if path:
            assert answer.status_code == 409
            assert answer.json()["error"]["action"]


def test_a_manifest_that_is_not_json_is_listed_as_corrupt(tmp_path: Path) -> None:
    run = run_id("threshold")
    shutil.copytree(runs_folder() / run, tmp_path / run)
    (tmp_path / run / "manifest.json").write_text("{not json", encoding="utf-8")
    rows = request("/api/runs", on=create_app(tmp_path)).json()["runs"]
    assert [r["status"] for r in rows] == ["corrupt"]


def test_a_run_deleted_or_replaced_after_it_was_seen_is_noticed(tmp_path: Path) -> None:
    run = run_id("threshold")
    shutil.copytree(runs_folder() / run, tmp_path / run)
    served = create_app(tmp_path)
    assert request(f"/api/runs/{run}/series", on=served).status_code == 200
    _damage(tmp_path / run, lambda m: m["summary"].pop("value"))
    changed = request(f"/api/runs/{run}/series", on=served)
    assert changed.status_code == 409 and "manifest.json" in changed.json()["error"]["message"]
    shutil.rmtree(tmp_path / run)
    gone = request(f"/api/runs/{run}/series", on=served)
    assert gone.status_code == 404 and gone.json()["error"]["code"] == "not_found"


# ------------------------------------------------------------------- protocol


def _send(method: str, path: str) -> Any:
    import asyncio

    import httpx

    async def go() -> httpx.Response:
        transport = httpx.ASGITransport(app=app(), raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as c:
            return await c.request(method, path)

    return asyncio.run(go())


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
def test_a_wrong_method_on_a_real_endpoint_is_405_with_what_is_allowed(method: str) -> None:
    run = run_id("main")
    for path in ("/api/runs", f"/api/runs/{run}/lots", "/api/health"):
        response = _send(method, path)
        assert response.status_code == 405, (path, response.text)
        assert response.headers["allow"] == "GET, HEAD"
        assert response.json()["error"]["code"] == "method_not_allowed"
    assert _send(method, "/api/no/such/thing").status_code == 404


def test_head_answers_as_get_does_without_a_body() -> None:
    run = run_id("main")
    for path in ("/api/health", "/api/runs", f"/api/runs/{run}/series"):
        full, head = _send("GET", path), _send("HEAD", path)
        assert head.status_code == 200 and head.content == b""
        assert head.headers.get("etag") == full.headers.get("etag")
        assert head.headers["content-type"] == full.headers["content-type"]


# ---------------------------------------------------------------- concurrency


def test_the_body_cache_holds_up_under_many_threads() -> None:
    """Requests run on a thread pool: hammer the cache's lookup, insert and eviction together."""
    from openharvest.api import app as module

    served = create_app(runs_folder())
    run = run_id("main")
    old = module.BODY_CACHE_BYTES
    module.BODY_CACHE_BYTES = 200_000  # small enough that inserts evict all the time
    errors: list[str] = []
    start = threading.Barrier(16)

    def worker(k: int) -> None:
        start.wait()
        for i in range(25):
            px = 100 + (k * 7 + i) % 40
            r = request(f"/api/runs/{run}/series", {"columns": "value,cash", "px": px}, on=served)
            if r.status_code != 200 or r.json()["px"] != px:
                errors.append(f"{r.status_code} {r.text[:80]}")

    try:
        with ThreadPoolExecutor(16) as pool:
            list(pool.map(worker, range(16)))
    finally:
        module.BODY_CACHE_BYTES = old
    assert errors == []


# ------------------------------------------------------------------- figures


def test_each_trades_share_of_the_tracking_error_change_sums_to_the_change() -> None:
    for name in ("main", "many_lots"):
        r = get(f"/api/runs/{run_id(name)}/rebalance", risk_aversion=2000)
        if not r["trades"]["n"]:
            continue
        change = r["after"]["tracking_error"] - r["before"]["tracking_error"]
        # Names not traded move only by the cost's rescaling of every weight.
        assert sum(r["trades"]["te_effect"]) == pytest.approx(change, rel=2e-3, abs=2e-7)


def test_only_a_lot_at_a_loss_is_marked_as_a_wash_sale_if_sold() -> None:
    for name in ("main", "many_lots", "threshold"):
        d = get(f"/api/runs/{run_id(name)}/lots")
        h = get(f"/api/runs/{run_id(name)}/harvest")
        gain = np.array(d["gain"], dtype=float)
        wash = np.array(d["wash_if_sold"], dtype=bool)
        clear = np.array(d["wash_clear"])
        assert not wash[gain > 1.0].any(), "a sale at a gain is never a wash sale"
        assert (clear[~wash] == -1).all() and (clear[wash] >= 0).all()
        # The harvest list blocks exactly the lots the lots list marks.
        blocked = {i for i, b in zip(h["lot_id"], h["blocks"], strict=True) if b & 3}
        marked = {i for i, w in zip(d["lot_id"], wash, strict=True) if w}
        assert blocked == marked


def test_a_limit_can_be_switched_off_and_not_both_set_and_switched_off() -> None:
    run = run_id("main")
    base = get(f"/api/runs/{run}/rebalance", max_names=40, turnover_cap=0.5)
    assert base["settings"]["max_names"] == 40 and base["settings"]["turnover_cap"] == 0.5
    off = get(f"/api/runs/{run}/rebalance", without="max_names,turnover_cap,active_bound")
    for name in ("max_names", "turnover_cap", "active_bound"):
        assert off["settings"][name] is None
    both = request(f"/api/runs/{run}/rebalance", {"max_names": 40, "without": "max_names"})
    assert both.status_code == 400
    wrong = request(f"/api/runs/{run}/rebalance", {"without": "risk_aversion"})
    assert wrong.status_code == 400 and "switched off" in wrong.json()["error"]["message"]


def test_tax_saved_counts_the_years_that_are_final_on_the_day() -> None:
    run = run_id("main")
    years = get(f"/api/runs/{run}/tax-years")
    last = get(f"/api/runs/{run}/summary")
    assert last["tax_saved_through"] == years["year"][-1] and last["tax_saved"] is not None
    first = get(f"/api/runs/{run}/summary", day=last["first_day"])
    assert first["tax_saved"] is None and first["tax_saved_through"] is None
    assert first["carry_left"] is None
    if years["n"] > 1:
        days = get(f"/api/runs/{run}/series", columns="value", px=4000)["t"]
        from datetime import date, timedelta

        mid = next(
            d
            for d in (date(1970, 1, 1) + timedelta(days=int(t)) for t in days)
            if d.year == years["year"][1]
        )
        s = get(f"/api/runs/{run}/summary", day=mid.isoformat())
        assert s["tax_saved_through"] == years["year"][0]
        assert s["carry_left"] == pytest.approx(years["carry_out"][0])
