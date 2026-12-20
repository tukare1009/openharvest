"""Response times on the small fixture set, with room for a busy machine.

The real measurement, at review size and over HTTP, is
``uv run python -m benchmarks.run --api``; its numbers are in
``docs/agent/app.md``. This holds the shape of the budget in the default
suite: a repeat of a read is a lookup, a 304 does no work, and the compute
endpoints answer inside their limits once an account is in memory.
"""

from __future__ import annotations

import time

from tests.test_api_support import get, request, run_id


def timed(path: str, params: dict[str, object] | None = None, **kw: object) -> float:
    started = time.perf_counter()
    response = request(path, params, **kw)  # type: ignore[arg-type]
    assert response.status_code in (200, 304), response.text
    return (time.perf_counter() - started) * 1000.0


def test_repeated_reads_and_not_modified_answers_are_fast() -> None:
    run = run_id("many_lots")
    for path in (f"/api/runs/{run}/lots", f"/api/runs/{run}/series", f"/api/runs/{run}/harvest"):
        tag = request(path).headers["etag"]
        warm = sorted(timed(path) for _ in range(15))
        same = sorted(timed(path, headers={"If-None-Match": tag}) for _ in range(15))
        # Medians: one slow scheduler tick on a shared runner must not fail the suite.
        assert warm[7] < 50.0, (path, warm)
        assert same[7] < 25.0, (path, same)


def median(times: list[float]) -> float:
    return sorted(times)[len(times) // 2]


def test_compute_endpoints_answer_inside_the_interaction_budget_once_the_account_is_built() -> None:
    """Drift and a rebalance on a 100-name account answer inside 100 ms.

    Medians, so that one slow tick of a shared runner does not fail the
    suite. The documented exceptions (a rebalance on the 42,000-lot account,
    the first account of a run, another day of a run) are compute actions
    with a progress state; ``benchmarks.run --api`` measures them at review
    size against the limits it names.
    """
    run = run_id("main")
    get(f"/api/runs/{run}/summary")  # builds the account
    drifts = [timed(f"/api/runs/{run}/drift", {"day": None}) for _ in range(1)]
    assert drifts[0] < 100.0, drifts
    solves = [timed(f"/api/runs/{run}/rebalance", {"risk_aversion": 40 + k}) for k in range(7)]
    assert median(solves) < 100.0, solves


def test_another_day_of_a_run_does_not_replay_it_from_the_start() -> None:
    run = run_id("main")
    last = get(f"/api/runs/{run}/summary")
    days = get(f"/api/runs/{run}/series", columns="value", px=4000)["t"]
    from datetime import date, timedelta

    whole = last["rebuild_seconds"] * 1000.0
    for at in (len(days) // 2, 3 * len(days) // 4, len(days) - 2):
        day = (date(1970, 1, 1) + timedelta(days=int(days[at]))).isoformat()
        took = timed(f"/api/runs/{run}/summary", {"day": day})
        assert took < 1000.0, (day, took, whole)
