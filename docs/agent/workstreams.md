# Workstreams

How several sessions build this without colliding. The plan is in
[../plan.md](../plan.md); the quality bar is in
[../engineering.md](../engineering.md).

## Roles

- **Lead session.** Owns the contracts, the dependency list, CI, the plan and
  `status.md`. Starts and briefs stream sessions, reviews and merges their
  pull requests, runs integration. Does not write stream code while streams
  are running.
- **Stream session.** Owns one stream's files, on its own branch in its own
  worktree. Ends in a pull request.
- **Review session.** Fresh context, read-only. Given the diff and the
  standard, not the author's summary. Never reviews its own work.

## Streams and ownership

A session edits only its own paths. Anything else is a request to the lead.

| Stream | Owns | Milestones |
|---|---|---|
| lead | `src/openharvest/schemas.py`, `src/openharvest/interfaces.py`, `src/openharvest/smoke.py`, `pyproject.toml`, `uv.lock`, `.github/`, `benchmarks/` harness, `CLAUDE.md`, `docs/plan.md`, `docs/contracts.md`, `docs/engineering.md`, `docs/agent/` | M0, M9 |
| data | `src/openharvest/data/`, `src/openharvest/collect.py`, `scripts/`, `docs/data.md`, their tests | M1, M3 |
| engine | `ledger.py`, `lots.py`, `tax.py`, `selection.py`, `lotbook.py`, `synthetic.py`, `tests/reference.py`, `docs/tax-rules.md`, their tests | M2 |
| risk | `src/openharvest/risk/`, its tests and benchmarks | M4 |
| optimize | `src/openharvest/optimize/`, its tests and benchmarks | M5 |
| sim | `src/openharvest/backtest/`, `src/openharvest/study/`, their tests and benchmarks | M6, M8 |
| app | `src/openharvest/api/`, `web/`, `docs/ui.md` | M7, study site in M8 |

New dependencies: ask the lead, who adds them in one place so the lock file
has one writer.

## Rules for a stream session

1. Read `CLAUDE.md`, this note, `status.md`, the contracts, and the plan
   section for your milestone before writing anything.
2. Build against the contracts. If a contract is wrong or missing something,
   stop and tell the lead; do not work around it locally.
3. Work the five passes in order and record the evidence in the pull request.
4. Commit under the owner's identity with no AI attribution, as `CLAUDE.md`
   says. Never push to `main`. Never change repository visibility.
5. A pull request is ready when CI passes, budgets are measured, and the
   description lists what was not done or not verified.
6. Leave a hand-over note in your stream's file under `docs/agent/` (one file
   per stream, edited in place): what exists, how to run it, known gaps,
   gotchas.

## Merging

- Every change reaches `main` through a pull request with required checks.
- A review session reviews each pull request before the lead merges it.
- Contract changes merge alone, first, and every affected stream rebases.
- `main` always passes the full default test selection and the synthetic
  end-to-end run.

## Concurrency

- One agent at a time plus the lead (owner, 2026-12-11). That means one
  stream session or one review session, never both, and no parallel
  subagents inside a session. Only the owner changes this.
- The lead waits for the running session to finish before starting the next.
- Every subagent or stream is started on the Fable model, set explicitly
  (owner, 2026-12-18). Never rely on the default.
- If the app refuses to start a separate session, a stream runs as a subagent
  in its own worktree. The rules here apply unchanged.
- If a task needs files from two streams, the lead splits it or does it
  between streams.
- Long downloads and study runs go in the background of the session that owns
  them, never in a second session.

## Starting from a fresh session

A new session opened on this folder is the lead. It reads `CLAUDE.md`,
`status.md` and this note, then picks up the first item under "Next" in
`status.md`. Everything it needs is in the repo; nothing depends on an earlier
conversation. Keys are in the git-ignored `.env` and must not be printed.

## Briefing a stream

A brief names: the milestone and its gate, the owned paths, the contracts to
build against, the budgets that apply, what already exists, and what done
looks like. It is written by the lead from the current state of the repo, not
from memory of an earlier session.
