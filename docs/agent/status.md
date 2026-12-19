# Status

Updated 2026-12-18.

## Built

- Phase 0: design, data plan, phased plan.
- Phase 1: `ledger.py` (buy, sell, split, wash-sale rule), `selection.py`
  (FIFO, LIFO, HIFO, MIN_TAX, explicit picks), `tax.py` (unlimited and netted
  conventions), `synthetic.py`, `examples/naive_harvest.py`.
- Phase 2 so far: `scripts/feasibility_spike.py` (results in `docs/data.md`)
  and `collect.py`, the forward collector, with keyless sources only. First
  snapshot taken 2026-12-11 into `data/collected/`; scheduled nightly on the
  owner's PC and has run every night since. `scripts/tiingo_check.py` confirmed
  dead-company prices.

## Next

Merged: M0 (contracts, seams, benchmarks, CI) and M2 (engine: incremental lot
export, nine corporate-action events, citations checked, review fixes). The
15-year synthetic run is 6.1 s (was 28 s). Engine hand-over: `engine.md`.

Stopped on 2026-12-19 when the usage limit was reached, mid lead follow-up
(branch `lead-after-m2`): contract additions for realization kind, dividend
income, `wash_eligible`, worthless actions.

1. Lead: merge `lead-after-m2` once CI is green; update the baselines and
   component record in `docs/engineering.md` with the M2 numbers (pipeline
   6.1 s, export 1.2 ms, 241 tests in 49 s); have `smoke.py` exercise a few
   corporate actions.
2. Data stream (M1), as a subagent on the Fable model in its own worktree:
   security master, prices within the limits below, fundamentals, collector
   hardening.
3. Then the UI design brief, then M5, M4, M3.

## Open questions for the owner

- Backup location for `data/collected/` (see `collector.md`).
- Whether to pay for a price plan. Less urgent than thought: see the limits
  under "Price-source limits" below.
- Settled 2026-12-11: one agent at a time plus the lead.
- Sign-off on the UI design brief once it exists.
- GitHub remote: private at github.com/tukare1009/openharvest (created 2026-12-11).
  Stays private until the owner confirms the policy check. Going public shows
  the full commit history and dates.

## Price-source limits

The owner read these off his Tiingo account page on 2026-12-18 (free tier):
50 requests an hour, 1,000 a day, 2.00 GB of bandwidth (period not stated,
assume monthly). The page shows no cap on distinct symbols; an earlier
recollection of 500 a month is unconfirmed, so the backfill must detect a
refusal and stop cleanly rather than assume either way.

What follows: one request returns a symbol's whole history, so request count
allows about 1,000 symbols a day. Bandwidth binds first. Ask for CSV, only
the columns needed, compressed, and measure bytes per symbol on the first few
before planning the rest. Index members first. The nightly ticker-list
snapshot (about 0.8 MB) also counts against the 2 GB.

## Gotchas

- `.env` holds `TIINGO_API_KEY` and `OPENHARVEST_SEC_UA` (the owner approved
  that contact for SEC requests only). Never print or commit either.
- Shell-passed text turns a backslash-n into a real newline. Edit source files
  with the editor, not with inline shell patches.
- `www.sec.gov` rejects clients with no declared contact; `data.sec.gov` does not.
- Stooq is behind a browser check. Do not try to get around it.
- GitHub will not protect `main` on a private repository on the free plan
  (checked 2026-12-18). Until the repo is public, the rule is kept by
  convention: no direct pushes to `main`, merge only pull requests with green CI.
- `benchmarks/baseline.json` is per machine and git-ignored. Do not run tests
  or other heavy work while a benchmark is recording.
- `docs/contracts.md` is generated; a test fails if it drifts from `schemas.py`.

## Not verified

- Prior-art search used web search only; GitHub's API was timing out.
