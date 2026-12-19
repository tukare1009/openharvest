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

Merged: M0, M2, the contract additions after M2, post-M2 baselines, dividends
and returns of capital in the synthetic run, and the UI design brief
(`web/brief/`, signed off by the owner as drawn on 2026-12-19).

1. Data stream (M1): started 2026-12-19 as a subagent on branch `m1-data`.
   When it reports: independent review by a fresh subagent, fixes, merge.
2. Then M5 optimizer, M4 risk, M3 index, one at a time.
3. The front end may now proceed past the brief (design system, then screens
   on fixtures) when its turn comes in Wave 3.

After a usage-limit reset, resume from here without asking the owner.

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
