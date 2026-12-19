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

Merged: M0, M1 (data, pull request 10, reviewed and fixed), M2, the UI design
brief (signed off 2026-12-19). Data hand-over: `data.md`.

Running on the owner's PC since 2026-12-19 (scheduled tasks, see
`collector.md`): `openharvest-backfill` hourly (40 requests a run, index
members first; about 1,150 top-500 symbols left, under two days) and
`openharvest-backup` nightly at 10 PM to `D:\Backups\openharvest`. Check
progress with `uv run python -m openharvest.data.backfill status`.

1. M5 optimizer: built (pull request 11), under independent review. Then
   fixes and merge; the lock file will need regenerating after M1.
2. Then M4 risk and M3 index (both need the backfill's index members), then
   M6. Read prices through `scan_prices`, never `load_prices`, at full size.
3. Before M3: look by hand at the 42 borderline company-id changes in
   `master/successor_candidates.parquet`; M6 must refuse
   `tiingo:suspect_distribution` rows as ordinary dividends.
4. M1 gate item not met: 23 of the 34 test companies are priced end to end.
   Eight of the rest need a source that keeps reused tickers.

After a usage-limit reset, resume from here without asking the owner. The
owner allowed two streams at once on 2026-12-19 for the data and optimizer
streams only; the default is still one.

## Open questions for the owner

- Employer outside-activity and IP policy check: not confirmed. The repo
  stays private until it is.
- Optional: one month of EODHD ($19.99) to recover large dead companies whose
  ticker was reused (its `_old` symbols are unverified).
- Optimizer defaults (risk aversion, cash buffer, cost model): the lead picks
  defaults at the M5 merge unless the owner wants a say.

Decided 2026-12-19: free Tiingo tier, no paid plan; backup on this PC's D:
drive; Yahoo for private cross-checks only.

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
