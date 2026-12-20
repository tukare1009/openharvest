# Status

Updated 2026-12-19.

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

Merged: M0, M1 data (pull request 10), M2 engine, M5 optimizer (pull request
11), M4 risk model code (pull request 13), M6 backtester (pull request 14), the UI design brief (signed off
2026-12-19). Each was reviewed by a fresh agent and fixed; the fixes to M5 and
M4 were not reviewed a second time. Hand-overs: `data.md`, `engine.md`,
`optimizer.md`, `risk.md`.

Running on the owner's PC since 2026-12-19 (scheduled tasks, see
`collector.md`): `openharvest-backfill` hourly (40 requests a run, index
members first) and `openharvest-backup` nightly at 10 PM to
`D:\Backups\openharvest`. Check progress with
`uv run python -m openharvest.data.backfill status`.

1. M6 backtester and study runner: merged (pull request 14) after an
   independent review and fixes; the fixes were not reviewed a second time.
   Synthetic only. Hand-over: `backtest.md`. Open from it:
   - optimizer returns `hold` when a tax payment leaves cash negative (671
     of 315,000 decisions; the account stays slightly borrowed for days):
     fix in `optimize/`;
   - the close-against-actions check finds 189 unexplained large moves in
     32 securities on the real store (118 in three): data stream, before
     any real-data run;
   - `DAILY` and `TAX_YEAR` sit in `schemas.BACKTEST_TABLES`; fold them
     into `TABLES` with a GOOD example each in `tests/test_schemas.py`;
   - the stream's default tests take 36 s; mark the heavier ones `slow`
     (whole default suite is about 115 s against a 60 s target).
   First synthetic study (10 markets): harvesting adds about 15 bp a year
   after tax over no harvesting when losses offset only the account's own
   gains (`netted`, the headline convention), and about 180 bp when outside
   gains are unlimited. Synthetic prices: mechanics only.
2. M3 index: needs the backfill's index members. The 42 borderline
   company-id changes in `master/successor_candidates.parquet` were read by
   hand on 2026-12-19 (from memory of the events, to verify against the
   filings before linking). Eight look like the same shares continuing one
   for one and should be linked by the data stream: APA (6769 to 1841666),
   AVGO (1649338 to 1730168), SBGI (912752 to 1971213), TPL (97517 to
   1811074), GSM (1383571 to 1639877), FTI (1135152 to 1681459), ANGI
   (1491778 to 1705110), KNX (929452 to 1492691; the new id is the former
   Swift, so its earlier SWFT history must stay a separate security). Not
   one for one, so they need a merger row and not a link: AM (1598968),
   PDLB (ratio 1.3952), GYRO, PZG (a spin-off). Unknown: RNA, SUPN, PCAP.
   The other 26 are a ticker reused by an unrelated company and are rightly
   refused.
3. M4 gate is open: no real-data accuracy yet. When the panel is full, run
   `python -m openharvest.risk validate --docs`, decide on the eigenfactor
   adjustment, and re-measure the noise correction. The fit meets its 30 s
   budget at 3,000 stocks by under a second and takes 77 s at 8,000.
4. Data follow-ups found by the risk review, for the data stream:
   share counts per security for multi-class companies (ten securities have
   none, among them Meta and classes of Alphabet and Berkshire); a
   plausibility flag on filed share counts (unit errors of 1,000 and
   1,000,000); prices with a jump and no split (sid 156789200, 2022-06-21).
   Lists are in `data/risk/reports/` (`excluded_returns.csv`,
   `share_counts_not_accepted.csv`).
5. Before the study grid: time the optimizer with the Ledoit-Wolf baseline
   (up to 253 factors, dense).
6. M1 gate item not met: 23 of the 34 test companies are priced end to end.
   Eight of the rest need a source that keeps reused tickers.
7. Then M7 workbench, M8 study and site, M9 hardening.

Symbols at every seam on real data are `str(sid)`. Read prices through
`scan_prices`, never `load_prices`, at full size. The backtester refuses
`tiingo:suspect_distribution` rows as ordinary dividends. `uv run pytest`
skips tests marked `slow`; CI runs them all.

After a usage-limit reset, resume from here without asking the owner. The
owner allowed two streams at once on 2026-12-19 while the backfill runs; the
default is still one.

## Open questions for the owner

- Employer outside-activity and IP policy check: not confirmed. The repo
  stays private until it is.
- Optional: one month of EODHD ($19.99) to recover large dead companies whose
  ticker was reused (its `_old` symbols are unverified).
- Optimizer defaults were set by the lead at the M5 merge (risk aversion 100,
  0.1% cash buffer, proportional cost); recalibrate on real data in M8.
- Risk model sector grouping (11 groups of SIC divisions, this project's own)
  stands unless the owner objects.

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
