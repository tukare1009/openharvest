# Status

Updated 2026-12-21.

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
`collector.md`): `openharvest-backfill` hourly and `openharvest-backup`
nightly at 10 PM to `D:\Backups\openharvest`. Check progress with
`uv run python -m openharvest.data.backfill status`.

**Prices are capped.** The vendor's free tier serves 500 distinct symbols a
month and refused more on 2026-12-20 with 483 securities priced. The owner
decided on 2026-12-20 to wait, not pay: about 500 more from 2027-01-01
(whether the count resets by calendar month is to verify that day) and the
rest in February. The backfill requests nothing new until then and fetches
unpriced merger acquirers and ended top-500 names first. Until the store is
complete a real-data backtest is survivor-biased (of 2010's top 500, 227
priced; of the 93 that ended since, 24) and supports no performance claim.

1. M6 backtester and study runner: merged (pull request 14) after an
   independent review and fixes; the fixes were not reviewed a second time.
   Synthetic only. Hand-over: `backtest.md`. Open from it:
   - the close-against-actions check finds 189 unexplained large moves in
     32 securities on the real store (118 in three): data stream, before
     any real-data run;
   - `DAILY` and `TAX_YEAR` sit in `schemas.BACKTEST_TABLES`; fold them
     into `TABLES` with a GOOD example each in `tests/test_schemas.py`;
   - the stream's default tests take 36 s; mark the heavier ones `slow`
     (whole default suite is about 115 s against a 60 s target).
   First synthetic study (10 markets), `netted`: tax_aware was +11.2 bp a
   year over no harvesting *before liquidation*, of which the tax part was
   +15.0 (`docs/backtest.md`). Superseded by M8 (item 8), whose headline
   counts the tax on selling everything. Synthetic prices: mechanics only.
2. M3 index: needs the prices above, so February. Company links from the
   hand check were verified against filings and applied in the data
   follow-up (pull request 17); Knight exits into Swift with no link.
3. M4 gate is open: no real-data accuracy yet. When the panel is full, run
   `python -m openharvest.risk validate --docs`, decide on the eigenfactor
   adjustment, and re-measure the noise correction. The fit with tables is over its 30 s
   budget at 3,000 stocks (30.8 to 32.7 s on five runs; 27.5 s in memory)
   and takes 77 s at 8,000. The 2026-12-20 measurements ran while another
   program used about 6.5 of 16 threads; re-measure on a quiet machine
   (`risk.md`).
4. Data follow-up merged (pull request 17) and both consumers switched to
   it (pull request 19; reviewed, fixed, the fixes not reviewed a second
   time): the risk model reads `shares.counts_on`, forms no return from a
   suspect close, and agrees with the backtester's return on every
   stock-day but three documented ones; the backtester masks suspect
   closes, reads exits from filings, pays vendor factors above 1 as returns
   of capital and cashes out mergers into unpriced acquirers (both in
   `docs/tax-rules.md`). `data/risk/` is refitted (state version 3). A
   first real-data smoke run finished clean; it is survivor-biased, labels
   itself so, and is not a result. Open, all listed in `risk.md` and
   `backtest.md`: the data-package requests (wrong-scale counts for eight
   issuers, Honeywell 2026-06-29 booked wrongly, five factor rows to
   retype, prices for six acquirers and CBS past 2019-12-04, twin rows, a
   treasury flag); 42 held large moves unverified; default suite now 38 to 44 s
   on six workers (property tests draw a tenth of their examples locally,
   the full count in CI); the curated backup not yet run against the real
   drive.
5. Ledoit-Wolf in the optimizer, timed in the M8 study: 2.5 s a decision
   against 62 ms for a factor model, so it runs on 5 markets only.
6. M1 gate item not met: 23 of the 34 test companies are priced end to end.
   Eight of the rest need a source that keeps reused tickers.
7. M7 workbench merged (pull request 18) on synthetic results: API and six
   screens, reviewed independently for design and engineering, findings
   fixed, the fixes not reviewed a second time. Hand-over: `app.md`. Open:
   the owner's sign-off on each screen; Linux visual baselines (CI compares
   no pixels yet); no screen-reader pass; real-data screens; Lighthouse not
   rerun after the fixes; rebalance on the 42,456-lot account takes about
   215 ms (stated, over the 100 ms budget); the API replays through the
   engine's private `_attach` and `_step` (wants a public state-at-day
   method), a failed run does not record its spec, and `lot_snapshot` has
   no `wash_eligible`.
8. M8 study and site on synthetic markets (pull request 21): 2,140 runs
   over 20 markets, write-up `docs/study.md` with every number traced,
   nine static pages. Independent review on 2026-12-21, after the merge:
   every number was right, several explanations were not; fixed in a
   follow-up pull request, whose fixes were not reviewed a second time.
   - Headline (H1, the one primary result): under `netted`, harvesting is
     −10.1 bp a year after tax and liquidation (−19.1 to −1.1). About 6 of
     that is what the accounts happened to hold, which is chance on these
     markets. Without it, post hoc: −3.8 (−5.9 to −1.8), being tax +4.0,
     trading cost −6.0, cash −1.8.
   - Why the sign differs from the first study's +11.2: about 9 bp is the
     definition (that figure stops before liquidation) and about 10 is
     chance. Cost, cash and tax agree between the two.
   - The index tracker's cash (about 1% of the account) comes from the
     100-dollar smallest trade.
   - Capped accounts sit on cash (4% at 60 names); that is most of their
     after-tax shortfall. Cause suspected, not tested.
   Open, in `study.md`: the two later runs (fully invested, no trade
   floor); more legacy portfolios with real gains; one literature source to
   verify; reread the prose after the real-data run.
   Then M9 hardening.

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
