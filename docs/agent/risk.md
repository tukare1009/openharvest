# Risk model (M4): hand-over

Reader-facing description, math, parameters, validation tables and sources:
[`docs/risk-model.md`](../risk-model.md). This note is what the next session
needs to run and extend it.

## Commands

Set `OPENHARVEST_DATA` (and `OPENHARVEST_ENV`) as in [data.md](data.md) when
working from a worktree. Nothing here uses the network or any key. Everything
is written under `data/risk/` and nowhere else.

    uv run python -m openharvest.risk fit [--start 2009-01-02] [--end D]   # full fit, staged then swapped in
    uv run python -m openharvest.risk update [--end D] [--refit-on-mismatch] [--start D]
    uv run python -m openharvest.risk baselines [--every week|month|N]     # pca and ledoit_wolf on a schedule
    uv run python -m openharvest.risk validate [--quick] [--no-real] [--docs]
    uv run python -m openharvest.risk bench [--stocks 3000 --days 3780]

Every command takes `--polars-threads N` (default 4) before the subcommand.

- `fit` writes to `data/risk/fundamental.new/`, checks the forecast history
  on every day (`pipeline.check_forecast_history`) and only then swaps the
  folder in. A failed fit leaves the old model as it was.
- `update` first compares the state with the panel (calendar, security
  list, trailing 252 days of returns and caps, sectors) and raises
  `StateMismatch` naming the cause; `--refit-on-mismatch` refits instead.
  It cannot see a revision older than that window: refit now and then.
- `fit` and `update` write `data/risk/reports/excluded_returns.{parquet,csv}`
  (returns held out, with reason), for the data stream. The old
  `share_counts_not_accepted.csv` is removed on the next fit: which filings
  stand is the data layer's decision now (the flags of `share_count`).
- `validate` takes about 8 minutes; `--quick` about two with the real panel
  and never touches the docs. `--docs` rewrites the text between the two
  `validation:` markers in `docs/risk-model.md`. Reports:
  `data/risk/reports/validation[_quick].{md,json}`.
- `validate` also does the real-panel pipeline check: full fit into
  `data/risk/fundamental/`, weekly baselines into `data/risk/pca/` and
  `data/risk/ledoit_wolf/`, contract validation of every stored row, a
  point-in-time rebuild at three past days, an update-against-full check
  and three updates that must be refused, in scratch folders under
  `data/risk/` (removed afterwards).
- When the price backfill is complete, rerun `validate --docs` unchanged. Then
  the real-panel section needs real bias statistics: `walk_forward` in
  `risk/evaluate.py` already takes any panel; `real_check` does not call it
  yet because 459 survivors say nothing. Until then the M4 gate is open.
- The real-panel section can be re-run alone: `validate.real_check(Layout())`
  takes about 5 minutes; put its result under `"real"` in
  `data/risk/reports/validation.json` and call `validate.write_report`. The
  section carries its own date. Done this way on 2026-12-20.

## Layout

    src/openharvest/risk/
      stats.py        return screen, standardize, impute, constrained WLS, Newey-West, PSD subtraction, shrinkage
      panel.py        Panel: (days, stocks) arrays every model consumes
      fundamental.py  the factor model as recursions over a State; fit(), run(), check_history()
      baselines.py    PCAModel, ShrinkageModel (Ledoit-Wolf), no state
      store.py        state file, contract and side tables, staging and swap, RiskStore, StoredRiskSource
      pipeline.py     fit/update/baselines to disk, forecast-history check, reports
      realdata.py     Panel from the stored tables, point in time; share_panel over data.shares
      simulate.py     synthetic market with known truth (styles, regimes, churn)
      portfolios.py   test portfolios in factor form (min variance, tracker)
      evaluate.py     walk-forward scoring: bias, Q-like, forecast against truth
      validate.py     the harness and its report

## Measured (this machine, 16 threads, polars capped at 4; `bench`, 2026-12-19 and 2026-12-20)

12 sectors, 11 styles (24 factors), 3,780 days. The panel is the simulator's
(all 64-bit); the real builder holds fundamental descriptors as 32-bit.

| what | 3,000 stocks | budget | 8,000 stocks |
|---|---|---|---|
| full fit, in memory | 25.1 s | 30 s | 66.5 s |
| full fit writing all tables | 29.2 s (132 M rows, 874 MB) | 30 s | 76.8 s (346 M rows, 2,354 MB) |
| one-day update, state loaded to state saved, history checked, tables merged | 0.25 s | 2 s | 0.56 s |
| load one day, all stocks, new store | 7.1 ms | none set | 11.5 ms |
| load one day, 500 stocks | 4.4 ms | none set | 10.0 ms |
| input panel held | 779 MB | | 2,076 MB |
| peak memory, whole process | 1,506 MB | 2 GB | 3,356 MB |

- **The fit is 3.3 s slower than before the guards** (21.8 s in memory,
  26.4 s with tables) and the margin with tables is under a second. The
  profile shows no single cause: the return screen, the second pass that
  scores uncapped stocks, the estimation universe and the history ring each
  add a few tenths. Not optimized further; the next cut would be the robust
  median pass in `standardize` (a sort per style per day).
- At 8,000 stocks the process peak is set while the simulator builds the
  panel, before the fit starts; the fit does not exceed it. The 2 GB target
  is not met at that size with a 64-bit panel in memory (the panel alone is
  2.1 GB).
- **The fit is at the line, and over it with tables.** Five runs of `bench`
  at 3,000 stocks on 2026-12-20, one after another with nothing else
  started by this session: in memory 28.2, 27.5, 27.4, 27.5, 27.5 s
  (budget 30 s: met, 2.5 s to spare); with all tables written 32.7, 31.0,
  31.0, 31.2, 30.8 s (budget 30 s: **not met**, about 1 s over); peak 1,554
  to 1,598 MB (budget 2 GB); one-day update 0.32 s. The record of
  2026-12-19 was 25.1 and 29.2 s, a single run of 2026-12-20 gave 26.4 and
  29.3 s, and an independent run measured 30.7 to 31.1 s with tables. What
  this round added to the fit is one more 252-day ring (`size_ring`), which
  the profile does not show; the day-to-day spread on this machine (another
  session was working in the same checkout) is larger than that. Nothing
  was optimized. Where the time goes (profile of one run with tables,
  32.4 s): `standardize` 11.4 s in total, of which `_moments` 4.5 s and the
  two row medians 3.5 s; the regression step 3.1 s; writing the tables
  overlaps the fit on a writer thread and adds 3.5 s to the wall clock, of
  which 1.7 s is `fsync` (in `data/atomic.py`, not this stream's). The next
  cuts, in order: one `fsync` per table per month instead of per file
  (lead's file), and the medians by `np.partition` on the counted rows.
- **Lead's round, 2026-12-20 evening.** Three changes, none moving the wall
  clock measurably on a loaded machine. (1) Month tables are written without
  `fsync` (`atomic_open(durable=False)`): they are derived and a refit
  rebuilds them; the state file and `meta.json` stay durable. (2) The writer
  splits a block by month with zero-copy slices instead of `partition_by`
  (writer-thread time for the split 2.7 s to 1.7 s; process peak 1,522 to
  1,546 MB down to 1,399 to 1,437 MB). (3) A grouped `np.partition` median
  was tried and dropped: at 3,780 x 3,000 the row sort takes 0.10 s and the
  grouped partition 0.17 s, so the sort stays. Five runs afterwards: in
  memory 27.9, 28.8, 28.8, 28.7, 28.3 s; with tables 33.6, 32.8, 31.8, 32.1,
  31.6 s; update 0.28 to 0.55 s. **During these runs another program on the
  machine (not this repo) was using about 6.5 of 16 threads**, so these
  figures and probably the earlier ones of the same day are inflated; the
  2026-12-19 record (25.1 and 29.2 s) is the best available quiet-machine
  number. Re-measure on a quiet machine before any further work here. Where
  the writer thread's time goes with tables (one profiled run): frames 6.2
  s, writing parquet 4.9 to 6.8 s, contract checks 3.9 s, month split 1.7 s;
  about 18 s of work overlapping a 28 s fit and adding 3 to 5 s of wall
  clock, which points at contention for cores and memory bandwidth rather
  than at any single step. Compression is not the cost (a month of
  exposures writes in 16 ms under zstd, lz4, snappy or none).
- `bench` uses a simulated panel and so does not time the share reader. Its
  cost is in the panel build: 0.13 s on the stored panel, 0.79 s for the
  3,000 issuers with the most filings over 3,780 days (207,233 rows of
  `share_count`), 1.81 s for 8,000. A call of `counts_on` per day would be
  71 s on the stored panel.
- On the real panel (459 stocks, 4,519 days): panel build 2.8 s (1.5 s
  before the turnover medians of the wrong-scale rule, 1.4 s with the old
  share guard), full fit with tables 13.9 s on 2026-12-20 and 18.1 s on
  2026-12-21 (not traced: to verify), the update path 0.6 s **including building its 14-month input panel from parquet**. The
  panel build at full universe size has not been measured: there is no such
  data yet.
- The 3,000-stock figure holds with the polars cap of four threads, now an
  explicit argument (`polars_threads`, `--polars-threads`,
  `risk.configure_threads`). With one thread per core the first version
  peaked at 2,464 MB with no gain in time: each polars thread keeps its own
  buffers. polars reads the cap once, at first import; a caller that
  imported polars earlier gets a `RuntimeWarning` with the real pool size.
- A worker that only loads forecasts (a backtest) holds one month per table:
  tens of MB.
- `benchmarks/run.py` has `risk_fit_500x3780`, `risk_update_3000`,
  `risk_load_3000` (with `--smoke` sizes), unchanged. The full-size numbers
  above come from `bench`, which is too large for that harness's
  repeat-and-trace loop. No baseline was saved for those scenarios;
  `--check` ignores scenarios without one.

## What consumers need to know

- **Seam.** `StoredRiskSource(RiskStore(folder), dates, sids)` is a
  `RiskSource`. `risk(day)` returns the forecast dated `dates[day - 1]`
  (`lag=1`, decided by the lead): built only from data before `day`.
- **Symbols are security ids.** `FactorRisk.symbols` are `str(sid)` (decided
  by the lead).
- **A stock is covered** on a day when it has a price or a market cap, and
  every covered stock has a row from the first forecast day on. Whether a
  row comes from a fallback rule is in the `coverage` side table
  (`RiskStore.fallback_kind(day)` gives `{sid: "no_cap" | "carried_shares"}`;
  the second is no longer produced);
  `diagnostics` has the counts per day. No schema change was needed.
- **Two market values.** `Panel.cap` is the security's (weights);
  `Panel.size_cap` is the company's (size, book to price, earnings yield).
  They differ on 107,763 stock-days of 46 stored stocks. A panel without
  `size_cap` (the simulator's) uses `cap` for both.
- **A security the forecast does not hold** (first priced on `day` itself
  under `lag=1`) gets a stand-in from `StoredRiskSource`: market, its sector,
  the sector's median specific variance. Each is appended to
  `store.filled` as `(date, sid, reason)`; a backtest should report the
  count. `fill=False` raises `LookupError` instead.
- **Factor count differs by model.** fundamental: 1 + sectors + styles (24 on
  real data). pca: 10 (5 on the small real panel). ledoit_wolf: up to 253,
  because the shrunk matrix is written exactly in factor form. An optimizer
  that compiles its problem for a fixed factor count must handle all three.
- **Baselines are stored weekly by default** (last trading day of the week),
  not daily: Ledoit-Wolf is about 250 rows per stock per day. A daily
  consumer must run `baselines --every 1` and pay for it.
- **Zero sector exposures are not stored.** Read exposures through
  `RiskStore.load` or `exposures_matrix`, not by pivoting the parquet.
- **Baselines have no `factor_return` table**: their factors are re-estimated
  at every fit, so there is no continuous series.
- Stored variances are annual (daily times 252).

## Real data: what the model found (2026-12-20 store, 459 common stocks)

For the data stream. Numbers are from `validate.real_check` and
`realdata.build_panel` on the stored tables.

- **Coverage.** 136,461 of 1,772,890 priced stock-days have no market value
  (7.7%; 12.8% of forecast-day stock-days before, 3.8% now). 126,546 are
  before the issuer's first public count (2009 to 2011), 4,257 a count past
  550 days (17 stocks), 484 refused as on the wrong scale, 5,174 other gaps. No
  common stock is without a count for its whole history (32 were).
- **Other gaps, by security** (a count is public for the issuer, none is in
  force for this security): 1469301 1,723 days 2012-06-27 to 2019-05-03;
  620100 907 days 2010-07 to 2014-02; 157058501 and 157058502 798 days each
  2010-08 to 2018-07; 106798301 439 days 2009-11 to 2011-08; 177217700 127;
  103220800 74; 161892100 69; 1686800 65; 82118900 64; 9223000 61;
  156789200 36; 89512600 13.
- **Counts on the wrong scale that are flagged usable** (requests for the
  data package, each with the rows): 76642100, two filings in thousands
  confirm each other, 2011-02-24 and 2011-05-05, in force 127 days at 1,000
  times; 89772300, a first count of 8.0e10 on 2011-02-08, 53 days; 105147000,
  a first count of 2.9e11 on 2009-08-31, 48 days; 100521000, 1,000 times
  from 2010-11-24 (48 days) and again 2022-11-23 to 2023-05-03 (110 days);
  100573100, 1,000 times too small 2012-03-13 to 2014-03-11 (501 days);
  170792500, a first count of 25,000 shares for 30 days in 2018;
  172868800, a company count of 9.1e9 for 98 days in 2019; 106798300,
  the count of the other class 2009-11-09 to 2011-08-05 (439 days). The
  risk panel refuses the five that are too large (76642100, 89772300,
  105147000, 100521000 both times, 172868800: 484 stock-days, every range
  in full) by the turnover rule, and uses the rest as they are.
- **A reverse split inside a price factor.** 77384000 on 2026-06-29: the
  vendor's factor 0.9535 is a one-for-two reverse split times a
  distribution, and there is no split row. The share count in force stays
  the old one until the next filing, so the market value is about twice
  too large from 2026-06-29 to 2026-07-22, and the backtester leaves a
  holder with 1.907 times the real share count (see
  [backtest.md](backtest.md)). 83344400 on 2016-09-06 (0.955) is a true
  consolidation; no rule in code can tell the two apart.
- **Returns agree with the backtester** on 1,770,426 of 1,770,429
  stock-days; the 3 are flagged days.
- **Bad prints.** 45 stock-days are held out, 3 of them flagged by the data
  layer; 10 returns are not formed because a close is `suspect_price` and
  1,979 because the close before is under 0.10 USD. The largest return
  before the screen is +458% (156789200, 2023-05-19: to verify).
- **Price factors.** 4 stock-days carry a factor and a cash row for one
  distribution; the cash is not added again (see the request in
  [backtest.md](backtest.md)).
- **The stale list of 87 held returns** (190 stocks, 2026-12-19) was
  overwritten by the first run of the consumer pass before it was copied.
  Only its totals survive, in the earlier report.

Requests for the data package (the backtester's are in
[backtest.md](backtest.md)):

1. The wrong-scale counts above. Two rules would catch most: a unit step
   (1,000 or 1,000,000) is not confirmed by a second filing in the same
   unit, and a first count is checked against the day's largest company,
   not 1e13 USD. 100573100 (1,000 times too small) needs the same check
   downward; nothing here can see it.
2. Split the row of 77384000 on 2026-06-29 into a `split` of 0.5 (so that
   `shares.split_rows` restates the count) and the distribution.
3. A panel reader in `data/shares.py` (`counts_panel(table, days, splits)`)
   so that consumers do not each build one. `realdata.share_panel` is a
   candidate: one call of `counts_on`, equal to it on all 4,519 days of the
   stored panel.
4. A flag or a separate column for treasury shares where a filer's count
   includes them; nothing downstream can tell.

## Gotchas

- **Trailing-year fundamentals and moved period starts.** Filers restate
  comparatives with period boundaries shifted by a few days, so two periods
  end on the same day. The first version broke ties by row order and the same
  day's value changed with the rows loaded. Found by the real-panel
  point-in-time check, not by the synthetic fixture (which now has such
  rows). The rule is in `realdata.ttm_events`; the slow reference is
  `tests/risk_fixtures.reference_ttm`.
- **Mostly-missing styles blow up small panels.** A style filled for more
  than half the stocks is switched off for the day (`min_style_coverage`).
  Without it the small real panel gave factor volatilities of 1e15.
- **State is refused, not migrated.** `load_state` raises `StateMismatch` on
  another `STATE_VERSION`, other parameters, or a damaged file: refit. Bump
  the version when a state array changes meaning (now 3: `size_ring`, the
  company values the fit used).
- **A refit swaps folders.** On Windows the swap fails, with the finished
  model kept in `fundamental.new/`, if another process holds a file of the
  old one open. Close the reader and call `store.swap_in`.
- **Mutation list.** The review's 41 hand mutations plus 21 for the guards
  are all caught by the default tests. A new estimator step should come
  with a constructed panel and a closed-form answer in
  `tests/test_risk_closed_form.py`, not a threshold on a simulated market.
- **Sids must ascend** in a panel that is written to tables (the contract
  order is produced directly, without a sort).
- **`check_history` compares three things** over the trailing 252 days:
  returns, the security's cap and the company value (`size_cap`, or the cap
  where a panel has none). A sibling class's count revised is a refusal.
- **The wrong-scale rule depends on the universe** (`untraded_giants`: the
  day's 50 largest, at least 100 market values, turnover under 5e-5 of the
  value over 63 days). The nearest accepted name on the stored panel is
  106798301 at 4.5 times the threshold; every other is at 30 times or
  more. A universe with thinly traded large listings (foreign lines,
  closely held companies) would need the threshold looked at again. It is
  counted and each refused range listed in the fit's `panel` summary
  (`caps_refused_spans`).
- **The panel's returns must stay the backtester's.** A change to how
  either reads an action row needs the other changed too;
  `validate.backtest_return_check` and
  `test_the_panels_returns_are_the_backtesters` hold them together.
- **Tests.** `tests/test_risk_*.py`: about 7 s of test time by default, 36 s
  more with `-m slow` (the validation harness on two fixed seeds, which is a
  regression pin and not the gate; the command tests; day-by-day update;
  the slow point-in-time reference).
- On Windows set `PYTHONIOENCODING=utf-8` before printing polars frames.

## Not done

- No accuracy result on real stocks (459 survivors). Bias statistics and
  forecast-against-realized tracking error on real data, which the M4 gate
  asks for, wait for the backfill (it resumes 2027-01-01). The gate is open.
- Eigenfactor adjustment: left out by decision; the error it targets is the
  `min_variance` rows.
- Sector and security-type history: both are current-state (look-ahead in
  sector and universe membership only).
- Half-lives, winsorizing, the return screen and the estimation universe are
  "to verify" on the full panel.
- Plan text says weekly regressions; the model runs daily ones, as the M4
  brief asked.
- Panel build time and memory at full universe size: not measurable yet.
