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
  (returns held out, with reason) and `share_counts_not_accepted.csv`
  (filings corrected, waiting or replaced). These are for the data stream.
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
  yet because 190 stocks say nothing. Until then the M4 gate is open.

## Layout

    src/openharvest/risk/
      stats.py        return screen, standardize, impute, constrained WLS, Newey-West, PSD subtraction, shrinkage
      panel.py        Panel: (days, stocks) arrays every model consumes
      fundamental.py  the factor model as recursions over a State; fit(), run(), check_history()
      baselines.py    PCAModel, ShrinkageModel (Ledoit-Wolf), no state
      store.py        state file, contract and side tables, staging and swap, RiskStore, StoredRiskSource
      pipeline.py     fit/update/baselines to disk, forecast-history check, reports
      realdata.py     Panel from the stored tables, point in time; share_events
      simulate.py     synthetic market with known truth (styles, regimes, churn)
      portfolios.py   test portfolios in factor form (min variance, tracker)
      evaluate.py     walk-forward scoring: bias, Q-like, forecast against truth
      validate.py     the harness and its report

## Measured (this machine, 16 threads, polars capped at 4; `bench`, 2026-12-19)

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
- On the real panel (190 stocks, 4,519 days): full fit with tables 10.8 s;
  the update path 0.3 s **including building its 14-month input panel from
  parquet**. The panel build at full universe size has not been measured:
  there is no such data yet.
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
  (`RiskStore.fallback_kind(day)` gives `{sid: "no_cap" | "carried_shares"}`);
  `diagnostics` has the counts per day. No schema change was needed.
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

## Real data: what the model found

For the data stream; details in `data/risk/reports/`.

- **Ten securities typed common stock never have a share count** and are
  covered by the fallback only: sids 1469301, 4661901, 6788700, 6788701,
  10049300, 88698201, 106798301, 127102400, 132680100, 165204401. Two
  causes. Issuers with more than one share class have `SharesOutstanding`
  attached to one sid of the company and none to its siblings. And some
  issuers report shares only per class, with a dimension, which the
  company-facts source does not carry: they have no `SharesOutstanding` rows
  in shares at all. One (127102400) has five share facts in its whole
  history.
- **A count of one class against the price of another** (106798300) and
  **an all-class total against one class** (165204400 from 2014-04) give
  caps wrong by a constant factor that nothing in the risk package can see.
- **Bad prints.** 87 stock-days are held out, 26 of them flagged by the data
  layer; the largest was +119,850%. All are in `excluded_returns.csv`.
- **Share filings**: 16 unit errors, 28 jumps that waited for confirmation
  (23 confirmed), 4 first counts replaced (pre-listing stubs).
- Wanted from the data layer: a share count per security rather than per
  company, and a plausibility flag on counts (against the previous count and
  against equity or revenue per share).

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
  the version when a state array changes meaning (now 2).
- **A refit swaps folders.** On Windows the swap fails, with the finished
  model kept in `fundamental.new/`, if another process holds a file of the
  old one open. Close the reader and call `store.swap_in`.
- **Mutation list.** The review's 41 hand mutations plus 21 for the guards
  are all caught by the default tests. A new estimator step should come
  with a constructed panel and a closed-form answer in
  `tests/test_risk_closed_form.py`, not a threshold on a simulated market.
- **Sids must ascend** in a panel that is written to tables (the contract
  order is produced directly, without a sort).
- **Tests.** `tests/test_risk_*.py`: about 7 s of test time by default, 36 s
  more with `-m slow` (the validation harness on two fixed seeds, which is a
  regression pin and not the gate; the command tests; day-by-day update;
  the slow point-in-time reference).
- On Windows set `PYTHONIOENCODING=utf-8` before printing polars frames.

## Not done

- No accuracy result on real stocks (panel too small). Bias statistics and
  forecast-against-realized tracking error on real data, which the M4 gate
  asks for, wait for the backfill. The gate is open.
- Eigenfactor adjustment: left out by decision; the error it targets is the
  `min_variance` rows.
- Sector and security-type history: both are current-state (look-ahead in
  sector and universe membership only).
- Half-lives, winsorizing, the return screen and the estimation universe are
  "to verify" on the full panel.
- Plan text says weekly regressions; the model runs daily ones, as the M4
  brief asked.
- Panel build time and memory at full universe size: not measurable yet.
