# Backtest and study stream (M6)

Hand-over note. The timeline of a day, every stated rule, the tax
conventions, the measured numbers and the limits are in
[../backtest.md](../backtest.md); this note is how the code is put together,
how to run and check it, and what the next stream needs to know.

## What exists

`src/openharvest/backtest/`:

- `market.py`: the `MarketSource` and `IndexSource` protocols and their
  array-backed forms. `resolve()` is the one place an action row is read: it
  turns each security-day's rows into `Step`s under `PanelRules`.
  `holder_outcome()` walks steps to a return; `returns_from()` does that for
  the whole panel; the engine's `_apply` books the same steps.
  `check_actions()` is the separate pass of closes against raw rows.
  `build_panel()` puts these together into a `MarketPanel`; `build_index()`
  makes a `TableIndex` from an `index_membership` table. `StaticRisk` is a
  constant `RiskSource`; `align_risk()` fills in securities the model does
  not cover.
- `synth.py`: `SynthSpec` and `make()`: the synthetic market with every
  action kind, same-day pairs of every combination (`same_day`), securities
  that stop pricing with no row (`quiet_endings`), spin-off children that
  start trading late (`late_children`), late listings, exits and a top-N
  index rebuilt on a schedule. `plain()` is the same with no actions.
- `spec.py`: `TaxConfig`, `RunConfig` (among it `min_trade`, `fill_lag`,
  `refuse_flagged`), `Flow`, `Recurring`, `StrategySpec`, `MarketSpec` (with
  `version` for file-backed markets), `RunSpec`. Plain values that
  round-trip through JSON; `RunSpec.run_id()` is the hash of the canonical
  JSON.
- `strategies.py`: `IndexTracker`, `NoHarvest`, `ThresholdHarvest` (wraps
  `smoke.ThresholdOptimizer`), and `make()` which also builds
  `TaxAwareOptimizer` and gives all four the run's `min_trade`. Shared
  helpers: `settle()`, `raise_cash()`, `concentrate()`, `predict()`.
- `engine.py`: `Engine`: the daily loop, `_apply` (steps into ledger calls),
  tax settlement, `_decide`, `_fill` (a late list restated and scaled),
  `_book`, the conservation checks, checkpoints, and `_finish()` which builds
  the tables from the ledger. `State` is everything a checkpoint holds.
  `plan_trades()` restates the share-grid rounding of `lotbook.apply_trades`
  on purpose, so the two can be compared.
- `taxes.py`: `year_tax()`, `chain()` (years with carryforwards), `Mirror`
  (running sums over the ledger's realizations), `liquidation()`.
- `tables.py`: `RUN_TABLES` and `REPRODUCIBLE`; the contracts themselves are
  in `schemas.py`.
- `run.py`: `execute()`: spec in, finished folder out. `pin()` (data version
  into the spec), `inputs_hash()`, resume, the manifest, `FAILED.json`,
  `verify()`.
- `panels.py`: `save()` and `load()` of a prepared market as `.npy` files
  for memory mapping, with the checks on load. `Sources`.
- `stored_risk.py`: `StoredRisk`, the stored risk model on a market's
  calendar, with a content fingerprint and the first-day rule.
- `real.py`: the read-only adapter over the stored price and action tables.
- `proc.py`: peak memory, git version, package versions, thread settings,
  physical cores, whether a process exists.

`src/openharvest/study/`: `grid.py` (`StudySpec`, the `small` and
`representative` presets) and `runner.py` (`run_study`, `classify`,
`status`, `collect`, the lock, the worker pool).

Tests, by file: `test_backtest_examples.py` (one worked example per flow),
`test_backtest_actions.py` (same-day pairs, unpriced receipts, quiet
endings, id changes, flagged distributions, the check of closes against
rows), `test_backtest_tax.py` (each tax rule, the ties between cash, records
and tax, and the second-opinion differential), `test_backtest_rules.py` (the
other stated rules and each conservation check with an injected violation),
`test_backtest_fill.py` (late fills), `test_backtest_gate.py` (zero-tax
tracking, the leak gate over 24 markets, forecast against realized tracking
error, the never-sell baseline, reproduction), `test_backtest_resume.py`
(checkpoints, kept runs, panel stores, data versions, threads),
`test_backtest_stored_risk.py`, `test_backtest_properties.py` (hypothesis),
`test_backtest_real.py` (the adapter on an invented store),
`test_backtest_budget.py` (slow, off CI), `test_study_runner.py` (grids,
states, resume, failures, damage, collection, locks, killed workers, a dead
parent, the golden file `tests/study_golden.json`). Shared fixtures:
`tests/backtest_fixtures.py` (`hand_market`, the `Scripted` strategy).

## How to run it

    uv run pytest tests/test_backtest_*.py tests/test_study_*.py          # 36 s
    uv run pytest tests/test_backtest_*.py tests/test_study_*.py -m "slow or not slow"   # 3 minutes
    uv run python -m benchmarks.run --backtest          # full-size runs, about 2 minutes
    uv run python -m benchmarks.run --backtest --only study_tenth_144    # one market of the grid
    OPENHARVEST_UPDATE_GOLDEN=1 uv run pytest -k golden # after an intended change

## Gotchas

- **The ledger is the only book.** The engine's `State` holds running totals
  (cash, expected shares per security, cost paid, capital returned,
  proceeds) only so that `_check_exact` has something independent to compare
  the ledger with. Do not read a position or a basis from them.
- **Order inside a day matters** and is fixed in `_step`: actions, marks,
  value check, flow, tax, fill, decision, exact checks. The value check runs
  before flows and trades because those are not returns.
- **Change an action's meaning in `resolve`, nowhere else.** The returns and
  the bookings both follow its steps. `_apply` only translates a step into
  ledger calls; if it needs a number that is not on the step, put it on the
  step.
- **A day's steps are ordered across securities** (`market._ordered`):
  exchanging securities first (targets before their acquirers), so a target's
  holders take the acquirer's split and dividend of that day; then the
  rest; spin-off receipts last, so a child received does not take its own
  split or dividend. A
  flagged distribution on a security that also has a spin-off that day and
  is itself received by another holder that day is not handled; the value
  check would stop the run.
- **`Mirror` is incremental.** It reads only new realizations and keeps the
  ones inside their wash-sale window as a tail. A later purchase can change
  those; the engine notices through the basis identity and calls `reread`.
- **Negative cash:** `apply_trades` is called with `cash=max(cash, 0)`, so a
  list on such a day may sell but not buy.
- **Strategies must take their rates, cost and floor from the run.**
  `strategies.make` passes them and refuses a strategy-level `min_trade`.
- **The index moves at the close of the effective day.** `weights(day)` on a
  rebuild day already returns the new weights; the day's index return was
  earned on the old ones.
- **The fixtures default to the `unlimited` convention** (`run_hand`,
  `engine_for`), because the worked examples state their tax that way. The
  product default is `netted`.
- **`forecast_te_mean` is not what realized tracking error should equal.**
  `forecast_te_rms` is (see the doc).
- **Windows:** worker processes are spawned; anything sent to one must
  pickle, and only the run spec and a folder path are sent (a `StoredRisk`
  refuses to pickle on purpose). Renaming a run folder can fail for a moment
  while a scanner holds a file (`_replace_folder` retries).
  `peak_private_mb` is Windows-only.
- **Thread variables only bind libraries loaded after they are set.** That
  is why the command lines restart themselves once, and why the size of the
  polars pool is recorded beside the variables.
- **Fault injection** for tests lives in the worker, not the engine:
  `OPENHARVEST_FAULT=<run_id>:<day>:<marker path or "always">`.
- **The hygiene test** rejects any tracked 32-character hex string: keep
  full hashes out of fixtures and docs (run ids are 12 hex digits).
- **A checkpoint is a pickle** of `State` and the optimizer behind a
  checksum and an identity header. It is ignored, with a note, when either
  does not match. `CHECKPOINT_VERSION` is 3 since the state gained
  `cashed_out`, `suspect_prices` and `factors_restated`; an older
  checkpoint is not used and the note says "written by another version of
  the code", not "damaged".
- **A decision's names are counted once.** `_prices` and `_risk` take
  `count=False` when a delayed list is filled (`fill_lag = 1`).
- **`min_open_price` is in `RunConfig`** (default 1.0), so it is in every
  run id. Adding it re-keyed `tests/study_golden.json`: 8 runs, 240 fields
  unchanged, ids only.
- **Source suffixes are the data layer's vocabulary**, matched in
  `market.py` by suffix: `suspect_distribution`, `suspect_price`,
  `adjustment_factor`, `distribution_confirmed`, `confirmed_special`. A new
  one there needs a rule here.
- **`build_panel(..., suspect=)`** takes the suspect (day, security) pairs;
  `real.load_market` supplies them. A caller that builds a panel from a
  price frame itself must pass them or the closes are used.

## Measured

Reference machine, 8 physical cores, 16 logical. Detail and method in
`../backtest.md`.

| What | Result | Budget |
|---|---|---|
| Tax-aware run, 500 stocks, 15 years, weekly | 57.9 s (optimizer 40.5 s), 389 MB | 3 minutes, 2 GB |
| Threshold run, same size | 12.6 s, 388 MB | |
| Resume from a checkpoint at four fifths | 3.8 s, one day redone | |
| Representative study, 1,440 runs, 8 workers | 66 minutes; workers 3.2 GB private (6.4 GB with mapped panels), parent 1.3 GB; no failures | 2 hours, 12 GB |
| One market of it (144 runs) on 4 / 8 / 16 workers | 685 / 411 / 271 s | |
| Small study, 32 runs, then started again | 9.9 s, then 0.9 s (all 32 kept after verification) | |

Findings worth knowing before reading results:

- After-tax advantage over never selling, `netted`: about +15 bp a year
  from tax for every harvester (sd 10 over 10 markets), pre-tax part not
  different from zero (sd 15 to 22). One market can show either sign.
  `unlimited` is 150 to 200 bp and is an upper bound.
- Realized tracking error is 4% to 8% above the root-mean-square forecast
  and up to 23% above the mean forecast. Compare with `forecast_te_rms`.
- `tax_aware` holds on 0.2% of decisions, all after the April tax payment
  leaves cash negative and the optimizer's rounded list does not cover it.
  The account is then slightly borrowed for days (19 at the longest). This
  is the optimizer's to fix; the engine counts it.
- Sixteen workers are 1.5 times faster than the default eight here, for
  twice the memory.
- The threshold rule's pro rata spending removes its cash (0.6% of value)
  but does not lower its tracking error (146 to 176 bp, not resolved on
  three markets).

## Mutation pass

By hand with a scratch script; there is no mutation tool in the repo. Each
mutation is one edit, run against this stream's tests, then reverted.

48 mutations this round: the 13 the reviewer found alive in the first
version, and 35 new ones on what this round added (neutralised days,
checkpoint and store verification, study states, the proceeds and yearly
ties, late fills, the lock, the stored risk model, ratio checks, the order
of receipts). 46 are caught by the default tests, all 13 of the reviewer's
among them. The two that are not:

- *Workers do not watch their parent*: caught only by the slow test
  `test_a_worker_leaves_when_its_parent_is_gone`, which starts and kills
  real processes.
- A control that changes nothing (`cash -= 0.0`), there to show the script
  reports a survivor when there is one.

One mutation (the threshold rule's pro rata spending switched off) was
caught only by the golden file; it now has a worked example of its own.

## Gaps and what the next stream needs

- **One smoke run on real data, 2026-12-20, and no result.** Folder
  `data/runs/smoke_2026-12-20_survivor_biased_not_a_result/`; counters and
  what broke are in `../backtest.md` ("A smoke run"). The script was a
  scratch file: `real.sources` with an `index_membership` parquet built
  from the top 250 stored common stocks, `risk_model="fundamental"`, then
  `run.execute` per strategy. The real index (M3) does not exist and the
  store is 483 survivors until 2027-01-01.
- **Requests for the data package** from that run and the fixture work:
  1. Acquirer prices for stock mergers whose acquirer has an id and no
     usable price: 7 in the store (2 in the smoke window). Six acquirers
     have no price rows at all (170160500, 90183200, 189526200, 73271700,
     71507200, 179204400). The seventh is a continuation the data layer
     should carry: 133994700 merges into 81382800 on 2019-12-05 and
     81382800's own prices stop on 2019-12-04, the day before its ticker
     changed with the merger; the company trades on. Its holders are closed
     out by the stale rule and the target's are cashed out. Until then each
     is a taxable cash-out (`docs/tax-rules.md`).
  2. `tiingo:adjustment_factor` rows that are true share restatements
     should be typed as such: candidates by size and date are five rows
     with factors 1.265 (3610400, 2001-02-27, a merger exchange ratio),
     1.11 (88218400, 2001), 1.4925 (88461400, 2003), 2.2637 (149090600,
     2010) and 1.395 (187407100, 2022), to verify against filings. The
     backtester pays them as capital, which keeps the value and gets the
     share count wrong.
  3. Split the factor row of 77384000 on 2026-06-29 (0.9535) into a
     `split` of 0.5 and the distribution. As stored the holder has 1.907
     times the real share count and the risk panel's market value is twice
     too large for 17 days.
  4. A factor row and a cash row for one distribution on one day (5 in the
     store) should be one row. The backtester and the risk panel each skip
     the cash by a 10% match.
  5. The 64 security-days `check_actions` still lists (`panel_reports.json`
     in the run folder).
- **Stand-in risk rows are split by cause** in the counters
  (`risk_rows_filled_not_yet_priced`, `_after_last_price`, `_never_priced`,
  `_while_priced`). Only the last can matter to a trade; in the smoke run
  it is 73, all one delisted security between scattered quotes.
- **`evidence_caveat`** is the manifest field (also in `sources`) that says
  what a run may be used for: null for a synthetic market, the sentence
  `real.SURVIVOR_BIASED` for a real market unless its options carry
  `store_complete: true`. The command prints it first. The API and the
  workbench should read this field and show it wherever a number from the
  run is shown; nothing else marks a real run as not a result.
- **`min_open_price` stays 1.0** (decided by the lead). The M3 index must
  apply the same floor when it is rebuilt, or a tracker cannot hold what
  the index holds.
- **`factors_restated` in the manifest** lists every vendor factor applied
  to a held share count. Read each: one of the two in the store is wrong.
- **Not exercised on real data**: a suspect close on a held name, the price
  floor, a receipt with no price. Fixture tests only.
- **`DAILY` and `TAX_YEAR` are in `schemas.BACKTEST_TABLES`, not in
  `schemas.TABLES`**, because `tests/test_schemas.py` (the lead's) wants a
  worked example for every table in `TABLES`. They are in the generated
  `docs/contracts.md`. Folding them into `TABLES` needs two examples there.
- **Costs are one proportional rate.** A per-stock cost is still deferred in
  `apply_trades`.
- **Checkpoint cost grows with the run** (the whole ledger is pickled). A
  ledger that can save only what is new would remove it.
- **The single-run budget test is skipped on CI** (timing on shared
  runners); it runs with `-m slow` locally. The benchmark's smoke run is on
  CI.
- **The golden file** is produced on Windows; the optimizer's rows are held
  to 1% because a solver sits in the loop.
- **Late fills** are one day, at the close. A wash-sale purchase that
  becomes one between decision and fill is dropped by rule, but no test
  builds that case (it needs a loss booked by a corporate action in between
  on a security that stays tradable).
- **The stream's default tests take 36 s**, against a target of about 10 s
  added to the default suite. No one test is over 3.3 s; it is 165 tests,
  most of them a full small run each. The candidates to mark slow, if the
  time matters more: the 24-market leak gate (3.2 s), the golden study
  (2.5 s), the two tracking-error ratio tests (2.3 s).
- **`tax_aware` holds when a tax payment leaves cash negative** (see
  Measured). The optimizer's rounded list does not raise enough and its own
  gate refuses it. Needs a fix in `optimize/`: round sales up, or fall back
  to the forced-sale path, when cash is negative.
