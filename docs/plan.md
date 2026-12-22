# Plan

This is the full build plan. It is written to be run by several agent sessions
over several days, with one lead session integrating. Three companion documents
carry the detail:

- [engineering.md](engineering.md): the quality bar, the pass protocol every
  component goes through, and the latency, memory and failure budgets.
- [ui.md](ui.md): what the front end is, its stack, and its design standard.
- [agent/workstreams.md](agent/workstreams.md): who owns which files, how
  sessions hand work over, and how many run at once.

Current state is in [agent/status.md](agent/status.md). Sizes below are
estimates in agent-days of focused work. They are guesses, not commitments.

## What "done" means for the whole project

1. One command rebuilds every published number and figure from raw data, on a
   clean clone, and a second run gives the same numbers.
2. Every component has passed the five passes in
   [engineering.md](engineering.md) and meets its budget, or the miss is
   written down with the measurement.
3. The study answers the six questions in [design.md](design.md), with data
   gaps counted and stated next to each result.
4. The study site and the workbench meet [ui.md](ui.md) and have been signed
   off by the owner.
5. A reviewer with no context can clone, install, run the synthetic pipeline
   and the test suite in under ten minutes.

## Milestones

Each milestone ends at a gate. A gate is a list of checks that either pass or
do not. Work does not move past a gate on a promise to fix something later.

| # | Milestone | Size | Needs | State |
|---|---|---|---|---|
| M0 | Foundations and contracts | 1 day | nothing | built 2026-12-18; UI brief moved to M7's first step |
| M1 | Data foundation | 3 days, plus backfill wait | M0 | merged 2026-12-19; gate open: price backfill running (index members first), 23 of 34 test companies priced end to end |
| M2 | Engine completion | 2 days | M0 | merged 2026-12-18 |
| M3 | Index | 1 day | M1 | waiting for the backfill's index members |
| M4 | Risk model | 3 days | M0; real data from M1 | merged 2026-12-19; gate open: no real-data accuracy until the panel is full |
| M5 | Optimizer | 3 days | M0, M2 | merged 2026-12-19 |
| M6 | Backtester and study runner | 2 days | M2, M5 | merged 2026-12-19 on synthetic data (pull request 14); no real-data run yet |
| M7 | API and workbench | 4 days | M0; live data from M6 | merged 2026-12-20 (pull request 18) on synthetic results |
| M8 | Study, write-up, study site | 3 days | M3, M4, M6 | merged 2026-12-21 on synthetic markets (pull request 21), reviewed the same day; real-data run waits for M3 |
| M9 | Hardening and release | 2 days | all | |
| M10 | Optional: MCP server | 1 day | M6 | |

About 24 agent-days. One stream session works at a time alongside the lead,
so the milestones run in sequence and that is also roughly the elapsed working
time. It does not count the price backfill, which may be limited by the price
source rather than by effort (see "Owner decisions").

### M0: Foundations and contracts

Done by the lead session alone, before any parallel work starts, because every
other stream builds against what it fixes.

- **Data contracts.** One module, `schemas.py`, defines every table that
  crosses a module boundary: column names, types, units, keys, sort order and
  null rules. Tables: `security`, `ticker_history`, `price_daily`,
  `corporate_action`, `fundamental_pit`, `index_membership`, `exposure`,
  `factor_return`, `factor_cov`, `specific_risk`, `run`, `trade`,
  `lot_snapshot`, `realization`. Written up in `docs/contracts.md`.
- **Identity.** Securities get a stable integer id (`sid`) assigned by the
  security master. Tickers and names are attributes with date ranges, never
  keys.
- **Module interfaces.** Typed protocols for the four seams: data to risk,
  risk to optimizer, ledger to optimizer, optimizer to backtester. Each seam
  gets a synthetic implementation so streams can build before real data exists.
- **Synthetic factor market.** Extend `synthetic.py` so returns come from a
  known factor structure. The risk model can then be tested against the truth.
- **Benchmark harness.** `benchmarks/` with fixed scenarios, a recorded
  baseline per machine, and a command that fails when a budgeted number
  regresses.
- **Baseline measurements.** Time and peak memory for the ledger at realistic
  event counts. This decides whether a fast ledger path is needed at all.
- **CI hardening.** Strict type checking, branch coverage with a floor on the
  ledger, a synthetic end-to-end run, and a move from direct commits to
  branches and pull requests with required checks.
- **UI design brief.** The first deliverable of the UI stream, reviewed by the
  owner before any screen is built ([ui.md](ui.md)).

Gate: contracts merged; every seam has a synthetic implementation and a test;
benchmark command runs in CI; baseline numbers recorded in `engineering.md`.

### M1: Data foundation

- **Security master.** Keyed by SEC company id, with share classes, a
  ticker-history table, listing and delisting dates and reasons. Built from the
  SEC company list, filing headers and the nightly symbol snapshots.
- **Prices.** Two independent sources behind one adapter interface, raw files
  kept immutable, a reconciliation step that flags disagreements above a
  tolerance instead of picking a winner silently. Splits and dividends stored
  as events; adjusted series derived, never stored as truth.
- **Reused tickers.** A ticker lookup returns the security that held the
  ticker on that date. The known failure case (an acquired company whose
  ticker was reissued) becomes a regression test.
- **Point-in-time fundamentals.** Every fact carries the date it became
  public. Restatements are kept as later rows, not overwrites.
- **Corporate actions.** One table for splits, cash and stock dividends,
  mergers, spin-offs, ticker changes and delistings, with the terminal value
  for each delisting.
- **Data quality report.** Coverage by year, gaps, reconciliation
  disagreements, survivorship counts. Generated, not hand-written, and
  published with the study.
- **Collector hardening.** Retries with backoff, atomic writes, a staleness
  alarm when a night is missed, a disk-space check, and an off-machine backup
  that is verified by hash.

Gate: any (security, date) lookup is unambiguous; the 34-company delisting
test set from the spike resolves end to end; reconciliation and coverage
numbers are in the quality report; a full load of the price panel meets its
budget.

### M2: Engine completion

- Dividends, return of capital, cash and stock mergers, spin-offs with basis
  allocation, ticker changes, delisting and worthless securities, each as a
  ledger event with a worked example, a reference-model rule and a doc row.
- Export of open lots to arrays for the optimizer, with the wash-sale
  restrictions as masks.
- Tax-rule citations in [tax-rules.md](tax-rules.md) checked against primary
  sources.
- Performance pass against the baseline from M0. A fixed-point fast path is
  built only if the profile shows the exact ledger is a real share of backtest
  time. If built, the exact ledger stays as the oracle and the two are compared
  on every generated case.

Gate: differential and property tests cover every event type; mutation checks
catch a change to any rule; ledger budget met.

### M3: Index

Top-500 by market value, rebuilt quarterly, from M1 data only. Compared with a
public large-cap total-return series; the tracking gap is decomposed into
float adjustment, membership differences and data gaps.

Gate: index level and membership reproducible from one command; gap reported
by year.

### M4: Risk model

- Exposures: market, sectors from SIC codes, and the style factors in the
  design, each standardized with documented outlier handling.
- Daily weighted regressions in closed form, factor covariance with
  exponential weighting and a Newey-West correction, shrunk specific risk.
- Two baselines: a statistical PCA model and Ledoit-Wolf shrinkage.
- Covariance is always carried in factor form (exposures, factor covariance,
  specific variances). A dense stock-by-stock matrix is never built in a hot
  path.

Gate: on the synthetic factor market the model recovers the known factor
covariance within a stated error; on real data, bias statistics and
forecast-against-realized tracking error are reported for all three models;
full-history fit meets its budget.

### M5: Optimizer

- Lot-level convex problem: tracking error in factor form, tax on realized
  gains by lot and holding period, trading cost, wash-sale masks from the
  ledger, drift and turnover bounds.
- Problem construction is compiled once and re-used with new numbers each
  week, so setup time is not paid on every solve.
- Name cap: exact mixed-integer solves on small cases, a heuristic at full
  size, and the measured gap between them.
- A failure ladder: retry with adjusted settings, then a second solver, then
  hold. Every step down the ladder is counted and reported. Nothing fails
  silently.

Gate: KKT and feasibility checks pass; exact solves match on small cases; the
tax the optimizer predicts equals the tax the ledger books when the trades are
replayed; solve-time budget met at 500 names.

### M6: Backtester and study runner

- Weekly decisions, daily marking, cash flows, all M2 corporate actions, index
  rebuilds.
- Conservation checks run at every step in every run, not only in tests.
- A runner that fans a grid of runs across processes, shares the price and
  risk panels read-only between them, checkpoints each run and resumes after a
  crash.
- Each run writes a manifest: code version, input hashes, parameters, solver
  versions, fallback counts.

Gate: a zero-tax run reproduces plain index tracking; a no-harvest run matches
the baseline; a killed study resumes without redoing finished runs; single-run
and full-study budgets met.

### M7: API and workbench

Described in [ui.md](ui.md). A read API over study results and a small set of
compute endpoints (propose a rebalance, explain drift, harvest candidates),
and the workbench front end over them. The design system and screens are built
against fixtures from M0 onward and switched to live results after M6.

Gate: every budget and checklist item in `ui.md` passes; owner sign-off on
each screen.

### M8: Study, write-up, study site

One command per figure; the six results in [design.md](design.md); the methods
paper; the study site built from the same outputs. Each result is shown with
its sensitivity to cost assumptions and to survivorship gaps.

Gate: clean-clone rebuild matches published numbers; every claim in the
write-up traces to a run manifest.

### M9: Hardening and release

- A full review by fresh sessions that did not write the code: correctness,
  then security, then performance, one at a time, findings fixed and
  re-reviewed.
- Fault injection: kill processes mid-run, corrupt an input file, drop a
  network source, fill the disk. Each must fail loudly and recover.
- Dependency audit and licence check. Install and quick-start tested on
  Windows, macOS and Linux.
- The publication checks below, again.

## Order of work

Streams and their file ownership are in
[agent/workstreams.md](agent/workstreams.md).

One stream session runs at a time. Within a wave the streams do not depend on
each other, so they run in the order listed and the order can change if one is
blocked.

| Wave | Streams, in order | Unblocks |
|---|---|---|
| 0 | Lead: M0 | everything |
| 1 | Engine (M2), then Data (M1), then UI design brief and system | M3, M5 |
| 2 | Optimizer (M5), then Risk (M4, synthetic first), then Index (M3, when M1 lands) | M6 |
| 3 | Backtester (M6), then API and workbench screens on fixtures (M7) | M8 |
| 4 | Study (M8), then workbench on live results (M7) | M9 |
| 5 | Hardening (M9) | release |

Real data arrives part-way through. Streams that need it start on the
synthetic market and switch over; none of them waits. Price downloads run in
the background while another stream works.

## Owner decisions

Work continues on defaults where one exists. These are the choices that are the
owner's.

| Decision | Default until told otherwise | Why it matters |
|---|---|---|
| Pay for a price-data plan for a month or two | Stay on the free tier; backfill index members first | The free tier's symbol cap (to verify) is the main schedule risk; a paid month could turn a wait of months into days |
| How many sessions run at once | One stream session plus the lead (owner, 2026-12-11) | More is faster and uses the usage allowance faster |
| Backup location for collected data | None yet | Nightly snapshots cannot be re-created |
| UI design brief | Needs sign-off before screens are built | Rework is expensive after that |

## Risks

| Risk | Sign | Response |
|---|---|---|
| Price history incomplete for delisted names | Coverage below target in the quality report | Second source; report the gap and its effect on each result rather than hide it |
| Reused tickers return the wrong company | Reconciliation or continuity check fails | Resolve by security id and date; regression test on the known case |
| Fundamental model no better than the baselines | M4 comparison | Report it; use the best model in the optimizer; the comparison is itself a result |
| Optimizer too slow for the study grid | M5 budget missed | Factor form, compiled problem, lot pruning with a proven bound, then a first-order solver |
| Name-cap heuristic far from exact | Gap on small cases | Report the gap; tighten with a better relaxation before scaling up |
| Results sensitive to cost assumptions | M8 sensitivity runs | Publish the sensitivity as a headline result |
| Parallel sessions collide | Merge conflicts, broken main | File ownership, contracts first, required CI on every pull request |
| Novelty claim wrong | Prior-art recheck | Recheck before the write-up; reword to what is actually new |

## Publication

The repository went public in December 2026 with results on synthetic markets
only; the owner cleared it. Checked before that, and again before the
real-data results are added:

- The prior-art comparison in [design.md](design.md).
- No price or dividend of a source that bars redistribution is quoted.
- Tax-rule citations carry a status; the README says this is not tax advice.
- Files, commit history and CI logs hold no keys or contact details.

The history was rewritten once, for publication, to remove contact details
and a few quoted vendor prices. Pull requests from before then, and the
commits that run manifests name, are in the private original.
