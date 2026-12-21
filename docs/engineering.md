# Engineering standard

The bar is a production research system at a quantitative firm: correct first,
measured second, fast third, and honest about what is not known. This document
sets the passes every component goes through and the budgets it must meet.

## Principles

1. **An oracle for everything that matters.** Each core component has a slow,
   obviously correct reference, and the real implementation is compared with
   it on generated inputs. The ledger has one already. The optimizer gets
   exact solves on small cases; the risk model gets a synthetic market with a
   known answer; the fast paths get the slow paths.
2. **No optimization without a measurement.** A profile or benchmark shows the
   cost before code is made faster, and shows the gain after. The numbers go in
   the pull request.
3. **Fail loudly, recover deliberately.** No silent fallback, no swallowed
   exception, no defaulted missing value. A fallback is a designed, counted,
   reported path.
4. **Point-in-time or it is wrong.** No computation may read a value before
   the date it became public. This is tested, not assumed.
5. **Reproducible by construction.** Same code, same inputs, same numbers.
6. **State what was not verified.** "To verify" in the docs is a normal,
   expected marker. An unmarked claim is a checked claim.

## The five passes

Every component in [plan.md](plan.md) goes through these in order. A component
is not done until all five are recorded in the table at the end of this file.

| Pass | Question | Evidence required |
|---|---|---|
| 1. Correct | Does it give the right answer? | Reference implementation or closed-form cases; property tests; worked examples; mutation checks on the rules |
| 2. Measured | What does it cost? | Benchmarks at realistic size checked in; CPU profile; peak-memory profile; numbers recorded |
| 3. Optimized | Does it meet its budget? | Before and after numbers; the change that produced them; budget met or the miss explained |
| 4. Hardened | How does it fail? | A written list of failure modes; a test or injected fault for each; recovery path exercised |
| 5. Reviewed | Would someone else sign it? | Review by a fresh session that did not write it, working from the code and not from the author's summary; findings fixed and re-checked |

Passes 2 to 4 are repeated when a later change touches the hot path. Pass 5 is
repeated before release (M9).

## Budgets

These are targets set before measurement. M0 records the baselines; a target
that turns out to be wrong is changed here with the reason, not quietly missed.
The reference machine is the owner's desktop; CI runners are slower and get
looser limits.

### Latency

| Operation | Target |
|---|---|
| Read prices for one use through `scan_prices` (a year, or a few columns of the whole panel) | under 1 s; measured 0.04 to 0.38 s at 51.8M rows. A full sorted, validated `load_prices` takes 4.8 s and 10.5 GB there, so it is for tests and small panels only |
| Any (security, date) identity lookup | under 1 ms |
| Risk model, full-history fit | under 30 s |
| Risk model, one-day incremental update | under 2 s |
| Optimizer solve, 500 names, about 3,000 lots, no name cap | median under 300 ms, 99th percentile under 1 s |
| Optimizer solve with name-cap heuristic | under 3 s |
| One 15-year weekly backtest | under 3 min |
| Full study grid | under 2 h using all cores |
| Synthetic end-to-end run in CI | under 60 s |
| Test suite, default selection | under 60 s |
| API read, cached | 95th percentile under 50 ms |
| API compute (propose a rebalance) | 95th percentile under 1.5 s |

Front-end budgets are in [ui.md](ui.md).

### Memory

| Scope | Target |
|---|---|
| One backtest worker, peak | under 2 GB |
| Full study, all workers, peak | under 12 GB |
| API server, steady state | under 500 MB |
| Nightly collector, peak | under 200 MB |

How the memory targets are met:

- Panels are dense arrays of (date, security), written once and
  memory-mapped, so parallel workers share one copy.
- Covariance stays in factor form. A 500-by-500 dense matrix is fine; a
  universe-wide one is never built.
- Tables are scanned lazily and filtered before they are loaded. Ids are
  integers. Names are strings in the contracts and dictionary-encoded on
  disk; long tables are for storage and exchange, and computation uses arrays.
- No per-row Python objects in a hot loop. The ledger's exact objects are the
  one deliberate exception, and its cost is measured in M0.

### Failures

| Scope | Target |
|---|---|
| Nightly collector | No silently missed night; a miss raises an alarm within 36 hours |
| Collected data | Every file hash-verified; a verified copy exists off the machine |
| Optimizer | Zero unhandled solver failures; fallback rate reported, target under 0.5% of solves |
| Backtest | Conservation of cash and shares checked at every step; a violation stops the run |
| Study | A killed study resumes; finished runs are not repeated |
| Pipelines | Every stage can be re-run with the same result; partial output is never left looking complete |

## Measured baselines

Taken 2026-12-19 (after M2) on the reference machine (16 logical cores, Windows 11,
Python 3.12) with `uv run python -m benchmarks.run`. Best of three, setup
excluded; memory is Python and numpy allocations only.

| Scenario | Time | Rate | Peak memory |
|---|---|---|---|
| 15-year weekly synthetic pipeline, 500 stocks, stand-in optimizer | 6.8 s (was 28.1 s before M2) | 111 steps/s | 74 MB |
| Export 2,500 open lots to arrays, nothing changed | 1.3 ms each (was 4.2 ms) | | under 1 MB |
| Export 40,000 open lots after 100 buys and 10 sales | 9.3 ms each | | 12 MB |
| 15 years of dividends and corporate actions, 500 stocks, 20 lots each | 1.15 s | 26,900 events/s | 16 MB |
| Ledger stress: 50,000 random buys and partial sales, 50 symbols | 37.8 s | 1,320 events/s | 407 MB |
| Generate a 15-year, 500-stock synthetic market | 0.06 s | | 72 MB |
| Forecast tracking error, 500 stocks, factor form | 5 µs each | | under 1 MB |
| Validate a 15-million-row price table against its contract | 0.14 s | | |
| Optimizer solve, 500 names, 3,000 lots, no name cap | median 114 ms, 95th percentile 134 ms, max 139 ms | 5.5 solves a call | |
| Optimizer solve, 1,000 names, 40,000 lots | median 1.49 s, max 2.05 s | 5.0 solves a call | |
| Optimizer solve, 500 names, name cap 250 reached in one call | median 294 ms, max 391 ms | 24 solves a call | |
| 15-year weekly pipeline, 500 stocks, tax-aware optimizer | 42.4 s, of which 37.2 s in the optimizer | median 49 ms a call | |
| Risk model full fit, 3,000 stocks, 15 years, 24 factors, writing all tables | 29.2 s (25.1 s in memory) on 2026-12-19; 31.6 to 33.6 s (27.9 to 28.8 s) on a loaded machine on 2026-12-20, see risk-model.md | | 1,506 MB whole process, polars capped at 4 threads; 1,400 to 1,437 MB on 2026-12-20 |
| Risk model one-day update, 3,000 stocks | 0.25 s | | |
| Risk model full fit, 8,000 stocks, 15 years | 76.8 s | | 3,356 MB |
| One 15-year weekly backtest, 500 stocks, tax-aware optimizer | 57.9 s, of which 40.5 s in the optimizer | | 389 MB |
| Same, threshold rule | 12.6 s | | |
| Study grid, 1,440 runs, 8 workers | 66 min | | workers 6.4 GB with mapped panels, parent 1.3 GB |
| API read from memory, worst endpoint | 95th percentile 7.1 ms; 304 revalidation 4.8 ms | | |
| API rebalance proposal, 100 names / 42,456 lots | median 12 ms, worst 20 ms / worst 215 ms | | |
| API account on another day (state rebuilt from kept states) | 15 to 417 ms, 100 names; 33 ms to 1.9 s, 42,456 lots | | |
| Workbench script per screen, compressed | 85.6 to 120.3 KB; CSS 5.4 KB | | |
| Workbench interactions on 42,456 lots | 5 to 32 ms; table scroll 89 to 165 fps | | |
| Test suite, default selection, 1,039 tests, six workers | 38 to 44 s (119 s on one; about 180 s before the lighter property-test default) | | |

The risk fit with tables is at or over its 30 s budget at 3,000 stocks and does
not meet it at 8,000; the optimized pass is open ([risk-model.md](risk-model.md)).
The optimizer rows come from `uv run python -m benchmarks.run --optimizer`;
[optimizer.md](optimizer.md) has the full table and the cost of the side search.

What the baselines say:

- **The exact ledger is not the bottleneck in a backtest.** In the 15-year
  pipeline its buys and sells take about 5 s in total. No fixed-point fast
  path is planned unless a later profile changes this.
- **Exporting lots to arrays is.** It is most of the pipeline's time. Removing
  per-lot copies halved the run (39.2 s to 20.3 s on the price path in use at
  the time). What remains is converting every open lot from exact numbers to
  floats at each step. The stand-in optimizer leaves about 38,600 open lots
  after 15 years, far more than a real one should, so this is a stress case.
  M2 made the export incremental (a lot is converted once and only changed
  symbols are rebuilt), which took the run from 28.1 s to 6.8 s.
- **A check that walks every lot at every step is not free.** Comparing the
  exported book with the ledger lot by lot cost 10 s of the run. The ledger
  now carries an event counter, and the staleness check is one comparison.
- **The ledger stress case is pathological on purpose.** 92% of its sales are
  wash sales, and each one splits lots into smaller pieces: 20,000 events
  leave about 167,000 sale records. Time grows faster than linearly and memory
  reaches 400 MB. A real strategy avoids wash sales, so this bounds the worst
  case; M2 decides whether fragment merging is worth building.
- **Contract validation is cheap enough to run on every read.** Sort order and
  key uniqueness are checked in one pass.
- **Risk evaluation in factor form is free** at this size.
- At 28 s before any optimizer, a 3-minute backtest leaves about 200 ms per
  weekly solve. That is the number the optimizer budget has to respect.

## Correctness practices

- **Tests in layers.** Unit and worked examples; property tests; differential
  tests against references; golden-file tests for study outputs on the
  synthetic market; an end-to-end synthetic run. Slow tests are marked and run
  nightly and before release.
- **Look-ahead tests.** For each derived series, perturb data after date `t`
  and assert that nothing computed for `t` changes.
- **Data checks at boundaries.** Every table is validated against its contract
  when written and when read by another module: types, keys, sort order,
  ranges. Bad rows are quarantined with a reason, never dropped.
- **Numerics.** Exact arithmetic in the ledger. Elsewhere, 64-bit floats for
  returns and money, stated tolerances in every comparison, and no equality
  tests on floats. Solver tolerances are pinned and recorded.
- **Types.** Strict static type checking on `src/`. Public functions have
  typed signatures and docstrings that state units.

## Reliability practices

- **Atomic writes.** Write to a temporary name, flush, then rename. Raw
  downloads are immutable once written.
- **Network.** Timeouts on every request; bounded retries with jittered
  backoff; each source fails independently; a declared client identity where a
  source asks for one; rate limits respected and never worked around.
- **Run manifests.** Every pipeline and backtest run records the code version,
  input hashes, parameters, library and solver versions, timing, and warning
  and fallback counts.
- **Determinism.** Seeds fixed and recorded. Locked dependencies. Results
  identical across runs on one machine, and within stated tolerance across
  operating systems.
- **Logging.** Structured logs with a run id. Warnings are counted and appear
  in the manifest, so a clean-looking run with a thousand warnings cannot pass
  unnoticed.

## Performance practices

- Benchmarks live in `benchmarks/`, use fixed seeds and sizes, and record a
  baseline per machine. A pull request that touches a budgeted path includes
  the before and after.
- Profile CPU with a sampling profiler and memory with an allocation profiler
  before changing code.
- Order of preference when something is slow: a better algorithm or data
  layout, then vectorizing, then caching a compiled or factored structure,
  then parallelism across independent runs, then a compiled extension. A
  compiled extension needs a measured case and a differential test against the
  Python version.
- Parallelism is across runs, at the process level. Numerical libraries are
  pinned to one thread inside each worker so cores are not oversubscribed.

## Security and licence hygiene

- Keys and contact details only in `.env`. A pre-commit and CI scan blocks
  anything that looks like a secret.
- The API binds to localhost by default and has no write access to raw data.
- Dependencies are pinned, audited before release, and checked for licences
  compatible with MIT. Copyleft libraries are not dependencies.
- Data sources' terms are recorded in [data.md](data.md); nothing is
  redistributed that a source does not allow.

## Component record

Filled in as passes complete. A date means done; the linked evidence is the
pull request or the benchmark output.

| Component | Correct | Measured | Optimized | Hardened | Reviewed |
|---|---|---|---|---|---|
| Ledger core | 2026-12-11 | 2026-12-18 | | | |
| Ledger corporate actions | 2026-12-18 | 2026-12-19 | | 2026-12-18 | 2026-12-18 |
| Collector | 2026-12-11 | | | 2026-12-19 | 2026-12-19 |
| Security master | 2026-12-19 | 2026-12-19 | | 2026-12-19 | 2026-12-19 |
| Prices | 2026-12-19 | 2026-12-19 | 2026-12-19 | 2026-12-19 | 2026-12-19 |
| Fundamentals | 2026-12-19 | 2026-12-19 | 2026-12-19 | | 2026-12-19 |
| Contracts and seams | 2026-12-18 | 2026-12-18 | | 2026-12-18 | 2026-12-18 |
| Index | | | | | |
| Risk model | 2026-12-19 | 2026-12-19 | | 2026-12-19 | 2026-12-19 |
| Optimizer | 2026-12-19 | 2026-12-19 | 2026-12-19 | 2026-12-19 | 2026-12-19 |
| Backtester | 2026-12-19 | 2026-12-19 | 2026-12-19 | 2026-12-19 | 2026-12-19 |
| Study runner | 2026-12-19 | 2026-12-19 | | 2026-12-19 | 2026-12-19 |
| API | 2026-12-20 | 2026-12-20 | 2026-12-20 | 2026-12-20 | 2026-12-20 |
| Workbench | 2026-12-20 | 2026-12-20 | 2026-12-20 | 2026-12-20 | 2026-12-20 |
| Study site | | | | | |
