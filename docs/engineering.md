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
| Load the full daily price panel into memory | under 1 s |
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
- Tables are scanned lazily and filtered before they are loaded. Identifiers
  are integers or dictionary-encoded, not strings.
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
| Ledger core | 2026-12-11 | | | | |
| Ledger corporate actions | | | | | |
| Collector | 2026-12-11 | | | | |
| Security master | | | | | |
| Prices | | | | | |
| Fundamentals | | | | | |
| Index | | | | | |
| Risk model | | | | | |
| Optimizer | | | | | |
| Backtester | | | | | |
| Study runner | | | | | |
| API | | | | | |
| Workbench | | | | | |
| Study site | | | | | |
