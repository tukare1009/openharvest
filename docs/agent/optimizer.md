# Optimizer stream (M5)

Hand-over note. The formulation, parameters, ladder, limits and sources are in
[../optimizer.md](../optimizer.md); this note is how the code is put together,
what was measured, and what the next stream needs to know.

## What exists

`src/openharvest/optimize/`:

- `config.py`: `OptimizerConfig` (frozen, validated), `Limits` (the soft
  constraints in force for one solve), `SolveReport`, `Counters`.
- `prepare.py`: `prepare()` validates one day's seam inputs and turns them
  into weights and masks (`Prepared`): tax per dollar sold per lot, which
  lots may be sold, which stocks bought, the book's groups. `evaluate()` is
  the objective of any trades.
- `qp.py`: `build()` assembles the conic matrices (vectorized, factor form);
  `solve()` runs them, checks the answer against the problem
  (`kkt_residuals`, `_checked`) and reads trades and reduced costs back;
  `clarabel_solve()` is the only place Clarabel is imported, behind the
  `ConicSolver` callable type.
- `trades.py`: `to_shares()` (rounding), `problems()` (the last gate),
  `threshold_rule()` (the fallback), `predicted_tax()`, `predicted_te()`.
- `optimizer.py`: `TaxAwareOptimizer`: the ladder, the choice of sides, the
  name cap.
- `simulate.py`: the weekly loop of `smoke.run` with any optimizer, asserting
  conservation and predicted-equals-booked tax at every step. Evidence, not
  the backtester.

Tests: `tests/test_optimizer_core.py` (second solver, KKT, exhaustive search,
closed forms), `test_optimizer_properties.py` (hypothesis, ledger replay, a
loop with corporate actions), `test_optimizer_ladder.py` (fault injection,
edge inputs), `test_optimizer_guards.py` (one test per review finding: wrong
answers labelled solved, input validation, negative cash, the name-cap
approach), `test_optimizer_units.py` (one rule each, from the mutation
checks), `test_optimizer_end_to_end.py`, and the shared `optimizer_cases.py`.

## How to run it

    uv run pytest tests/test_optimizer_core.py tests/test_optimizer_properties.py \
        tests/test_optimizer_ladder.py tests/test_optimizer_units.py \
        tests/test_optimizer_guards.py tests/test_optimizer_end_to_end.py   # about 20 s
    uv run pytest -m "slow or not slow"               # everything; `slow` is left out by default
    uv run python -m openharvest.optimize.simulate    # stand-in against optimizer
    uv run python -m benchmarks.run --optimizer       # solve times by size, about 2 min
    uv run python -m benchmarks.run --only optimize_500x3000

## Measured (2026-12-19, reference machine)

After the review fixes. Solve time per call, a different synthetic day each
call; the first version, timed back to back, is the last column.

| Names | Lots | Name cap | Exits per call | Median | 95th pct | Max | Solves per call | Peak RSS MB | First version, median (solves) |
|---|---|---|---|---|---|---|---|---|---|
| 100 | 1,000 | | | 30 ms | 35 ms | 40 ms | 5.1 | 60 | 12 ms (2.2) |
| 500 | 3,000 | | | 114 ms | 134 ms | 139 ms | 5.5 | 88 | 44 ms (2.5) |
| 500 | 5,000 | | | 169 ms | 199 ms | 206 ms | 5.5 | 99 | 69 ms (2.5) |
| 1,000 | 5,000 | | | 213 ms | 239 ms | 246 ms | 5.2 | 133 | 80 ms (2.0) |
| 1,000 | 40,000 | | | 1,489 ms | 1,832 ms | 2,047 ms | 5.0 | 187 | 793 ms (2.5) |
| 500 | 3,000 | 250 | 10 | 108 ms | 119 ms | 119 ms | 5.5 | 187 | |
| 500 | 3,000 | 250 | no limit | 294 ms | 369 ms | 391 ms | 24.1 | 187 | 341 ms (29.9) |

Budget: median under 300 ms and 99th percentile under 1 s at 500 names and
3,000 lots; under 3 s with the name cap. Met, with less room than before: the
side search now takes three more solves a call. Over 90% of a call is inside
Clarabel. The check of every answer against the problem costs 0.3 ms a solve
at 500 names and 1.5 ms at 40,000 lots (1.4% and 0.6% of a call). CVXPY with
parameters was measured and is slower (21.7 ms against 14.1 ms for one solve
at 500 names) and cannot compile the 40,000-lot problem.

Side selection against exhaustive search, exact of 60 seven-stock cases
(worst share lost of the attainable improvement):

| Risk aversion | Index | First version | Now (2 trials) | 4 trials |
|---|---|---|---|---|
| 5 | unrelated | 42 (71%) | 59 (1.1%) | 59 (1.1%) |
| 5 | near | 43 (14%) | 50 (19%) | 54 (9.0%) |
| 100 | unrelated | 60 | 60 | 60 |
| 100 | near | 51 (21%) | 59 (2.4%) | 60 |
| 1000 | unrelated | 60 | 60 | 60 |
| 1000 | near | 58 | 60 | 60 |

In the weekly loop (100 names, 3 years) other starting sides beat the first
version on 61 of 151 steps, by 9.3% of its gain over holding; now 12 steps
and 0.14% (4 trials: 8 steps, 0.11%). Name cap: exact in 36 of 36 small
cases with the swap search, 31 of 36 without (mean 3.3%, worst 56%).

End to end, 100 stocks, 3 years weekly, seed 0, no costs: the stand-in
harvests $360,040 at 1.77% mean forecast tracking error; the optimizer
$363,998 at 0.67% (default risk aversion 100), or $432,192 at 1.19% (risk
aversion 30). Zero disallowed losses in every run. Over five seeds the
default's tracking error is 30% to 52% of the stand-in's; risk aversion 30
harvested more than the stand-in on four of five. Totals move a few percent
when the search changes; the table and what is safe to claim are in
`optimizer.md`.

**In the loop.** The 15-year weekly synthetic pipeline at 500 stocks (756
steps, seed 0, no costs, `simulate.run(..., check_tax_each_step=False)`):

| | Whole run | In `propose` | Median / 99th pct / max per call | Losses | Gains | Mean forecast TE | Open lots at end | End value (index $3,739,553) |
|---|---|---|---|---|---|---|---|---|
| Threshold stand-in | 6.9 s | 0.3 s | 0.2 / 1.1 / 1.4 ms | $504,825 | $0 | 0.53% | 38,651 | $3,476,868 |
| Optimizer, defaults | 42.4 s | 37.2 s | 49 / 95 / 112 ms | $518,118 | $11,277 | 0.48% | 1,464 | $3,677,704 |

All 756 calls ended `OK` with no retry, 3.10 solves a call (1.46 and 15 s in
`propose` before the review fixes). Predicted and booked tax agree to the
cent (-$192,856.01); no loss was disallowed.

Status rates on the review's fuzz (8,373 daily steps, random settings,
outside purchases, share classes): 99.3% `OK`; 58 `RELAXED`, of which 52 for
the name cap and 6 (0.07%) for solver settings; 1 `FALLBACK` (0.01%); no
`HOLD`; nothing refused, nothing disallowed.

## What M6 needs to know

- **Build one optimizer per run and keep it.** `optimizer.counters` then holds
  the status counts, reasons, solves and retries for the run manifest.
  `optimizer.last` is the report of the latest call.
- **`cost_rate` must match.** Give `OptimizerConfig.cost_rate` the same value
  as `apply_trades(..., cost_rate=)`. The predicted tax includes the sale's
  cost in the proceeds, as the ledger does. A size-dependent cost model has no
  place to go yet (see "Seam" below).
- **Share classes and the wash window come with the lot book**
  (`LotBook.group`, `LotBook.wash_window_days`, filled by `export_lots`).
  There is nothing to configure and nothing to keep in step. A `LotBook`
  built by hand gets each stock in its own group and a 30-day window.
- **Status meanings.** `OK` with an empty list is normal: the optimum was not
  to trade. `HOLD` is a failure with nothing better to do, or a day on which
  nothing could be done ("the portfolio has no value", "nothing can be traded
  today"). `RELAXED` covers "a soft constraint was loosened", "the name cap
  is still being approached" and "the solver needed a retry"; the reason
  tells them apart. `FALLBACK` is the threshold rule. The reason is on the
  trade list (`TradeList.reason`); nothing a caller needs is only in
  `optimizer.last`.
- **It raises `ValueError` for inputs that are a caller's bug**: risk symbols
  that differ from the book's, NaN cash, and a target that is not index
  weights (negative, not finite, or not summing to one within 1e-6). A
  universe that drops a constituent must renormalize its target first. NaN
  or zero prices are allowed and mean "cannot trade today". Negative cash is
  allowed and forces sales. Solver trouble never raises.
- **A name cap far below the book takes many calls.** At most
  `max_name_exits` (default 10) names are forced out per call, with status
  `RELAXED` until the cap is met. A backtest that counts `RELAXED` as trouble
  should look at the reason.
- **`predicted_te` is after trades and after costs**, against `target`, with
  cash as a zero-risk holding.
- **`predicted_tax` is at `config.rates` under the "losses always usable"
  convention.** For the stand-alone convention, net the realizations with
  `tax_netted` afterwards.
- **Dividends and corporate actions before the call.** The optimizer reads
  only the book it is given. Export the book after the day's events.
- **Time.** The optimizer adds 37 s to the 15-year weekly synthetic run at
  500 names (49 ms a step). `Ledger.realizations` copies the whole list on
  every read: reading it once a step made the same run take 86 s instead of
  7 s for the stand-in. Use `Ledger.n_realizations` and
  `Ledger.realizations_since(n)` to read only the new ones, as
  `optimize/simulate.py` does.
- **Determinism.** Same inputs, same trades, bit for bit, on one machine
  (tested). Clarabel runs on one thread. Across machines expect differences at
  the solver's tolerance, which rounding to the share grid mostly removes but
  can flip at a grid boundary.
- **It pickles** (config, counters, last report), so a checkpoint can carry
  the counters. It keeps no state that changes its answers: a rebuilt
  optimizer gives the same trades.

## Seam: what was worked around, and what to ask the lead for

Changed after the review, with the lead's approval (one line each in
`decisions.md`):

1. `TradeList.reason: str = ""`, filled by the optimizer.
2. `LotBook.group` and `LotBook.wash_window_days`, filled by `export_lots`
   from `Ledger.identity_group()` and `Ledger.wash_window_days`. The
   optimizer's `identical` and `wash_window_days` settings are gone. The
   group array is cached per ledger and symbol tuple; `lot_export_*`
   benchmarks did not move (0.025 s and 0.17 s before and after).
3. `Ledger.n_realizations` and `Ledger.realizations_since(n)`.

Still worked around with constructor parameters: tax rates, cost rate, cash
buffer, turnover cap, active bound, name cap, dust limit.

Deferred by the lead: a per-stock cost in `apply_trades` (a spread-plus-impact
model needs it). Not asked for: `FactorRisk` gives exposures as a dense
array, which is fine at 20 factors.

## Gotchas

- **Clarabel can cycle.** Version 0.11.1 never converged on one ten-variable
  problem (a redundant inequality with nothing to buy). The retry levels in
  `qp.Settings` fix it and the redundant row is no longer built; the case is
  a test. If a solver upgrade changes iteration counts or statuses, run
  `tests/test_optimizer_ladder.py` first.
- **An interior-point solution is never exactly zero or exactly at a bound.**
  `to_shares` snaps: under 1e-7 of the portfolio is nothing, within 1e-7 of a
  lot is the whole lot. With `risk_aversion=0` the problem is a degenerate
  linear program and the noise is largest; CI found a case there where the
  threshold rule beat the solver by 6e-11, and the review's fuzz three more
  at about 1e-9, which is why nothing is traded or displaced for less than
  the materiality margin in `optimizer.py`. Anything that reads
  `QPResult.sold` directly must do the same.
- **A solver's "solved" is checked.** `qp._checked` fails any answer whose
  residuals are above `KKT_TOLERANCE`. A fake solver in a test has to return
  a real solution or patch that tolerance (the `trusting` fixture in
  `test_optimizer_units.py`). The gap is measured as primal less dual
  objective; slack times dual gave false alarms at 1e-4 with duals in the
  millions.
- **A renamed Clarabel setting raises.** `clarabel_settings()` is called
  outside the catch-all on purpose. Clarabel is pinned below 0.12; on an
  upgrade run `tests/test_optimizer_guards.py` first.
- **Scaling matters.** Variables are in percent and the objective in basis
  points (`qp.PCT`), so Clarabel's absolute tolerance of 1e-8 means something.
  In raw weights the objective is about 1e-4 and the default tolerances are
  too loose.
- **`random_case` without `near=` is the easy case for side selection**, not
  the hard one: with an index unrelated to the holdings nearly every stock
  plainly wants to be bought or sold. `near=0.1` (a portfolio that already
  tracks its index) is both the realistic case and the harder one. Judge
  behaviour on `near=` cases.
- **Simulated totals are chaotic.** A change that improves every call's
  objective moved three-year losses harvested by up to 5% either way.
  Assert ratios with room, not orderings within a few percent.
- **The exit limit does not bound voluntary exits.** `max_name_exits` limits
  how far the cap pushes; a book with many losses can still leave more names
  than that by harvesting whole positions.
- **The threshold rule can lose to holding.** It only spends toward
  underweights, so after large sales it can leave cash idle. Then a failed
  solve ends in `HOLD`, not `FALLBACK`.
- **Hypothesis keeps a database of failing examples** in `.hypothesis/`. The
  Clarabel cycle was found on a later run, not the first.
- Do not run tests while a benchmark is timing.

## What is left

- The review's fixes have not themselves been reviewed by a fresh session.
- The mutation checks were not repeated after the review changes.
- Side selection is still weakest at low risk aversion on a portfolio near
  its index (exact in 50 of 60 at risk aversion 5). An exact method on
  mid-size cases (say 30 names) would say what that costs at scale.
- 40,000 lots now takes about 1.5 s a call. Re-using the factorization, or
  skipping the relaxation solve when the previous day's sides still fit, are
  the first things to try if a large grid needs it.
- Factor and sector drift bounds (rows on `f`; not in the M5 brief).
- A per-stock cost (deferred by the lead with the `apply_trades` change).
- `risk_aversion`, `cash_buffer` and `max_name_exits` were chosen on
  synthetic data. M8 should set them from the real tracking-error and
  tax-alpha frontier.
- Status rates on real data are not measured.
- Multi-period effects (see "Limits" in `optimizer.md`).
- For the lead: CI should run `uv run pytest -m "slow or not slow"` (the
  default run leaves out the `slow` marker); `docs/agent/README.md` and the
  component record in `docs/engineering.md` need a line for this stream.
