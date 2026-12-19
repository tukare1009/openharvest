# The optimizer

`openharvest.optimize.TaxAwareOptimizer` decides one day's trades: how many
shares to sell from each tax lot and how many to buy of each stock. It trades
off forecast tracking error against tax and trading cost, and it never
proposes a trade that the ledger would book as a wash sale.

This is a simulation tool built from published methods. Nothing here is tax or
investment advice. Statements marked **to verify** were not checked against
their source.

    from openharvest.optimize import OptimizerConfig, TaxAwareOptimizer

    optimizer = TaxAwareOptimizer(OptimizerConfig(cost_rate=0.0005))
    trades = optimizer.propose(book=book, risk=risk, target=weights, prices=prices, cash=cash)
    trades.status, trades.reason  # how the call ended, and why if not plainly OK
    optimizer.last                # the full report of this call
    optimizer.counters            # totals, for a run manifest

## Inputs

`book` is `export_lots(ledger, symbols, day)`. It carries the ledger's groups
of substantially identical stocks (`LotBook.group`) and its wash window
(`LotBook.wash_window_days`), so neither is configured here and neither can
disagree with the ledger.

`target` is the index weights, one per symbol of the book. They must be
finite, not negative, and sum to one within 1e-6; anything else raises
`ValueError` at the seam ("target weights must sum to one; they sum to ...").
A target that sums to 0.97 is nearly always a universe that lost a
constituent, and trading toward it silently would leave 3% in cash by
construction. Renormalize it or add the missing names before the call.

`prices` may hold NaN, zero or negative entries: such a stock is valued at
zero and not traded today. `cash` must be finite. It may be negative (an
overdraft after a fee, say): then sales are required to bring it back above
zero by 0.01% of the portfolio, and if no sales can, the call ends in `HOLD`
with a reason that says so. A list the ledger would refuse is never returned.

Arrays that are not aligned to the book, or a risk model for other symbols,
also raise `ValueError`. Those are the only exceptions `propose` raises.

## The problem

Everything is a weight: a fraction of the portfolio's value `V` before
trading, stocks at today's prices plus cash.

| Symbol | Meaning |
|---|---|
| `y_j` | weight sold from lot `j`, `0 <= y_j <= v_j` where `v_j` is the lot's weight |
| `z_i` | weight bought of stock `i`, `z_i >= 0` |
| `w0`, `b` | weights held before trading; index weights |
| `a = w0 - G y + z - b` | active weights after the trades (`G` adds a stock's lots) |
| `X`, `F`, `d` | factor exposures, factor covariance, specific variances |
| `t_j` | tax per dollar sold from lot `j` |
| `k` | trading cost as a fraction of traded value |

Minimize

    g * ( (X'a)' F (X'a) + sum_i d_i a_i^2 )  +  u * sum_j t_j y_j  +  k * (sum_j y_j + sum_i z_i)

subject to

    0 <= y_j <= v_j,   z_i >= 0                                   long only, no short sales
    (1 + k) sum z - (1 - k) sum y <= c0 - floor                   cash stays at or above the floor;
                                                                  negative cash must be covered by sales
    y_j = 0   for a loss lot the wash rule blocks                  see "Wash sales"
    z_i = 0   for a stock the ledger marks buy_blocked
    for each stock: z_i = 0, or y_j = 0 for all its loss lots     see "Sides"
    sum y + sum z <= turnover cap                                 optional
    |a_i| <= active bound                                         optional
    number of stocks held <= name cap                             optional

`g` is `risk_aversion` and `u` is `tax_weight`. Cash earns no risk and counts
as zero weight in every stock, so uninvested cash shows up as tracking error.

**Tax per dollar sold.** `t_j = rate_j * ((1 - k) - basis_j / value_j)`, with
`rate_j` the long-term or short-term rate by the lot's holding period today.
The sale's cost reduces the proceeds, as it does in the ledger, so a lot can
be a loss after costs while its price is above its basis. A partial sale takes
its share of the lot's basis. This is linear in `y_j`, and it is exactly the
figure `tax_unlimited` gives for the realizations the ledger books: every loss
is assumed usable at its own rate (see `tax.py` for the other convention,
which is not linear and is applied after the fact).

**Risk.** The covariance is only ever used as `X F X' + diag(d)`. The solver
sees `a` and `f = X'a` as variables tied together by equalities, so its
matrices have a diagonal block for `d` and a small dense block for `F`. No
stock-by-stock matrix is built.

The lot-level convex formulation follows Moehle, Kochenderfer, Boyd and Ang
(2021). **To verify:** how that paper treats same-day wash sales; the "sides"
treatment below is this project's and was not compared with it line by line.
The factor-form risk term and the linear cost follow Boyd et al. (2017).

## Wash sales

The ledger's rule (see [tax-rules.md](tax-rules.md)) is turned into three
restrictions, each chosen so that the tax predicted equals the tax booked.

1. **No purchase that washes an earlier loss.** `z_i = 0` where
   `LotBook.buy_blocked` is set.
2. **No loss sale against a recent purchase.** A lot that would sell at a loss
   is frozen when the stock's group holds shares bought in the last 30 days
   from a *different* purchase (`recent_purchases` less the lot's own purchase,
   found from `origin`, `age_days`, `wash_eligible` and `is_replacement`).
   This is stricter than the ledger in one case: the ledger would let the loss
   through if those recent shares were all sold in the same trade list. The
   optimizer does not try that.
3. **No purchase on the day of a loss sale.** `apply_trades` books sales
   before purchases, so a purchase would be matched to the day's loss. A
   stock is either bought today or has losses sold today.

A lot within rounding of zero gain is treated as a loss for all three. Groups
of substantially identical stocks (the ledger's `identical`) arrive with the
lot book: restriction 3 applies to the group, and the other two already
arrive per group from the ledger. The window is the ledger's too.

Restriction 2 and the buy block look back. Nothing looks forward: a purchase
today blocks loss sales in that stock for 30 days, and the optimizer does not
price that. It is a one-day problem.

## Sides

Restriction 3 is the only non-convex part. Put each group on a side, "harvest"
(losses may be sold, nothing bought) or "buy" (may be bought, no loss sold),
and what is left is a convex quadratic program. Gains may be sold on either
side. Only a group with both a loss it may sell and a stock it may buy has a
choice to make.

The sides are chosen by a search of a few convex solves:

1. **Relaxation.** Solve with every such group allowed to do both. If no
   group does both in the answer, the answer obeys restriction 3 and is the
   optimum of the real problem: done. Otherwise each group goes to the side
   worth more to it at that answer: harvest when the tax its loss sales save
   there, net of cost, is more than `g` times its own variance times the
   square of what it bought.
2. **Free moves.** Solve with those sides. Read the reduced cost of every
   trade that was held out from the duals (`q_c + A_c' z`, which needs no
   extra solve). Move a harvest-side group that sold no loss and whose
   purchase has a negative reduced cost to the buy side, and a buy-side group
   that bought nothing and has a loss whose sale has a negative reduced cost
   to the harvest side. Either move keeps the solution in hand feasible, so
   the next solve can only be better. Up to `max_polish` times (default 2).
3. **Trial moves.** A group that did use its side may still be on the wrong
   one. Estimate to first order what the other side is worth to each (for a
   harvesting group, what buying at its reduced cost would gain against the
   curvature of its own risk, less the tax its sales save; for a buying
   group, the reduced costs of its loss lots times their size, less the risk
   its purchase removes), move the group with the largest positive estimate,
   solve, and keep the move only if the objective falls. Up to `side_trials`
   times (default 2).

This is a heuristic, and how close it gets depends on the problem. It is
weakest where taking a loss and staying at target pull hardest against each
other: low risk aversion, and a portfolio that already tracks the index.

Measured against exhaustive search over every assignment of sides, on 60
seven-stock cases per setting (seeds 100 to 159 of `random_case`; no costs).
"Exact" is within 1e-7 of portfolio value. In brackets, the worst share lost
of what the exact optimum gains over not trading. "Unrelated" is an index
that has nothing to do with the holdings; "near" is a portfolio that tracks
it give or take 10% (`near=0.1`), which is what a managed account looks like.
The first version is the one the review measured: every group with a loss
starts on the harvest side, then free moves only.

| Risk aversion | Index | First version | Now, 2 trials (default) | Now, 4 trials |
|---|---|---|---|---|
| 5 | unrelated | 42 of 60 (71%) | 59 (1.1%) | 59 (1.1%) |
| 5 | near | 43 (14%) | 50 (19%) | 54 (9.0%) |
| 100 | unrelated | 60 | 60 | 60 |
| 100 | near | 51 (21%) | 59 (2.4%) | 60 |
| 1000 | unrelated | 60 | 60 | 60 |
| 1000 | near | 58 | 60 | 60 |
| All | | 314 of 360 | 348 | 353 |

The worst gap now is 2.4e-3 of portfolio value (risk aversion 5, unrelated
index), in an objective of that order. Risk aversion 5 on a portfolio near
its index stays the weak corner: one case in six is not exact, and the worst
loses a fifth of the attainable improvement. Without the trial moves the
relaxation start alone is exact in 397 of 480 (these 360 plus the 120 of the
default test); with two, 460; with four, 468.

At full size there is no exact answer to compare with. A lower bound on the
gap comes from the weekly loop (100 names, three years, risk aversion 100):
at every step the problem was solved again from four other starting sides
with ten free moves each. The first version was beaten on 61 of 151 steps,
by 9.3% of its total gain over not trading. The search is now beaten on 12
of 151 steps, by 0.14% (with four trials: 8 steps, 0.11%). Other starts that
are not better do not prove the answer exact.

The cost is solves: on the benchmark books a call went from 2.5 solves to
5.5 (7.5 with four trials), and in the 15-year loop from 1.46 to
3.10. Two trials is the default because it holds the cost to three
solves more than the first version; `side_trials=4` is there for a study
that wants the last few cases and can pay 40% more time.

`test_side_selection_against_every_assignment_of_sides` asserts the 20-case
version of the table in the default run (exact in 20, 14, 20, 19, 20 and 19
of 20), and `test_side_selection_on_the_sixty_cases_of_the_review` asserts
the 60-case column among the slow tests.

## The name cap

A cap on the number of stocks held makes the problem mixed-integer, which is
NP-hard in general (Bienstock 1996). The method is relax, round and polish:

1. Solve without the cap. If the answer already fits, done.
2. Over `name_rounds` rounds (default 3), drop the names that look cheapest to
   leave and solve again with those sold in full and purchases confined to the
   names kept. "Cheapest to leave" is the tax and cost of selling what is
   left, plus the variance the position carries on its own.
3. Try up to `name_swaps` exchanges (default 8) of a kept name for a dropped
   one, keeping any that lowers the objective.

A stock with a lot that cannot be sold today (a blocked loss, or no price)
cannot be left. If there are more of those than the cap, the cap is raised to
that number and the status is `RELAXED`.

**The cap is approached, not jumped to.** A book far above the cap is not
sold down in one call. The cap in force on a call is never lower than the
names held less `max_name_exits` (default 10), so the cap forces out at most
ten names a call and a 500-name book given a cap of 250 gets there in at most
25 calls. (Names the optimum leaves anyway, by harvesting a whole position,
are not limited by this.)
While it is on the way the status is `RELAXED` and the reason reads
`max_names 250 not reached, 490 allowed today: at most 10 names are left in
one call`. When leaving that many names does not fit another limit (a
turnover cap, usually), the number is halved until it fits, so a turnover
cap slows the approach and does not remove the name cap. Only when not even
one name can be left today is the cap dropped for the day (`max_names
dropped`). `max_name_exits=None` asks for the whole way in one call. Ten is a
judgement, not a measurement: about 2% of a 500-name book per call. Set it
with the rebalance frequency in mind.

Measured against the exact optimum, found by enumerating every set of at most
four of seven names and every assignment of sides, on 36 cases (13 of them
are in `test_the_name_cap_against_every_set_of_names`): with the swap search
exact in all 36; without it exact in 31, mean gap 3.3%, worst 56%. The swap
search covers a large share of the neighbourhood on problems this small, so
read "36 of 36" as a statement about small problems.
**To verify:** the gap at realistic size (say 250 of 500); no exact solver was
run there. An exact mixed-integer solver is not a dependency: the small cases
are enumerated instead, which needs no second solver and is exact.

## From the solution to a trade list

The solver works in weights; the ledger books shares on a grid of a millionth
of a share. `trades.to_shares` is the only place share counts are made:

- weights below 1e-7 (ten cents in a million dollars) are solver noise and
  dropped;
- a sale within rounding of a whole lot, or leaving less than `min_trade`
  dollars in it, sells the whole lot (exactly: `apply_trades` then uses the
  ledger's exact share count);
- other sales and all purchases are rounded down to the grid;
- a stock's sales, or its purchase, worth less than `min_trade` are dropped;
- purchases are scaled down if the sales that survived no longer pay for them.

Then `trades.problems` checks the list against everything `apply_trades`
would refuse and against the three wash-sale restrictions. A list that fails
is not returned. `predicted_tax` and `predicted_te` are computed from the
rounded list, not from the solver's solution.

Finally the rounded list is compared, under the objective, with not trading
and with the threshold rule (below). The best of the three is returned, so
the result is never worse than holding. Differences that do not matter are
not acted on: the solved trades have to beat not trading, and the rule has to
beat the solved trades, by more than ten cents per million dollars plus a
part per million of the objective. That is the size of what rounding itself
drops, and without it an interior-point solution that sits 1e-9 from a
corner was reported as a `FALLBACK` (measured: 3 of 8,375 fuzz steps before
the margin, none after). If not trading is best, the list is empty and the
status is still `OK`: that is a decision, not a failure.

With `risk_aversion=0` there is no reason to buy anything and none to sell a
lot that saves no tax, so those trades are not offered to the solver at all
(it would be free to make any amount of them): only lots whose sale lowers
tax net of cost are sold. Cash that has to be raised is the exception.

## The ladder

Each call ends in one `SolveStatus`, carried on the trade list with a
`reason` (empty for a plain `OK`). `optimizer.last` holds the same and more.
Nothing on the ladder raises; see "Inputs" for what does.

| Status | When | What is returned |
|---|---|---|
| `OK` | Solved to tolerance with every constraint in force | The optimum, or an empty list if holding is as good |
| `RELAXED` | Solved, but the solver needed a retry or stopped at reduced accuracy ("solver settings"); or a soft constraint was loosened because the problem was infeasible; or the name cap is still being approached | The optimum of the loosened problem |
| `FALLBACK` | The solver failed at all three setting levels, or its answer did not pass the checks below, or it was beaten by the threshold rule | The threshold rule's trades |
| `HOLD` | As `FALLBACK`, and the threshold rule is no better than holding or breaks a limit. Also: "the portfolio has no value", "nothing can be traded today" (no price, or everything blocked) | No trades |

Order of loosening when infeasible: the name cap (fewer names left today,
then raised, then dropped), the active-weight bound, the turnover cap. The
cash, long-only and wash-sale constraints are never loosened; holding
satisfies them unless cash is negative.

**The solver's word is not taken.** Whatever the `solver` callable returns
is checked against the problem that was posed: it has to be a solution
object with vectors of the right shape, finite, whose primal residual, dual
residual and duality gap (each relative, computed from the matrices in
`qp.kkt_residuals`) are under 1e-5, or under 1e-3 if the solver itself said
"almost solved". Anything else, including an exception or an object of
another type, counts as a failed solve and goes to the next rung. Solutions
Clarabel calls solved measure 2e-8 or better (5,753 small solves and the
benchmark sizes), so the check has three orders of magnitude of room. It
costs 0.3 ms a solve at 500 names and 3,000 lots and 1.5 ms
at 40,000 lots: 1.4% and 0.6% of a call of a call.

The solver is tried at three levels: Clarabel's defaults at the pinned
tolerances; then a shorter step (`max_step_fraction` 0.9); then also without
equilibration and with more regularization. The settings object is built
outside the catch-all, so a setting renamed by a new Clarabel fails loudly
in the tests instead of turning every solve into a fallback; the dependency
is pinned to `clarabel>=0.11.1,<0.12`.

**How often.** Measured on the review's fuzz, rerun on this version: 8,373 daily steps over 82 generated
ledgers with outside purchases, share classes and random settings (not in the
repository's tests; the corporate-action property test is its descendant).
8,314 ended `OK` (99.3%). 58 ended `RELAXED`: 52 for the name cap (36 on
the way to it, 16 with it dropped for the day) and 6 for "solver settings"
(0.07%), which were Clarabel stopping at "AlmostSolved" with residuals
under 1e-6, accepted after the check, or reaching its iteration limit at
the default settings and being solved by the second level. One ended
`FALLBACK` (0.01%): a two-cent purchase paid for by selling dust lots, which
rounding dropped from the solver's answer as noise and the threshold rule
kept, at a risk aversion of 1,000 where two cents of tracking was worth
more than the margin. None ended `HOLD`. No list was refused, no loss was
disallowed, and predicted tax equalled booked tax at every step. In the
benchmark and simulation runs on this page every call ended `OK` with no
retry. These are rates on synthetic problems. The rate on real data is not
measured: **to verify**.

The second level exists because of a measured failure. On a ten-variable
problem found by the property tests, Clarabel 0.11.1 alternates between two
points and stops at its iteration limit; a shorter step solves it in 11
iterations. The row that set it off (a cash limit when nothing can be
bought, which can never bind) is no longer built, and the case is kept in
`test_the_retry_settings_solve_a_problem_the_defaults_cycle_on`.

**The threshold rule** is the stand-in from `smoke.py`, made aware of cost and
the cash floor: sell whole lots down more than `fallback_threshold` in stocks
with no recent purchase, and spend cash toward index weights. It goes through
the same rounding and the same checks. `plan.md` describes the ladder as
"retry, then a second solver, then hold". The lead's decision for M5 is that
the threshold rule is the second rung and no second conic solver is added.

## Parameters

| Parameter | Default | Why |
|---|---|---|
| `rates` | `TaxRates()` | The ledger's defaults: 40.8% short-term, 23.8% long-term |
| `risk_aversion` | 100 | Tax, as a fraction of the portfolio, that one unit of annualized active variance is worth. Chosen on synthetic data, to recalibrate on real data in M8: 100 gave a mean forecast tracking error near 0.7% while harvesting about what the 10% threshold rule does (table below) |
| `tax_weight` | 1 | A dollar of tax is a dollar |
| `cost_rate` | 0 | Must equal the `cost_rate` given to `apply_trades`, or predicted tax will not match booked tax |
| `cash_buffer` | 0.001 | Cash is not spent below 0.1% of the portfolio, which absorbs price moves between decision and booking. It never forces a sale: if cash is below it, cash only has to stay where it is. Chosen on synthetic data, to recalibrate on real data in M8 |
| `turnover_cap` | none | Sales plus purchases over portfolio value, per call |
| `active_bound` | none | Largest absolute active weight per stock |
| `max_names` | none | See "The name cap" |
| `max_name_exits` | 10 | Most names left in one call on the way to `max_names`; none for no limit |
| `min_trade` | $1 | Trades smaller than this are not worth a ticket |
| `fallback_threshold` | 0.10 | The stand-in's threshold |
| `max_polish`, `side_trials` | 2, 2 | Re-solves allowed for sides; measured under "Sides" |
| `name_rounds`, `name_swaps` | 3, 8 | Re-solves allowed for names; measured under "The name cap" |
| `tolerance` | 1e-8 | Clarabel's feasibility and gap tolerances, in the scaled problem (variables in percent of value, objective in basis points) |
| `max_iterations`, `time_limit` | 100, 20 s | Doubled and tripled on the retry levels |

The wash window and the identity groups are not parameters: they come with
the lot book. Trading cost is one proportional rate (the lead's decision for
M5; a per-stock cost is deferred, see "Limits").

Risk aversion on the synthetic market (100 stocks, 3 years, weekly, seed 0, no
costs; `uv run python -m openharvest.optimize.simulate` prints the default row):

| | Losses harvested | Gains realized | Mean forecast TE | Turnover |
|---|---|---|---|---|
| Threshold stand-in (10%) | $360,040 | $0 | 1.77% | 5.3x |
| Optimizer, `risk_aversion` 30 | $432,192 | $8,283 | 1.19% | 9.6x |
| Optimizer, `risk_aversion` 100 | $363,998 | $8,084 | 0.67% | 5.6x |
| Optimizer, `risk_aversion` 300 | $315,820 | $5,202 | 0.33% | 3.6x |
| Optimizer, `risk_aversion` 1000 | $248,584 | $2,691 | 0.14% | 2.3x |

The same comparison over five seeds (same size; "tax booked" is at the
default rates, negative for a net benefit):

| Seed | Index return | Method | Losses | Tax booked | Mean forecast TE |
|---|---|---|---|---|---|
| 0 | -30% | stand-in | $360,040 | -$138,830 | 1.77% |
| | | optimizer, 30 | $432,192 | -$163,349 | 1.19% |
| | | optimizer, 100 | $363,998 | -$137,749 | 0.67% |
| 1 | -12% | stand-in | $328,649 | -$125,778 | 1.46% |
| | | optimizer, 30 | $372,410 | -$140,586 | 1.07% |
| | | optimizer, 100 | $337,075 | -$121,249 | 0.59% |
| 2 | +3% | stand-in | $390,819 | -$157,214 | 2.19% |
| | | optimizer, 30 | $419,096 | -$163,229 | 1.19% |
| | | optimizer, 100 | $355,971 | -$133,974 | 0.65% |
| 3 | +65% | stand-in | $103,460 | -$36,500 | 0.48% |
| | | optimizer, 30 | $101,702 | -$35,434 | 0.52% |
| | | optimizer, 100 | $75,476 | -$24,766 | 0.24% |
| 4 | +22% | stand-in | $210,336 | -$82,903 | 0.90% |
| | | optimizer, 30 | $262,301 | -$100,840 | 0.81% |
| | | optimizer, 100 | $246,019 | -$90,883 | 0.47% |

What this says and does not say:

- At the default of 100 the tracking error was 30% to 52% of the stand-in's
  on all five seeds, and the losses were 73% to 117% of the stand-in's: about
  level on seeds 0 and 1, 9% less on seed 2, 27% less on seed 3, 17% more on
  seed 4.
- At risk aversion 30 the optimizer harvested more than the stand-in on four
  seeds (7% to 25% more) at a lower tracking error. On seed 3, a market that
  rises 65% and offers few losses, it harvested 2% less at a higher tracking
  error (0.52% against 0.48%).
- So "lower tracking error at comparable losses" holds on four of five
  synthetic seeds at risk aversion 30, not all. The optimizer is myopic and
  its objective is tax plus risk today, not losses harvested over three years.
- A three-year path is sensitive to its early trades. Between the first
  version of the side search and this one the totals in this table moved by
  up to 5% in either direction (seed 3 at risk aversion 30 went from 1% above
  the stand-in to 2% below), while every call's objective got no worse. Read
  differences of a few percent between rows as noise. The tests assert only
  what held on all five seeds with room: tracking error under 0.6 of the
  stand-in's at the default, and losses at least 0.9 of the stand-in's at
  risk aversion 30.

Synthetic prices: these show the mechanics and the direction of the trade-off,
nothing about real markets.

## Measured

Reference machine (16 logical cores, Windows 11, Python 3.12, Clarabel 0.11.1,
one thread), 2026-12-19, `uv run python -m benchmarks.run --optimizer`. Each
row solves a different synthetic day; books are built as arrays with lots
bought over the previous five years. "Python MB" is the peak of Python and
numpy allocations in one call; "peak RSS" is the whole process, solver
included, and only ever rises down the table.

| Names | Lots | Name cap | Exits per call | Median | 95th pct | Max | Solves per call | Python MB | Peak RSS MB |
|---|---|---|---|---|---|---|---|---|---|
| 100 | 1,000 | | | 30 ms | 35 ms | 40 ms | 5.1 | 0.4 | 60 |
| 500 | 3,000 | | | 114 ms | 134 ms | 139 ms | 5.5 | 1.3 | 88 |
| 500 | 5,000 | | | 169 ms | 199 ms | 206 ms | 5.5 | 1.9 | 99 |
| 1,000 | 5,000 | | | 213 ms | 239 ms | 246 ms | 5.2 | 2.3 | 133 |
| 1,000 | 40,000 | | | 1,489 ms | 1,832 ms | 2,047 ms | 5.0 | 13.5 | 187 |
| 500 | 3,000 | 250 | 10 | 108 ms | 119 ms | 119 ms | 5.5 | 1.3 | 187 |
| 500 | 3,000 | 250 | no limit | 294 ms | 369 ms | 391 ms | 24.1 | 1.3 | 187 |

40 days per row (20 for the last four). Every call ended `OK`, except the
row that approaches the cap ten names at a time, where every call is
`RELAXED` by design. The last row asks for all 250 exits in one call
(`max_name_exits=None`), which is the most work a call can be given.

The budget in [engineering.md](engineering.md) is a median under 300 ms and a
99th percentile under 1 s at 500 names and about 3,000 lots, and under 3 s
with the name cap. Both are met.

The first version, timed back to back with this one, took 12, 44, 69, 80, 793
and 341 ms on the same rows at 2.0 to 2.5 solves a call (29.9 with the cap). The difference is the side
search: three more solves a call on these books, and the first of them (the
relaxation) is a larger problem. The check of each answer adds about 1%.

Where the time goes: more than 90% of a call is inside Clarabel. Assembling
the matrices is under 1 ms at 500 names and 2.5 ms at 40,000 lots.

**Direct conic form against CVXPY with parameters.** One convex solve, same
formulation, CVXPY 1.9.4 compiled once and re-solved with new parameter
values, which is its best case (a real book gains and loses lots every day,
and each change is a recompile):

| Size | CVXPY first solve | CVXPY re-solve | Direct (build + solve) |
|---|---|---|---|
| 100 names, 1,000 lots | 18 ms | 5.5 ms | 4.5 ms |
| 500 names, 3,000 lots | 43 ms | 21.7 ms | 14.1 ms |
| 1,000 names, 40,000 lots | out of memory compiling (asked for 24.7 GiB) | | 385 ms |

The direct form is kept. CVXPY is a development dependency only, used by the
tests as an independent reference.

**Warm starts.** Clarabel is an interior-point method and has no warm start
(its Python API offers none in 0.11.1). It can re-use a factorization
structure through `update()` when the sparsity pattern is unchanged; setup is
4 ms of a 13 ms solve at 500 names. That was not built: the pattern changes
with the sides, and the budget is met without it (the lead's decision for M5:
no factorization-reuse path now).

**Solver options tried** at 500 names and 3,000 lots (one solve, 13.2 ms as
shipped): the `faer` linear solver 14.4 ms, `faer` on four threads 13.4 ms,
no presolve 12.4 ms, tolerance 1e-6 instead of 1e-8 11.5 ms. None is worth a
change. At 40,000 lots (385 ms as shipped) all four were slower.

**In the loop.** The 15-year weekly synthetic pipeline at 500 stocks (756
steps, seed 0, no costs, `simulate.run(..., check_tax_each_step=False)`):

| | Whole run | In `propose` | Median / 99th pct / max per call | Losses | Gains | Mean forecast TE | Open lots at end | End value (index $3,739,553) |
|---|---|---|---|---|---|---|---|---|
| Threshold stand-in | 6.9 s | 0.3 s | 0.2 / 1.1 / 1.4 ms | $504,825 | $0 | 0.53% | 38,651 | $3,476,868 |
| Optimizer, defaults | 42.4 s | 37.2 s | 49 / 95 / 112 ms | $518,118 | $11,277 | 0.48% | 1,464 | $3,677,704 |

All 756 calls ended `OK` with no retry, 3.10 solves a call (1.46 and 15 s in
`propose` before the side search was extended). Predicted and booked tax
agree to the cent over the run (-$192,856.01), and no loss was disallowed.
Solves are faster here than in the table above because a book the optimizer
has managed for years holds about 1,500 lots, not 3,000.

## Evidence

| Claim | Test |
|---|---|
| The convex core is solved correctly | `test_the_convex_core_matches_a_dense_solve_by_another_solver`: dense covariance, CVXPY and OSQP against factor form and Clarabel, objectives equal to 1e-7 relative over 12 cases with every constraint type |
| Optimality conditions hold | `test_the_solution_satisfies_the_optimality_conditions`: primal feasibility and the sign of every reduced cost. And in every call: the residual check under "The ladder" |
| Sides: measured against exhaustive search | `test_side_selection_against_every_assignment_of_sides` (six settings, 20 cases each) and, slow, `test_side_selection_on_the_sixty_cases_of_the_review`; table under "Sides" |
| The name cap is near exact on small cases | `test_the_name_cap_against_every_set_of_names`, gaps under "The name cap" |
| Closed forms | No tax and no cost: trades to the index (weights within 2e-6). No holdings: buys the index. No risk aversion: sells every unblocked loss lot in full, no gain, and no lot at zero gain. All gains and a high tax weight: holds |
| Predicted tax is booked tax; no wash sale | `test_every_trade_list_is_booked_as_predicted_with_no_wash_sale` (500 generated ledgers; hypothesis draws the size, history length, account scale, distance from the index and settings), and for arbitrary sales `test_the_tax_in_the_objective_is_the_tax_the_ledger_books` |
| The same through corporate actions | `test_a_loop_with_splits_spin_offs_mergers_and_missing_prices`: hypothesis draws several days of outside trades, splits, spin-offs, stock mergers and missing prices on a ledger with two share classes; every list is booked, with no loss disallowed then or later |
| Never worse than holding or the stand-in | `test_never_worse_than_holding_or_the_threshold_stand_in` |
| Share classes are not washed against each other, with nothing configured | `test_substantially_identical_stocks_are_never_washed_against_each_other`, `test_the_ledgers_share_classes_are_respected_without_any_configuration`, `test_the_wash_window_is_the_ledgers` |
| Every rung of the ladder | `tests/test_optimizer_ladder.py`, with the fault injected through the `solver` argument |
| A wrong answer labelled solved is not traded | `tests/test_optimizer_guards.py`: eight kinds of bad return from the solver, with and without a name cap, and the residuals of a real and a wrong solution |
| Inputs | Same file: target validation, NaN prices, negative cash, no value, nothing tradable |
| The name cap is approached | Same file: exits per call, the turnover cap slowing it, the reason on the trade list |
| End to end | `tests/test_optimizer_end_to_end.py`: the weekly loop with share and cash conservation and predicted-equals-booked tax asserted at every step; five seeds among the slow tests |

The default run (`uv run pytest`) leaves out tests marked `slow` (the
five-seed simulation and the 60-case side table, about 35 s). Run everything
with `uv run pytest -m "slow or not slow"`.

Mutation checks, 2026-12-19, on the first version: 31 deliberate wrong
changes to the package, one at a time. 23 were caught by the tests as first
written. Seven survived and each is now caught by a directed test in
`tests/test_optimizer_units.py`. One is equivalent (the sign of `X` in
`f = X'a` does not change `f'Ff`). The directed tests also found a real
difference: a lot exactly at the fallback threshold fell on the other side
from the stand-in, from the order of two multiplications. The checks were
not repeated after the review changes.

## Limits

- **One day at a time.** No look-ahead: it does not price the 30-day block a
  purchase puts on later loss sales, a lot about to turn long-term, or the
  value of keeping a loss for later.
- **Losses are always worth their rate.** The objective uses the "losses
  always usable" convention. The stand-alone-account convention (netting, the
  $3,000 cap, carryforwards) is not in the objective.
- **Sides and names are heuristics.** The side search is not exact in about
  one small case in twenty-five overall and one in six in its worst corner (table
  under "Sides"). At full size only a lower bound on its gap is measured. The
  name cap's gap is measured on small cases only.
- **Costs are proportional.** One rate for every stock. No spread-plus-impact
  model; a per-stock cost needs a change to `apply_trades` and was deferred
  by the lead.
- **No factor or sector drift bounds.** `design.md` lists them; they are a few
  more rows on `f` and were not asked for in M5.
- **No second conic solver.** If Clarabel fails at all three levels the
  threshold rule answers. `ConicSolver` in `qp.py` is the seam if one is
  wanted later.
- **A loss sale is not freed by selling the recent purchase that blocks it**,
  though the ledger would allow it.
- **Limits can be overshot by rounding.** Selling out a lot's last dust can
  exceed the turnover cap by that dust; dropped dust trades can leave an
  active weight outside its bound by the same amount.
- **The dust limit is applied after the solve.** When `min_trade` is a
  visible share of the account ($500 on a $1,000 account), the rounded
  optimum can lose to the threshold rule and the call ends in `FALLBACK`.
- **Stocks without a price** are valued at zero and not traded.
- **40,000 lots takes about 1.5 s.** Accepted by the lead for M5 at the
  first version's 0.8 s; the side search has since added solves. Fine for
  one backtest, slow for a large grid. Options: `side_trials=0` (about
  0.85 s, at the accuracy in "Sides"); and, not built, re-use Clarabel's factorization
  across the re-solves; merge a stock's lots whose tax per dollar is within a
  small tolerance; a first-order solver.
- **Defaults are from synthetic data.** `risk_aversion`, `cash_buffer` and
  `max_name_exits` are to be recalibrated on real data in M8.

## Sources

- Moehle, N., Kochenderfer, M. J., Boyd, S., Ang, A. (2021). "Tax-Aware
  Portfolio Construction via Convex Optimization." *Journal of Optimization
  Theory and Applications* 189. arXiv:2008.04985. The lot-level convex
  formulation. **To verify:** journal volume and the paper's wash-sale
  treatment.
- Boyd, S., Busseti, E., Diamond, S., Kahn, R. N., Koh, K., Nystrup, P.,
  Speth, J. (2017). "Multi-Period Trading via Convex Optimization."
  *Foundations and Trends in Optimization* 3(1). Factor-form risk, linear
  transaction costs.
- Goulart, P. J., Chen, Y. (2024). "Clarabel: An interior-point solver for
  conic programs with quadratic objectives." arXiv:2405.12762. The solver and
  its conic form.
- Stellato, B., Banjac, G., Goulart, P., Bemporad, A., Boyd, S. (2020). "OSQP:
  an operator splitting solver for quadratic programs." *Mathematical
  Programming Computation* 12. The reference solver in the tests.
- Diamond, S., Boyd, S. (2016). "CVXPY: A Python-embedded modeling language
  for convex optimization." *Journal of Machine Learning Research* 17. The
  reference formulation in the tests.
- Bienstock, D. (1996). "Computational study of a family of mixed-integer
  quadratic programming problems." *Mathematical Programming* 74. Cardinality
  constraints. **To verify:** that the hardness result is stated there.
- IRC §1091 and Treas. Reg. §1.1091-1, as read for [tax-rules.md](tax-rules.md).
