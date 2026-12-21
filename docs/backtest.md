# The backtester and the study runner

A backtest walks one account through a market day by day: it applies
corporate actions, marks the holdings, takes cash in and out, pays tax, and on
decision days asks a strategy for trades and books them. A study is a grid of
backtests run across processes. Every share and dollar goes through the
ledger, which is the book of record; the engine keeps its own running totals
only to check the ledger against, and stops the run when they differ.

Everything measured here is on the **synthetic** market
(`openharvest.backtest.synth`): seeded factor-driven prices with generated
corporate actions and a top-N index rebuilt every quarter. The numbers show
the mechanics and the cost of running them. They say nothing about real
markets or about what any strategy earns. Not tax advice.

## Running it

```
uv run python -m openharvest.backtest run --out runs --strategy tax_aware --stocks 500 --days 3780
uv run python -m openharvest.backtest run --out runs --manifest runs/<run_id>/manifest.json
uv run python -m openharvest.backtest check runs/<run_id>
uv run python -m openharvest.backtest spec --strategy threshold > spec.json

uv run python -m openharvest.study run studies/demo --preset small
uv run python -m openharvest.study run studies/demo            # the same command resumes
uv run python -m openharvest.study status studies/demo
uv run python -m openharvest.study collect studies/demo
```

A run is defined by a `RunSpec` (`backtest/spec.py`): the market, the
strategy and its parameters, the tax settings, and the account's schedule. Its
id is `bt-` plus the first twelve hex digits of the hash of that spec, so the
same spec is always the same run and a different parameter is a different one.
For a market read from files (`store`, `real`) the spec carries a version of
the data, filled in when the run starts, so the same settings on other data
are another run (see Nothing on trust).

### Reproducing a run

`manifest.json` in a run's folder holds the full spec, the git commit and
whether the tree was dirty, the fingerprints of the market, index and risk
inputs and one hash over all of them and the spec, the versions of Python,
numpy, polars, scipy and clarabel, the thread settings the process ran under,
the seed, the count of each solve status, every counter below, the flagged
security-days it met, timings by stage and peak memory. `run --manifest` reads
the spec back out of it and runs it again; the same code and inputs give the
same tables (tested: `test_a_run_is_reproduced_from_its_manifest`). The `run`
table is the one exception, since it records when the run happened.

### What a run writes

`<out>/<run_id>/` holds one parquet file per table, each validated against
its contract in `schemas.py` before it is written:

| Table | Rows |
|---|---|
| `run` | one: id, times, git commit, the spec, the input hash, warnings, fallbacks |
| `trade` | one per lot sold and per purchase, with price and cost |
| `lot_snapshot` | the open lots at each year end and on the last day |
| `realization` | every closed lot piece: sale, merger, delisting, worthless |
| `dividend_income` | every cash dividend received |
| `daily` | one per day: value, cash, flow, tax paid and owed, returns, index level, what the decision did |
| `tax_year` | one per calendar year: results, carryforwards, tax, when it was settled |

Three things about `daily` and `tax_year` that are easy to read wrongly:

- `daily.ret` is the account's return before tax and time-weighted: flows
  and tax payments are taken out of it. It is the figure to set beside the
  index, not the result for the investor.
- `daily.index_level` is 1 on the run's first day, wherever in the market
  the run starts. `forecast_te`, `predicted_te` and `lots` are filled on
  decision days and empty on every other day.
- `tax_year.from_account` means something only where `settled` is filled.
  A year's `carry_in` is the year before's `carry_out`; both are zero under
  the `unlimited` convention. `carry_left` is what is still carried after the
  last year, reported and given no value anywhere.

`run.warnings` counts every time a stated rule below had to be applied (all
counters except `actions_applied` and `decisions`), plus `relaxed` solves,
plus a checkpoint that was found and not used. `run.fallbacks` counts
decisions whose trade list came back `fallback` or `hold`. The count behind
each is in the manifest.

A realization or dividend row carries the security id that was in force when
it was booked; a later change of id does not rewrite it.

A run works in `<run_id>.partial/` and is renamed to `<run_id>/` only after
`COMPLETE.json` lists the SHA-256 of every file. A folder without a
`COMPLETE.json` that matches its files is not a finished run; `check` says
which file fails.

## One simulated day

In this order, every day:

1. **Corporate actions** with today as their ex-date, applied through the
   ledger to what is held, in the order given under Corporate actions.
2. **Marks.** Each security with a close today is marked at it; one without
   keeps its last mark.
3. **Value check.** Yesterday's holdings at today's total returns must equal
   today's holdings at today's marks (see Conservation).
4. **Scheduled cash flow**, if one falls today, in or out.
5. **Tax**, if a year's tax falls due today.
6. **Fill**, with `fill_lag=1`, of the trade list decided yesterday.
7. **Decision**, if today is a decision day or cash is below zero: the
   strategy sees the open lots, the risk forecast, the index weights, today's
   closes and the cash, and returns a trade list. By default it is booked at
   once, at today's closes.
8. **Exact checks** of cash, shares, basis and proceeds against the ledger.
9. The day's row is recorded; lots are snapshotted at year end; the state is
   checkpointed every 252 trading days.

Decision days are the first day, then the last trading day of each ISO week
(`weekly`, the default), each month, every day, or every N trading days;
plus, by default, every index rebuild day and every day with a scheduled
flow.

### When trades fill

By default a trade list is booked at the same closes the strategy saw when it
made it. That is a **mild look-ahead**: nobody trades at a close they have
already seen. It flatters any rule that reacts to the day's price, a loss
harvester included, by the part of the next day's move that the close
predicts, which on this market is none (returns are independent from day to
day) and on a real one is small but not zero. The only friction is a
proportional cost (`cost_rate`, a fraction of traded value on both sides).
There is no market impact.

`fill_lag=1` books the list at the next trading day's closes instead. Then:

- The decision is made as before. Nothing is booked that day.
- Next day the corporate actions, marks, flow and tax of that day come
  first. A flow or a tax payment on the fill day therefore changes the cash
  the list has to work with.
- The list is restated: a sale is the same fraction of its lot (so a split
  in between changes nothing; a lot that no longer exists is dropped); a
  purchase is the same number of shares times any split ratio in between. A
  line in a security that has no price that day, has left, may not be traded
  that day, or would now be a wash-sale purchase when it was not at the
  decision, is dropped (`order_lines_dropped`).
- Purchases are scaled down to what the cash and the sale proceeds at the
  fill's prices pay for (`orders_scaled_down`).
- The day's `daily` row carries the trade, with the forecast made at the
  decision. A list decided on the last day is never filled
  (`orders_unfilled`).
- Cash made negative by a withdrawal stays negative for the one day the
  sales take to fill.
- A sale that was a gain at the decision can be a loss at the fill, and a
  loss next to shares bought in the last 30 days is a wash sale. A harvester
  that never washes a loss with same-day fills washes a little with late
  ones; the ledger books it either way.
- The first day's purchases fill on the second, so the account spends its
  first day in cash. Over a run that is one day's index return, up or down,
  in the pre-tax difference from the index. Compare runs with and without
  the lag from the second day on.

Measured effect of the lag: see Sensitivities.

## Corporate actions

Each action row is read in one place, `market.resolve`, which turns a
security's rows for a day into steps (`restate`, `income`, `capital`,
`spin_off`, `cash_out`, `worthless`, `exchange`, `neutralise`, `skip`). The
market's total returns are computed by walking those steps
(`holder_outcome`), the index is built from those returns, and the engine
books the same steps through the ledger. There is no second reading for the
two to disagree on.

Order on one security-day, and what each amount means:

1. **Restatements** (split, stock dividend). `ratio` is shares held after
   per share held before: 2.0 for two-for-one, 1.05 for a 5% stock dividend.
   The engine converts to the ledger's own argument. A ratio that cannot be
   a multiplier (not finite, outside 0.0001 to 10,000, or for a stock
   dividend not above 1 and at most 3) stops the build with the row.
   A `split` row whose source ends in `adjustment_factor` is **not a
   split**: it is the price vendor's factor for value that left the share as
   something other than a cash dividend (a spin-off with no row of its own,
   a distribution in kind). Shares do not multiply. With a factor `f` above
   1 and a last close `p`, the holder is paid `p x (1 - 1/f)` per share as a
   return of capital: the cash a holder would have had by selling what was
   distributed at the value the vendor gave it. Basis falls by it, and a
   gain is recognized only past zero basis (`factors_as_capital`). A factor
   below 1, or one with no last close to value it against, is applied to
   the share count as the vendor's own series does (`factors_restated`),
   and every such row applied to a held position is listed in the manifest
   (`factors_restated`: date, security, factor, shares before), because the
   rule is right for some and wrong for others and code cannot tell which.
   Of the two in the store, 83344400 on 2016-09-06 (0.955) is a true
   consolidation. **77384000 on 2026-06-29 (0.9535) is known wrong**: it is
   a one-for-two reverse split times a distribution, so the holder is left
   with 0.9535 shares per share where the real holder has 0.5, 1.907 times
   too many. The account's value is right that day and after (the vendor's
   factor is what makes its series continuous, and the price is the real
   one), so returns and tracking are unaffected; the share count, the
   per-share basis and anything read per share are wrong, and what the real
   holder received in the distribution is carried as extra shares of the
   parent. It ends when the data layer splits the row
   (`docs/agent/backtest.md`). A
   cash row the same day within 10% of what a factor paid is the same
   distribution stated twice and is not paid again
   (`distributions_stated_twice`).
2. **Cash distributions** (dividend, return of capital), **per share held
   after the restatements**. A dividend with a split's ex-date is quoted by
   the vendors per share as it trades that day, after the split. The other
   reading is one switch, `PanelRules.dividends_per = "pre_split"` (the
   `rules` option of a real market). A pair whose two readings differ by more
   than 2% of the day's return is counted and listed (`ambiguous_pairs`).
3. **Spin-offs**: `ratio` child shares per share now held. The child is
   valued, for the account, the index and the basis split alike, at its
   close that day; failing that its last close; failing that the row's
   `other_price`; failing that the parent's fall that day per child share,
   provided the child trades within 10 trading days (`receipt_wait`). A child
   with none of these is not booked: the holder keeps the parent and takes
   its fall (`spin_offs_written_off`). A stated price that differs from the
   close used by more than 0.5% is counted (`stated_price_not_used`).
4. **The exit**, at most one: cash merger, delisting, worthless, stock
   merger, or a ticker change that names another id. A second exit row on
   the day is not applied (`conflicting_exits`). A restatement dated the day
   a security leaves is not applied either: an exit value is per share as
   last quoted (`restatements_dropped_on_exit`). Distributions on the day are
   paid first, on the shares held coming in.
5. **A flagged distribution**, last (see below).

Shares received in a spin-off are received **after** the received
security's own steps that day: its close is after its split and ex its
dividend, so the new holder gets neither. Shares received in a **stock
merger or a change of id** are received **before** the acquirer's own steps:
a target's last day is the day before the exit row, so its holders own the
acquirer through that day and take its split and its dividend. The receipt
is valued at the acquirer's close restated by its splits that day plus what
it pays that day, and the exchanging securities' steps are ordered first
(targets before acquirers, `market._ordered`).

| Case | Rule | Counter |
|---|---|---|
| Stock merger, acquirer has no close that day | The shares are valued at the acquirer's last close; failing that at `other_price`; failing that the holding keeps the value it had (the target's last close less the cash paid), until the acquirer trades. | `receipts_at_last_close`, `receipts_valued_by_carry` |
| Merger or spin-off into a security the market does not carry | Stock merger: paid out in cash at `ratio x other_price + cash`, or the last close when no price is given. Spin-off: skipped. | `actions_other_missing`, `mergers_cashed_out` |
| Stock merger into a security the market carries but that has no close on or after the day (a foreign acquirer with no stored prices) | The same cash-out, listed with the acquirer's id in the manifest (`mergers_cashed_out`: date, security, acquirer, shares, value). **This realizes a gain or loss the real deal may not have**: a share-for-share exchange is usually not a sale. It is the stated cost of not having the acquirer's prices. | `mergers_cashed_out` |
| A close whose source ends in `suspect_price` | Not a price. The security keeps its last mark, earns no return that day or into the next close from it, and may not be traded that day; the index treats it the same way. Listed in the manifest (`suspect_prices`) when held or an index member. A suspect row after the security's exit is counted in the panel statistics only. | `suspect_prices` (panel), `suspect_price_days`, `stale_marks` |
| Spin-off with no basis allocation | Basis is split by the values above: `ratio x child value` against the parent's close. | `spin_offs_allocated_by_value` |
| Ticker change | With no new id: ignored (the id is the identity). Naming another id: the lots move to it with basis, dates and open wash-sale windows intact. If the new id is already in use in the ledger (held, or a loss on it still inside its window) the change is booked as a one-for-one stock exchange instead: basis and holding period carry, and the shares are not replacement shares for that loss. | `ticker_changes_ignored`, `id_changes_as_exchange` |
| A security stops pricing with no exit row | After 20 trading days without a price (`stale_days`) it is closed at its last price, for the account and the index, as a delisting with source `derived:stale_price`. Until then it is held at its last mark. | `stale_marks`, `stale_exits` |
| An action on a security that is not held | Nothing happens. | `actions_not_held` |
| A security received with no close that day | Marked at the value it was booked at until it trades; that value is what its first return is measured from. | `unpriced_receipts` |

### A distribution the data builder did not believe

A row whose source ends in `suspect_distribution` is never paid. If nothing
else were done, the price fall that came with it would be a loss that only a
strategy that sells can take: a harvester would book it, the never-sell
baseline would carry it, and the difference would be an artefact of bad
data. So the security-day is **neutralised**, for the account and the index
alike:

- The holding is restated by the ratio that makes the day's return zero
  after that day's other actions (a share-count change in the ledger: basis
  and holding period carry, nothing is realized, no cash moves).
- The security may not be bought or sold that day (`blocked_names`).
- From the next day it moves with its price again. The price level keeps
  the fall; the share count has absorbed it. No jump is booked later.

Counted (`suspect_distributions_neutralised`) and listed: the manifest's
`flagged` holds every such security-day on which the security was held or in
the index, with the amount. On an exit day, or with no price to neutralise
against, the amount is simply not paid (`suspect_distributions_refused`).
`refuse_flagged` in the run settings stops a run at the first flagged row on
a held security or an index member instead.

### Checking the rows against the prices

The engine's value check compares the ledger with returns built from the
same rows, so it cannot see a row that disagrees with the prices: both sides
would be wrong together. `market.check_actions` is a separate pass over the
closes and the raw table, run when a panel is built:

- a close, restated by that day's split ratios, outside 0.6 to 1.7 times the
  last close (a halving with no split row, a split row with no halving);
- a cash amount above a quarter of the last close that is not flagged and
  not confirmed (a source ending in `distribution_confirmed` or
  `confirmed_special` has been checked against a filing);
- an exit value outside the same band around the last close.

Exceptions do not stop anything. They are counted (`inconsistent` in the
panel statistics) and listed with date, security and size under `reports` in
the run's `sources`, beside the flagged rows and the ambiguous pairs.

## Other stated rules

Each rule has a counter in the manifest and a test.

| Case | Rule | Counter |
|---|---|---|
| Index rebuild | The index earns the effective day's return on the old weights and moves to the table's weights at that day's close. The decision that day sees the new weights. | (rebuild days are decision days) |
| A member has no price on a decision day | Its price is passed as missing and its target weight is zero; the other targets are scaled to sum to one. It keeps its last mark. A trade in it is refused and stops the run. | `missing_price_names`, `stale_marks` |
| A held name has left the index | It stays in the problem with target weight zero; the strategy decides (the references sell it, the optimizer weighs tax against risk). | `held_outside_index` |
| Cash below zero after a withdrawal or tax | A decision is forced that day even if none is scheduled. The trade list may raise cash but may not spend any. If the strategy leaves cash negative the run goes on and the day is counted. No interest is charged. | `decisions_forced`, `negative_cash_days` |
| Trade list status HOLD, FALLBACK or RELAXED | Whatever the list contains is booked like any other. Each status and reason is counted. | manifest `statuses`, `reasons` |
| A security the risk model does not cover | It stays in the problem with the mean exposures of the covered names and the 95th percentile of their specific variances. | `uncovered_names` |
| The first day, with a stored risk model served a day late | There is no forecast from the day before. That one decision uses the forecast dated the same day. | `risk_first_day` |
| A security the stored risk model has no row for | The risk store's own stand-in (its `fill` option). Told not to fill, the run stops with the day. | `risk_rows_filled` |
| A position whose security has never had a price | Its first mark is taken as it is; the value check cannot explain it by a return. | `first_marks`, `unmarked` |
| A tax year settled while a wash-sale window is still open | Settled on what is known that day. | `tax_years_settled_early` |
| No index member has a price | The decision is skipped. | `decisions_skipped` |
| A name not held whose close is under `min_open_price` (1 USD by default, a run setting; 0 switches it off) | It is passed as not tradable for that decision: no new position. A name already held stays and can be sold. The index must apply the same rule when it is rebuilt, or the account cannot follow it. | `low_price_names` |
| A close under 0.10 USD | Nothing special: a holder's return out of a 4-cent close is what he earned, and the account books it. The risk panel does not form that return (`docs/risk-model.md`), because it estimates from returns and a cent is a quarter of that price; the account is not estimating anything. The price floor above keeps new money out. | none |
| Every index member is written off on one day | The index has no level after that. Building it stops with the day. | an error |

A trade list the ledger cannot book (an unaffordable purchase, more shares
than a lot holds, a stale book) stops the run with the day and the ledger's
reason. The reference strategies and the optimizer are built never to
produce one, and a property test holds them to it.

## Taxes

- Realized results come from the ledger: short- and long-term by each
  realization's own holding period, with wash-sale disallowance already
  applied. The engine keeps a running sum and compares it with the ledger's
  full record at each settlement and at the end.
- A calendar year's tax is settled on the first trading day on or after 15
  April of the next year (`pay_month`, `pay_day`). With `pay_from_account`
  (default) the amount leaves the account's cash; a negative amount (a
  saving) enters it. Without it the tax is recorded and carried as owed.
- Convention **`netted`** (the default, and the headline): the account on
  its own (`tax.tax_netted`). Short and long are netted, at most 3,000 of
  net loss a year offsets ordinary income at the ordinary rate, and the rest
  is carried forward by character. A loss still carried at the end has **no
  value in any headline figure**; it is reported as `carry_left`
  (`carry_left_after_liquidation` once everything is sold).
- Convention **`unlimited`**: each year's short-term result at the
  short-term rate, long-term at the long-term rate, a net loss an immediate
  saving at that rate. This assumes the investor has unlimited gains
  elsewhere of the right character every year. It is an **upper bound** on
  what harvesting is worth and is reported as one.
- Every cash dividend is taxed at the `dividend` rate (default 23.8%).
  Qualified and non-qualified dividends are not told apart.
- Default rates: short-term 40.8%, long-term 23.8%, ordinary 37%.
- Tax paid or received is not counted as investment return; nor is a flow.

Three end values, in the manifest's `summary`:

- `value`: stocks at the last marks plus cash. Tax already settled is out
  of it; tax owed and not yet settled is still in it.
- `value_after_tax_due`: `value` less the tax owed on what has been
  realized. Nothing more is sold. This is the hold-forever value.
- `liquidation_value`: every lot sold at the last marks, the trading cost
  and the tax on all of it paid, loss carryforwards used against the gains.
  This is what could be withdrawn.

A harvesting strategy defers tax; it does not remove it. `value` flatters it,
`liquidation_value` charges it for every deferred dollar at once, and the
truth for a given investor lies between. Report both.

## Conservation

Checked on every day of every run. A difference stops the run with the day,
the security where there is one, and both numbers.

| What | How | Tolerance |
|---|---|---|
| Cash | Opening cash plus flows less tax paid plus the ledger's own totals (proceeds, capital returned, income, less cost paid) equals the engine's cash. | exact |
| Shares, per security | The engine's running count from its own trades and actions equals the ledger's position. | exact |
| Basis | Cost paid less capital returned plus disallowed losses less the basis of everything realized equals the basis of the open lots. | exact |
| Proceeds | The proceeds the ledger was paid, the sum of proceeds over its realization records, and the engine's own total from trades and actions are one number. Tax is computed from the records and cash from the total; this is what ties them. | exact |
| Trades | Cash the ledger moved equals what the trade list implies on the share grid; the lots and quantities sold are the ones asked for. | exact |
| Dividends | The ledger's record equals shares held times the amount. | exact |
| Value | Yesterday's holdings at today's total returns equal today's holdings at today's marks. | 1e-9 of the account's value plus 1e-6 USD |
| Yearly | At each settlement the running tax view equals the ledger's full record for the year. At the end every year's tax inputs (short, long, disallowed, dividends) are summed again from the realization and income records and compared with what the tax was computed on. | exact |

The value check proves the ledger and the market's returns agree with each
other. Both come from the same action rows, so it does not prove the rows
agree with the prices; that is the separate check above.

The exact checks use the ledger's change stamps so they cost what changed,
not the whole book. At each checkpoint, on loading one, and at the end the
same checks are made from every lot with no cache.

## Strategies

All sit behind the `Optimizer` seam and take the run's tax rates, cost rate
and smallest trade, so what a strategy plans and what is booked agree and
every strategy in a study works under the same floor.

| Name | What it does |
|---|---|
| `index_tracker` | Trades every stock to its index weight at each decision. Ignores tax (it may wash its own losses). With tax rates at zero this is plain index tracking. |
| `no_harvest` | Buys toward the index with whatever cash arrives and never sells, except a name that has left the index and what a withdrawal or tax bill forces. It does not buy a name while that would wash a loss. The baseline a harvesting strategy is measured against. |
| `threshold` | The rule from `smoke.py`: sell lots that are down 10% or more, do not buy a stock back while that would wash the loss, spend cash toward the index. Money it cannot put into a blocked stock goes to the stocks it may buy, in proportion to their index weights, instead of waiting in cash. |
| `tax_aware` | The M5 optimizer. |

`min_trade` (100 USD by default) is one setting of the run for all four. The
reference strategies concentrate small purchases: the cash to spend goes to
the most underweight names, to as many as leaves each purchase at or above
the floor. The optimizer takes the same floor as its own smallest trade.
Without a floor a weekly trickle of dividends is spread over hundreds of
names in hundreds of thousands of tiny purchases. What the floor changes in
the results is measured under Sensitivities.

## Nothing on trust

A checkpoint, a finished run and a prepared market are files someone or
something may have changed. None is used because it is there.

- **A checkpoint** is a header, a SHA-256 of the payload, and the payload.
  It is used only if the checksum matches and the header equals this run's:
  the hash of the inputs (market, index and risk fingerprints and every
  parameter), the strategy, the run settings, the days, and the code version.
  Otherwise the run starts from the beginning, the manifest says why
  (`checkpoint_not_used`) and the run's warnings count it.
- **A finished run** is kept only if every file matches its hash in
  `COMPLETE.json` and the inputs hash in its manifest is the one the inputs
  give now. Otherwise it is removed and run again, and the manifest of the
  new run says why (`redone`).
- **A prepared market** (`panels/<id>/`, or a `store` market): `meta.json`
  lists the SHA-256 of every array and carries a hash of itself. Opening
  checks both, then derives the market fingerprint again from the closes and
  the action table and the risk fingerprint from the risk arrays, and
  compares them with the recorded ones. A store that fails is refused.
- **The data version is in the run id** for `store` and `real` markets: the
  store's self-hash; for a real market the price store's version name with
  the name, size and time of each price file, the bytes of the membership
  file and of a stand-in risk file, and the file listing of a stored risk
  model. A spec pinned to one version refuses to read another.
- **A risk source must have a fingerprint.** A stored model's is a hash of
  its files' contents. There is no fallback to a class name.

## The study runner

`StudySpec` (`study/grid.py`) is a base run plus grids of changes; a grid
maps a dotted path in the run spec to the values to try, and the study is
the union of its grids. Equal specs are one run.

- **Panels are built once**, for every kind of market. Each distinct market,
  with its index and risk model, is written to `panels/<id>/` as arrays and
  opened memory-mapped and read-only by every worker. Workers share the
  pages through the operating system's file cache; nothing is pickled to
  them but the run spec. A stored risk model is not copied: the store holds
  its description, and each worker opens the model itself after checking it
  has not changed.
- **Workers are processes started by spawn** (the only start method on
  Windows), reused for run after run. Each has its own pipe to the parent and
  is handed one run at a time, so a dead worker is known to have taken
  exactly one run with it. A worker watches its parent and exits when the
  parent is gone, however it went, so none is left running.
- **One worker per physical core by default** (`--workers` to change it). A
  second worker on the same core added little (measured below).
- **Threads are set, not defaulted.** Every worker is started with each
  numerical library's thread variable set to `--threads` (1), whatever the
  caller's environment says. A single run from the command line and a study
  with `--workers 0` restart themselves once under the same setting. The
  settings actually in force are recorded in each run's manifest.
- **One study run per folder.** `study.lock` names the process holding the
  folder; a second `run` fails at once. A lock left by a process that no
  longer exists on this machine is cleared and reported.
- **What counts as finished** is one rule (`runner.classify`) used by `run`,
  `status` and `collect`: the folder is there, every file matches its hash,
  and the inputs hash is the one the prepared market and the spec give now.
  Other states: `corrupt` (a file missing or changed), `stale` (run on other
  inputs), `failed`, `partial`, `pending`. `status --no-check` skips the
  hashing and says so.
- **Resume.** `run` on an existing folder keeps every finished run, redoes
  corrupt and stale ones (counted apart), and continues an unfinished one
  from its last checkpoint if the checkpoint passes.
- **Failure.** A run that raises is recorded with its error and traceback
  (`attempts.jsonl`, and `FAILED.json` in its partial folder) and the study
  goes on. A run whose worker dies is tried again in a new worker, twice in
  all by default, then recorded as failed. `--timeout` kills a run that takes
  too long.
- **Collection.** `tables/` holds each run table joined across runs, plus
  `runs.parquet`: one row per run with every parameter and every summary
  number. `collect` refuses a study in which any run is not finished and
  says how many are in which state; `--allow-partial` collects the finished
  ones and writes `tables/INCOMPLETE.json` naming every run left out and
  why. Each run's table is read and validated against its contract, and
  checked to hold that run's rows only, before it is joined, at any size.

## Real data

`backtest/real.py` reads the stored price and action tables read-only. A
`real` market takes, as options: an `index_membership` file (the real index
is not built yet); a risk source, either a stored model (`risk_model` by
name or `risk_folder`, served `risk_lag` trading days late, default 1) or a
stand-in file; and `rules`, the `PanelRules` fields, among them the
`dividends_per` switch.

A stored model (`backtest/stored_risk.py`) must cover the market's calendar:
a market day inside the model's span with no forecast is refused. Rows are
matched by security id.

The panel holds the index's members and every security a member can be
exchanged into (`real.with_acquirers`), so a stock merger has something to
pay. The adapter applies the data layer's marks: where a security-day has
rows from several sources the non-suspect one is used, a `suspect_price`
close is masked, and exits come from the filings as the action table gives
them.

### A smoke run, 2026-12-20: pipeline counters only

**Survivor-biased, not a result.** The store has 483 priced securities,
every one chosen because it existed in 2026 or was fetched for a reason;
the index is a stand-in (the 250 largest stored common stocks by close
times shares, rebuilt each quarter end, close at least 1 USD). Nothing
about returns, tracking or tax from this run means anything and none is
reported here. The run exists to show that the pipeline finishes and to
count what the rules did. Output:
`data/runs/smoke_2026-12-20_survivor_biased_not_a_result/` (2.4 MB, with a
README saying the same).

2019-01-02 to 2026-12-18, 2,003 trading days, 302 securities (2 of them
outside the index: acquirers), 32 rebuilds, weekly decisions, 5 bp cost, the
stored `fundamental` risk model a day late.

Panel, once for all four runs:

| | Count |
|---|---|
| Action rows in the window on panel securities | 7,012 |
| Flagged distributions, neutralised | 1 |
| Price factors paid as a return of capital / applied to shares | 15 / 1 |
| Distributions stated twice | 1 |
| Stock mergers cashed out (acquirer has no stored prices) | 2 |
| Suspect closes masked | 4, all after the security's exit; none held |
| Securities that stop pricing with no exit row | 1 |
| Split and cash on one day whose readings differ over 2% | 1 (a reverse split with a 26.97 cash distribution, 2019-06-03, 59% apart) |
| Price moves the action table does not explain | 64 security-days; 53 are one failed bank's sub-dollar quotes after March 2023 |

Runs (repeated on 2026-12-21 after the review fixes): all four finished,
every conservation check passed, no warnings. Each manifest carries
`evidence_caveat`.

| | index_tracker | no_harvest | threshold | tax_aware |
|---|---|---|---|---|
| seconds | 5.7 | 5.5 | 6.6 | 21.3 |
| decisions (forced) | 442 (6) | 443 (7) | 443 (7) | 443 (7) |
| trade list status | ok 442 | ok 443 | ok 443 | ok 443 |
| actions applied / on names not held | 6,399 / 613 | 6,390 / 622 | 6,408 / 604 | 6,283 / 729 |
| factors as capital / restated / stated twice | 12 / 1 / 1 | 12 / 1 / 1 | 12 / 1 / 1 | 13 / 1 / 1 |
| mergers cashed out while held | 1 | 1 | 1 | 1 |
| flagged day neutralised while held | 1 | 1 | 1 | 1 |
| stand-in forecast rows, all panel columns, summed over decisions | 6,956 | 6,970 | 6,970 | 6,970 |
| of those: first close after the forecast day | 2,065 | 2,066 | 2,066 | 2,066 |
| last close before it | 3,934 | 3,945 | 3,945 | 3,945 |
| no close in the panel (the two acquirers) | 884 | 886 | 886 | 886 |
| closes on both sides | 73 | 73 | 73 | 73 |
| held outside the index (name-decisions) | 131 | 130 | 2,759 | 2,189 |
| suspect closes on held names, low-price names, stale marks | 0 | 0 | 0 | 0 |

(`tax_aware` differs from the first run of 2026-12-20 in three counters
because the risk model was refitted in between and its trades changed; the
other three have the counters they had.)

What it shows, and what broke:

- **The first attempt failed at once**: the adapter looked for the stored
  risk model one folder too deep. Fixed, with a test. Nothing else stopped.
- **One cash-out is booked as a sale in every run** (a 2021 acquisition by a
  foreign company whose shares are not stored; about 2,170 USD of a 1 M
  account). The other (2020) was not held on the day. See the limit above.
- **Stand-in forecast rows are columns of the panel that have no price on
  the forecast day**, not index members the model is missing. The risk
  store is asked for all 302 columns at each decision and makes up a row
  for each it does not hold: 6,970 over 443 decisions, 15.7 a decision. By
  cause (`risk_rows_filled_*` in the manifest): 2,066 not listed yet, 3,945
  after the last close, 886 the two acquirers with no prices at all, and 73
  with closes on both sides, every one of them a failed bank
  (71973900) between its scattered quotes after delisting, with no close on
  the forecast day itself. No security with a close on the forecast day
  lacked a forecast, and none of these rows can reach a trade list.
- **One price factor was applied to a held share count** (77384000,
  2026-06-29, 0.9535, about 39 shares in each run), which is the known
  wrong case under "Corporate actions". Value is unaffected; the share
  count after it is 1.907 times too high.
- **64 unexplained price moves remain**, against 189 before the data fix on
  a smaller panel. Most are a delisted bank quoted under a dollar. A real
  index would not hold it there; the stand-in does not either after its
  rebuild, but the moves are in the panel.
- **Rules that did not fire**: no suspect close on a held name, no name
  under the price floor at a decision, no receipt without a price. They are
  covered by the fixture tests only.

## How it is tested

- **Worked examples** (`test_backtest_examples.py`, `test_backtest_actions.py`,
  `test_backtest_tax.py`, `test_backtest_fill.py`): each small enough to do
  by hand, with the arithmetic in the comment. One for every pair of actions
  that can share a day, for every stated rule, and for every tax rule.
- **A second opinion on tax** (`test_backtest_tax.py`): runs of three and a
  half years, with settlements, long-term lots, carryforwards, both
  conventions and four different rates, whose every tax figure is worked out
  again in the test from the run's realization, dividend and lot tables by
  code that shares nothing with the engine.
- **Closed forms and a brute-force account** (`test_backtest_gate.py`):
  with tax and cost at zero and daily decisions the account is the index to
  1e-6; the never-sell account against a loop written in the test; over 24
  markets the mean shortfall that costs and cash do not explain is inside
  2 bp a year (measured -0.6, known to 0.4).
- **Properties** (`test_backtest_properties.py`): any small market crowded
  with actions, any strategy, schedule, convention, floor and fill lag
  conserves, reconciles and repeats.
- **Injected faults** (`test_backtest_rules.py`, `test_backtest_tax.py`,
  `test_backtest_resume.py`, `test_study_runner.py`): each conservation
  check, a checkpoint with one bit changed, a store with a changed array, a
  run on other inputs, a dead worker, a dead parent, a stale lock.
- **The golden study** (`tests/study_golden.json`) is a **regression
  snapshot**: numbers this code produced, compared with what it produces
  now. It shows that behaviour changed, not that it was right.
- **Mutation pass**: see `docs/agent/backtest.md`.

## Measured

Reference machine: 8 physical cores, 16 logical, Windows 11, Python 3.12.
Wall time, nothing else running. `uv run python -m benchmarks.run --backtest`.

### One run

500 stocks, 15 years (3,780 days), weekly decisions, 5 bp cost.

| Run | Time | Peak memory | Where the time goes |
|---|---|---|---|
| Threshold rule | 12.6 s | 388 MB | checkpoints 2.6 s, booking 2.4 s, exports 1.7 s, actions 1.6 s, marks 1.4 s, checks 1.0 s |
| Tax-aware optimizer | 57.9 s | 389 MB | the optimizer 40.5 s (808 decisions), booking 4.0 s, checkpoints 4.0 s |
| Threshold, stopped at four fifths and resumed | 8.4 s + 3.8 s | 388 MB | one day redone; the checkpoint is 6.3 MB |

Budget: the tax-aware run under 3 minutes and 2 GB. Everything this round
added (the verified checkpoint, the proceeds and yearly ties, the resolved
steps) is inside those times.

### The representative study

10 markets x 12 start dates x 2 conventions x 6 strategies = 1,440 runs,
500 stocks, up to 15 years, on the default 8 workers:

| | |
|---|---|
| Wall time | 3,962 s (66 minutes); budget 2 hours |
| Sum of the runs' own times | 31,213 s; longest run 119 s |
| Failed, resumed, redone | 0, 0, 0 |
| Memory | parent 1.3 GB peak; workers 3.2 GB private in total at their peaks (6.4 GB counting the mapped panels once per worker); largest worker 812 MB; budget 12 GB |
| On disk | panels 0.8 GB, run folders 1.5 GB, collected tables 1.5 GB |
| Collected | 2.9 million daily rows, 27 million trades, 13 million realizations, 21 million lot rows, 12,600 tax years |

Workers, on one market of that grid (144 runs):

| Workers | Wall time | Sum of run times | Against 4 workers | Workers' private memory |
|---|---|---|---|---|
| 4 | 685 s | 2,710 s | 1.0 | 1.2 GB |
| 8 (default: physical cores) | 411 s | 3,220 s | 1.67 | 2.3 GB |
| 16 (logical cores) | 271 s | 4,201 s | 2.53 | 4.2 GB |

Each run gets slower as workers are added (the sum of run times rises 19%
from 4 to 8 workers and 55% from 4 to 16), which is cores and memory
bandwidth being shared, not the runner waiting: the wall time is the sum of
run times over the workers to within 3%. Sixteen workers are still 1.5 times
faster than eight on this machine and use twice the memory, so
`--workers 16` is worth giving here when nothing else needs the machine. The
default stays at physical cores because it is the safe choice on a machine
that is also doing something else.

### What the study says, and how sure it is

Synthetic prices: these numbers show the mechanics and the size of the
noise, not what harvesting earns. The market has no momentum, no reversal
and no relation between a stock's past and future return, so a harvester's
pre-tax return against a never-sell account is noise around zero by
construction.

Advantage over `no_harvest`, in basis points of annual growth. Runs of at
least three years (1,200 of the 1,440). The mean over a market's start dates
first, then the mean and the standard deviation over the 10 markets. The
standard error of each mean is its standard deviation over 3.2.

`netted` (the headline: tax is paid from the account, a loss is worth what
it offsets):

| Strategy | After tax | sd | Pre-tax part | sd | Tax part | sd | Markets ahead |
|---|---|---|---|---|---|---|---|
| threshold | +17.0 | 20.0 | +1.6 | 21.7 | +15.4 | 10.2 | 8 of 10 |
| tax_aware, risk aversion 100 | +11.2 | 20.4 | -3.8 | 15.9 | +15.0 | 10.1 | 7 of 10 |
| tax_aware, 300 | +11.2 | 14.3 | -2.5 | 11.4 | +13.7 | 9.4 | 7 of 10 |
| tax_aware, 30 | -0.4 | 23.0 | -15.9 | 20.5 | +15.5 | 10.5 | 5 of 10 |
| index_tracker | -30.7 | 20.6 | -6.1 | 14.1 | -24.6 | 12.7 | 1 of 10 |

`unlimited` (an upper bound: every loss is refunded at once at the full
rate, as if there were always gains elsewhere to set it against):

| Strategy | After tax | sd | Pre-tax part | sd | Tax part | sd | Markets ahead |
|---|---|---|---|---|---|---|---|
| threshold | +184.0 | 57.4 | -2.0 | 19.3 | +186.0 | 52.7 | 10 of 10 |
| tax_aware, 100 | +178.0 | 42.3 | -4.4 | 15.9 | +182.4 | 50.1 | 10 of 10 |
| tax_aware, 300 | +146.2 | 41.2 | -3.1 | 10.9 | +149.3 | 41.9 | 10 of 10 |
| tax_aware, 30 | +188.0 | 45.1 | -15.6 | 20.5 | +203.6 | 54.6 | 10 of 10 |
| index_tracker | -35.5 | 19.5 | -6.1 | 14.0 | -29.4 | 11.8 | 0 of 10 |

Read with the dispersion:

- The tax part is the result. Under `netted` it is about 15 bp a year for
  every harvester, known to about 3 bp, and positive in every market. Under
  `unlimited` it is 150 to 200 bp.
- The pre-tax part is not distinguishable from zero for any strategy except
  `tax_aware` at risk aversion 30 (-15.9, standard error 6.5), which pays for
  its looser tracking in cost. One market's pre-tax part is anywhere between
  -41 and +35 bp. A study on one market, which the first version of this
  grid was, could have reported either sign.
- Under `netted` most of what is harvested is still unused when the run
  ends: the carryforward left is 21% to 30% of the initial cash for the
  harvesters, against 3% for `no_harvest`. It has no value in the headline
  figure. It is reported in its own column (`carry_left`), and what it is
  worth depends on gains the account does not have.
- The tracker loses after tax because it realizes gains at every rebuild.

End values over the full 15 years, per 1 of initial cash, mean over markets
(the index grew to 3.64; the standard deviation over markets of every figure
is about 2.4, so only differences within a market mean anything): value
after tax due `no_harvest` 3.450, `threshold` 3.543, `tax_aware` 3.536
(`netted`); 3.462, 4.075 and 4.068 (`unlimited`).

### Forecast and realized tracking error

All 1,200 runs of three years or more, basis points a year:

| Strategy | Realized | Forecast, mean | Forecast, root mean square | Realized over RMS |
|---|---|---|---|---|
| index_tracker | 19.1 | 16.2 | 18.0 | 1.08 |
| no_harvest | 73.2 | 59.6 | 69.7 | 1.05 |
| tax_aware, 300 | 30.4 | 28.0 | 29.1 | 1.05 |
| tax_aware, 100 | 55.0 | 51.7 | 53.0 | 1.04 |
| tax_aware, 30 | 91.3 | 85.6 | 87.9 | 1.04 |
| threshold | 135.3 | 122.9 | 130.1 | 1.04 |

Realized tracking error is above the mean forecast in every row, by 7% to
23%, although the risk model is the generator's own covariance. Three
causes, in order of size:

1. **The wrong average.** Realized tracking error over a run is the root of
   the mean daily variance, so the forecast to compare it with is the root
   mean square of the forecasts, not their mean. The forecast changes over a
   run (a never-sell account drifts from 0 to over 100 bp), and the root mean
   square of a changing number is above its mean. For `no_harvest` this is
   10 of the 13.6 bp. The summary now reports both (`forecast_te_mean`,
   `forecast_te_rms`). In a separate check on 100 stocks over 5 years the
   daily difference divided by its forecast had standard deviation 1.0.
2. **Days the model does not describe.** A cash-out, a spin-off valued by
   the parent's fall, a neutralised distribution or a stale exit moves the
   account against the index by more than a covariance of ordinary days
   allows. These are a few days a year.
3. **Drift between decisions.** The forecast is made at a decision and is
   used until the next one. Weights move in between, and an index rebuild
   between two decisions changes the target under the account. It is largest
   relative to the forecast for the tracker (1.08).

The second and third together are the remaining 4% to 8%; they have not
been measured apart.

So the forecast is unbiased where it applies, and the comparison that the
docs used to call exact by construction is good to about 5%. A test holds
the ratio of realized to root-mean-square forecast between 0.85 and 1.15
on a small market (to 1.35 for the tracker, whose forecast is smallest).

### Sensitivities

Three markets, 500 stocks, 15 years from the first day, `netted`. Each
figure is the mean over the three markets of the difference within a
market, with the standard deviation of that difference in brackets. Three
markets resolve a few basis points for the quiet strategies and nothing
under about 15 for `threshold`.

**Smallest purchase, 0 against 100 USD** (100 is the study's setting for all
four strategies):

| Strategy | Trades, 0 / 100 | Open lots at the end | Run time | Pre-tax growth, 0 less 100 | After tax, 0 less 100 |
|---|---|---|---|---|---|
| index_tracker | 443,821 / 7,539 | 291,587 / 4,905 | 275 s / 11 s | +5.8 (5.5) | -4.6 (4.5) |
| no_harvest | 405,940 / 6,885 | 265,439 / 4,211 | 193 s / 10 s | -1.7 (5.2) | -8.8 (3.9) |
| threshold | 405,564 / 37,566 | 251,313 / 3,623 | 189 s / 18 s | -14.2 (25.9) | -17.4 (27.8) |
| tax_aware | 78,513 / 50,304 | 3,176 / 1,804 | 129 s / 74 s | +3.6 (10.6) | +3.6 (10.4) |

Without a floor the three rule-based strategies reinvest every dividend
into every name, which for the tracker and the never-sell account is about sixty
times the trades and the lots, for a difference in growth that three markets cannot tell from zero. Two
effects are visible. The tracker with the floor holds 0.9% in cash on
average (dividends waiting to be worth a purchase) against 0.02% without,
and tracks at 17 bp instead of 4. And the threshold rule without a floor
recognizes less than half the losses (322 thousand against 743 thousand USD
per million): a name bought every week is always inside the wash-sale
window, so its losses cannot be taken.

**Fills one day late against same-close fills** (from the second day on, so
that the first day in cash is not counted):

| Strategy | Pre-tax return against the index from day two, late less same | After-tax growth, whole run, late less same | Losses disallowed as wash sales, late |
|---|---|---|---|
| index_tracker | +0.3 (0.7) | +1.7 (3.4) | 9.0 thousand USD (8.0 thousand with same-close fills) |
| no_harvest | -0.5 (0.6) | +0.9 (3.8) | 0 |
| tax_aware | -3.6 (1.9) | -2.1 (4.4) | 817 USD of 809 thousand recognized |
| threshold | -12.5 (16.4) | -12.0 (21.5) | 23 USD of 744 thousand |

On this market the look-ahead in a same-close fill is worth nothing by
construction, and the measurement agrees for the two strategies that do not
react to prices. `tax_aware` loses about 4 bp a year with late fills: its
list is solved for one day's prices and filled at the next day's, with
purchases scaled down on 5 days and 7 lines dropped per run. The threshold
figure is not resolved. Late fills wash almost nothing.

**The threshold rule and the money from names it may not buy.** A name sold
at a loss cannot be bought back for 30 days. The rule used to leave that
name's share of new cash uninvested; it now spends it pro rata on the names
it may buy (`spread_blocked`, on by default).

| | Cash kept | Spent pro rata |
|---|---|---|
| Cash, average share of value | 0.62% | 0.02% |
| Realized tracking error | 146 bp | 176 bp |
| Pre-tax growth against the index | -14.5 bp | +10.8 bp |

The difference in tracking error is +30 bp with a standard deviation of 45
over three markets, and in pre-tax growth +25 (23): neither is resolved.
Spending the money removes the cash drag, which is the part that is certain
(0.6% of the account earning nothing). It does not reduce tracking error
and may raise it, because the money goes into overweights rather than into
cash. If tracking matters more than cash drag, set `spread_blocked` to
false.

### Days the optimizer could not trade

In the representative study `tax_aware` returned `hold` on 671 of its
315,000 decisions, in 124 of 720 runs, all in April and May: the tax payment
on 15 April left cash negative (by 0.24% of value at the median, 2.5% at
the worst) and the optimizer's rounded list did not raise enough to cover
it ("the sales do not cover the negative cash"), so its last gate refused
the list and nothing was traded. Decisions are then forced daily and the
account stays slightly borrowed, without interest, until dividends or a
later list cover it: 3 trading days at the median, 19 at the longest. The engine counts
these (`negative_cash_days`, `statuses`) and does not hide them; the cause
is in the optimizer's rounding of a list that must raise cash and is
outside this package. The other three strategies never held.

## Limits

- Synthetic markets, and one smoke run on real data that is a pipeline
  check and nothing more (above). A run on a real market carries
  `evidence_caveat` in its manifest and its sources, and the command prints
  it first, unless the market's options declare `store_complete`. The real index (M3) does not exist and
  the stored universe is survivors only until the backfill resumes.
- A stock merger into a security with no stored prices is a taxable
  cash-out here, which the real exchange usually is not (7 in the store;
  direction of bias in `docs/tax-rules.md`). A vendor price
  factor is paid as cash at the vendor's valuation; the real holder
  received shares of something.
- One account, one currency, long only, no margin interest, no borrowing
  cost on negative cash.
- Same-close fills by default (a mild look-ahead, above); `fill_lag=1` is
  the alternative. No impact, no spread beyond `cost_rate`. A per-stock cost
  is not modelled.
- Dividends are received on the ex-date, not the pay date.
- Fractional shares to a millionth; no cash in lieu.
- Tax: federal-style rates only, no state tax, no qualified-dividend test,
  no AMT, no estimated payments. Worthless securities and wash sales follow
  the ledger's rules (`docs/tax-rules.md`). A stock merger with cash follows
  the ledger's stated simplification.
- The data version of a real market names its price files by size and time,
  not by content. The market fingerprint in a run's manifest is of the
  content, and a finished run is kept only if that still matches.
- The synthetic risk model is the true covariance of the generator, constant
  through time, so its forecasts are right by construction. What that does
  and does not imply is under Forecast and realized tracking error. It says
  nothing about a fitted model.
- Checkpoints pickle Python objects: they are for resuming on the same code
  version, not an archive format.
