# Tax-loss harvesting in a direct index: a study on synthetic markets

**Every number in this document comes from synthetic markets.** They show how
the strategies and the accounting behave under stated assumptions. They are
not estimates of what harvesting earns on real stocks, and nothing here is
tax or investment advice.

The commands that produce each table, and the run manifests behind each
number, are given with the table. Hand-over notes for running it are in
[agent/study.md](agent/study.md).

<!-- gen:evidence -->
Every run of the design was finished when the figures were built. No run carries an evidence caveat about its data beyond being synthetic.
<!-- /gen:evidence -->

## Abstract

<!-- traced -->

On <!-- n:tax_alpha:markets:int -->20<!-- /n --> synthetic markets, each an index of five hundred stocks run
for ten years from eight start dates, a tax-aware optimizer that harvests
losses was compared with an account that buys the index and never sells to
harvest. The one primary result: when losses offset only the account's own
gains (the `netted` convention, unused losses worth nothing at the end),
harvesting changed the after-tax return, counting the tax on selling
everything at the end, by <!-- n:tax_alpha:H1.mean:bp -->−10.1<!-- /n --> (<!-- n:tax_alpha:H1.lo:bp -->−19.1<!-- /n --> to <!-- n:tax_alpha:H1.hi:bp -->−1.1<!-- /n -->) bp a
year (interval over markets). Much of that size is chance. The tax part was
<!-- n:tax_alpha:H1_taxpart.mean:bp -->+4.0<!-- /n --> bp; trading cost took <!-- n:tax_alpha:versus.tax_aware.cost.mean:bp -->−6.0<!-- /n --> and cash held
<!-- n:tax_alpha:versus.tax_aware.cash.mean:bp -->−1.8<!-- /n -->; the stocks held happened to return
<!-- n:tax_alpha:versus.tax_aware.held.mean:bp -->−6.2<!-- /n --> against the baseline's, in markets where that
difference is zero on average by construction. Without it the figure is
<!-- n:tax_alpha:versus.tax_aware.adjusted.mean:bp -->−3.8<!-- /n --> (<!-- n:tax_alpha:versus.tax_aware.adjusted.lo:bp -->−5.9<!-- /n --> to <!-- n:tax_alpha:versus.tax_aware.adjusted.hi:bp -->−1.8<!-- /n -->) bp, an estimate made after seeing
the data: harvesting that can only net against its own account cost slightly
more than it saved.

The rest is descriptive. If the investor had unlimited gains elsewhere for
every loss to offset (`unlimited`, an upper bound), harvesting adds
<!-- n:tax_alpha:H1_unl.mean:bp -->+83.0<!-- /n --> (<!-- n:tax_alpha:H1_unl.lo:bp -->+69.6<!-- /n --> to <!-- n:tax_alpha:H1_unl.hi:bp -->+96.4<!-- /n -->) bp. The losses found
fade: the second five years recognize <!-- n:decay:H2.mean:pct0 -->33%<!-- /n --> (<!-- n:decay:H2.lo:pct0 -->25%<!-- /n --> to <!-- n:decay:H2.hi:pct0 -->42%<!-- /n -->) of what the first five
did. Holding at most <!-- n:name_cap:H3_cap:int -->60<!-- /n --> names multiplies tracking error by
<!-- n:name_cap:H3.te_ratio.mean:num2 -->3.79<!-- /n -->. Fitted risk models forecast held portfolios' tracking error to
within a few percent, but an optimizer trading on Ledoit-Wolf ran
<!-- n:risk_accuracy:loop.ledoit_wolf.ratio.mean:num2 -->1.32<!-- /n --> times the tracking error it forecast, on five markets. None of
this is an estimate for real markets: the generator has no fat tails, no
volatility regimes and no differences in expected return, and the same
commands will be run on real prices.

<!-- /traced -->

## 1. Question

A direct index holds the stocks of an index in a taxable account, so losses
on single stocks can be realized and the gains deferred, while the account
tracks the index. The study asks six questions, in the order of
[design.md](design.md) ("Main results the study will produce"):

1. How much does harvesting add after tax, by start date, when losses offset
   only the account's own gains (`netted`) and when they are worth their full
   rate at once (`unlimited`)?
2. How fast does harvesting fade as the lots gain, and do new deposits
   restart it?
3. What does a cap on the number of names held cost in tracking error?
4. Moving a concentrated legacy portfolio in: how much tax must be paid for
   how much less tracking error?
5. How accurate is each risk model's forecast of tracking error for the
   portfolios of 1 to 4: the fundamental model against the principal
   component and Ledoit-Wolf baselines?
6. How much does each answer move with trading costs, and, as a placeholder
   for the real-data run, with exits from the market left in or taken out?

## 2. Design

Fixed in `src/openharvest/study/design.py` (`FULL`) and stated here before
the first run. A change to anything below after the runs started is listed
under "Changes after the runs" with its reason.

### 2.1 Markets

Twenty synthetic markets (seeds 0 to 19), each 13 years of trading days from
4 January 2010, a 500-stock index rebuilt every 63 trading days from 650
listed securities (`openharvest.backtest.synth`, default event rates). Each
seed is one independent market: its own factor paths, stock-only returns,
corporate actions and index history.

**Why twenty.** The first synthetic study (10 markets; `docs/backtest.md`,
"What the study says") put the market-to-market standard deviation of the
after-tax advantage of the tax-aware optimizer over never selling at about
20 bp a year under `netted`, almost all of it from the pre-tax part (16 bp);
the tax part alone varied by 10 bp. With 10 markets the standard error of
the mean after-tax advantage is 6.5 bp and a 95% interval is about ±15 bp,
which cannot tell a 15 bp effect from zero. With 20 markets it is about
±9.4 bp. Thirty markets would narrow that to ±7.6 bp for 50% more compute;
twenty is where the headline's interval can exclude zero if the first study's
effect is real and the compute stays inside a few hours.

**The independent unit is the market.** Start dates within a market overlap
in time and share the market's paths, so they are averaged within a market
first and every interval is across the 20 market means.

### 2.2 What the generator is, and where it is unrealistic

`openharvest.synthetic.make_market`: daily log returns are a market factor
(16% a year, stock betas drawn from a normal with mean 1 and sd 0.25), one of
eight sector factors (10% a year each, independent), and stock-only noise
(15% to 45% a year, uniform), all Gaussian and independent from day to day,
with the same expected total return (7% a year) for every stock.
`backtest.synth` adds quarterly dividends for 60% of stocks (2% a year),
splits, stock dividends, returns of capital, spin-offs, cash and stock
mergers at a premium, delistings at 20% to 90% of the last close, worthless
exits, ticker and identifier changes, flagged distributions and late
listings, at the rates in `SynthSpec`. The measured statistics of the twenty
markets are in table 2.2 (generated).

<!-- gen:calibration -->
Table 2.2. `python -m openharvest.study calibration`, manifest `results/calibration/manifest.json`.

| Statistic | Mean, 20 markets | Range | Mean, no-exit markets |
|---|---:|---:|---:|
| Index volatility, a year | 16.7% | 15.7% to 17.7% | 16.9% |
| Index total return, a year | 7.5% | −1.5% to 15.4% | 8.2% |
| Median stock volatility, a year | 31.5% | 30.7% to 32.7% | 31.8% |
| Mean pairwise correlation of daily returns | 0.16 | 0.13 to 0.17 | 0.17 |
| Cross-sectional sd of one-year returns | 34.0% | 31.8% to 36.9% | 34.5% |
| Excess kurtosis of daily index returns | 0.03 | −0.23 to 0.16 | −0.01 |
| Exits a year (mergers, delistings, worthless) | 16.0 | 13.5 to 18.2 | 11.4 |
| Cash dividends a year, all securities | 1,238 | 1,183 to 1,351 | 1,314 |
<!-- /gen:calibration -->

What this can and cannot tell:

- **It can** show the mechanics (that the ledger, wash-sale rule, tax
  conventions and the optimizer do what they say together), the size of the
  effects under these assumptions, how they move when an assumption moves,
  and how noisy a study of this size is.
- **It cannot** say what harvesting earned or will earn. Real returns have
  fat tails, volatility that clusters and correlation that rises in a crash
  (the generator has none of these: excess kurtosis is zero by construction),
  momentum and reversal (none here: a harvester's pre-tax return against a
  never-sell account is noise around zero by construction), and expected
  returns that differ across stocks. Real cross-sectional dispersion moves
  with the cycle; here it is constant. Harvesting is worth most in a
  drawdown with wide dispersion, which this generator produces only by
  chance and never as a regime.
- Corporate-action rates are plausible for illustration, not calibrated.
  A real index's membership changes for reasons other than size rank.
- The risk model the backtests trade on is the generator's own covariance,
  constant through time (result 5 replaces it with fitted models).

### 2.3 Accounts, strategies and conventions

Every run: 1,000,000 of initial cash, weekly decisions plus every index
rebuild day and every deposit day, fills at the decision's close (the mild
look-ahead in `docs/backtest.md`, worth nothing on this market by
construction), the smallest trade 100, trading cost 5 bp of traded value a
side, tax rates 40.8% short-term, 23.8% long-term and on dividends, 37%
ordinary, tax paid from the account each April. Strategies:

| Name | What it is |
|---|---|
| `tax_aware` | The M5 optimizer at its default risk aversion of 100 (`docs/optimizer.md`) |
| `threshold` | Sell lots down 10% or more, buy toward the index, no wash sales |
| `no_harvest` | Buy toward the index with cash that arrives; never sell to harvest. **The baseline.** |
| `index_tracker` | Trade to index weights at every decision, tax ignored |

`netted` is the headline convention: the account on its own, losses offset
its own gains, at most 3,000 a year against ordinary income, the rest carried
forward and given **no value** if unused at the end. `unlimited` treats every
net loss as refunded at its full rate at once, as if the investor had
unlimited gains elsewhere: an **upper bound**.

### 2.4 The grids

All in one study folder for the runner, plus the custom runs (result 4 and
result 5b), which the engine runs directly with the same tables and manifest
(`study/custom.py`). 2,140 runs in all.

| Part | Markets | Starts | Strategies | Convention | Changes | Runs |
|---|---|---|---|---|---|---|
| Core (results 1, 2, 5) | 20 | 8, every 63 days from day 0 | the four | both | none | 1,280 |
| Deposits (2) | 20 | day 0 | tax_aware, threshold, no_harvest | netted | 25,000 every quarter; or 1,000,000 once on day 1,260 | 120 |
| Name caps (3) | 20 | day 0 | tax_aware with at most 30, 60, 120, 250 names | netted | | 80 |
| Costs (6) | 20 | day 0 | the four | netted | cost 0 and 20 bp | 160 |
| Cap at 20 bp (6) | 20 | day 0 | tax_aware, 60 names | netted | cost 20 bp | 20 |
| No exits (6) | 20 | day 0 | the four | netted | no delistings, no worthless exits | 80 |
| Equal rates (decomposition) | 20 | day 0 | tax_aware, threshold, no_harvest | both | short-term rate 23.8% | 120 |
| Onboarding (4) | 20 | day 0 | legacy held 756 days, then tax_aware at risk aversion 1 to 1,000 (7), sell all (tracker), keep (hold) | netted | | 180 |
| Onboarding at 20 bp (6) | 20 | day 0 | as above at aversions 10, 100, 1,000, and sell all | netted | cost 20 bp | 80 |
| Fitted risk models (5b) | 5 (seeds 0 to 4) | day 504 | tax_aware on each of four risk models | netted | 504-day runs | 20 |

Every run is 2,520 trading days (10 years) except result 4 (1,512 days: 756
held, 756 after the handover) and 5b (504 days).

**Result 4, the legacy portfolio.** On day 0 the account buys 20 index
members drawn at random (seeded by the market), equal weights, and holds them
for 756 trading days, putting dividends and exit proceeds in cash and
covering any tax bill by the sales that cost least in tax. On day 756 it is
handed to the strategy named, whose decisions then run weekly for 756 days.
`hold` keeps the legacy portfolio and only invests the cash toward the index.

**Result 5, the models.** Each market is turned into the risk package's
panel (total returns, the generator's sector of each stock, caps from the
index's share counts) and fitted with the fundamental model (market, the
eight sectors, size, beta, momentum, residual volatility; no fundamentals
exist on this market), the principal-component model (10 factors, 504-day
window) and Ledoit-Wolf shrinkage to constant correlation (252-day window),
each with its defaults in `docs/risk-model.md`. The generator's covariance
("truth") is the fourth. The sectors are the generator's own, which flatters
the fundamental model.

### 2.5 Statistics, and the headline numbers, defined before the runs

For a run `r` over `y` years (trading days less one, over 252): `P` is the
growth of 1 at the account's pre-tax, time-weighted daily return (after
costs, before tax); `A` is the end value less tax owed on what has been
realized (`value_after_tax_due`, nothing more is sold); `L` is the end value
if everything were sold and all tax paid (`liquidation_value`). Both are per
unit of initial cash.

For a strategy `s` against a baseline `b` on the same market, start,
convention and cost, in basis points a year, continuously compounded:

- after tax, after liquidation: `a_post = 10^4 x (ln L_s - ln L_b) / y`
- after tax, before liquidation: `a_pre = 10^4 x (ln A_s - ln A_b) / y`
- pre-tax part: `p = 10^4 x (ln P_s - ln P_b) / y`; tax part `t = a_post - p`

Logs make the parts add exactly. A harvest defers tax rather than removing it,
so `a_pre` overstates the benefit and `a_post` charges every deferred dollar
at once; the truth for an investor lies between, and both are reported.

**Across markets.** Each market's mean over its start dates, then the mean
over the 20 markets with a 95% t-interval (19 degrees of freedom). A
percentile bootstrap over markets (10,000 resamples, seed 0) is computed as a
check and reported where it differs from the t-interval by more than 1 bp.
Also reported: the standard deviation across markets and how many markets
are ahead.

**No effect.** An interval that contains zero is reported as "not
distinguishable from zero". An interval inside ±5 bp a year is "negligible".

**Pre-registered headline numbers.** Their definitions are fixed here; the
values are whatever the runs give.

| Id | Number | Definition |
|---|---|---|
| H1 | **The headline** | `a_post`, `tax_aware` over `no_harvest`, `netted`, 5 bp, core grid: mean of 20 market means, 95% t-interval |
| H1-pre | | the same with `a_pre` |
| H1-unl | | `a_post`, `unlimited` (the upper bound) |
| H1-thr | | `a_post`, `threshold` over `no_harvest`, `netted` |
| H1-trk | | `a_post`, `tax_aware` over `index_tracker`, `netted` |
| H2 | Decay | Losses recognized in years 6 to 10 over those in years 1 to 5, each as a share of the account's value at the start of its year, `tax_aware`, no deposits, start day 0, `netted`: mean of market ratios, t-interval |
| H2-dep | | The same with 25,000 deposited every quarter |
| H2-lump | | With the lump on day 1,260: losses recognized in year 6 over year 5 |
| H3 | Name cap | Realized tracking error of `tax_aware` with at most 60 names, bp a year; and its `a_post` over `no_harvest` |
| H4 | Onboarding | At risk aversion 100: tax on gains realized in the first year after the handover as a share of what selling everything at once realizes; realized tracking error in that year, against keeping the legacy portfolio |
| H5 | Risk models | The bias statistic of each model (below), mean over markets with t-interval |
| H6-cost | Costs | H1 at 0 and 20 bp against 5 bp, on start day 0 |
| H6-exit | Exits | H1 on start day 0 on markets with no delistings and no worthless exits, less the same on the base markets, paired by seed |

**Decomposition of the tax part** (start day 0, both conventions), against
`no_harvest`:

- *rate arbitrage*: the tax part with the base rates less the tax part with
  the short-term rate set to the long-term rate (23.8%), each against a
  `no_harvest` run at the same rates;
- *deferral net of the final tax*: the tax part at equal rates, where no
  character difference is left to exploit;
- *the final tax*: `a_pre - a_post`, what of the advantage before
  liquidation is tax still owed at the end.

Pre-tax part, rate arbitrage and deferral add to `a_post`.

**Result 2** counts losses recognized (after wash-sale disallowance) in each
year of a run since its start, as a share of the account's value at the start
of that year.

**Result 4.** At the handover day `h`: the embedded gain (open lots' value
less basis, over the account's value). After it: the tax on gains realized
from `h` for 252 and for 756 trading days (each sale's gain at its own
term's rate, losses offset), over the value at `h`; and the realized tracking
error over the same days (standard deviation of the daily return less the
index's, times the root of 252). Each strategy setting is one point; points
are means over markets with intervals on both axes.

**Result 5a, forecast accuracy.** At each year-end lot snapshot of the core
`netted` runs, the name-cap runs and the onboarding runs, the active weights
(holdings over account value less index weights) are held fixed for the next
63 trading days. Each model's forecast at the snapshot (data up to that close
only) gives a daily standard deviation; the bias statistic is the standard
deviation of the 63 daily active returns divided by it. Correct forecasts give
1, and with 63 days 95% of portfolios fall between about 0.83 and 1.17. Per
model: the mean bias statistic over a market's portfolios, then across
markets with a t-interval; the share of portfolios inside the band; and the
ratio of realized to forecast tracking error pooled over a market's
portfolios.

**Result 5b.** Realized tracking error, the root mean square of the
optimizer's forecasts over the decisions, and their ratio, per model, on five
markets. Five is enough to see a ratio far from one, not to rank close
models.

**Result 6** repeats the headline of each result at the other costs on start
day 0 (where the cost runs are), so that each comparison is like for like.
The no-exits markets are drawn with the same seeds but with fewer events, so
the generator's other draws move too: they are a different market of the
same recipe, and the comparison by seed is not a true pairing. On real data
this placeholder becomes the same run with the survivor-biased store and the
complete one.

### 2.6 Literature, for scale only

Chaudhuri, Burnham and Lo ("An Empirical Evaluation of Tax-Loss-Harvesting
Alpha", *Financial Analysts Journal*, 2020) put the value of harvesting at
1.08% a year before trading costs on the 500 largest US stocks from 1926 to
2018, and at 0.82% once the wash-sale rule is applied, with short-term gains
taxed at 35% and long-term at 15% ([summary by the
publisher](https://rpc.cfainstitute.org/research/financial-analysts-journal/2020/empirical-evaluation-tax-loss-harvesting-alpha),
[abstract](https://dspace.mit.edu/handle/1721.1/135992); the full text was
not read). The `unlimited` convention with the wash-sale rule is the nearest
one here, but the markets, tax rates, costs and definition of the advantage
all differ, so agreement or not in size says little.

Arnott, Berkin and Ye (*Journal of Wealth Management*, 2001) is the usual
earlier reference; its findings are to verify and none is quoted. No number in
this section is used below.

## 3. Results

<!-- traced -->

### How to read the results

H1 is the single primary result. Every other interval, on every page and in
every table, is descriptive: there are dozens of them, each at the usual
level on its own, none adjusted for the others, so a few would exclude zero
by chance alone. Numbers marked *post hoc* were defined after the data were
seen.

### 3.1 Tax alpha by start date

Under `netted` the headline H1 is <!-- n:tax_alpha:H1.mean:bp -->−10.1<!-- /n --> (<!-- n:tax_alpha:H1.lo:bp -->−19.1<!-- /n --> to <!-- n:tax_alpha:H1.hi:bp -->−1.1<!-- /n -->) bp a year, with
the harvester ahead in <!-- n:tax_alpha:H1.ahead:int -->4<!-- /n --> of the markets. By the reading fixed in
advance that is a loss. It is a fragile one: the p-value is
<!-- n:tax_alpha:H1.p:num3 -->0.030<!-- /n -->, and there are <!-- n:tax_alpha:H1.drops:int -->2<!-- /n --> markets of which leaving out either one puts zero
inside the interval.

**What the number is made of (post hoc, table 3.4).** The pre-tax part is
<!-- n:tax_alpha:H1_pretax.mean:bp -->−14.1<!-- /n --> (<!-- n:tax_alpha:H1_pretax.lo:bp -->−24.0<!-- /n --> to <!-- n:tax_alpha:H1_pretax.hi:bp -->−4.2<!-- /n -->). Trading cost is
<!-- n:tax_alpha:versus.tax_aware.cost.mean:bp -->−6.0<!-- /n --> (<!-- n:tax_alpha:versus.tax_aware.cost.lo:bp -->−6.7<!-- /n --> to <!-- n:tax_alpha:versus.tax_aware.cost.hi:bp -->−5.3<!-- /n -->) of it and cash held
<!-- n:tax_alpha:versus.tax_aware.cash.mean:bp -->−1.8<!-- /n --> (<!-- n:tax_alpha:versus.tax_aware.cash.lo:bp -->−2.2<!-- /n --> to <!-- n:tax_alpha:versus.tax_aware.cash.hi:bp -->−1.4<!-- /n -->). Most of the rest is what the two accounts
held: <!-- n:tax_alpha:versus.tax_aware.held.mean:bp -->−6.2<!-- /n --> (<!-- n:tax_alpha:versus.tax_aware.held.lo:bp -->−16.2<!-- /n --> to <!-- n:tax_alpha:versus.tax_aware.held.hi:bp -->+3.7<!-- /n -->). Every stock here has the same expected
return, so that piece is zero on average by construction, its interval
contains zero, and more than half of it is the never-harvested account
beating the index in these markets (<!-- n:tax_alpha:index.no_harvest.held.mean:bp -->+3.8<!-- /n --> (<!-- n:tax_alpha:index.no_harvest.held.lo:bp -->−6.0<!-- /n --> to <!-- n:tax_alpha:index.no_harvest.held.hi:bp -->+13.6<!-- /n -->)). It is
chance, not a cost of harvesting. Taking it out leaves
<!-- n:tax_alpha:versus.tax_aware.adjusted.mean:bp -->−3.8<!-- /n --> (<!-- n:tax_alpha:versus.tax_aware.adjusted.lo:bp -->−5.9<!-- /n --> to <!-- n:tax_alpha:versus.tax_aware.adjusted.hi:bp -->−1.8<!-- /n -->) bp a year: the same sign as H1, less than
half its size, and known far more closely. H1 stays the registered result;
this is the better guide to what harvesting did.

**The tax part**, <!-- n:tax_alpha:H1_taxpart.mean:bp -->+4.0<!-- /n --> (<!-- n:tax_alpha:H1_taxpart.lo:bp -->+2.3<!-- /n --> to <!-- n:tax_alpha:H1_taxpart.hi:bp -->+5.8<!-- /n -->), is small because
a netted loss is worth something only against the account's own gains, and
the never-harvested account realizes few. Before liquidation losses worth
<!-- n:tax_alpha:H1_carry.mean:pct0 -->33%<!-- /n --> (<!-- n:tax_alpha:H1_carry.lo:pct0 -->25%<!-- /n --> to <!-- n:tax_alpha:H1_carry.hi:pct0 -->40%<!-- /n -->) of the opening account are unused. Most of them then
offset the gains realized by selling everything, and
<!-- n:tax_alpha:H1_carry_after.mean:pct1 -->5.5%<!-- /n --> (<!-- n:tax_alpha:H1_carry_after.lo:pct1 -->−0.1%<!-- /n --> to <!-- n:tax_alpha:H1_carry_after.hi:pct1 -->11.1%<!-- /n -->) is left with no value.

**The `unlimited` bound**, <!-- n:tax_alpha:H1_unl.mean:bp -->+83.0<!-- /n --> (<!-- n:tax_alpha:H1_unl.lo:bp -->+69.6<!-- /n --> to <!-- n:tax_alpha:H1_unl.hi:bp -->+96.4<!-- /n -->), is not that
carry-forward counted in full. From the first start date
<!-- n:tax_alpha:decomp.unlimited.rate_arbitrage.mean:bp -->+70.4<!-- /n --> of its <!-- n:tax_alpha:decomp.unlimited.a_post.mean:bp -->+83.8<!-- /n --> bp (table 3.3) is the gap
between the two rates: a short-term loss is refunded at the short-term rate
now and the gain it leaves behind is taxed at the long-term rate later. It
assumes gains of the same character elsewhere, without limit. An investor
with some gains elsewhere sits between the two; this study cannot say where.

**Against the index tracker** tax_aware is <!-- n:tax_alpha:H1_trk.mean:bp -->+2.2<!-- /n --> (<!-- n:tax_alpha:H1_trk.lo:bp -->−4.8<!-- /n --> to <!-- n:tax_alpha:H1_trk.hi:bp -->+9.1<!-- /n -->).
That comparison flatters it: the tracker held <!-- n:tax_alpha:index.index_tracker.cash_share.mean:int -->100<!-- /n --> bp of the account in cash
on average, which cost it <!-- n:tax_alpha:index.index_tracker.cash.mean:bp -->−8.0<!-- /n --> bp a year against
<!-- n:tax_alpha:index.tax_aware.cash.mean:bp -->−2.1<!-- /n --> for tax_aware. The tracker is not an exact copy of the index either:
its tracking error is <!-- n:tax_alpha:te.index_tracker.mean:te -->20<!-- /n --> bp. Section 5 says where its cash comes from.

<!-- gen:r1-table -->
Table 3.1. Advantage in bp a year: mean of market means (95% interval). `python -m openharvest.study tax-alpha`, manifest `results/tax_alpha/manifest.json`.

| Convention | Comparison | After tax, after liquidation | Before liquidation | Pre-tax part | Tax part | Markets ahead |
|---|---|---:|---:|---:|---:|---:|
| netted | tax_aware over no_harvest | −10.1 (−19.1 to −1.1) | −3.9 (−15.1 to +7.2) | −14.1 (−24.0 to −4.2) | +4.0 (+2.3 to +5.8) | 4 of 20 |
| netted | threshold over no_harvest | −11.3 (−23.9 to +1.2) | −5.4 (−20.6 to +9.7) | −15.5 (−29.3 to −1.7) | +4.2 (+2.2 to +6.1) | 6 of 20 |
| netted | index_tracker over no_harvest | −12.2 (−21.6 to −2.8) | −28.0 (−40.0 to −16.0) | −9.4 (−19.3 to +0.5) | −2.8 (−4.4 to −1.2) | 5 of 20 |
| netted | tax_aware over index_tracker | +2.2 (−4.8 to +9.1) | +24.1 (+11.8 to +36.4) | −4.7 (−11.6 to +2.2) | +6.8 (+4.3 to +9.4) | 13 of 20 |
| unlimited | tax_aware over no_harvest | +83.0 (+69.6 to +96.4) | +147.3 (+122.6 to +172.1) | −15.8 (−26.1 to −5.5) | +98.8 (+88.7 to +108.9) | 20 of 20 |
| unlimited | threshold over no_harvest | +81.6 (+67.3 to +95.9) | +149.6 (+121.3 to +178.0) | −14.9 (−26.1 to −3.8) | +96.5 (+85.4 to +107.7) | 20 of 20 |
| unlimited | index_tracker over no_harvest | −11.0 (−20.1 to −1.9) | −32.9 (−44.0 to −21.8) | −9.0 (−18.9 to +0.8) | −2.0 (−4.0 to +0.1) | 5 of 20 |
| unlimited | tax_aware over index_tracker | +94.0 (+81.9 to +106.0) | +180.2 (+160.0 to +200.4) | −6.8 (−12.7 to −0.9) | +100.8 (+90.3 to +111.2) | 20 of 20 |
<!-- /gen:r1-table -->

<!-- gen:r1-start -->
Table 3.2. tax_aware over no_harvest by start date, bp a year (95% interval over 20 markets). `python -m openharvest.study tax-alpha`, manifest `results/tax_alpha/manifest.json`.

| Start | netted, after liquidation | unlimited, after liquidation |
|---|---:|---:|
| 2010-01-04 | −6.4 (−16.4 to +3.5) | +83.8 (+66.2 to +101.3) |
| 2010-04-01 | −5.8 (−13.0 to +1.5) | +82.8 (+68.5 to +97.2) |
| 2010-06-29 | −7.1 (−15.9 to +1.7) | +85.0 (+70.2 to +99.8) |
| 2010-09-24 | −11.6 (−19.9 to −3.3) | +73.2 (+60.8 to +85.5) |
| 2010-12-22 | −10.7 (−20.1 to −1.2) | +80.4 (+66.1 to +94.6) |
| 2011-03-21 | −11.1 (−22.4 to +0.2) | +85.7 (+67.0 to +104.3) |
| 2011-06-16 | −12.8 (−26.7 to +1.1) | +87.0 (+67.8 to +106.2) |
| 2011-09-13 | −15.2 (−31.2 to +0.8) | +86.1 (+64.7 to +107.5) |
<!-- /gen:r1-start -->

<!-- gen:r1-decomp -->
Table 3.3. The advantage over no_harvest in parts, start day 0, bp a year (95% interval). The first three add to the fourth; the fourth and the fifth add to the sixth. `python -m openharvest.study tax-alpha`, manifest `results/tax_alpha/manifest.json`.

| Convention | Strategy | Pre-tax | Rate arbitrage | Deferral net of final tax | After liquidation | Final tax | Before liquidation |
|---|---|---:|---:|---:|---:|---:|---:|
| netted | tax_aware | −9.7 (−20.2 to +0.7) | +0.3 (−0.6 to +1.2) | +3.0 (+1.1 to +4.9) | −6.4 (−16.4 to +3.5) | +5.5 (+2.1 to +8.8) | −0.9 (−12.4 to +10.5) |
| netted | threshold | −12.0 (−25.0 to +0.9) | +0.6 (+0.1 to +1.0) | +2.6 (+0.5 to +4.8) | −8.8 (−20.7 to +3.0) | +5.8 (+2.2 to +9.4) | −3.1 (−17.1 to +10.9) |
| unlimited | tax_aware | −12.6 (−23.3 to −2.0) | +70.4 (+60.2 to +80.6) | +26.0 (+14.8 to +37.1) | +83.8 (+66.2 to +101.3) | +57.6 (+39.4 to +75.8) | +141.4 (+120.1 to +162.7) |
| unlimited | threshold | −9.4 (−20.4 to +1.5) | +64.7 (+53.9 to +75.4) | +26.7 (+14.7 to +38.8) | +82.0 (+62.7 to +101.2) | +61.3 (+42.3 to +80.4) | +143.3 (+116.7 to +169.9) |
<!-- /gen:r1-decomp -->

<!-- gen:r1-split -->
Table 3.4. Post hoc: what the pre-tax part is made of, netted, all start dates, bp a year (95% interval over markets). The four parts add to the first column. `python -m openharvest.study tax-alpha`, manifest `results/tax_alpha/manifest.json`.

| Comparison | Pre-tax part | Trading cost | Cash held | What was held | Compounding | After tax, less what was held | Average cash, bp of value |
|---|---:|---:|---:|---:|---:|---:|---:|
| tax_aware less the index | −10.8 (−17.1 to −4.4) | −6.2 (−6.9 to −5.5) | −2.1 (−2.6 to −1.6) | −2.5 (−8.8 to +3.9) | +0.1 (0.0 to +0.2) | – | 26.8 |
| threshold less the index | −12.1 (−28.6 to +4.3) | −3.1 (−3.6 to −2.6) | −0.4 (−0.8 to 0.0) | −7.9 (−24.2 to +8.3) | −0.7 (−1.8 to +0.4) | – | 2.7 |
| index_tracker less the index | −6.1 (−8.4 to −3.7) | −0.4 (−0.4 to −0.3) | −8.0 (−10.1 to −6.0) | −0.3 (−1.6 to +0.9) | +2.7 (+2.1 to +3.2) | – | 100.0 |
| no_harvest less the index | +3.4 (−6.3 to +13.0) | −0.2 (−0.3 to −0.2) | −0.3 (−0.6 to 0.0) | +3.8 (−6.0 to +13.6) | +0.1 (−0.2 to +0.5) | – | 2.4 |
| tax_aware over no_harvest | −14.1 (−24.0 to −4.2) | −6.0 (−6.7 to −5.3) | −1.8 (−2.2 to −1.4) | −6.2 (−16.2 to +3.7) | −0.1 (−0.5 to +0.3) | −3.8 (−5.9 to −1.8) | – |
| threshold over no_harvest | −15.5 (−29.3 to −1.7) | −2.9 (−3.4 to −2.4) | 0.0 (−0.3 to +0.2) | −11.7 (−25.2 to +1.7) | −0.8 (−1.9 to +0.2) | +0.4 (−1.7 to +2.5) | – |
| index_tracker over no_harvest | −9.4 (−19.3 to +0.5) | −0.1 (−0.2 to −0.1) | −7.7 (−9.7 to −5.7) | −4.1 (−14.1 to +5.8) | +2.5 (+1.9 to +3.1) | −8.1 (−11.1 to −5.1) | – |
<!-- /gen:r1-split -->

### 3.2 Decay, and the restart from deposits

The harvest fades as lots climb above their cost: H2 is
<!-- n:decay:H2.mean:pct0 -->33%<!-- /n --> (<!-- n:decay:H2.lo:pct0 -->25%<!-- /n --> to <!-- n:decay:H2.hi:pct0 -->42%<!-- /n -->). Quarterly deposits buy new lots and slow the
fade a little: the ratio is <!-- n:decay:H2_dep.mean:pct0 -->42%<!-- /n --> (<!-- n:decay:H2_dep.lo:pct0 -->32%<!-- /n --> to <!-- n:decay:H2_dep.hi:pct0 -->53%<!-- /n -->), and paired by market (post
hoc) it is higher by <!-- n:decay:H2_dep_diff.mean:num3 -->0.089<!-- /n --> (<!-- n:decay:H2_dep_diff.lo:num3 -->0.068<!-- /n --> to <!-- n:decay:H2_dep_diff.hi:num3 -->0.111<!-- /n -->). A lump sum equal to the
opening account restarts it for a year: the year it arrives recognizes
<!-- n:decay:H2_lump.mean:num2 -->3.52<!-- /n --> (<!-- n:decay:H2_lump.lo:num2 -->2.17<!-- /n --> to <!-- n:decay:H2_lump.hi:num2 -->4.87<!-- /n -->) times the losses of the year before.

<!-- gen:r2-table -->
Table 3.5. Losses recognized on sales in each year of the run, as a share of the account's value at the start of that year, mean over 20 markets; the last column is the pre-registered ratio with its 95% interval. `python -m openharvest.study decay`, manifest `results/decay/manifest.json`.

| Strategy | Deposits | Year 1 | Year 2 | Year 3 | Year 4 | Year 5 | Year 6 | Year 7 | Year 8 | Year 9 | Year 10 | Second half over first |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tax_aware | none | 16.0% | 6.3% | 5.9% | 4.5% | 3.7% | 2.6% | 2.5% | 2.5% | 2.0% | 1.9% | 0.33 (0.25 to 0.42) |
| tax_aware | 25,000 a quarter | 16.7% | 7.5% | 7.2% | 6.0% | 4.9% | 3.9% | 3.6% | 3.8% | 3.0% | 2.9% | 0.42 (0.32 to 0.53) |
| tax_aware | 1,000,000 once | 16.0% | 6.3% | 5.9% | 4.5% | 3.7% | 8.3% | 4.1% | 3.8% | 2.6% | 2.4% | 0.62 (0.47 to 0.77) |
| threshold | none | 15.1% | 6.3% | 5.9% | 4.8% | 3.7% | 2.6% | 2.5% | 2.5% | 1.9% | 1.7% | 0.33 (0.23 to 0.43) |
| threshold | 25,000 a quarter | 15.8% | 7.4% | 7.3% | 6.1% | 4.8% | 3.8% | 3.6% | 3.6% | 2.8% | 2.5% | 0.41 (0.30 to 0.52) |
| threshold | 1,000,000 once | 15.1% | 6.3% | 5.9% | 4.8% | 3.7% | 7.7% | 3.9% | 3.7% | 2.4% | 2.0% | 0.60 (0.43 to 0.76) |
<!-- /gen:r2-table -->

### 3.3 Tracking error against the cap on names

Tracking error rises steeply as names are cut, from
<!-- n:name_cap:H3.te_full.mean:te -->52<!-- /n --> bp with every name to <!-- n:name_cap:H3.te.mean:te -->194<!-- /n --> (<!-- n:name_cap:H3.te.lo:te -->189<!-- /n --> to <!-- n:name_cap:H3.te.hi:te -->198<!-- /n -->)
bp at <!-- n:name_cap:H3_cap:int -->60<!-- /n -->. The optimizer's forecast stays within a few
percent of the realized figure because it sees the generator's own
covariance; result 5 asks what fitted models do.

After tax, tax_aware with at most <!-- n:name_cap:H3_cap:int -->60<!-- /n --> names is
<!-- n:name_cap:H3.a_post.mean:bp -->−34.1<!-- /n --> (<!-- n:name_cap:H3.a_post.lo:bp -->−60.6<!-- /n --> to <!-- n:name_cap:H3.a_post.hi:bp -->−7.7<!-- /n -->) bp a year against the never-harvested
account. Most of that is idle cash, not the price of holding fewer names. The
capped accounts sat on cash (post hoc, table 3.6b): at <!-- n:name_cap:H3_cap:int -->60<!-- /n --> names <!-- n:name_cap:H3.cash_share.mean:te -->415<!-- /n --> (<!-- n:name_cap:H3.cash_share.lo:te -->362<!-- /n --> to <!-- n:name_cap:H3.cash_share.hi:te -->468<!-- /n -->) bp of
the account on average, and the index return that cash missed was
<!-- n:name_cap:H3.cash.mean:bp -->−36.8<!-- /n --> (<!-- n:name_cap:H3.cash.lo:bp -->−49.2<!-- /n --> to <!-- n:name_cap:H3.cash.hi:bp -->−24.4<!-- /n -->) bp a year out of a pre-tax shortfall against the index
of <!-- n:name_cap:H3.total.mean:bp -->−40.3<!-- /n --> (<!-- n:name_cap:H3.total.lo:bp -->−69.7<!-- /n --> to <!-- n:name_cap:H3.total.hi:bp -->−10.9<!-- /n -->). What was held made no measurable difference:
<!-- n:name_cap:H3.held.mean:bp -->+6.1<!-- /n --> (<!-- n:name_cap:H3.held.lo:bp -->−25.5<!-- /n --> to <!-- n:name_cap:H3.held.hi:bp -->+37.7<!-- /n -->). The suspected cause is that the optimizer
prices cash only through tracking error, so when names are few, holding less
of each lowers variance. That was not tested; a fully invested run would.

<!-- gen:r3-table -->
Table 3.6. tax_aware with a cap on names held, start day 0, netted, 95% intervals. `python -m openharvest.study name-cap`, manifest `results/name_cap/manifest.json`.

| Most names | Realized tracking error, bp | Forecast (rms), bp | Against no cap | After tax over no_harvest, after liquidation | Before liquidation |
|---|---:|---:|---:|---:|---:|
| 30 | 318 (310 to 327) | 303 (297 to 309) | 6.23 (5.90 to 6.56) | −66.0 (−109.9 to −22.1) | −73.6 (−124.9 to −22.3) |
| 60 | 194 (189 to 198) | 185 (181 to 190) | 3.79 (3.59 to 3.98) | −34.1 (−60.6 to −7.7) | −32.4 (−63.8 to −1.0) |
| 120 | 112 (108 to 116) | 108 (105 to 111) | 2.19 (2.07 to 2.32) | −14.8 (−34.6 to +4.9) | −11.0 (−33.7 to +11.8) |
| 250 | 64 (61 to 67) | 62 (59 to 64) | 1.24 (1.21 to 1.27) | −10.9 (−21.2 to −0.5) | −6.2 (−18.4 to +6.0) |
| 500 (no cap) | 52 (49 to 55) | 50 (47 to 52) | 1.00 (1.00 to 1.00) | −6.4 (−16.4 to +3.5) | −0.9 (−12.4 to +10.5) |
<!-- /gen:r3-table -->

<!-- gen:r3-split -->
Table 3.6b. Post hoc: what a capped account loses to the index before tax, start day 0, netted, bp a year (95% intervals). `python -m openharvest.study name-cap`, manifest `results/name_cap/manifest.json`.

| Most names | Average cash, bp of value | Pre-tax, less the index | Trading cost | Cash held | What was held | Compounding |
|---|---:|---:|---:|---:|---:|---:|
| 30 | 834 (736 to 933) | −73.3 (−127.0 to −19.6) | −8.2 (−9.1 to −7.4) | −72.6 (−97.0 to −48.2) | +5.9 (−48.9 to +60.7) | +1.6 (+0.5 to +2.6) |
| 60 | 415 (362 to 468) | −40.3 (−69.7 to −10.9) | −8.8 (−9.9 to −7.7) | −36.8 (−49.2 to −24.4) | +6.1 (−25.5 to +37.7) | −0.8 (−1.3 to −0.4) |
| 120 | 169 (144 to 194) | −19.6 (−38.1 to −1.1) | −8.3 (−9.4 to −7.2) | −14.7 (−21.2 to −8.2) | +4.3 (−15.8 to +24.4) | −0.9 (−1.2 to −0.7) |
| 250 | 50 (45 to 55) | −15.0 (−24.9 to −5.1) | −7.9 (−9.0 to −6.9) | −4.3 (−5.8 to −2.8) | −2.5 (−12.5 to +7.6) | −0.3 (−0.4 to −0.1) |
| 500 (no cap) | 26 (24 to 28) | −9.7 (−18.2 to −1.3) | −6.1 (−6.8 to −5.4) | −2.3 (−3.2 to −1.4) | −1.3 (−9.7 to +7.1) | 0.0 (−0.1 to +0.2) |
<!-- /gen:r3-split -->

### 3.4 The onboarding frontier

The legacy portfolios' embedded gain at the handover was
<!-- n:onboarding:H4.embedded.mean:pctv1 -->5.5%<!-- /n --> (<!-- n:onboarding:H4.embedded.lo:pctv1 -->−7.6%<!-- /n --> to <!-- n:onboarding:H4.embedded.hi:pctv1 -->18.6%<!-- /n -->) of their value on average, but
from market to market it ran from <!-- n:onboarding:H4.embedded.min:pctv1 -->−59.2%<!-- /n --> to <!-- n:onboarding:H4.embedded.max:pctv1 -->48.7%<!-- /n -->. The averages in table
3.7 mix portfolios with large gains and portfolios with large losses.

There is a trade-off, and it runs the expected way. From the highest risk
aversion to the lowest, first-year tax falls from
<!-- n:onboarding:H4.high.tax1.mean:pctv2 -->−2.33%<!-- /n --> to <!-- n:onboarding:H4.low.tax1.mean:pctv2 -->−8.53%<!-- /n --> of the account while tracking error rises
from <!-- n:onboarding:H4.high.te1.mean:te -->20<!-- /n --> to <!-- n:onboarding:H4.low.te1.mean:te -->617<!-- /n --> bp. A negative tax means more losses than gains were
realized, worth something only against other gains. At the middle aversion
the tax is <!-- n:onboarding:H4.mid.tax1.mean:pctv2 -->−5.72%<!-- /n --> (<!-- n:onboarding:H4.mid.tax1.lo:pctv2 -->−9.05%<!-- /n --> to <!-- n:onboarding:H4.mid.tax1.hi:pctv2 -->−2.38%<!-- /n -->) and tracking error
<!-- n:onboarding:H4.mid.te1.mean:te -->82<!-- /n --> (<!-- n:onboarding:H4.mid.te1.lo:te -->76<!-- /n --> to <!-- n:onboarding:H4.mid.te1.hi:te -->88<!-- /n -->) bp, against <!-- n:onboarding:H4.hold.te1.mean:te -->785<!-- /n --> bp for keeping the portfolio. Selling
everything cost <!-- n:onboarding:H4.liq.tax1.mean:pctv2 -->1.12%<!-- /n --> (<!-- n:onboarding:H4.liq.tax1.lo:pctv2 -->−1.90%<!-- /n --> to <!-- n:onboarding:H4.liq.tax1.hi:pctv2 -->4.14%<!-- /n -->), which cannot be
told from zero.

The registered form of H4, the tax as a share of what selling everything
realizes, is <!-- n:onboarding:H4.mid.tax1_share.mean:num2 -->1.22<!-- /n --> (<!-- n:onboarding:H4.mid.tax1_share.lo:num2 -->−0.94<!-- /n --> to <!-- n:onboarding:H4.mid.tax1_share.hi:num2 -->3.38<!-- /n -->). It says nothing: the denominator is near
zero in some markets and negative in others.

The case the question is about is a portfolio with a large gain. In the
<!-- n:onboarding:H4.gain.markets:int -->7<!-- /n --> markets where the gain was over <!-- n:onboarding:H4.gain_floor:int -->15<!-- /n -->% (post hoc, table 3.7b; the
threshold was chosen after seeing the data), selling everything costs real
tax and a gradual move defers most of it for a moderate tracking error.
That is few markets, and real legacy portfolios may hold more gain still.

<!-- gen:r4-table -->
Table 3.7. Moving a 20-stock legacy portfolio in (95% intervals over markets). Tax is each sale's gain at its own term's rate, losses offset. `python -m openharvest.study onboarding`, manifest `results/onboarding/manifest.json`.

| After the handover | Tax, first year, % of value | Tracking error, first year, bp | Tax, all years, % of value | Tracking error, all years, bp |
|---|---:|---:|---:|---:|
| tax_aware, risk aversion 1 | −8.53 (−11.30 to −5.75) | 617 (550 to 684) | −11.75 (−15.11 to −8.38) | 570 (484 to 657) |
| tax_aware, risk aversion 3 | −8.56 (−11.30 to −5.81) | 578 (506 to 651) | −11.84 (−15.17 to −8.50) | 533 (443 to 623) |
| tax_aware, risk aversion 10 | −7.93 (−10.90 to −4.97) | 364 (311 to 417) | −11.39 (−14.90 to −7.89) | 327 (273 to 380) |
| tax_aware, risk aversion 30 | −7.01 (−10.21 to −3.80) | 178 (152 to 204) | −10.73 (−14.43 to −7.03) | 161 (135 to 187) |
| tax_aware, risk aversion 100 | −5.72 (−9.05 to −2.38) | 82 (76 to 88) | −9.56 (−13.28 to −5.84) | 72 (66 to 78) |
| tax_aware, risk aversion 300 | −4.36 (−7.72 to −1.00) | 41 (38 to 45) | −7.86 (−11.50 to −4.21) | 36 (34 to 38) |
| tax_aware, risk aversion 1000 | −2.33 (−5.50 to 0.85) | 20 (18 to 21) | −5.18 (−8.65 to −1.70) | 17 (16 to 18) |
| sell everything (index_tracker) | 1.12 (−1.90 to 4.14) | 12 (9 to 15) | 1.46 (−1.68 to 4.61) | 16 (12 to 19) |
| keep the legacy portfolio | −0.10 (−0.31 to 0.11) | 785 (747 to 823) | −0.79 (−1.29 to −0.29) | 797 (746 to 849) |
<!-- /gen:r4-table -->

<!-- gen:r4-gain -->
Table 3.7b. Post hoc: the first year of table 3.7, by the legacy portfolio's gain at the handover; tax in % of value (95% intervals over markets). `python -m openharvest.study onboarding`, manifest `results/onboarding/manifest.json`.

| After the handover | Tax, gain over 15% (7 markets) | Tracking error, bp | Tax, the other 13 markets | Tracking error, bp |
|---|---:|---:|---:|---:|
| tax_aware, risk aversion 1 | −3.43 (−5.92 to −0.94) | 715 (630 to 800) | −11.27 (−14.51 to −8.03) | 564 (480 to 649) |
| tax_aware, risk aversion 3 | −3.50 (−6.01 to −0.99) | 695 (606 to 785) | −11.29 (−14.47 to −8.10) | 515 (428 to 603) |
| tax_aware, risk aversion 10 | −2.67 (−5.65 to 0.31) | 476 (417 to 534) | −10.77 (−14.26 to −7.27) | 304 (254 to 354) |
| tax_aware, risk aversion 30 | −1.01 (−4.32 to 2.30) | 241 (204 to 278) | −10.24 (−13.84 to −6.63) | 144 (131 to 158) |
| tax_aware, risk aversion 100 | 0.88 (−2.72 to 4.48) | 94 (83 to 105) | −9.27 (−12.78 to −5.76) | 76 (71 to 81) |
| tax_aware, risk aversion 300 | 2.36 (−1.33 to 6.05) | 44 (38 to 50) | −7.98 (−11.45 to −4.51) | 40 (36 to 44) |
| tax_aware, risk aversion 1000 | 4.12 (0.64 to 7.59) | 19 (16 to 22) | −5.80 (−9.03 to −2.56) | 20 (18 to 22) |
| sell everything (index_tracker) | 7.41 (4.64 to 10.18) | 8 (7 to 9) | −2.27 (−5.34 to 0.80) | 14 (10 to 18) |
| keep the legacy portfolio | −0.03 (−0.52 to 0.47) | 792 (716 to 868) | −0.14 (−0.38 to 0.10) | 781 (730 to 832) |
<!-- /gen:r4-gain -->

### 3.5 Risk-model accuracy

The generator's covariance is the control: it is right by construction, and
reads <!-- n:risk_accuracy:H5.truth.bias.mean:num2 -->1.00<!-- /n --> (<!-- n:risk_accuracy:H5.truth.bias.lo:num2 -->0.99<!-- /n --> to <!-- n:risk_accuracy:H5.truth.bias.hi:num2 -->1.01<!-- /n -->). A fitted model's error is its distance
from the control on the same markets, not from one, and not from the band of
<!-- n:risk_accuracy:band_lo:num2 -->0.83<!-- /n --> to <!-- n:risk_accuracy:band_hi:num2 -->1.17<!-- /n --> in section 2.5: that band is for a single portfolio, and a mean
over thousands is held to a far tighter standard. (The statistic also reads
<!-- n:risk_accuracy:perfect:num3 -->0.988<!-- /n --> on average for a perfect forecast of independent normal returns,
because it is taken about the mean of the days scored.)

Against the control (post hoc) the mean statistic differs by
<!-- n:risk_accuracy:H5.fundamental.excess.mean:num3 -->−0.005<!-- /n --> (<!-- n:risk_accuracy:H5.fundamental.excess.lo:num3 -->−0.009<!-- /n --> to <!-- n:risk_accuracy:H5.fundamental.excess.hi:num3 -->−0.001<!-- /n -->) for the fundamental model,
<!-- n:risk_accuracy:H5.pca.excess.mean:num3 -->−0.012<!-- /n --> (<!-- n:risk_accuracy:H5.pca.excess.lo:num3 -->−0.015<!-- /n --> to <!-- n:risk_accuracy:H5.pca.excess.hi:num3 -->−0.009<!-- /n -->) for principal components and
<!-- n:risk_accuracy:H5.ledoit_wolf.excess.mean:num3 -->−0.038<!-- /n --> (<!-- n:risk_accuracy:H5.ledoit_wolf.excess.lo:num3 -->−0.044<!-- /n --> to <!-- n:risk_accuracy:H5.ledoit_wolf.excess.hi:num3 -->−0.033<!-- /n -->) for Ledoit-Wolf: each forecast slightly
too much risk for the average portfolio, by a few percent at most. Pooled
over portfolios, which weights the ones that track loosely, the differences
are <!-- n:risk_accuracy:H5.fundamental.excess_ratio.mean:num3 -->0.005<!-- /n --> (<!-- n:risk_accuracy:H5.fundamental.excess_ratio.lo:num3 -->−0.001<!-- /n --> to <!-- n:risk_accuracy:H5.fundamental.excess_ratio.hi:num3 -->0.011<!-- /n -->),
<!-- n:risk_accuracy:H5.pca.excess_ratio.mean:num3 -->−0.011<!-- /n --> (<!-- n:risk_accuracy:H5.pca.excess_ratio.lo:num3 -->−0.017<!-- /n --> to <!-- n:risk_accuracy:H5.pca.excess_ratio.hi:num3 -->−0.006<!-- /n -->) and
<!-- n:risk_accuracy:H5.ledoit_wolf.excess_ratio.mean:num3 -->−0.008<!-- /n --> (<!-- n:risk_accuracy:H5.ledoit_wolf.excess_ratio.lo:num3 -->−0.015<!-- /n --> to <!-- n:risk_accuracy:H5.ledoit_wolf.excess_ratio.hi:num3 -->−0.001<!-- /n -->): about a percent or less, which
suggests Ledoit-Wolf's gap is mostly in the closely tracking portfolios. The sectors
the fundamental model uses are the generator's own, which flatters it.

<!-- gen:r5-table -->
Table 3.8. Forecasts of tracking error for the portfolios of results 1, 3 and 4, scored over the next 63 trading days (1 is right; 95% intervals over markets). `python -m openharvest.study risk-accuracy`, manifest `results/risk_accuracy/manifest.json`.

| Model | Bias statistic | Less the control | Realized over forecast, pooled | Portfolios inside 0.83 to 1.17 |
|---|---:|---:|---:|---:|
| Generator's covariance | 1.00 (0.99 to 1.01) | – | 1.00 (0.98 to 1.02) | 93% |
| Fundamental | 1.00 (0.99 to 1.00) | −0.005 (−0.009 to −0.001) | 1.01 (0.98 to 1.03) | 89% |
| Principal components | 0.99 (0.98 to 1.00) | −0.012 (−0.015 to −0.009) | 0.99 (0.97 to 1.01) | 91% |
| Ledoit-Wolf | 0.96 (0.95 to 0.97) | −0.038 (−0.044 to −0.033) | 0.99 (0.97 to 1.01) | 85% |
<!-- /gen:r5-table -->

Traded on, the order turns. With Ledoit-Wolf in the optimizer,
realized tracking error was <!-- n:risk_accuracy:loop.ledoit_wolf.ratio.mean:num2 -->1.32<!-- /n --> (<!-- n:risk_accuracy:loop.ledoit_wolf.ratio.lo:num2 -->1.27<!-- /n --> to <!-- n:risk_accuracy:loop.ledoit_wolf.ratio.hi:num2 -->1.38<!-- /n -->)
times the forecast. A plausible reason, not tested here, is that an optimizer
seeks out the portfolios whose risk its model understates, and a covariance
estimated stock by stock has many such directions. The factor models stayed
close to one. Ledoit-Wolf also takes
<!-- n:risk_accuracy:loop.ledoit_wolf.per_call.mean:num1 -->2.5<!-- /n --> s a decision against
<!-- n:risk_accuracy:loop.truth.per_call.mean:num3 -->0.062<!-- /n --> s with a factor model, which
is why 5b is five markets.

<!-- gen:r5-loop -->
Table 3.9. tax_aware trading on each model, 5 markets, 504 days each. `python -m openharvest.study risk-accuracy`, manifest `results/risk_accuracy/manifest.json`.

| Model in the optimizer | Realized tracking error, bp | Realized over forecast | Seconds a decision |
|---|---:|---:|---:|
| Generator's covariance | 66 (58 to 74) | 1.01 (0.96 to 1.06) | 0.062 |
| Fundamental | 67 (57 to 77) | 1.02 (0.94 to 1.09) | 0.073 |
| Principal components | 69 (61 to 76) | 1.06 (1.00 to 1.12) | 0.076 |
| Ledoit-Wolf | 89 (77 to 102) | 1.32 (1.27 to 1.38) | 2.514 |
<!-- /gen:r5-loop -->

### 3.6 Bootstrap check

<!-- gen:boot -->
Table 3.10. The headline numbers in bp a year whose bootstrap interval has an end more than 1 bp from the t-interval's, as section 2.5 asks. Within it: H1-thr; H1-trk; H3, tracking error; H6-cost, no cost; H6-cost, 20 bp.

| Id | Mean | t-interval | Bootstrap |
|---|---:|---:|---:|
| H1 | −10.1 | −19.1 to −1.1 | −18.8 to −2.5 |
| H1-pre | −3.9 | −15.1 to +7.2 | −14.5 to +5.4 |
| H1-unl | +83.0 | +69.6 to +96.4 | +71.3 to +95.3 |
| H3, after tax | −34.1 | −60.6 to −7.7 | −58.3 to −10.2 |
| H6-exit | +0.3 | −10.9 to +11.5 | −9.2 to +11.2 |
<!-- /gen:boot -->

## 4. Sensitivity

Raising the cost from the base to the highest changes tax_aware's after-tax
advantage by <!-- n:sensitivity:H6.shift0.002.tax_aware.mean:bp -->−15.6<!-- /n --> (<!-- n:sensitivity:H6.shift0.002.tax_aware.lo:bp -->−21.2<!-- /n --> to <!-- n:sensitivity:H6.shift0.002.tax_aware.hi:bp -->−9.9<!-- /n -->) bp a year, paired by
market, and the threshold rule's by <!-- n:sensitivity:H6.shift0.002.threshold.mean:bp -->−7.4<!-- /n --> (<!-- n:sensitivity:H6.shift0.002.threshold.lo:bp -->−12.4<!-- /n --> to <!-- n:sensitivity:H6.shift0.002.threshold.hi:bp -->−2.4<!-- /n -->).
At no cost tax_aware's advantage is <!-- n:sensitivity:H6.cost0.tax_aware.mean:bp -->−0.4<!-- /n --> (<!-- n:sensitivity:H6.cost0.tax_aware.lo:bp -->−6.8<!-- /n --> to <!-- n:sensitivity:H6.cost0.tax_aware.hi:bp -->+5.9<!-- /n -->):
with costs gone, harvesting under netting cannot be told from break-even.
Costs barely move the decay of result 2. The exits placeholder, markets with
no delistings or worthless exits but with their mergers
(<!-- n:calibration:cal.noexit.exits_per_year.mean:num1 -->11.4<!-- /n --> exits a year remain against <!-- n:calibration:cal.base.exits_per_year.mean:num1 -->16.0<!-- /n -->), moves the headline by
<!-- n:sensitivity:H6.exits.diff.mean:bp -->+0.3<!-- /n --> (<!-- n:sensitivity:H6.exits.diff.lo:bp -->−10.9<!-- /n --> to <!-- n:sensitivity:H6.exits.diff.hi:bp -->+11.5<!-- /n -->) bp, a comparison by seed that is not a true
pairing.

<!-- gen:r6-costs -->
Table 4.1. After tax, after liquidation, start day 0, netted, bp a year (95% intervals; changes paired by market). `python -m openharvest.study sensitivity`, manifest `results/sensitivity/manifest.json`.

| Over no_harvest | No cost | 5 bp | 20 bp | Change at no cost | Change at 20 bp |
|---|---:|---:|---:|---:|---:|
| tax_aware | −0.4 (−6.8 to +5.9) | −6.4 (−16.4 to +3.5) | −22.0 (−31.7 to −12.3) | +6.0 (+0.2 to +11.8) | −15.6 (−21.2 to −9.9) |
| threshold | −7.0 (−19.0 to +4.9) | −8.8 (−20.7 to +3.0) | −16.2 (−28.1 to −4.4) | +1.8 (−1.6 to +5.3) | −7.4 (−12.4 to −2.4) |
| index_tracker | −10.3 (−20.1 to −0.5) | −10.4 (−20.2 to −0.6) | −10.7 (−20.5 to −0.9) | +0.1 (0.0 to +0.2) | −0.3 (−0.5 to −0.1) |
<!-- /gen:r6-costs -->

<!-- gen:r6-other -->
Table 4.2. The other results at other costs, and the exits placeholder (95% intervals). `python -m openharvest.study sensitivity`, manifest `results/sensitivity/manifest.json`.

| What | Value |
|---|---:|
| Result 2: second half over first, no cost | 0.33 (0.25 to 0.42) |
| Result 2: second half over first, 5 bp | 0.33 (0.25 to 0.42) |
| Result 2: second half over first, 20 bp | 0.33 (0.24 to 0.41) |
| Result 3: tracking error at most 60 names, 5 bp, bp | 194 (189 to 198) |
| Result 3: after tax at most 60 names, 5 bp | −34.1 (−60.6 to −7.7) |
| Result 3: tracking error at most 60 names, 20 bp, bp | 195 (190 to 200) |
| Result 3: after tax at most 60 names, 20 bp | −64.7 (−98.4 to −31.0) |
| Result 4: tax_aware, risk aversion 100, 5 bp: first-year tax, % / tracking error, bp | −5.72 (−9.05 to −2.38) / 82 (76 to 88) |
| Result 4: sell everything (index_tracker), 5 bp: first-year tax, % / tracking error, bp | 1.12 (−1.90 to 4.14) / 12 (9 to 15) |
| Result 4: tax_aware, risk aversion 100, 20 bp: first-year tax, % / tracking error, bp | −5.96 (−9.34 to −2.58) / 83 (77 to 89) |
| Result 4: sell everything (index_tracker), 20 bp: first-year tax, % / tracking error, bp | 1.05 (−1.98 to 4.08) / 12 (9 to 15) |
| Result 1 on markets with no delistings or worthless exits, start day 0 | −6.1 (−14.2 to +1.9) |
| The same seeds with them | −6.4 (−16.4 to +3.5) |
| Difference by seed (not a true pairing) | +0.3 (−10.9 to +11.5) |
<!-- /gen:r6-other -->

### Runs behind each table

<!-- gen:runs -->
| Figure | Runs read | Code of the runs | From an uncommitted tree | Design runs missing |
|---|---:|---|---:|---:|
| `calibration` | 0 | – | 0 | 0 |
| `tax_alpha` | 1,400 | 82cc6ff | 0 | 0 |
| `decay` | 180 | 82cc6ff | 0 | 0 |
| `name_cap` | 120 | 82cc6ff | 0 | 0 |
| `onboarding` | 260 | 8aecb6f | 0 | 0 |
| `risk_accuracy` | 920 | 82cc6ff, 8aecb6f | 0 | 0 |
| `sensitivity` | 460 | 82cc6ff | 0 | 0 |
<!-- /gen:runs -->

<!-- /traced -->

## Against the first synthetic study

`docs/backtest.md` records an earlier study on 10 markets in which tax_aware
was *ahead* of never harvesting under `netted`, by 11.2 bp a year, with a tax
part of 15.0. H1 has the other sign. The review of this study traced the
difference by running the earlier design again on the present code (10
markets, 10 start dates, runs of 3.7 to 15 years, 300 runs; not part of this
study's outputs):

| tax_aware over no_harvest, netted, bp a year | Earlier study, as recorded | Its design, run again | This study |
|---|---:|---:|---:|
| Before liquidation | +11.2 | +8.8 | <!-- n:tax_alpha:H1_pre.mean:bp -->−3.9<!-- /n --> |
| After liquidation | not reported | −0.4 (−10.8 to +10.0) | <!-- n:tax_alpha:H1.mean:bp -->−10.1<!-- /n --> (<!-- n:tax_alpha:H1.lo:bp -->−19.1<!-- /n --> to <!-- n:tax_alpha:H1.hi:bp -->−1.1<!-- /n -->) |
| Pre-tax part | −3.8 | −5.0 | <!-- n:tax_alpha:H1_pretax.mean:bp -->−14.1<!-- /n --> |
| Trading cost | not reported | −6.1 | <!-- n:tax_alpha:versus.tax_aware.cost.mean:bp -->−6.0<!-- /n --> |
| Cash held | not reported | −2.3 | <!-- n:tax_alpha:versus.tax_aware.cash.mean:bp -->−1.8<!-- /n --> |
| What was held (chance here) | not reported | +2.9 | <!-- n:tax_alpha:versus.tax_aware.held.mean:bp -->−6.2<!-- /n --> |
| Tax part, after liquidation | not reported | +4.6 | <!-- n:tax_alpha:H1_taxpart.mean:bp -->+4.0<!-- /n --> |

About 9 bp is the definition: the earlier figure stops before liquidation and
leaves the deferred tax unpaid. The other 10 or so is what the accounts
happened to hold, well inside the noise of either study. The parts that are
not chance, cost, cash and tax, agree. The 2.4 bp between the record and the
rerun was not traced; the backtest and optimizer changed in between.

## 5. Limits

The design section says what the generator cannot do; these are the limits of
the study built on it.

- **The markets are the generator's.** Every interval above is over draws of
  one recipe. It measures how much the answers vary from market to market of
  that recipe, not how far the recipe is from real markets. A real market
  is one draw of a recipe nobody knows.
- **The pre-tax part holds no return from what is held.** Every stock has
  the same expected return and the daily returns are independent, so a
  strategy's pre-tax part is its trading cost, the cash it holds, and chance
  (table 3.4 splits them).
  What a harvester gives up in the real world by holding a slightly different
  portfolio (momentum, reversal, the premium of the stocks it sells) is
  absent. The tax part is what this study can speak to; the after-tax total
  inherits the pre-tax part's noise, which is most of its interval.
- **The tax model is simplified** as `docs/tax-rules.md` states: federal
  rates only, no state tax, no alternative minimum tax. The study also leaves
  out a step-up in basis at death and gifts of lots, the two ways deferred
  tax is never paid. `netted` gives an unused carry-forward no value at the
  end, which understates harvesting for an investor who will use it later;
  `unlimited` overstates it for almost everyone.
- **The tracker's cash is the smallest trade.** Every account skips trades
  under 100 dollars, and an account that trades each week toward 500 weights
  has many of those. On one market over three years the tracker held 96 bp of
  cash with that floor, 24 bp with a floor of 20 and 1.6 bp with none (a
  one-off check, not part of the outputs). The floor is the same for all
  strategies, but the tracker pays most for it.
- **One optimizer setting** carries the headline (risk aversion as in 2.3);
  result 4 is the only place the setting moves.
- **Liquidation at the end** is one view of the deferred tax. An investor who
  never sells, or who gives the lots away, keeps more than `a_post` and less
  than `a_pre`.
- **Result 5b runs on five markets** and two years; it can show a model far
  off, not rank close ones.
- **Fills at the decision's close** are a mild look-ahead (`docs/backtest.md`);
  on these markets it is worth nothing by construction, on real ones it is not.

## 6. What the real-data run will add, and what could overturn each finding

The same commands run on real prices once the data package's store is
complete (`docs/agent/study.md`, "Moving to real data"). Real data adds what
the generator lacks: fat tails, volatility that clusters, dispersion that
moves with the cycle, real index changes and corporate actions, and real
expected-return differences. It removes the independence of markets: one
history, so intervals come from start dates and universes that overlap, and
must be read as weaker.

| Result | What real data adds | What would overturn it |
|---|---|---|
| 1. Tax alpha | Drawdowns with wide dispersion, when harvesting is worth most | A pre-tax drag from holding a portfolio tilted away from recent losers (momentum) larger than the tax part |
| 2. Decay | Real paths: a crash late in a run restarts harvesting with no deposit | Regimes of high dispersion recurring often enough that the second half recognizes as much as the first |
| 3. Name cap | Real concentration: a few large names carry more of the index than here | Fat-tailed stock returns making a capped portfolio's realized tracking error far above its forecast |
| 4. Onboarding | Real legacy portfolios: concentrated, with large old gains | Real embedded gains much larger than here, so that every setting short of keeping the portfolio pays most of the tax of selling all |
| 5. Risk models | Fundamentals for the fundamental model, and sectors that are not the generator's own | Volatility clustering, which a 252-day Ledoit-Wolf window and a slow factor model both miss; the generator has none |
| 6. Sensitivity | The real survivorship effect: the same run on the survivor-only and complete stores | A survivorship effect as large as the headline, which would make the survivor-biased store unusable for it |

## Changes after the runs

Listed in the order they were made. None changes a grid, a strategy setting
or a pre-registered definition.

- **The bias statistic** was first coded as a root mean square of the active
  returns over the forecast; it was changed to the standard deviation that
  section 2.5 defines before any full-study figure was built.
- **The result-page titles** for results 1 and 5 gained a clause chosen by
  the data after the first full build, and both were rewritten after the
  review below. They still follow the readings of section 2.5, but their
  wording was not fixed in advance.
- **Result 4** was designed to show a trade-off between tax and tracking
  error for portfolios with gains; many of the legacy portfolios carried
  losses instead. The design was kept. H4's registered share of the sell-all
  tax is reported in 3.4 with the reason it says nothing.
- **After an independent review on 21 December 2026** these were added, all
  post hoc and labelled so: the split of the pre-tax part and the estimate
  without what was held (table 3.4, which replaces a table of cost and cash
  for the first start date only); the losses left after liquidation; the
  paired comparison of deposits; the cash of capped accounts (table 3.6b);
  onboarding by embedded gain (table 3.7b); each risk model less the control;
  the bootstrap table that section 2.5 asks for (3.10), missing until then;
  and the comparison with the first study. No run was repeated and no
  registered number changed. Explanations that the review found wrong were
  replaced: that a third of the account in losses was worthless at the end,
  that the `unlimited` bound is that carry-forward counted in full, that
  result 4 shows no trade-off, and that deposits make no clear difference.
- **Code versions.** These commits are in the private original of this
  repository (`docs/plan.md`, "Publication"). The runner grid ran at commit `82cc6ff`; the custom runs
  (results 4 and 5b) at a later commit whose only changes are in the study
  package, which they need. The engine, ledger, optimizer and risk model are
  the same for both. Each figure's manifest lists the code of its runs.
- **The quick preset** (tests and the page build only) was resized after the
  design was committed: longer runs, 504 days for 252, on longer markets, 600
  days for 504. The full preset is unchanged.
