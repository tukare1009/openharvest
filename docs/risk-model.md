# Risk model

Three models of the covariance of stock returns behind one interface. Each
returns a `FactorRisk` (exposures, factor covariance, specific variances; see
`interfaces.py`), so the optimizer and backtester never see which one they got
and a dense stock-by-stock matrix is never built.

| model | what it is | where |
|---|---|---|
| `fundamental` | market, sector and style factors; daily cross-sectional regression | `risk/fundamental.py` |
| `pca` | statistical factors from a trailing window of returns | `risk/baselines.py` |
| `ledoit_wolf` | sample covariance shrunk toward constant correlation | `risk/baselines.py` |

Everything is built from published methods, cited under "Sources". Where a
number was chosen to follow common practice rather than measured here, it is
marked "to verify". Nothing in this document is a claim about real markets:
the stored price panel is still too small (see "Real panel" below), and the
M4 gate, which asks for bias statistics and forecast-against-realized
tracking error on real stocks, is **not met** until it is not.

## Timing: what a forecast may use

- Exposures dated `t` use prices and market caps up to the close of `t`, and
  fundamentals whose `available` date is on or before `t` (the SEC acceptance
  rule of `docs/data.md`; filings accepted after 16:00 New York count from the
  next trading day).
- The factor returns of day `t` come from regressing day-`t` returns on the
  exposures of day `t-1`.
- The forecast dated `t` (factor covariance and specific variances) uses
  factor returns and residuals up to `t`, and is a forecast of day `t+1`
  onward. It is stored with the exposures of `t`.
- `StoredRiskSource.risk(day)` serves the forecast dated the trading day
  before `day` by default (`lag=1`), because the seam says the forecast is
  "built only from earlier data". A consumer that trades at the close on
  information of the same close can pass `lag=0`.

Tests cut or scramble every input after a day and require identical output up
to it (`tests/test_risk_model.py`, `tests/test_risk_realdata.py`).

**Two attributes of the security master carry look-ahead.** The master has
one row per security with its current state (`docs/data.md`), and the model
reads two columns of it as if they had always been true:

- `sic` gives the sector. A company that changed industry has today's sector
  on every past date.
- `security_type` decides the universe: only securities typed common stock
  today are in the panel at all, on every past date.

No return, price or fundamental value is affected, but membership of the
universe and of each sector is as of today. Removing it needs dated histories
of both, which the data stream does not have. Names and delisting dates from
the master are not used: a stock is covered on a day when it has a price or a
market cap that day.

## The fundamental model

Daily returns are modelled as

    r(t) = X(t-1) f(t) + u(t)

with `X` the exposures (stocks by factors), `f` the factor returns and `u`
the specific returns, assumed uncorrelated across stocks. The forecast
covariance of the stocks is `X F X' + D`: `F` the factor covariance, `D`
diagonal.

### Factors

One market factor (exposure 1 for every stock), one factor per sector, and
the style factors below.

**Sectors.** Eleven groups of SIC codes plus `unclassified`
(`realdata.SECTOR_RULES`): this project's own grouping of the public SIC
divisions, not a commercial classification. A sector with fewer than three
stocks on a day gets no exposure that day (its stocks keep the market and
style exposures) and its factor return is exactly zero.

**Styles from prices** (every stock with enough history has them):

| style | raw descriptor |
|---|---|
| `size` | log of market cap |
| `beta` | slope of the stock's daily return on the cap-weighted market return, exponentially weighted, half-life 63 days, at least 63 days |
| `momentum` | sum of the 231 daily log returns of the window that is 252 trading days long and ends today, leaving out its last 21 (about twelve months less the latest one); at least 126 of the 231 present |
| `resvol` | residual volatility from the beta regression, then made orthogonal to beta and size (regression across stocks with square-root-of-cap weights) and standardized again |

**Styles from fundamentals** (the real-data panel only; `realdata.build_panel`):

| style | raw descriptor | `fundamental_pit` concepts |
|---|---|---|
| `book_to_price` | common equity over market cap | `Equity` |
| `earnings_yield` | trailing-year net income over market cap | `NetIncome` |
| `leverage` | 1 - equity / total assets | `Equity`, `Assets` |
| `growth` | trailing-year revenue over its value 252 trading days earlier, minus 1 | `Revenue` |
| `profitability` | trailing-year operating income (net income when there is none) over total assets | `OperatingIncome`, `NetIncome`, `Assets` |
| `dividend_yield` | ordinary cash dividends with ex-dates in the last 252 trading days over price | `corporate_action` |
| `liquidity` | log of mean daily volume over shares outstanding, 63 days, at least 42 present | `price_daily.volume`, `SharesOutstanding` |

These are single plain descriptors chosen from the public accounting concepts
the data stream extracts. They are in the spirit of the style families in the
published factor-model literature and are not copies of any vendor's
definitions.

Point-in-time details:

- *Market cap* is the close times shares outstanding; the share count is
  described under "Share counts" below.
- *Balance values* are the latest period known on the day, in its latest
  version available on the day. A restatement takes effect on its own
  `available` date and not before. A value whose period ended more than 460
  days ago is missing.
- *Trailing-year values* are an annual value as reported, or
  `year + year-to-date - the same year-to-date a year before`, every piece in
  the latest version available on the day. The newest period end for which a
  value can be formed wins.
- The fast event tables behind this are checked against a slow reference that
  asks `fundamentals.as_of` one day at a time (`tests/test_risk_realdata.py`).
- Only facts in USD (and share counts in shares) are used. A company that
  reports in another currency has missing fundamentals.
- Returns are `(close * split ratio + cash paid) / previous close - 1` on
  consecutive priced days. A day with no price has no return, and neither has
  the next one.
- A distribution the price source marked `suspect_distribution` does not
  count in the dividend yield, and the return of that stock-day is held out
  of the model (next section).
- Descriptors from fundamentals are held as 32-bit floats (seven digits; they
  are ratios known to three). Returns, prices, caps and everything estimated
  are 64-bit.

### Returns that cannot be right

The stored prices contain bad prints: a close of 0.02 between closes of 24 is
a return of +119,850% followed by -99.9%, and one such day sets a factor's
variance for a year. Returns are therefore screened before anything uses them
(`stats.screen_returns`), in two steps with different meanings:

1. **Held for review.** A return beyond a doubling or a halving
   (`|log(1 + r)| > log 2`, `hold_return = 1.0`) on a day with no corporate
   action that could explain it is taken out: the stock has no return that
   day. It is excluded, not clipped, because a clipped bad print is still a
   10 or 20 standard deviation residual. "Explained" means a split on the
   day, or a cash distribution of at least 25% of the previous close. A
   stock-day the data layer flags `suspect_distribution` is held whatever its
   size.
2. **Clipped.** What is left is pulled in to the day's cross-sectional median
   plus or minus the larger of 10 robust standard deviations (1.4826 times
   the median absolute deviation) and 10 percentage points.

Both are counted per day (`diagnostics` table). Every held stock-day is
written with its value and reason to the `held_returns` table of the model
and to `data/risk/reports/excluded_returns.{parquet,csv}`, for the data
stream to chase. The baselines read the same screened returns.

Two costs, stated: a true move beyond a doubling with no split or large
distribution on the day (a biotech on trial results, a stock leaving
bankruptcy) is held out too, and the model's risk for that stock is
understated by it; and the bound and the clip width were set by looking at
the bad prints in the stored panel, not estimated ("to verify" on the full
panel). The 10-point floor keeps a quiet day from making an ordinary 6% move
an outlier.

After the fit, `pipeline.check_forecast_history` reads the forecast
volatility of the cap-weighted covered portfolio on **every** stored day and
raises `ImplausibleForecast` if any is outside 3% to 100% a year or moves by
more than a factor 1.75 from one day to the next. The fit command runs it
before the new model replaces the old one. The update command runs it over
the days it added and fails after they are written, so they can be looked
at; the remedy is a refit once the cause is found. The largest one-day move on the real panel is in the table below.

### Share counts

Market cap needs a share count on the day, on the same basis as the price.
`realdata.share_events` turns the filed `SharesOutstanding` facts into counts
on one common basis (all splits undone); the count in force on a day is the
latest accepted one, times the splits with ex-dates up to that day.

- **Which splits a filed count already reflects** is decided from the filing
  day together with the period end. A split with an ex-date on or before the
  period end is in the count. A split after the filing day is not. For a
  split between the two, filers do both: most restate the count for it, some
  report the count as it stood at the period end. The count is read both
  ways and the reading closer to the last accepted count is taken; with
  nothing to compare, it is read as restated. Reading by period end alone
  doubles the cap of every stock that files across its split, which is what
  the first version did.
- **Continuity.** A count more than a factor 1.5 from the last accepted one
  (`SHARE_JUMP`) is not used until the next filing confirms the new level;
  the last accepted count is carried meanwhile. A count that is a factor
  1,000 or 1,000,000 away from the accepted one is a unit error (filed in
  thousands) and is corrected. A first count has no standing until a second
  agrees with it: if the second disagrees, the second stands.
- **Age.** Every share fact is read however old. A count whose period ended
  more than 550 days ago is still used, and the stock-day is marked
  `carried_shares`.
- Counts and the list of filings not accepted as filed go to
  `data/risk/reports/share_counts_not_accepted.csv`.

Limits, stated: a true recapitalisation (an issue that doubles the count) is
used one filing late, about a quarter; if a company's *first* count is the
unit error, later ones are "corrected" to it; and where the facts attach the
count of one share class to the price of another, or the all-class total to
one class, the cap is wrong throughout and nothing here can see it (examples
and counts in the real-panel table and in `docs/agent/risk.md`). A check of
caps against fundamentals belongs in the data layer.

### Coverage and the fallback

A stock is **covered** on a day when it has a price or a market cap, and
every covered stock has exposures and a forecast from the first forecast day
on. Three kinds, recorded per stock-day in the `coverage` table (rows only
for the two fallbacks):

| kind | when | exposures | regression weight |
|---|---|---|---|
| normal | a cap from a share count in date | all | yes, if in the estimation universe |
| `carried_shares` | the count's period ended more than 550 days ago | all, computed with that cap | as normal |
| `no_cap` | a price but no share count at all | market, sector, and `beta`, `momentum`, `resvol` scored on the scale the capped stocks set; `size` and every fundamental style zero | none |

A `no_cap` stock takes no part in any cross-sectional statistic: means,
standard deviations, the fill for missing values, the regression and the
structural specific-risk regression are computed over capped stocks only, and
a test requires factor returns, factor covariance and every other stock's
specific risk to be the same with and without them. Its specific return is
its return less its exposures times those factor returns, with no leverage
scaling (it has none); its specific risk is its own history blended with the
structural level like any other stock, the structural level taken at its
exposures. Zero for `size` puts it at the cap-weighted mean, which for a
typical uncapped stock (a second share class of a large company) is closer
than any guess from price alone.

**The estimation universe** decides who shapes factor returns among capped
stocks: price at least 1.00 (`est_min_price`) and cap at least 2% of the
day's median cap (`est_min_cap_rel`), both judged on the day before the
return. Stocks outside it are explained by the day's factor returns and get
a specific return, exposures and a forecast, but have zero weight. The
defaults are deliberately loose and are "to verify" on the full universe.

A security the stored forecast does not hold at all on a day (first priced
on the very day it is asked about under `lag=1`) is given a stand-in by
`RiskStore.load(..., fill=True)`, which `StoredRiskSource` uses by default:
market exposure, its sector from the stored security list, the median
specific variance of its sector that day (of all stocks when the sector is
unknown). Each one is recorded in `RiskStore.filled` with its reason, so a
backtest can report how often it happened; `fill=False` raises instead.


### Standardizing and missing values

For each style and day, across the stocks with the descriptor and a cap:

1. Pull values in to the median plus or minus 5.2 median absolute deviations
   (about 3.5 standard deviations if normal). A gross error cannot move the
   median, which it can the mean and standard deviation.
2. Twice: pull values in to the equal-weighted mean plus or minus 3 standard
   deviations.
3. Subtract the cap-weighted mean and divide by the equal-weighted standard
   deviation, so the cap-weighted market has zero exposure to every style.

The winsorizing widths follow common practice and are "to verify".

**Missing rule.** A capped stock without a descriptor gets the cap-weighted
mean of the standardized values of its sector that day (zero if the sector
has none). The share of stocks filled is recorded per style and day. If more
than half the stocks would be filled, the style is switched off for the day
(all exposures zero, factor return zero): a factor that is mostly fill is
nearly a combination of the sector factors, and on the real small panel such
factors produced absurd factor volatilities before this rule.

### Regression

Each day, weighted least squares of screened returns on the previous day's
exposures, weights proportional to the square root of market cap, over the
estimation universe. The market factor is the sum of the sector factors, so
one constraint is added: cap-weighted sector returns sum to zero. The market
factor is then approximately the return of the cap-weighted market: exactly
so only if the regression weights were caps and the universe the whole
market; with square-root weights, a screened universe and filled styles it
is close to it and net of the styles, and the sector factors are relative to
it. The constrained problem is solved exactly through its bordered (KKT)
system, for a block of days at a time. A day with fewer stocks than factors
plus five is not estimated and contributes nothing (counted).

Tests check the result against a null-space least-squares reference and check
the identities: returns are reproduced exactly, the constraint holds,
residuals are orthogonal to the regressors, leverages sum to the number of
free parameters.

### Estimation noise

A factor return estimated from N stocks carries the stocks' specific noise.
Its squares therefore overstate the factor's variance, by an amount that is
large for weak factors and small universes and that an optimizer does not
exploit evenly. Two steps, both from the regression itself, with a flag each:

- **Noise subtraction** (`noise_subtraction`). The sampling covariance of the
  day's factor returns, `G X'W diag(u^2 / (1 - h)) W X G'` (a
  heteroskedasticity-consistent estimate; `G` maps weighted returns to factor
  returns, `h` is leverage), is averaged with the same weights as the factor
  returns and subtracted from the factor covariance.
- **Leverage scaling** (`leverage_scaling`). Residuals are divided by
  `sqrt(1 - h)` before they enter specific risk, since a residual is smaller
  than the specific return by the share the regression absorbed.

The subtraction is positive semi-definite by construction
(`stats.subtract_psd`): in the coordinates where the covariance is the
identity, each eigenvalue of what is subtracted is capped so that no
direction loses more than 90% of its variance. Where nothing reaches the cap
the result is exactly the difference. The first version subtracted and then
repaired the matrix on nearly every day; now the repair counter
(`covariance_repairs`) counts only days on which the long-run matrix itself
was not positive semi-definite before the subtraction, which Newey-West with
factors of different histories can produce.

This is this project's addition, built from standard regression results
rather than taken from a factor-model paper; "to verify" whether a published
model does the same. Its effect is measured in the ablation table below
("no noise subtraction", "no leverage scaling", "neither noise step").

### Factor covariance

- Variances: exponentially weighted mean of squared factor returns,
  half-life 84 days. Correlations: the same with half-life 252 days. The two
  are combined as correlation times volatilities. (Separate half-lives follow
  the published USE4 notes; the particular values are "to verify" against
  them and were not tuned here.)
- Serial correlation: Newey-West with Bartlett weights, 2 lags for each. One
  implementation (`stats.newey_west`), with a weight per pair of factors,
  tested where the model uses it against the sum written out by hand.
- A factor's averages run over the days it was live, so a sector that is
  switched off for a while is not averaged with zeros.
- The long-run matrix is floored at zero eigenvalues if needed (counted, see
  above), the noise is subtracted, and the result is rescaled to a
  correlation matrix. A variance is floored at 10% of its uncorrected value.
- No demeaning: factor returns are treated as mean zero at daily frequency.

### Specific risk

- Each stock's own estimate: exponentially weighted mean of its squared
  (leverage-scaled) residuals, half-life 84 days.
- Structural estimate: each day, log volatility of stocks with a full history
  regressed on the exposures (square-root-of-cap weights), then scaled so the
  weighted mean matches. It prices a stock with little or no history from
  what it looks like. A fitted value is an exponential of a regression and
  can be absurd for a stock with extreme exposures, so it is held within the
  5th percentile divided by 2 and the 95th percentile times 2 of the own
  estimates of that day (`struct_bound = 2`).
- Blend: the own estimate gets weight 0 below 60 residuals, rising linearly
  to 1 at 180.
- Shrinkage: each volatility is pulled toward the cap-weighted mean of its
  size decile, by more the further it is from it (strength 0.1).
- A stock listed today therefore has a forecast today: sector exposure,
  size, filled styles, and the structural specific risk.

### Volatility regime adjustment

Each day, the squared factor returns over yesterday's forecast of one-day
variances are averaged across factors; an exponentially weighted mean of that
ratio (half-life 42 days) scales the factor covariance. The same is done for
specific risk across stocks, cap-weighted. Forecasts made inside the burn-in
are not judged.

The one-day variance it is judged against is the plain exponentially
weighted variance (lag 0), net of noise, not the Newey-West one. A squared
daily return measures one-day variance; judged against the long-run
variance, positive serial correlation reads as "forecasts too high" and the
adjustment undoes the Newey-West correction it sits on top of, which is what
the first version did.

Measured, serially correlated factor returns (0.15 a day), cap-weighted
portfolio:

| | forecast / true one-day vol | daily bias | 21-day bias |
|---|---|---|---|
| first version, adjustment on | 1.073 | 0.931 | 1.082 |
| first version, adjustment off | 1.123 | n/a | 1.041 |
| now, adjustment on | 1.131 | 0.882 | 1.030 |
| now, adjustment off | 1.123 | n/a | 1.041 |

The adjustment used to take back about half of what Newey-West added and
now leaves it. The forecast is therefore deliberately above one-day risk
when returns trend (daily bias 0.88) and close at 21 days (1.03); a consumer
with a one-day horizon should know that.

Under drifting volatility it lowers the loss for the two optimized families
(Q-like 0.197 against 0.205 and 0.147 against 0.163) and the period bias
(1.116 against 1.130), and is level for the cap-weighted portfolio (0.166
against 0.162); with constant volatility it changes little. Kept on that
evidence, which is modest. The half-life is "to verify".

### Left out, and why

**Eigenfactor adjustment** (scaling up the low-risk eigen-directions of the
factor covariance by simulation, Menchero, Wang and Orr 2012). Not
implemented, by decision of the lead for this milestone. The error it
targets is measured below: the fundamental model's forecast for its own
minimum-variance portfolio is between 10% under and 3% over the truth across
the five synthetic cases and 13% under at 500 stocks with 756 days, against
22 to 59% under for the two statistical models in the cases. The adjustment
is a simulated scaling with a tuned amplitude; fitting that amplitude to
synthetic markets that share the model's structure would not show it helps
on real stocks, and the real panel is too small to try. To revisit when the
panel is full, starting from the `min_variance` rows.

**Newey-West on specific risk.** Not implemented; the unused parameter of
the first version was removed. Daily specific returns in the synthetic
markets have no serial correlation to test it against.

### Parameters

`FundamentalParams` holds every number above. A saved state records them and
refuses to continue under different ones.

| parameter | value | reason |
|---|---|---|
| `beta_half_life`, `beta_min_obs` | 63, 63 | a quarter of data; responsive, noisy below that |
| `momentum_window`, `momentum_skip` | 252, 21 | the usual 12-month-less-1 definition (Jegadeesh and Titman 1993) |
| `winsor_clip` | 3 | usual practice; "to verify" against USE4 |
| `min_sector_names` | 3 | below this a sector return is one or two stocks' noise |
| `min_style_coverage` | 0.5 | see "Missing rule" |
| `vol_half_life`, `corr_half_life` | 84, 252 | "to verify" against USE4; not tuned |
| `nw_lags_vol`, `nw_lags_corr` | 2, 2 | measured: with serially correlated factor returns the 21-day bias is 1.03 against 1.16 without; with independent days it only adds noise (cap-weighted Q-like 0.056 against 0.047). Kept because real daily factor returns are not independent; to re-measure on the full panel |
| `spec_half_life` | 84 | same as factor volatility |
| `spec_min_obs`, `spec_full_obs` | 60, 180 | own estimate trusted fully after about nine months |
| `struct_bound` | 2 | structural volatility within twice the 5th to 95th percentile range of the day |
| `hold_return`, `clip_mads`, `clip_floor` | 1.0, 10, 0.10 | see "Returns that cannot be right"; "to verify" on the full panel |
| `est_min_price`, `est_min_cap_rel` | 1.00, 0.02 | see "The estimation universe"; loose on purpose, "to verify" |
| `spec_shrink_q` | 0.1 | measured: no visible effect in any case (table); kept small |
| `vra_half_life` | 42 | "to verify" against USE4; see "Volatility regime adjustment" |
| `noise_subtraction` | on | measured, minimum-variance forecast over truth with and without: 1.03 against 1.36 where the model has factors the market lacks, 0.99 against 1.07 under drifting volatility, 1.00 against 1.08 with serial correlation. It is not free: 0.90 against 0.95 in the styled case |
| `leverage_scaling` | on | measured, 50-name tracker forecast over truth with and without: 1.00 against 0.95, 1.00 against 0.96, 1.00 against 0.94 in three cases; under drifting volatility 1.04 against 0.99, further from 1 |
| `burn_in` | 126 | no forecast before this many estimated days |

## The baselines

**PCA** (`PCAModel`). On the trailing 504 days, 10 factors by asymptotic
principal components (Connor and Korajczyk 1986): eigenvectors of the
days-by-days matrix when stocks outnumber days. Two extra passes divide each
stock by its specific volatility from the pass before. A stock with less than
half the window is not used to find the factors; its loadings come from a
regression on the factor returns over the days it has, and one with fewer
than 20 days gets the average loadings and the median specific variance
(counted as a fallback). Returns are demeaned over the window.

**Ledoit-Wolf** (`ShrinkageModel`). The sample covariance of the trailing 252
days shrunk toward the constant-correlation target with the optimal
intensity of Ledoit and Wolf (2004). The intensity is computed in
O(days² × stocks) without forming a stocks-by-stocks matrix, and tested
against the paper's formulas written out densely. To pass through the seam
the result is written exactly in factor form: the sample part has rank at
most the number of days, the target is one more factor plus a diagonal. So
this model has up to 253 "factors", which is what it costs a consumer: the
factor-form products are O(stocks × 253) rather than O(stocks × 24).

Both read the screened returns of the fundamental model's screen, cover the
same stocks, are refitted from scratch on each forecast day and keep no
state.

**A stock that does not move.** A stock whose returns in the window are all
zero (halted, or a stale price repeated) has zero sample variance: a
correlation with it is 0/0 and a specific variance of zero makes a
minimum-variance portfolio put everything in it. Ledoit-Wolf leaves such a
stock out of the estimate and gives it a variance of 1% of the median
variance of the others (`FLOOR_FRAC`), uncorrelated with everything. PCA
floors every specific variance at 1% of the median total variance of the
stocks that move. Both count how often (`floored`).

**Storage.** `python -m openharvest.risk baselines --every week` stores both
on a schedule: `week` (the last trading day of each week, the default),
`month`, or every N-th day. Ledoit-Wolf at 253 factors is about 250 rows per
stock per day, so daily storage at 3,000 stocks would be tens of gigabytes a
year; the study rebalances weekly and reads weekly rows.

## Stored tables and incremental fitting

`python -m openharvest.risk fit` writes, under `data/risk/fundamental/`:

    exposure/year=YYYY/month=MM.parquet        contract table `exposure`
    factor_return/year=YYYY/month=MM.parquet   contract table `factor_return`
    factor_cov/year=YYYY/month=MM.parquet      contract table `factor_cov`
    specific_risk/year=YYYY/month=MM.parquet   contract table `specific_risk`
    coverage/...                               date, sid, kind: the fallback stock-days
    diagnostics/...                            one row a day: covered, forecast, fallback,
                                               held, clipped, regression names, market_vol
    held_returns/...                           date, sid, value, reason
    securities.parquet                         sid, sector, first covered day
    state.npz                                  everything needed to continue
    meta.json                                  factor order, parameters, first and last day

The four contract tables are unchanged; the three side tables and the
security list are this package's own and need no schema change. Every file
is written to a temporary name and renamed. Sector exposures equal to zero
are not stored (a stock has one sector); the loader fills zeros.

**A refit never leaves a half-written model.** `fit` writes into
`data/risk/fundamental.new/`, checks the forecast history there, and only
then swaps the folders (old moved aside, new renamed, old removed). A fit
that fails, or whose history is implausible, leaves the old model as it was
and removes its own folder. On Windows the swap fails cleanly, with the new
model kept complete in the `.new` folder, if another process has a file of
the old one open.

**Incremental fitting, and its condition.** The whole model is a set of
recursions, and a full fit is the same code as an update run from an empty
state. `python -m openharvest.risk update` loads the state, reads about 14
months of prices (so one-year windows are whole for the new days), and adds
the days after the last fitted one. The result equals a full fit to within
1e-9 relative (state and tables; 1e-6 on the real panel, where fundamental
descriptors are 32-bit) **provided the history the state was fitted on has
not changed**. That is checked, not assumed. The state holds the calendar,
each security's first day of data, and the returns (after the hold screen)
and market caps of its trailing 252 days, and `update` compares them with the panel it is
given before doing anything. It raises `StateMismatch` naming the cause and
writes nothing when:

- a security the state has no data for has data on or before the last fitted
  day (`new history`): a backfilled name;
- a return or a market cap in the trailing window differs (`history
  revised`): a corrected price, a restated share count;
- the panel does not start on or before the day after the last fitted one, or
  has other trading days than the state saw (`calendar gap`, `calendar
  differs`);
- a security's sector differs from the one the state has (`sector changed`);
- the state file is damaged, truncated, of another version or fitted under
  other parameters (`damaged or incomplete ... refit`).

`update --refit-on-mismatch` then does a full fit from `--start` into the
staging folder and swaps it in, printing the cause under `refit`. Two things
the check cannot see, stated: a revision older than the trailing 252 days,
and a changed fundamental value that does not change a cap (it moves an
exposure of the past, which the stored tables keep as they were). A periodic
full refit is the remedy for both. Tests cover each cause
(`tests/test_risk_guards.py`), a fit cut short and continued in pieces, one
day at a time across a month end, and from a tail of the history.

**Threads.** The fit entry points (`fit_to_store`, `real_fit`,
`real_update`, and the command's `--polars-threads`) take the polars thread
cap as an explicit argument, default 4. polars reads it once, when first
imported, so `openharvest.risk.configure_threads(n)` must run before that:
the command does it; a caller that imported polars earlier gets a
`RuntimeWarning` naming the actual pool size, and the fit summary records it.
The cap matters for memory, not time (`docs/agent/risk.md`).

`RiskStore.load(day, sids)` returns a `FactorRisk` for a day; it keeps one
month per table in memory, so a weekly loop reads each month file once.

## Validation

`python -m openharvest.risk validate --docs` reruns everything in this
section and rewrites it; the same report and its raw numbers go to
`data/risk/reports/validation.{md,json}`. `--quick` is a two-minute version
(written to `validation_quick.*`, never to this file).

Method: walk forward. Every 21 days each model forecasts with what it knew at
that close; portfolios are formed from that forecast and held for 21 days;
their daily returns are compared with the forecast. On synthetic markets the
true covariance is known, so forecast volatility is also compared with the
truth directly, which needs far fewer periods than bias statistics do.

<!-- validation:begin -->
Run of 2026-12-19, full sizes, Windows AMD64, Python 3.12.10, numpy 2.5.5, polars 2.2.0, 460 s. Synthetic markets only: these numbers show whether the estimators find a known truth, not how they do on real stocks.

**Portfolio families.** `cap_weighted`: the cap-weighted portfolio of the covered stocks. `random_long`: long-only, random weights. `min_variance`: fully invested minimum variance, built with the model under test. `active_random`: dollar-neutral long-short, random weights. `active_tracker`: active weights of a 50-name portfolio optimized, with the model under test, to track the cap-weighted one.

**Columns.** *bias*: root mean square of daily returns over forecast daily volatility, out of sample; 1 is exact, above 1 means risk was understated; the bound is the 95% half-width under normal returns. *rolling out*: share of rolling 12-period windows whose bias is outside its own 95% bounds (5% expected). *bias (period)*: the same from whole 21-day returns. *Q-like*: mean of v/f - ln(v/f) - 1 per period (lower is better). *forecast/true*: mean forecast volatility over the true one, and the root mean square of its error.

#### repo_market: `synthetic.make_market`: market betas, sector factors, stock noise; no style factors

500 stocks, 2016 days, 71 holding periods of 21 days, 500 stocks covered on average, 0 stock-days lost to delisting inside a period.

| model | portfolios | bias | rolling out | bias (period) | Q-like | forecast/true | rms error |
|---|---|---|---|---|---|---|---|
| fundamental | cap_weighted | 1.008 ± 0.037 | 0.17 | 1.093 | 0.072 | 1.029 | 0.072 |
| fundamental | random_long | 1.016 ± 0.037 | 0.08 | 1.124 | 0.069 | 1.015 | 0.069 |
| fundamental | min_variance | 0.989 ± 0.037 | 0.10 | 0.974 | 0.051 | 1.032 | 0.054 |
| fundamental | active_random | 0.990 ± 0.037 | 0.05 | 1.022 | 0.048 | 1.002 | 0.013 |
| fundamental | active_tracker | 1.013 ± 0.037 | 0.04 | 1.083 | 0.048 | 0.997 | 0.018 |
| pca | cap_weighted | 0.999 ± 0.037 | 0.05 | 1.092 | 0.061 | 1.032 | 0.041 |
| pca | random_long | 0.999 ± 0.037 | 0.03 | 1.110 | 0.058 | 1.025 | 0.035 |
| pca | min_variance | 1.324 ± 0.037 | 1.00 | 1.319 | 0.244 | 0.776 | 0.225 |
| pca | active_random | 0.986 ± 0.037 | 0.06 | 1.017 | 0.048 | 1.007 | 0.018 |
| pca | active_tracker | 1.024 ± 0.037 | 0.05 | 1.111 | 0.051 | 0.988 | 0.017 |
| ledoit_wolf | cap_weighted | 0.987 ± 0.037 | 0.00 | 1.082 | 0.062 | 1.045 | 0.056 |
| ledoit_wolf | random_long | 0.993 ± 0.037 | 0.00 | 1.104 | 0.060 | 1.033 | 0.049 |
| ledoit_wolf | min_variance | 1.692 ± 0.037 | 1.00 | 1.947 | 0.864 | 0.594 | 0.406 |
| ledoit_wolf | active_random | 0.999 ± 0.037 | 0.07 | 1.031 | 0.050 | 0.995 | 0.032 |
| ledoit_wolf | active_tracker | 1.063 ± 0.037 | 0.22 | 1.134 | 0.059 | 0.952 | 0.056 |

#### styled: style factors that carry risk, constant volatility

500 stocks, 2016 days, 71 holding periods of 21 days, 500 stocks covered on average, 0 stock-days lost to delisting inside a period.

| model | portfolios | bias | rolling out | bias (period) | Q-like | forecast/true | rms error |
|---|---|---|---|---|---|---|---|
| fundamental | cap_weighted | 1.048 ± 0.037 | 0.13 | 0.963 | 0.056 | 0.981 | 0.065 |
| fundamental | random_long | 1.074 ± 0.037 | 0.28 | 0.967 | 0.069 | 0.953 | 0.080 |
| fundamental | min_variance | 1.089 ± 0.037 | 0.38 | 1.022 | 0.065 | 0.896 | 0.114 |
| fundamental | active_random | 1.006 ± 0.037 | 0.01 | 1.018 | 0.048 | 0.999 | 0.020 |
| fundamental | active_tracker | 0.993 ± 0.037 | 0.03 | 1.001 | 0.048 | 0.999 | 0.016 |
| pca | cap_weighted | 0.995 ± 0.037 | 0.03 | 0.929 | 0.042 | 1.026 | 0.036 |
| pca | random_long | 1.003 ± 0.037 | 0.00 | 0.917 | 0.047 | 1.012 | 0.028 |
| pca | min_variance | 1.633 ± 0.037 | 1.00 | 1.729 | 0.738 | 0.610 | 0.391 |
| pca | active_random | 0.997 ± 0.037 | 0.02 | 1.007 | 0.047 | 1.007 | 0.019 |
| pca | active_tracker | 1.016 ± 0.037 | 0.05 | 1.028 | 0.047 | 0.978 | 0.028 |
| ledoit_wolf | cap_weighted | 0.996 ± 0.037 | 0.00 | 0.926 | 0.045 | 1.027 | 0.043 |
| ledoit_wolf | random_long | 1.000 ± 0.037 | 0.00 | 0.909 | 0.051 | 1.018 | 0.041 |
| ledoit_wolf | min_variance | 2.410 ± 0.037 | 1.00 | 2.450 | 3.093 | 0.408 | 0.593 |
| ledoit_wolf | active_random | 1.008 ± 0.037 | 0.03 | 1.019 | 0.048 | 0.997 | 0.032 |
| ledoit_wolf | active_tracker | 1.059 ± 0.037 | 0.24 | 1.074 | 0.056 | 0.936 | 0.072 |

#### regimes: as styled, with market-wide volatility that drifts (log-vol spread 0.35, half-life 60 days)

500 stocks, 2016 days, 71 holding periods of 21 days, 500 stocks covered on average, 0 stock-days lost to delisting inside a period.

| model | portfolios | bias | rolling out | bias (period) | Q-like | forecast/true | rms error |
|---|---|---|---|---|---|---|---|
| fundamental | cap_weighted | 1.016 ± 0.037 | 0.25 | 1.116 | 0.166 | 1.057 | 0.226 |
| fundamental | random_long | 1.037 ± 0.037 | 0.29 | 1.115 | 0.174 | 1.038 | 0.221 |
| fundamental | min_variance | 1.104 ± 0.037 | 0.48 | 1.014 | 0.197 | 0.988 | 0.212 |
| fundamental | active_random | 1.029 ± 0.037 | 0.26 | 0.967 | 0.138 | 1.048 | 0.228 |
| fundamental | active_tracker | 1.056 ± 0.037 | 0.36 | 1.068 | 0.147 | 1.039 | 0.226 |
| pca | cap_weighted | 1.085 ± 0.037 | 0.40 | 1.187 | 0.180 | 1.002 | 0.268 |
| pca | random_long | 1.085 ± 0.037 | 0.48 | 1.165 | 0.177 | 0.999 | 0.259 |
| pca | min_variance | 1.880 ± 0.037 | 1.00 | 1.672 | 1.461 | 0.601 | 0.433 |
| pca | active_random | 1.052 ± 0.037 | 0.49 | 0.997 | 0.183 | 1.063 | 0.301 |
| pca | active_tracker | 1.110 ± 0.037 | 0.51 | 1.127 | 0.202 | 1.027 | 0.284 |
| ledoit_wolf | cap_weighted | 1.035 ± 0.037 | 0.37 | 1.163 | 0.173 | 1.052 | 0.280 |
| ledoit_wolf | random_long | 1.073 ± 0.037 | 0.53 | 1.187 | 0.183 | 1.015 | 0.263 |
| ledoit_wolf | min_variance | 2.621 ± 0.037 | 1.00 | 2.572 | 4.149 | 0.436 | 0.579 |
| ledoit_wolf | active_random | 1.064 ± 0.037 | 0.51 | 1.012 | 0.182 | 1.048 | 0.291 |
| ledoit_wolf | active_tracker | 1.189 ± 0.037 | 0.68 | 1.219 | 0.260 | 0.957 | 0.273 |

#### serial: as styled, with factor returns serially correlated (0.15 a day)

500 stocks, 2016 days, 71 holding periods of 21 days, 500 stocks covered on average, 0 stock-days lost to delisting inside a period.

| model | portfolios | bias | rolling out | bias (period) | Q-like | forecast/true | rms error |
|---|---|---|---|---|---|---|---|
| fundamental | cap_weighted | 0.882 ± 0.037 | 0.75 | 1.030 | 0.101 | 1.131 | 0.157 |
| fundamental | random_long | 0.874 ± 0.037 | 0.74 | 1.029 | 0.105 | 1.148 | 0.169 |
| fundamental | min_variance | 0.982 ± 0.037 | 0.05 | 1.164 | 0.065 | 0.997 | 0.053 |
| fundamental | active_random | 0.987 ± 0.037 | 0.06 | 0.990 | 0.049 | 1.010 | 0.023 |
| fundamental | active_tracker | 0.997 ± 0.037 | 0.04 | 1.014 | 0.054 | 0.996 | 0.029 |
| pca | cap_weighted | 0.981 ± 0.037 | 0.07 | 1.171 | 0.059 | 1.008 | 0.031 |
| pca | random_long | 0.984 ± 0.037 | 0.11 | 1.180 | 0.061 | 1.012 | 0.028 |
| pca | min_variance | 1.679 ± 0.037 | 1.00 | 1.893 | 0.835 | 0.576 | 0.426 |
| pca | active_random | 0.991 ± 0.037 | 0.06 | 0.994 | 0.050 | 1.007 | 0.019 |
| pca | active_tracker | 1.015 ± 0.037 | 0.05 | 1.051 | 0.052 | 0.975 | 0.032 |
| ledoit_wolf | cap_weighted | 0.973 ± 0.037 | 0.03 | 1.151 | 0.059 | 1.016 | 0.047 |
| ledoit_wolf | random_long | 0.985 ± 0.037 | 0.00 | 1.167 | 0.059 | 1.011 | 0.043 |
| ledoit_wolf | min_variance | 2.273 ± 0.037 | 1.00 | 2.757 | 2.589 | 0.422 | 0.578 |
| ledoit_wolf | active_random | 1.004 ± 0.037 | 0.03 | 1.005 | 0.051 | 0.995 | 0.033 |
| ledoit_wolf | active_tracker | 1.072 ± 0.037 | 0.40 | 1.092 | 0.066 | 0.924 | 0.083 |

#### churn: as styled, with 30% of stocks listing late, 20% delisting, 1% of prices missing and 20% of stocks without descriptors in their first year

500 stocks, 2016 days, 71 holding periods of 21 days, 391 stocks covered on average, 12072 stock-days lost to delisting inside a period.

| model | portfolios | bias | rolling out | bias (period) | Q-like | forecast/true | rms error |
|---|---|---|---|---|---|---|---|
| fundamental | cap_weighted | 1.003 ± 0.037 | 0.13 | 1.020 | 0.058 | 0.993 | 0.073 |
| fundamental | random_long | 0.998 ± 0.037 | 0.08 | 1.027 | 0.059 | 0.985 | 0.071 |
| fundamental | min_variance | 1.003 ± 0.037 | 0.07 | 0.967 | 0.059 | 0.944 | 0.075 |
| fundamental | active_random | 0.995 ± 0.037 | 0.03 | 1.046 | 0.051 | 1.001 | 0.022 |
| fundamental | active_tracker | 1.004 ± 0.037 | 0.01 | 1.001 | 0.044 | 0.983 | 0.026 |
| pca | cap_weighted | 0.992 ± 0.037 | 0.18 | 0.993 | 0.057 | 1.002 | 0.028 |
| pca | random_long | 0.992 ± 0.037 | 0.20 | 1.007 | 0.060 | 0.989 | 0.028 |
| pca | min_variance | 1.613 ± 0.037 | 1.00 | 1.673 | 0.713 | 0.605 | 0.396 |
| pca | active_random | 0.984 ± 0.037 | 0.04 | 1.036 | 0.050 | 1.011 | 0.024 |
| pca | active_tracker | 1.011 ± 0.037 | 0.04 | 0.984 | 0.049 | 0.977 | 0.028 |
| ledoit_wolf | cap_weighted | 1.008 ± 0.037 | 0.07 | 1.015 | 0.057 | 0.986 | 0.052 |
| ledoit_wolf | random_long | 1.007 ± 0.037 | 0.09 | 1.025 | 0.059 | 0.975 | 0.056 |
| ledoit_wolf | min_variance | 2.208 ± 0.037 | 1.00 | 2.519 | 2.346 | 0.449 | 0.551 |
| ledoit_wolf | active_random | 0.994 ± 0.037 | 0.03 | 1.045 | 0.053 | 1.003 | 0.033 |
| ledoit_wolf | active_tracker | 1.041 ± 0.037 | 0.08 | 1.022 | 0.045 | 0.947 | 0.062 |

#### How many bias statistics are inside their own bound

Each row above has a bias statistic and a 95% bound. By chance about one row in twenty should fall outside. Counted over the families of each case (five rows per model and case):

| case | fundamental: outside | pca: outside | ledoit_wolf: outside |
|---|---|---|---|
| repo_market | 0 of 5 | 1 of 5 (min_variance) | 2 of 5 (min_variance, active_tracker) |
| styled | 3 of 5 (cap_weighted, random_long, min_variance) | 1 of 5 (min_variance) | 2 of 5 (min_variance, active_tracker) |
| regimes | 3 of 5 (random_long, min_variance, active_tracker) | 5 of 5 (cap_weighted, random_long, min_variance, active_random, active_tracker) | 4 of 5 (random_long, min_variance, active_random, active_tracker) |
| serial | 2 of 5 (cap_weighted, random_long) | 1 of 5 (min_variance) | 2 of 5 (min_variance, active_tracker) |
| churn | 0 of 5 | 1 of 5 (min_variance) | 2 of 5 (min_variance, active_tracker) |
| all cases | 8 of 25 | 9 of 25 | 12 of 25 |

#### What each option of the fundamental model is worth

One option off at a time. Forecast over true volatility (1 is exact) and Q-like loss, for the two optimized families and the cap-weighted portfolio.

| case | variant | cap f/t | min-var f/t | tracker f/t | cap Q | min-var Q | tracker Q | cap bias (period) |
|---|---|---|---|---|---|---|---|---|
| repo_market | default | 1.029 | 1.032 | 0.997 | 0.072 | 0.051 | 0.048 | 1.093 |
| repo_market | no leverage scaling | 1.025 | 1.019 | 0.954 | 0.073 | 0.051 | 0.055 | 1.097 |
| repo_market | no noise subtraction | 1.047 | 1.359 | 1.023 | 0.072 | 0.195 | 0.047 | 1.074 |
| repo_market | neither noise step | 1.043 | 1.357 | 0.976 | 0.072 | 0.193 | 0.050 | 1.078 |
| repo_market | no regime adjustment | 1.025 | 1.032 | 0.999 | 0.072 | 0.052 | 0.048 | 1.099 |
| repo_market | no specific shrinkage | 1.030 | 1.027 | 0.997 | 0.072 | 0.051 | 0.050 | 1.092 |
| repo_market | no Newey-West | 1.044 | 1.068 | 0.997 | 0.066 | 0.051 | 0.048 | 1.079 |
| styled | default | 0.981 | 0.896 | 0.999 | 0.056 | 0.065 | 0.048 | 0.963 |
| styled | no leverage scaling | 0.979 | 0.894 | 0.963 | 0.056 | 0.065 | 0.050 | 0.965 |
| styled | no noise subtraction | 0.992 | 0.945 | 1.023 | 0.054 | 0.053 | 0.051 | 0.952 |
| styled | neither noise step | 0.991 | 0.944 | 0.985 | 0.054 | 0.053 | 0.050 | 0.953 |
| styled | no regime adjustment | 0.974 | 0.891 | 1.003 | 0.055 | 0.065 | 0.048 | 0.970 |
| styled | no specific shrinkage | 0.981 | 0.895 | 0.997 | 0.056 | 0.065 | 0.048 | 0.963 |
| styled | no Newey-West | 1.029 | 0.970 | 1.003 | 0.047 | 0.046 | 0.049 | 0.923 |
| regimes | default | 1.057 | 0.988 | 1.039 | 0.166 | 0.197 | 0.147 | 1.116 |
| regimes | no leverage scaling | 1.053 | 0.984 | 0.988 | 0.167 | 0.198 | 0.164 | 1.120 |
| regimes | no noise subtraction | 1.072 | 1.072 | 1.066 | 0.166 | 0.176 | 0.143 | 1.101 |
| regimes | neither noise step | 1.069 | 1.070 | 1.014 | 0.166 | 0.176 | 0.154 | 1.104 |
| regimes | no regime adjustment | 1.050 | 0.985 | 1.045 | 0.162 | 0.205 | 0.163 | 1.130 |
| regimes | no specific shrinkage | 1.057 | 0.988 | 1.039 | 0.166 | 0.198 | 0.147 | 1.116 |
| regimes | no Newey-West | 1.037 | 1.012 | 1.043 | 0.164 | 0.184 | 0.147 | 1.140 |
| serial | default | 1.131 | 0.997 | 0.996 | 0.101 | 0.065 | 0.054 | 1.030 |
| serial | no leverage scaling | 1.127 | 0.993 | 0.944 | 0.099 | 0.064 | 0.061 | 1.034 |
| serial | no noise subtraction | 1.145 | 1.082 | 1.018 | 0.106 | 0.081 | 0.055 | 1.017 |
| serial | neither noise step | 1.141 | 1.080 | 0.964 | 0.105 | 0.080 | 0.057 | 1.021 |
| serial | no regime adjustment | 1.123 | 0.991 | 1.001 | 0.098 | 0.066 | 0.053 | 1.041 |
| serial | no specific shrinkage | 1.131 | 0.995 | 0.995 | 0.101 | 0.065 | 0.054 | 1.030 |
| serial | no Newey-West | 1.012 | 0.966 | 0.989 | 0.059 | 0.057 | 0.053 | 1.159 |

#### Factor returns and volatilities recovered

Correlation of estimated with true daily factor returns, their error as a share of the true factor's daily volatility, and forecast over true factor volatility. Beta is estimated from returns, so its exposures carry error; the others are observed.

| case | factor | correlation | error / vol | vol forecast/true |
|---|---|---|---|---|
| styled | market | 0.988 | 0.156 | n/a |
| styled | size | 0.821 | 0.689 | 0.987 |
| styled | beta | 0.962 | 0.275 | n/a |
| styled | value | 0.876 | 0.549 | 1.023 |
| styled | quality | 0.740 | 0.862 | 0.989 |
| styled | sectors (mean) | 0.825 | 0.685 | n/a |
| regimes | market | 0.983 | 0.190 | n/a |
| regimes | size | 0.814 | 0.742 | 1.141 |
| regimes | beta | 0.945 | 0.334 | n/a |
| regimes | value | 0.862 | 0.604 | 1.074 |
| regimes | quality | 0.740 | 0.891 | 1.091 |
| regimes | sectors (mean) | 0.814 | 0.714 | n/a |
| serial | market | 0.982 | 0.194 | n/a |
| serial | size | 0.799 | 0.747 | 1.109 |
| serial | beta | 0.949 | 0.318 | n/a |
| serial | value | 0.847 | 0.631 | 1.106 |
| serial | quality | 0.734 | 0.947 | 1.165 |
| serial | sectors (mean) | 0.799 | 0.753 | n/a |
| churn | market | 0.980 | 0.206 | n/a |
| churn | size | 0.788 | 0.789 | 0.961 |
| churn | beta | 0.945 | 0.327 | n/a |
| churn | value | 0.816 | 0.686 | 0.987 |
| churn | quality | 0.715 | 1.000 | 1.011 |
| churn | sectors (mean) | 0.780 | 0.803 | n/a |

#### As the numbers of stocks and days vary

Styled market. Mean forecast over true volatility on forecast days in the last third of each history.

| stocks | days | model | cap_weighted | random_long | min_variance | active_random | active_tracker |
|---|---|---|---|---|---|---|---|
| 100 | 756 | fundamental | 0.979 | 0.971 | 0.939 | 1.018 | 0.974 |
| 100 | 756 | pca | 0.992 | 0.999 | 0.707 | 1.013 | 0.943 |
| 100 | 756 | ledoit_wolf | 0.987 | 0.995 | 0.759 | 1.006 | 0.962 |
| 100 | 1512 | fundamental | 0.942 | 0.947 | 0.934 | 1.022 | 0.998 |
| 100 | 1512 | pca | 0.994 | 0.999 | 0.827 | 1.009 | 0.946 |
| 100 | 1512 | ledoit_wolf | 0.954 | 0.992 | 0.780 | 0.993 | 0.956 |
| 100 | 2520 | fundamental | 0.982 | 0.986 | 0.950 | 1.032 | 0.954 |
| 100 | 2520 | pca | 1.018 | 1.019 | 0.822 | 0.998 | 0.969 |
| 100 | 2520 | ledoit_wolf | 1.007 | 1.007 | 0.795 | 0.997 | 0.943 |
| 500 | 756 | fundamental | 0.956 | 0.970 | 0.867 | 1.009 | 0.999 |
| 500 | 756 | pca | 0.946 | 0.962 | 0.497 | 1.029 | 0.962 |
| 500 | 756 | ledoit_wolf | 0.943 | 0.972 | 0.480 | 1.014 | 0.958 |
| 500 | 1512 | fundamental | 1.027 | 1.037 | 0.994 | 1.001 | 0.999 |
| 500 | 1512 | pca | 0.990 | 1.000 | 0.615 | 1.010 | 0.971 |
| 500 | 1512 | ledoit_wolf | 1.025 | 1.024 | 0.401 | 0.998 | 0.919 |
| 500 | 2520 | fundamental | 1.029 | 1.014 | 1.029 | 1.000 | 0.990 |
| 500 | 2520 | pca | 0.997 | 0.998 | 0.638 | 1.003 | 0.974 |
| 500 | 2520 | ledoit_wolf | 1.023 | 1.003 | 0.414 | 0.993 | 0.915 |
| 1500 | 756 | fundamental | 0.994 | 0.991 | 0.950 | 0.995 | 1.010 |
| 1500 | 756 | pca | 0.979 | 0.984 | 0.354 | 1.013 | 0.969 |
| 1500 | 756 | ledoit_wolf | 0.998 | 0.992 | 0.262 | 0.996 | 0.946 |
| 1500 | 1512 | fundamental | 1.024 | 1.046 | 0.962 | 0.996 | 1.000 |
| 1500 | 1512 | pca | 1.016 | 1.012 | 0.414 | 1.008 | 0.982 |
| 1500 | 1512 | ledoit_wolf | 1.031 | 1.033 | 0.275 | 0.998 | 0.950 |
| 1500 | 2520 | fundamental | 1.021 | 1.025 | 0.968 | 0.994 | 1.000 |
| 1500 | 2520 | pca | 0.982 | 0.991 | 0.401 | 1.010 | 0.963 |
| 1500 | 2520 | ledoit_wolf | 0.987 | 0.992 | 0.270 | 0.998 | 0.928 |

#### Real panel: a pipeline check, not a result

The stored price tables hold 190 common stocks over 4519 trading days from 2009-01-02. That is far too few for a model with 24 factors, so nothing here is a finding about accuracy, and the part of the M4 gate that asks for real-data accuracy is not met. What this shows: the commands run end to end on the real tables, everything written passes its contract, bad inputs are screened and counted, and the forecast history is plausible on every day.

| check | result |
|---|---|
| full fit, tables and state written | 10.8 s |
| forecast volatility of the cap-weighted covered portfolio, every stored day | 4252 days: minimum 0.075, median 0.154, maximum 0.502 on 2020-04-06; largest one-day change x1.38 on 2018-02-05. The fit fails if any day is outside 0.03 to 1.00 or moves by more than x1.75 in a day |
| returns before the screen | 138 beyond 50% in either direction, 29 above +100%, largest +119850% |
| returns held out (no corporate action explains them, or flagged by the data layer) and clipped | 87 held, 2,283 clipped, of 746,743; 26 of the held were flagged by the data layer; largest return kept +100% (before clipping) |
| covered stock-days on forecast days, and how many have a forecast | 705,706 priced, 705,706 with a forecast |
| of those, covered by a fallback rule | 77,796 (11.0%): 51,137 with no market cap, 26,659 on a share count carried past its normal age |
| share-count filings | 10,255 read; 16 unit errors corrected, 28 waited for confirmation (23 confirmed by the next filing), 4 replaced an unconfirmed first count, 10 filed between a split and its period end |
| stock-days on an older count while a new level waited | 1,835 |
| stock-days with a cap more than 1.8, 5 and 100 times from the stock's own median level | 22,922, 2,714 and 99 of 666,056 |
| one-day update path (five days added to a fit cut short) | 0.3 s including building its panel; 252 earlier days compared with the state; worst relative difference from the full fit 3.6e-12 |
| update refused: five securities appear with full history | StateMismatch: new history: 5 securities the state has no data for have data on or before 2026-12-11 (first: security 180000 from 2025-12-11): refit |
| update refused: returns of one past day revised | StateMismatch: history revised: 158 returns on or before 2026-12-11 differ from the ones the state was fitted on (first: security 180000 on 2026-11-12): refit |
| update refused: panel starts after the state's last day | StateMismatch: calendar gap: the panel does not contain the state's last day 2026-12-11, so trading days between it and the panel's first day cannot be ruled out: refit |
| panel rebuilt from only what existed on 2014-12-26, 2020-12-18, 2026-12-11 | 0 cells differ from the full panel up to that day |
| days with a stored forecast | 4252 |
| last forecast | 2026-12-18: 160 stocks, 18 of them by a fallback rule |
| rows validated, `fundamental` | exposure 9,705,727, factor_return 105,048, factor_cov 2,449,152, specific_risk 705,706 |
| rows validated, `pca` | exposure 693,820, factor_return 0, factor_cov 20,825, specific_risk 138,764 |
| rows validated, `ledoit_wolf` | exposure 23,117,765, factor_return 0, factor_cov 23,101,670, specific_risk 138,764 |
| `pca` stored on last trading day of each week | 833 days, 0 skipped, 789 variances floored, 144 short-history fallbacks |
| `ledoit_wolf` stored on last trading day of each week | 833 days, 0 skipped, 46 variances floored, 887 short-history fallbacks |
| days not estimated (too few stocks) | 142 |
| forecast days whose long-run factor covariance needed repair before any noise was taken out | 169 of 4252 |

Through time: the forecast volatility of the cap-weighted covered portfolio (annualized), stock-days covered, the share covered by a fallback rule, the average number of stocks with weight in the day's regression, and returns held out and clipped.

| year | days | vol min | vol median | vol max | covered stock-days | no cap | carried count | regression names | held | clipped |
|---|---|---|---|---|---|---|---|---|---|---|
| 2009 | 252 | n/a | n/a | n/a | 38,911 | 74.6% | 0.0% | 38 | 2 | 73 |
| 2010 | 252 | 0.121 | 0.161 | 0.200 | 39,190 | 24.1% | 0.0% | 117 | 0 | 44 |
| 2011 | 252 | 0.119 | 0.136 | 0.271 | 39,510 | 9.0% | 0.9% | 141 | 1 | 54 |
| 2012 | 250 | 0.132 | 0.172 | 0.244 | 40,093 | 8.6% | 2.5% | 143 | 3 | 113 |
| 2013 | 252 | 0.103 | 0.118 | 0.139 | 41,188 | 8.2% | 4.0% | 146 | 2 | 109 |
| 2014 | 252 | 0.088 | 0.109 | 0.143 | 42,077 | 7.4% | 4.2% | 151 | 5 | 86 |
| 2015 | 252 | 0.103 | 0.143 | 0.202 | 42,443 | 6.8% | 3.9% | 153 | 5 | 129 |
| 2016 | 252 | 0.107 | 0.144 | 0.216 | 42,989 | 7.2% | 3.6% | 155 | 4 | 146 |
| 2017 | 251 | 0.075 | 0.082 | 0.120 | 42,647 | 7.0% | 4.5% | 153 | 4 | 133 |
| 2018 | 251 | 0.075 | 0.139 | 0.218 | 42,874 | 6.2% | 4.1% | 153 | 1 | 117 |
| 2019 | 252 | 0.115 | 0.152 | 0.224 | 43,358 | 5.3% | 4.1% | 154 | 3 | 190 |
| 2020 | 253 | 0.110 | 0.275 | 0.502 | 43,220 | 5.5% | 4.4% | 150 | 9 | 170 |
| 2021 | 252 | 0.119 | 0.145 | 0.224 | 43,106 | 5.7% | 4.7% | 152 | 10 | 151 |
| 2022 | 251 | 0.145 | 0.234 | 0.270 | 42,806 | 5.0% | 4.6% | 151 | 8 | 204 |
| 2023 | 250 | 0.144 | 0.173 | 0.235 | 41,952 | 4.8% | 4.2% | 149 | 17 | 270 |
| 2024 | 252 | 0.131 | 0.146 | 0.181 | 41,325 | 4.9% | 4.4% | 147 | 12 | 189 |
| 2025 | 250 | 0.156 | 0.189 | 0.297 | 40,381 | 5.0% | 4.4% | 146 | 1 | 65 |
| 2026 | 243 | 0.147 | 0.182 | 0.202 | 38,872 | 5.4% | 5.1% | 144 | 0 | 40 |

Stocks with a cap more than five times from their own median level on some day (each is discussed under "Share counts"):

| sid | stock-days | from | to | largest factor |
|---|---|---|---|---|
| 527200 | 74 | 2011-01-20 | 2011-05-05 | 5.7 |
| 3123500 | 123 | 2013-09-23 | 2014-03-19 | 6.2 |
| 81033200 | 160 | 2026-05-04 | 2026-12-18 | 19.4 |
| 89512600 | 1416 | 2021-05-03 | 2026-12-18 | 42.8 |
| 106798300 | 75 | 2009-11-09 | 2010-02-26 | 56.1 |
| 128226600 | 325 | 2016-02-26 | 2017-08-02 | 5.5 |
| 156789200 | 256 | 2022-11-08 | 2023-11-14 | 6.4 |
| 161892100 | 69 | 2014-12-30 | 2015-04-09 | 7,652,006.2 |
| 166670000 | 186 | 2017-11-06 | 2018-08-02 | 5.2 |
| 170792500 | 30 | 2018-10-01 | 2018-11-09 | 18,419.0 |

Coverage by year: stocks with a market cap, and the share of their stock-days on which each raw descriptor is missing (then filled as described under "Standardizing and missing values").

| year | stocks | book_to_price | earnings_yield | leverage | growth | profitability | dividend_yield | liquidity |
|---|---|---|---|---|---|---|---|---|
| 2009 | 106 | 0.00 | 0.93 | 0.00 | 1.00 | 0.93 | 0.99 | 0.43 |
| 2010 | 140 | 0.00 | 0.25 | 0.00 | 0.98 | 0.24 | 0.00 | 0.05 |
| 2011 | 145 | 0.00 | 0.06 | 0.00 | 0.43 | 0.06 | 0.00 | 0.01 |
| 2012 | 149 | 0.00 | 0.01 | 0.00 | 0.15 | 0.01 | 0.01 | 0.00 |
| 2013 | 154 | 0.00 | 0.02 | 0.00 | 0.10 | 0.02 | 0.01 | 0.01 |
| 2014 | 156 | 0.00 | 0.01 | 0.00 | 0.10 | 0.01 | 0.01 | 0.00 |
| 2015 | 160 | 0.00 | 0.02 | 0.00 | 0.10 | 0.02 | 0.01 | 0.00 |
| 2016 | 159 | 0.00 | 0.01 | 0.00 | 0.09 | 0.01 | 0.01 | 0.00 |
| 2017 | 160 | 0.01 | 0.01 | 0.01 | 0.08 | 0.01 | 0.00 | 0.00 |
| 2018 | 164 | 0.00 | 0.01 | 0.00 | 0.09 | 0.01 | 0.01 | 0.01 |
| 2019 | 164 | 0.00 | 0.01 | 0.00 | 0.10 | 0.01 | 0.01 | 0.00 |
| 2020 | 164 | 0.01 | 0.01 | 0.01 | 0.06 | 0.01 | 0.00 | 0.00 |
| 2021 | 165 | 0.01 | 0.01 | 0.01 | 0.06 | 0.01 | 0.01 | 0.00 |
| 2022 | 164 | 0.01 | 0.02 | 0.01 | 0.08 | 0.02 | 0.01 | 0.00 |
| 2023 | 161 | 0.00 | 0.01 | 0.00 | 0.07 | 0.01 | 0.00 | 0.00 |
| 2024 | 157 | 0.00 | 0.00 | 0.00 | 0.06 | 0.00 | 0.00 | 0.00 |
| 2025 | 154 | 0.00 | 0.00 | 0.00 | 0.05 | 0.00 | 0.00 | 0.00 |
| 2026 | 154 | 0.01 | 0.01 | 0.01 | 0.05 | 0.01 | 0.01 | 0.01 |
<!-- validation:end -->

### Reading the tables

Written by hand after the run of 2026-12-19; the tables above are the
record. Each statement says which numbers it rests on.

- **The M4 gate is not passed.** It asks for accuracy on real stocks. The
  real panel has 190 stocks, and no bias statistic or tracking-error
  comparison on it would mean anything, so none is reported. What follows
  is the synthetic half only.
- **Forecast volatility against the truth, fundamental model.** Across the
  five cases and five families the mean forecast is between 10% under and 6%
  over the true one-day volatility, except with serially correlated factor
  returns, where diversified portfolios are 13 to 15% over by design (see
  "Volatility regime adjustment"). Its own minimum-variance portfolio is 10%
  under in the styled case and 13% under at 500 stocks with 756 days (size
  table, 0.867).
- **Bias statistics do not all fall inside their bounds.** For the
  fundamental model 8 of 25 are outside (the count table above), against 9
  of 25 for PCA and 12 of 25 for Ledoit-Wolf. In the styled case the two
  baselines are inside their bounds for the cap-weighted and random
  long-only portfolios and the fundamental model is not (1.048 and 1.074
  against a bound of 0.037): on plain diversified portfolios in that case
  the baselines are the better forecasters. The fundamental model is inside
  on all five families in the repo-market and churn cases.
- **Diversified and random portfolios do not separate the models.** All
  three are within about 6% of the truth for cap-weighted, random long-only
  and random long-short portfolios outside the serial case. Bias statistics
  on such portfolios would pass a model that fails an optimizer.
- **Optimized portfolios do.** Each model's own minimum-variance portfolio,
  forecast over true volatility across the five cases: fundamental 0.90 to
  1.03, PCA 0.58 to 0.78, Ledoit-Wolf 0.41 to 0.59; across the size table:
  fundamental 0.87 to 1.03, PCA 0.35 to 0.83, Ledoit-Wolf 0.26 to 0.80, the
  baselines getting worse as stocks are added for a fixed history. 50-name
  trackers across the cases: fundamental 0.98 to 1.04, PCA 0.97 to 1.03,
  Ledoit-Wolf 0.92 to 0.96.
- **Making the noise subtraction positive semi-definite did not move the
  minimum-variance shortfall.** Styled case 0.903 before and 0.896 now;
  churn 0.956 and 0.944; 500 stocks with 756 days 0.871 and 0.867. The
  shortfall comes with the subtraction itself (0.945 without it in the
  styled case, where the noise it removes was offsetting the optimizer's
  selection of under-estimated directions) and with Newey-West (0.970
  without). It is the error the eigenfactor adjustment targets.
- **Factor volatilities** of the observed styles are within 4% in the styled
  and churn cases, 7 to 14% over when volatility drifts and 11 to 17% over
  with serial correlation (the long-horizon forecast against one-day truth).
- **Drifting volatility is the largest error for every model**: root mean
  square error of forecast volatility of 21 to 23% for the fundamental
  model, 26 to 43% for PCA and 26 to 58% for Ledoit-Wolf, against 1 to 17%
  for the fundamental model elsewhere.
- **Caveat that matters.** These markets are linear factor markets with
  observed exposures, the fundamental model's own form. The margin over the
  baselines is an upper bound on what to expect from real stocks.
- **The unit test on the quick run is a regression pin, not the gate**
  (`tests/test_risk_validation.py`). It holds on its two fixed seeds; an
  independent review found its bounds hold on 5 of 12 other seeds at that
  small size.

**Real panel, before and after the guards** (190 stocks; a pipeline check).

| | before | now |
|---|---|---|
| forecast volatility of the cap-weighted portfolio | 255% a month after one bad print; median 16% | 7.5% to 50.2% over 4,252 days, median 15.4%; largest one-day change x1.38 |
| largest return used | +119,850% | +100%, then clipped; 87 held out, 2,283 clipped of 746,743 |
| stock-days with a cap more than 5 and 100 times from the stock's own median | 3,130 and 421 | 2,714 and 99 |
| priced stock-days on forecast days without a forecast | about 10% | 0 of 705,706; 11.0% by a fallback rule |
| long-run covariance repaired | 4,374 of 4,519 days | 169 of 4,252 forecast days |
| update after history changed | silently different from a full fit | refused with the cause, three reproductions in the table |

What is left above five times, by stock (table above): three are real
changes of capital used one filing late or real new levels (527200 in 2011,
3123500 in 2013, 89512600 after 2021, whose new count is correct and whose
median is the old level); 81033200 is a real merger; 161892100 and 170792500
are first counts filed before the listing (a few thousand shares) that
stand until the second filing, 69 and 30 days; 106798300 has the count of
one share class against the price of another; 128226600, 156789200 and
166670000 are between 5 and 6.4 times and were not traced further. The
metric itself counts a stock that truly grew or shrank fivefold, so it will
not reach zero.

## Limits

- **No real-market evidence yet**, and the M4 gate is open for that reason.
  The stored prices cover 190 common stocks while the backfill runs. Every
  accuracy number above is from synthetic markets whose structure the
  fundamental model shares (linear factors, observed exposures). That favours
  it over the baselines; real markets will be less kind. The same command
  reruns unchanged when the backfill is complete.
- **Look-ahead in sector and universe membership**, as stated under
  "Timing".
- **Real extreme moves are held out with the bad prints** when no corporate
  action is on the day, and true changes of share count are used one filing
  late. Both are listed in `data/risk/reports/` for the data stream.
- **Wrong caps the model cannot see**: share-class mismatches and all-class
  totals in the share facts. Ten securities on the real panel never have a
  share count and are covered by the fallback only
  (`docs/agent/risk.md`).
- **Daily data, and a horizon between a day and a month.** Forecasts are
  annualized daily variances (times 252) with Newey-West at 2 lags; with
  trending returns they sit above one-day risk and near 21-day risk.
- **Specific returns are assumed uncorrelated.** Two share classes of one
  company, or two stocks that are about to merge, are not linked.
- **Optimized portfolios are mis-forecast**, the fundamental model's least:
  its own minimum-variance portfolio by up to 13% under (0.867 at 500 stocks
  with 756 days; 10% in the five cases), 50-name trackers by up to 5%. The
  optimizer stream should read the `min_variance` and `active_tracker` rows
  as the size of the error it will see, and should not be run on the two
  baselines without expecting risk understated by a quarter to three
  quarters.
- **Fundamental styles are single descriptors**, with no blending of several
  into one factor and no industry-relative versions.
- **Companies reporting in another currency** have no fundamental styles and
  are filled by the missing rule.
- **Half-lives, winsorizing widths, the return screen and the estimation
  universe** are set from common practice or from the small panel, not
  estimated: all "to verify".
- **`update` cannot see** a revision older than its trailing year or a
  changed fundamental that leaves caps alone; refit periodically.
- **Memory** is measured in `docs/agent/risk.md`.

## Sources

All public. Page-level details that could not be re-read while writing are
marked "to verify".

- Fama, E. and MacBeth, J. (1973). Risk, return, and equilibrium: empirical
  tests. *Journal of Political Economy* 81. Cross-sectional regression per
  period.
- Heston, S. and Rouwenhorst, K. G. (1994). Does industrial structure explain
  the benefits of international diversification? *Journal of Financial
  Economics* 36. The sum-to-zero constraint on group factors.
- Menchero, J., Orr, D. J. and Wang, J. (2011). The Barra US Equity Model
  (USE4), Methodology Notes. MSCI. Model outline: square-root-of-cap
  weights, cap-weighted standardization, separate volatility and correlation
  half-lives, structural specific risk and its blending, Bayesian shrinkage
  by size decile, volatility regime adjustment, bias statistics. Parameter
  values there are "to verify"; the ones here were set independently.
- Menchero, J., Wang, J. and Orr, D. J. (2012). Improving risk forecasts for
  optimized portfolios. *Financial Analysts Journal* 68(3). Eigenfactor
  adjustment (left out here).
- Newey, W. and West, K. (1987). A simple, positive semi-definite,
  heteroskedasticity and autocorrelation consistent covariance matrix.
  *Econometrica* 55.
- White, H. (1980). A heteroskedasticity-consistent covariance matrix
  estimator. *Econometrica* 48; MacKinnon, J. and White, H. (1985), *Journal
  of Econometrics* 29, for the leverage-scaled form used in the noise
  subtraction.
- Rousseeuw, P. and Croux, C. (1993). Alternatives to the median absolute
  deviation. *Journal of the American Statistical Association* 88. The 1.4826
  scaling of the median absolute deviation used in the return screen and the
  winsorizing.
- Ledoit, O. and Wolf, M. (2004). Honey, I shrunk the sample covariance
  matrix. *Journal of Portfolio Management* 30(4). Constant-correlation
  target and optimal intensity.
- Connor, G. and Korajczyk, R. (1986). Performance measurement with the
  arbitrage pricing theory. *Journal of Financial Economics* 15. Asymptotic
  principal components.
- Jegadeesh, N. and Titman, S. (1993). Returns to buying winners and selling
  losers. *Journal of Finance* 48. Momentum horizon.
- Patton, A. (2011). Volatility forecast comparison using imperfect
  volatility proxies. *Journal of Econometrics* 160. The Q-like loss.
- Shepard, P. (2009). Second order risk. Working paper, "to verify". Why
  optimized portfolios are under-forecast by estimated covariances.
