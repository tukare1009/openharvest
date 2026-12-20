# Data contracts

Generated from `src/openharvest/schemas.py`. Do not edit by hand; run
`uv run python -m openharvest.schemas > docs/contracts.md`.

Every table that crosses a module boundary is listed here and checked in
code when it is written and when it is read.

## Conventions

- `sid` is the security id assigned by the security master. Tickers and
  names are attributes with date ranges, never keys.
- Dates are calendar dates in New York. Timestamps are UTC.
- Prices are raw (unadjusted) US dollars per share. Adjusted series are
  derived from prices and corporate actions, never stored as truth.
- Returns are simple returns. Weights are fractions that sum to one.
- Variances are annualized with 252 trading days.
- A row dated `t` holds only what was public by the close of `t`.
- A corporate action takes effect on its ex-date before that day's trades.
- Rows are sorted by the key unless a sort order is given. Key and sort
  columns are never null.
- Numbers are finite. Bounds and the extra checks listed under a table are
  enforced with the types.
- Names (`model`, `factor`, `source`, `concept`) are strings here and
  dictionary-encoded on disk. Hot paths use arrays, not these long tables.
- The ledger identifies a security by the string form of its `sid`.

## security

One row per security. A company with two share classes has two rows.

Key: `sid`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `sid` | int32 | no | Security id. Never reused. At least 0. |
| `cik` | int64 | no | SEC company id of the issuer. At least 0. |
| `share_class` | string | yes | Share class label; null when there is one. |
| `name` | string | no | Issuer name as last reported. |
| `security_type` | string | no | Kind of security. One of: `common`, `adr`, `etf`, `preferred`, `unit`, `warrant`, `other`. |
| `sic` | int32 | yes | SEC industry code. At least 0. |
| `exchange` | string | yes | Last primary listing exchange. |
| `listed` | date | yes | First trading day known. |
| `delisted` | date | yes | Last trading day; null while listed. |
| `delist_reason` | string | yes | Why it stopped trading. One of: `acquired`, `bankrupt`, `liquidated`, `voluntary`, `other`. |

Also checked:

- delisted is not before listed.
- delist_reason is given only with a delisting date.

## ticker_history

Which security a ticker meant on each date.

Key: `ticker`, `start`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `ticker` | string | no | Ticker symbol, upper case. |
| `start` | date | no | First day the ticker meant this security. |
| `end` | date | yes | Last day, inclusive; null while current. |
| `sid` | int32 | no | Security id. At least 0. |
| `link` | string | no | How the row is known. snapshot: the ticker was seen on the SEC's map on those days. confirmed: a price vendor's symbol history whose owner is checked; the label is the vendor's last symbol for the security and may not be the ticker used on the day. provisional: ticker evidence and dates fit, the owner's name not yet compared. One of: `snapshot`, `confirmed`, `provisional`. |

Also checked:

- end is not before start.
- ticker is upper case.
- a ticker never means two securities on one day.

## price_daily

Raw daily prices. One row per security, day and source.

Key: `sid`, `date`, `source`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `sid` | int32 | no | Security id. At least 0. |
| `date` | date | no | Trading day. |
| `source` | string | no | Where the row came from. A source ending in `suspect_price` marks a close the data layer could not stand behind (a print far from its neighbours that no action explains): a reader must not form a return from it or trade at it. |
| `open` | float64 | yes | USD per share, unadjusted. Above 0. |
| `high` | float64 | yes | USD per share, unadjusted. Above 0. |
| `low` | float64 | yes | USD per share, unadjusted. Above 0. |
| `close` | float64 | no | USD per share, unadjusted. Above 0. |
| `volume` | float64 | yes | Shares traded. At least 0. |

Also checked:

- high is not below low.
- close is not above high.
- close is not below low.

## corporate_action

Splits, distributions, mergers, spin-offs, ticker changes and delistings.

Key: `action_id`.
Sorted by: `sid`, `ex_date`, `action_id`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `action_id` | int64 | no | Id of the action. At least 0. |
| `sid` | int32 | no | Security the action applies to. At least 0. |
| `ex_date` | date | no | First day the price reflects the action. |
| `pay_date` | date | yes | Day cash or shares arrive, when known. |
| `kind` | string | no | Type of action. One of: `split`, `cash_dividend`, `stock_dividend`, `return_of_capital`, `merger_cash`, `merger_stock`, `spin_off`, `ticker_change`, `delisting`, `worthless`. |
| `ratio` | float64 | yes | Shares held after the action per share held before, for a split or stock dividend (2.0 for two-for-one, 1.05 for a 5% stock dividend); shares of `other_sid` received per share held, for a stock merger or spin-off. Above 0. |
| `cash` | float64 | yes | USD per old share, where it applies. At least 0. |
| `other_sid` | int32 | yes | Security received, for mergers and spin-offs. At least 0. |
| `basis_fraction` | float64 | yes | Share of the old basis that moves to `other_sid` in a spin-off. At least 0. |
| `other_price` | float64 | yes | USD value of one share of `other_sid` on the ex-date, for a merger paid partly in cash or with cash in lieu; taken from prices when null. Above 0. |
| `source` | string | no | Where the row came from. A source ending in `suspect_distribution` marks a cash amount that is not known to be an ordinary dividend and must not be paid as one. Rows taken from filings name the form (`sec:8-K`); their evidence is in `action_provenance`. A `split` row whose source ends in `adjustment_factor` is the vendor's price-adjustment factor for a spin-off or distribution in kind: applying it as a split carries a holder's value through, but no share was issued and share counts are not restated for it. |

Also checked:

- basis_fraction is at most one.
- pay_date is not before ex_date minus 60 days.
- a split or stock dividend has a ratio.
- a cash distribution, cash merger or delisting has a cash amount.
- a stock merger or spin-off names the security received and a ratio.

## fundamental_pit

Reported facts, each dated by when it became public. A restatement is a later row, never an overwrite. The period is the fact's own: a quarterly report gives a three-month and a year-to-date value as two rows.

Key: `sid`, `concept`, `period_start`, `period_end`, `accepted`, `accession`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `sid` | int32 | no | Security id. At least 0. |
| `concept` | string | no | Reporting concept, e.g. Revenues. |
| `period_start` | date | no | First day of the period; equal to period_end for a balance. |
| `period_end` | date | no | Last day of the period the value describes. |
| `accepted` | timestamp (UTC) | no | When the SEC accepted the filing. |
| `accession` | string | no | Filing the value came from. |
| `available` | date | no | First trading day on which the value was public before the close: the acceptance day in New York, or the next trading day if accepted after 16:00. |
| `value` | float64 | no | Reported value. |
| `unit` | string | no | Unit as reported, e.g. USD, shares. |
| `form` | string | no | Form type of the filing, e.g. 10-K, 10-Q. |
| `accepted_estimated` | bool | no | True when the acceptance time was missing and the end of the filing day was used instead. |

Also checked:

- period_start is not after period_end.
- a value is not public before its period ends.
- available is not before the acceptance day.

## share_count

Shares outstanding per security and share class, as filed, each with the flag the plausibility rules gave it. The flag of an earlier row can be settled by a later filing; `flag` is what was known when the row became public and `final_flag` what it became on `final_from`, so a reader as of any day gets the flag of that day. Company-level rows (`all`) and class rows are both kept; which stands on a day is decided by the reader. Read through `data.shares.counts_on`, `as_of` or `shares_outstanding`, never row by row.

Key: `sid`, `class_id`, `available`, `accepted`, `accession`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `sid` | int32 | no | Security the count belongs to, or is valued with. At least 0. |
| `class_id` | string | no | Share class: `all` for a company-level count, `plain` for plain common stock of an issuer with several classes, else the class label (`A`, `B`). |
| `listed` | bool | no | True when the class is this security. False for a class with no security of its own, carried on the issuer's first listed security and valued at its price, one for one. |
| `role` | string | no | `economic` for shares with a claim on the company; `no_economic_interest` for a class that carries votes only (left out of company value); `ads_ordinary` for ordinary shares of a security quoted as depositary shares (not a market value at the quoted price). One of: `economic`, `no_economic_interest`, `ads_ordinary`. |
| `period_end` | date | no | Day the count describes. |
| `accepted` | timestamp (UTC) | no | When the SEC accepted the filing. |
| `accession` | string | no | Filing the count came from. |
| `available` | date | no | First trading day the count was public before the close. |
| `value` | float64 | no | Count as filed. Above 0. |
| `shares` | float64 | no | Count after any unit correction, on the share basis of `basis_date`. Above 0. |
| `basis_date` | date | no | Splits with an ex-date after this day are not in `shares`; a reader restates for them. |
| `source` | string | no | `companyfacts`, `fsds` or `cover`. |
| `flag` | string | no | Decision when the row became public. One of: `accepted`, `unit_corrected`, `held`, `rejected`. |
| `factor` | float64 | yes | `shares` over `value`, for a unit correction. Above 0. |
| `final_flag` | string | yes | Decision after a later filing settled the row; null if none has. One of: `accepted`, `unit_corrected`, `held`, `rejected`. |
| `final_from` | date | yes | First day `final_flag` applies. |
| `reason` | string | no | The rule that decided `flag`. |

Also checked:

- a count is not public before its period ends.
- basis_date is not after available.
- final_flag and final_from are set together.
- a row is not settled before it is public.
- a unit correction, and only one, has a factor.

## action_provenance

Evidence for corporate-action rows that do not come from the price vendor, and for vendor rows a filing was used to resolve.

Key: `action_id`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `action_id` | int64 | no | Id of the `corporate_action` row. At least 0. |
| `form` | string | yes | Form type of the filing relied on, e.g. 8-K. |
| `accession` | string | yes | Accession number of that filing. |
| `url` | string | yes | Where the evidence can be read. |
| `note` | string | no | What the evidence says, in a sentence. |
| `verified` | bool | no | False while the row is still to verify against the filing. |

## index_membership

Members and weights of a self-built index at each rebuild.

Key: `index`, `effective`, `sid`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `index` | string | no | Index name. |
| `effective` | date | no | First day the membership applies. |
| `sid` | int32 | no | Security id. At least 0. |
| `weight` | float64 | no | Fraction of the index. Above 0. |
| `shares` | float64 | no | Shares outstanding used for the weight. Above 0. |

Also checked:

- weights sum to one at each rebuild.

## exposure

Factor exposures by security and date. This long form is for storage and exchange; computation uses arrays.

Key: `model`, `date`, `sid`, `factor`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `model` | string | no | Risk model name. |
| `date` | date | no | Day whose close the exposure is known at. |
| `sid` | int32 | no | Security id. At least 0. |
| `factor` | string | no | Factor name. |
| `value` | float64 | no | Exposure; style factors are standardized. |

## factor_return

Estimated factor returns.

Key: `model`, `date`, `factor`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `model` | string | no | Risk model name. |
| `date` | date | no | Last day of the return period. |
| `factor` | string | no | Factor name. |
| `horizon_days` | int32 | no | Trading days in the return period. Above 0. |
| `value` | float64 | no | Simple return over the period. |

## factor_cov

Factor covariance forecasts, both triangles stored.

Key: `model`, `date`, `factor_i`, `factor_j`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `model` | string | no | Risk model name. |
| `date` | date | no | Day whose close the forecast was made at. |
| `factor_i` | string | no | Factor name. |
| `factor_j` | string | no | Factor name. |
| `value` | float64 | no | Annualized covariance. |

Also checked:

- a variance is not negative.
- both triangles are present and equal.

## specific_risk

Specific (stock-only) variance forecasts.

Key: `model`, `date`, `sid`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `model` | string | no | Risk model name. |
| `date` | date | no | Day whose close the forecast was made at. |
| `sid` | int32 | no | Security id. At least 0. |
| `variance` | float64 | no | Annualized variance. At least 0. |

## run

One row per pipeline or backtest run: the manifest.

Key: `run_id`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `run_id` | string | no | Id of the run. |
| `kind` | string | no | What ran, e.g. backtest. |
| `started` | timestamp (UTC) | no | Start time. |
| `finished` | timestamp (UTC) | yes | End time; null while running. |
| `status` | string | no | State of the run. One of: `running`, `done`, `failed`. |
| `git_sha` | string | no | Code version. |
| `params` | string | no | Parameters as JSON. |
| `inputs_hash` | string | no | Hash of every input file. |
| `warnings` | int32 | no | Events that did not stop the run but that a reader should know of: for a backtest, every counted data gap and rule applied in place of a missing fact. The run's manifest has each counter. At least 0. |
| `fallbacks` | int32 | no | Times a fallback path was taken: for a backtest, decisions whose trade list did not come from the intended method solving the intended problem (status other than `ok`). At least 0. |

Also checked:

- finished is not before started.
- a run is running exactly while it has no end time.

## trade

Trades a run made. A buy has no lot; a sale names the lot it sold from.

Key: `run_id`, `trade_id`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `run_id` | string | no | Id of the run. |
| `trade_id` | int64 | no | Id of the trade within the run, in booking order. At least 0. |
| `date` | date | no | Trade date. |
| `sid` | int32 | no | Security id. At least 0. |
| `lot_id` | int64 | yes | Lot sold from; null for a buy. At least 0. |
| `shares` | float64 | no | Positive for a buy, negative for a sale. |
| `price` | float64 | no | USD per share. Above 0. |
| `cost` | float64 | no | Trading cost in USD. At least 0. |

Also checked:

- shares are not zero.
- a buy has no lot and a sale has one.

## lot_snapshot

Open tax lots of a run at the close of a day, for reporting. Amounts are rounded to floats; a run is resumed from its own exact checkpoint, not from here.

Key: `run_id`, `date`, `lot_id`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `run_id` | string | no | Id of the run. |
| `date` | date | no | Snapshot day. |
| `lot_id` | int64 | no | Lot id. At least 0. |
| `sid` | int32 | no | Security id. At least 0. |
| `origin` | int64 | no | Id of the purchase the lot came from. At least 0. |
| `shares` | float64 | no | Open shares. Above 0. |
| `basis` | float64 | no | Adjusted basis of the open shares, USD. At least 0. |
| `acquired` | date | no | Purchase date. |
| `holding_start` | date | no | Date the holding period counts from. |
| `wash_adj` | float64 | no | Wash-sale loss included in the basis, USD. At least 0. |
| `is_replacement` | bool | no | The lot has already replaced shares sold at a loss. |
| `wash_eligible` | bool | no | The shares were bought, so they can act as wash-sale replacement shares. |

Also checked:

- acquired is not after the snapshot.
- holding_start is not after acquired.

## realization

Realized sales of a run, one row per lot and sale. A loss can still be disallowed for 30 days after the sale; `final` says whether that window had closed when the row was written.

Key: `run_id`, `realization_id`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `run_id` | string | no | Id of the run. |
| `realization_id` | int64 | no | Id of the sale piece. At least 0. |
| `sid` | int32 | no | Security id. At least 0. |
| `lot_id` | int64 | no | Lot sold from. At least 0. |
| `origin` | int64 | no | Id of the purchase the lot came from. At least 0. |
| `kind` | string | no | What produced the row. One of: `sale`, `merger_cash`, `cash_in_lieu`, `delisting`, `worthless`, `return_of_capital`, `merger_boot`. |
| `sold` | date | no | Sale date. |
| `shares` | float64 | no | Shares sold. For `return_of_capital` and `merger_boot` the shares stay open and this is the number the cash was paid on. Above 0. |
| `proceeds` | float64 | no | USD received, net of fees. At least 0. |
| `basis` | float64 | no | Adjusted basis of the shares sold, USD. At least 0. |
| `acquired` | date | no | Purchase date. |
| `holding_start` | date | no | Date the holding period counts from. |
| `long_term` | bool | no | Held more than one year. Use this flag as stored: a worthless security is judged at its year end, not on `sold`. |
| `wash_shares` | float64 | no | Shares whose loss was disallowed. At least 0. |
| `disallowed` | float64 | no | Loss disallowed as a wash sale, USD. At least 0. |
| `final` | bool | no | The wash-sale window had closed when this row was written. |

Also checked:

- acquired is not after sold.
- wash_shares is at most shares.
- only a loss can be disallowed, and no more than the loss.

## dividend_income

Cash dividends a run received. Whether a dividend is qualified is not decided here.

Key: `run_id`, `income_id`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `run_id` | string | no | Id of the run. |
| `income_id` | int64 | no | Id of the payment within the run. At least 0. |
| `sid` | int32 | no | Security id. At least 0. |
| `date` | date | no | Ex-dividend date. |
| `shares` | float64 | no | Shares the dividend was paid on. Above 0. |
| `amount` | float64 | no | USD received. At least 0. |

## daily

One row per trading day of a backtest, at the close, after that day's trades.

Key: `run_id`, `date`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `run_id` | string | no | Id of the run. |
| `date` | date | no | Trading day. |
| `value` | float64 | no | Account value: stocks at the mark plus cash, USD. |
| `cash` | float64 | no | Cash, USD. Negative when a withdrawal or tax was not covered. |
| `flow` | float64 | no | Scheduled cash paid in (negative: withdrawn) that day, USD. |
| `tax_paid` | float64 | no | Tax settled from the account that day, USD; negative: a saving. |
| `tax_due` | float64 | no | Tax on results realized so far and not yet settled, USD, at the run's rates and convention; negative for a saving. |
| `dividends` | float64 | no | Cash dividends received that day, USD. At least 0. |
| `cost` | float64 | no | Trading cost paid that day, USD. At least 0. |
| `traded` | float64 | no | Value bought plus value sold that day, USD. At least 0. |
| `ret` | float64 | no | Time-weighted return of the account over the day, before tax: flows and tax payments taken out, trading costs left in. Not the headline measure, which is after tax. |
| `index_ret` | float64 | no | Total return of the index over the day. |
| `index_level` | float64 | no | Index total-return level, normalised to 1.0 on the run's first day. At least 0. |
| `decision` | bool | no | The strategy was asked for trades that day. |
| `status` | string | yes | Status of the trade list; null when no decision was taken. One of: `ok`, `relaxed`, `fallback`, `hold`. |
| `forecast_te` | float64 | yes | Annualized forecast tracking error of the holdings after the trades, computed by the engine. At least 0. |
| `predicted_te` | float64 | yes | The strategy's own forecast of the same. At least 0. |
| `predicted_tax` | float64 | yes | Tax the strategy predicted for its trades, USD. |
| `booked_tax` | float64 | yes | Tax on what those trades realized in the ledger, at the same rates, USD. |
| `names` | int32 | no | Securities held at the close. At least 0. |
| `lots` | int32 | yes | Open tax lots when the decision was taken. At least 0. |

Also checked:

- a decision has a status.
- an undecided day trades nothing.
- forecast_te, predicted_te and lots are set exactly on decision days.

## tax_year

One row per calendar year of a backtest: what was realized and the tax on it. Losses are negative; carryforwards are positive amounts of loss. A year's `carry_in` is the year before's `carry_out`.

Key: `run_id`, `year`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `run_id` | string | no | Id of the run. |
| `year` | int32 | no | Calendar year. At least 0. |
| `short_term` | float64 | no | Net recognized short-term result, USD. |
| `long_term` | float64 | no | Net recognized long-term result, USD. |
| `disallowed` | float64 | no | Losses disallowed as wash sales, USD. At least 0. |
| `dividends` | float64 | no | Cash dividends received, USD. At least 0. |
| `carry_in_short` | float64 | no | Short-term loss carried in, USD. Zero under the `unlimited` convention, as is every carry column. At least 0. |
| `carry_in_long` | float64 | no | Long-term loss carried in, USD. At least 0. |
| `tax` | float64 | no | Tax for the year, USD; negative: a saving. |
| `carry_out_short` | float64 | no | Short-term loss carried forward, USD. At least 0. |
| `carry_out_long` | float64 | no | Long-term loss carried forward, USD. At least 0. |
| `carry_left` | float64 | no | Loss carried forward out of the run's last year, short- and long-term together, USD; zero in every other year. No headline figure gives it a value. At least 0. |
| `settled` | date | yes | Day the tax was settled; null if the run ended first. |
| `from_account` | bool | no | The tax was paid from (or into) the account's cash. Meaningful only when `settled` is set; false otherwise. |

Also checked:

- only a settled year is paid from the account.
