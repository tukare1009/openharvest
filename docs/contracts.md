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
- Rows are sorted by the key unless a sort order is given.
- The ledger identifies a security by the string form of its `sid`.

## security

One row per security. A company with two share classes has two rows.

Key: `sid`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `sid` | int32 | no | Security id. Never reused. |
| `cik` | int64 | no | SEC company id of the issuer. |
| `share_class` | string | yes | Share class label; null when there is one. |
| `name` | string | no | Issuer name as last reported. |
| `security_type` | string | no | Kind of security. One of: `common`, `adr`, `etf`, `preferred`, `unit`, `warrant`, `other`. |
| `sic` | int32 | yes | SEC industry code. |
| `exchange` | string | yes | Last primary listing exchange. |
| `listed` | date | yes | First trading day known. |
| `delisted` | date | yes | Last trading day; null while listed. |
| `delist_reason` | string | yes | Why it stopped trading. One of: `acquired`, `bankrupt`, `liquidated`, `voluntary`, `other`. |

## ticker_history

Which security a ticker meant on each date. Ranges for one ticker never overlap.

Key: `ticker`, `start`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `ticker` | string | no | Ticker symbol, upper case. |
| `start` | date | no | First day the ticker meant this security. |
| `end` | date | yes | Last day, inclusive; null while current. |
| `sid` | int32 | no | Security id. |

## price_daily

Raw daily prices. One row per security, day and source.

Key: `sid`, `date`, `source`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `sid` | int32 | no | Security id. |
| `date` | date | no | Trading day. |
| `source` | string | no | Where the row came from. |
| `open` | float64 | yes | USD per share, unadjusted. |
| `high` | float64 | yes | USD per share, unadjusted. |
| `low` | float64 | yes | USD per share, unadjusted. |
| `close` | float64 | no | USD per share, unadjusted. |
| `volume` | float64 | yes | Shares traded. |

## corporate_action

Splits, distributions, mergers, spin-offs, ticker changes and delistings.

Key: `action_id`.
Sorted by: `sid`, `ex_date`, `action_id`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `action_id` | int64 | no | Id of the action. |
| `sid` | int32 | no | Security the action applies to. |
| `ex_date` | date | no | First day the price reflects the action. |
| `kind` | string | no | Type of action. One of: `split`, `cash_dividend`, `stock_dividend`, `return_of_capital`, `merger_cash`, `merger_stock`, `spin_off`, `ticker_change`, `delisting`. |
| `ratio` | float64 | yes | New shares per old share, where it applies. |
| `cash` | float64 | yes | USD per old share, where it applies. |
| `other_sid` | int32 | yes | Security received, for mergers and spin-offs. |
| `source` | string | no | Where the row came from. |

## fundamental_pit

Reported facts, each dated by when it became public. A restatement is a later row, never an overwrite.

Key: `sid`, `concept`, `period_end`, `fiscal_period`, `available`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `sid` | int32 | no | Security id. |
| `concept` | string | no | Reporting concept, e.g. Revenues. |
| `period_end` | date | no | End of the fiscal period the value describes. |
| `fiscal_period` | string | no | FY, Q1, Q2, Q3 or Q4. |
| `available` | date | no | First day the value was public. |
| `value` | float64 | no | Reported value. |
| `unit` | string | no | Unit as reported, e.g. USD, shares. |
| `accession` | string | no | Filing the value came from. |

## index_membership

Members and weights of a self-built index at each rebuild.

Key: `index`, `effective`, `sid`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `index` | string | no | Index name. |
| `effective` | date | no | First day the membership applies. |
| `sid` | int32 | no | Security id. |
| `weight` | float64 | no | Fraction of the index; sums to one per rebuild. |
| `shares` | float64 | no | Shares outstanding used for the weight. |

## exposure

Factor exposures by security and date.

Key: `model`, `date`, `sid`, `factor`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `model` | string | no | Risk model name. |
| `date` | date | no | Date the exposure is known and applies. |
| `sid` | int32 | no | Security id. |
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
| `value` | float64 | no | Simple return over the period. |

## factor_cov

Factor covariance forecasts, both triangles stored.

Key: `model`, `date`, `factor_i`, `factor_j`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `model` | string | no | Risk model name. |
| `date` | date | no | Date the forecast was made. |
| `factor_i` | string | no | Factor name. |
| `factor_j` | string | no | Factor name. |
| `value` | float64 | no | Annualized covariance. |

## specific_risk

Specific (stock-only) variance forecasts.

Key: `model`, `date`, `sid`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `model` | string | no | Risk model name. |
| `date` | date | no | Date the forecast was made. |
| `sid` | int32 | no | Security id. |
| `variance` | float64 | no | Annualized variance. |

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
| `warnings` | int32 | no | Warnings logged. |
| `fallbacks` | int32 | no | Times a fallback path was taken. |

## trade

Trades a run made. A buy has no lot; a sale names the lot it sold from.

Key: `run_id`, `date`, `sid`, `lot_id`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `run_id` | string | no | Id of the run. |
| `date` | date | no | Trade date. |
| `sid` | int32 | no | Security id. |
| `lot_id` | int64 | yes | Lot sold from; null for a buy. |
| `shares` | float64 | no | Positive for a buy, negative for a sale. |
| `price` | float64 | no | USD per share. |
| `cost` | float64 | no | Trading cost in USD. |

## lot_snapshot

Open tax lots of a run at the close of a day.

Key: `run_id`, `date`, `lot_id`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `run_id` | string | no | Id of the run. |
| `date` | date | no | Snapshot day. |
| `lot_id` | int64 | no | Lot id. |
| `sid` | int32 | no | Security id. |
| `shares` | float64 | no | Open shares. |
| `basis` | float64 | no | Adjusted basis of the open shares, USD. |
| `acquired` | date | no | Purchase date. |
| `holding_start` | date | no | Date the holding period counts from. |
| `wash_adj` | float64 | no | Wash-sale loss included in the basis, USD. |

## realization

Realized sales of a run, one row per lot and sale.

Key: `run_id`, `realization_id`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `run_id` | string | no | Id of the run. |
| `realization_id` | int64 | no | Id of the sale piece. |
| `sid` | int32 | no | Security id. |
| `lot_id` | int64 | no | Lot sold from. |
| `sold` | date | no | Sale date. |
| `shares` | float64 | no | Shares sold. |
| `proceeds` | float64 | no | USD received, net of fees. |
| `basis` | float64 | no | Adjusted basis of the shares sold, USD. |
| `acquired` | date | no | Purchase date. |
| `holding_start` | date | no | Date the holding period counts from. |
| `long_term` | bool | no | Held more than one year. |
| `disallowed` | float64 | no | Loss disallowed as a wash sale, USD. |
