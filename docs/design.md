# Design

## What this is

`openharvest` is an open, reproducible study of tax-aware direct indexing, with
the engine needed to run it. Direct indexing means holding the stocks of an
index yourself instead of a fund, so that individual losers can be sold to
realize tax losses while the portfolio keeps tracking the index.

It has two pillars:

1. **A tax-aware portfolio engine.** A tax-lot ledger with the wash-sale rule,
   a lot-level optimizer that trades off tracking error, tax and trading cost,
   and a backtester that measures after-tax results.
2. **A point-in-time equity risk model.** A fundamental factor model built
   only from free public filings, with every input dated by when it was
   actually published. It supplies the tracking-error forecast the optimizer
   minimizes, and it is validated on its own.

The deliverable is the study as much as the code: every chart rebuilt from one
command, with the data gaps measured and stated.

## What already exists, and the gap

| Project | What it does | What it leaves open |
|---|---|---|
| [doublehq/oracle](https://github.com/doublehq/oracle) | Production tax-loss-harvesting optimizer with a direct-index mode | Returns trades only; bring your own data; no backtest or published results found |
| [cvxportfolio](https://github.com/cvxgrp/cvxportfolio) | Convex portfolio optimization and backtesting | No tax lots or wash sales found |
| [Moehle, Kochenderfer, Boyd, Ang (2021)](https://arxiv.org/abs/2008.04985) | The convex formulation of lot-level tax-aware construction | No code from the authors found |
| [mmmelowang/Direct-Indexing-Tax-Loss-Harvesting](https://github.com/mmmelowang/Direct-Indexing-Tax-Loss-Harvesting) | Backtests that method on CRSP data, 2000 to 2025, with rolling windows and a tracking-error frontier; code, saved results and report | Needs a licensed data feed to rerun |
| [fgzgsgd/tlh-direct-indexing](https://github.com/fgzgsgd/tlh-direct-indexing) | Lot ledger, wash-sale rule and a two-step optimizer on the S&P 500, 2016 to 2025, with a no-harvest control and a report | Licensed data; one period; losses offset outside gains in full |
| [aryamonani/sma-direct-indexing-platform](https://github.com/aryamonani/sma-direct-indexing-platform) | Multi-account demo with screens and harvesting on about 50 tickers | A platform demo, not a study |
| [wash-alpha](https://pypi.org/project/wash-alpha/) | Wash-sale detection across a person's real brokerage accounts | Not a simulation or optimization tool |
| [toraniko](https://github.com/Pleometric/toraniko) | Barra-style factor model | Its example uses Yahoo data; not built point-in-time from filings |
| [riskprism](https://github.com/wanxinwanxin/risk-prism) | Barra-style US model with EDGAR fundamentals, published weekly | Its README describes a forward-captured history whose survivorship bias fades as builds accumulate |
| [reeddl/risk-models](https://github.com/reeddl/risk-models) | Barra-style model with point-in-time EDGAR fundamentals | Its README names delisted companies as what stays biased on free data |
| [OpenFactor](https://github.com/ralliesai/openfactor) | Published factor model of the 1,000 largest US stocks | Covers active stocks |

What this project does not claim: the first open tax-loss-harvesting
backtest, or the first open point-in-time risk model. Others exist, several
from the same months.

What it tries to add is the combination, and showing the work:

- an exact ledger, checked against a separate reference implementation;
- harvesting judged after a final sale of everything, with and without
  outside gains, over many start dates and markets, with intervals;
- the same runs for decay, a cap on names, and moving a legacy portfolio in;
- a real-data path from free sources that counts the dead companies it
  misses (planned: no result on real prices yet).

This comparison rests on web searches and the projects' own READMEs, read on
2026-12-21; their code was not reviewed.

## Architecture

```
   data/  (never committed)                     src/openharvest/
 ┌──────────────────────────┐
 │ EDGAR filings            │──► secmaster   security master: CIK, tickers, listings, delistings
 │ price sources            │──► prices      reconciled daily prices, splits, dividends
 │ forward daily collector  │──► fundamentals point-in-time facts keyed by filing date
 └──────────────────────────┘        │
                                     ▼
                                   index     top-500 cap-weighted, rebuilt quarterly
                                     │
                    ┌────────────────┴───────────────┐
                    ▼                                ▼
                  risk  (pillar 2)                 ledger  (phase 1, built)
        exposures, factor returns,          lots, wash sales, lot selection,
        covariance, specific risk           tax netting
                    │                                │
                    └──────────────┬─────────────────┘
                                   ▼
                               optimize     lot-level trades: tracking error + tax + cost
                                   │
                                   ▼
                               backtest     weekly loop, cash flows, corporate actions
                                   │
                                   ▼
                                study       one command per chart; methods write-up
```

On top of `study` sit a read-and-compute API and two front ends, a static
study site and a local workbench, described in [ui.md](ui.md). The quality bar
and budgets for every box are in [engineering.md](engineering.md).

`synthetic` stands in for everything under `data/`, so the ledger, optimizer
and backtester can be developed and tested in CI with no downloads.

### Ledger (built)

One account, events in date order. Quantities and dollars are exact rationals,
so conservation laws are tested with `==`. See [tax-rules.md](tax-rules.md) for
the rules and simplifications. Queries the optimizer needs are already there:
open lots with basis and holding period, `buy_blocked_until` (a purchase would
create a wash sale) and `recent_purchases` (a loss sale would be disallowed).

### Index

A self-built index avoids any index licence. Each quarter: rank US common
stocks by market cap (shares outstanding from filings times price), take the
top 500, weight by cap. Float adjustment is not available from free data, so
weights use total shares; the write-up will measure the resulting gap against
a public large-cap total-return series rather than assume it is small.

### Risk model (pillar 2)

A cross-sectional fundamental factor model:

- **Factors:** market, sectors (from SIC codes, since GICS is proprietary) and
  styles: size, value, momentum, volatility/beta, profitability, leverage,
  growth, liquidity.
- **Point-in-time:** a fundamental value becomes visible on its filing date,
  not its fiscal period end. EDGAR gives both dates.
- **Estimation:** weekly weighted cross-sectional regressions (root-cap
  weights, sector returns constrained to sum to zero), exponentially weighted
  factor covariance with a Newey-West correction, shrunk specific risk.
- **Baselines it must beat or match:** a PCA statistical model and a
  Ledoit-Wolf shrinkage covariance. If the fundamental model does not forecast
  tracking error better, the write-up says so.

### Optimizer

Decision variables are shares bought per stock and shares sold per tax lot.
The objective is forecast tracking error squared, plus tax on realized gains
(negative for losses), plus trading cost. Constraints: exclusions, wash-sale
blocks from the ledger, factor and sector drift bounds, turnover, and a cap on
the number of names. Without the name cap the problem is convex once each
stock is fixed as a buy or a sell (the Moehle et al. result) and solves with
CVXPY and Clarabel. The name cap makes it mixed-integer; the plan is to
compare an exact solve (HiGHS or SCIP) on small cases against a heuristic used
at full size, and report the gap.

### Backtester

Weekly decisions, daily marking. It handles deposits and withdrawals, splits,
dividends, delistings and index rebuilds. The baseline is holding the same
index with no harvesting, taxed the same way. Costs: half-spread plus a
size-dependent impact term; the sensitivity to that assumption is a reported
result, not a footnote.

## Validation

| Component | How it is checked |
|---|---|
| Ledger | Worked examples incl. the IRS Pub 550 wash-sale example; property tests of conservation laws; differential test against a per-share reference model; mutation checks that each rule is covered |
| Data | Cross-source price reconciliation; index total return against a public large-cap series; counted and reported survivorship gaps |
| Risk model | Bias statistics by portfolio type; realized against forecast tracking error; minimum-variance out-of-sample volatility; factor returns against the Ken French library |
| Optimizer | Small cases solved exactly; KKT and feasibility checks; ledger replay confirms the optimizer's predicted tax equals the tax actually booked |
| Backtester | Zero-tax-rate run must reproduce plain index tracking; no-harvest run must match the baseline; cash and share conservation at every step |
| Study | One command rebuilds every figure from raw data; a synthetic run in CI keeps the pipeline alive |

## Main results the study will produce

1. Tax alpha by start date, for quarterly start dates across the sample, under
   both tax conventions (losses always usable, and a stand-alone account with
   the $3,000 cap).
2. How harvesting fades as lots appreciate, and how new deposits restart it.
3. Tracking error against the cap on the number of names.
4. The onboarding frontier: tax paid against tracking error when moving a
   concentrated legacy portfolio into the strategy.
5. Risk-model accuracy: forecast against realized tracking error for the
   portfolios in 1-4, fundamental model against the two baselines.
6. How much each result moves under different cost assumptions and with
   survivorship gaps closed or open.

## Out of scope

Short sales, options, multiple accounts and household-level wash sales, state
taxes, tax-exempt accounts, and trade execution. Nothing here is tax or
investment advice.
