# Plan

Phases are ordered so that each one ends with something that stands on its
own. Week counts are rough guesses at a few hours a week, not commitments.
Current state is in [agent/status.md](agent/status.md).

| Phase | Builds | Done when | Rough size |
|---|---|---|---|
| 0 | Repo, design, data plan | Docs committed | done |
| 1 | Tax-lot ledger, wash-sale rule, lot selection, tax netting, synthetic market | Property and differential tests pass; rules written up | done, see below |
| 2 | Data foundation | Feasibility spike answered; security master, prices and point-in-time fundamentals load from `data/`; forward collector running nightly | 3-5 weeks |
| 3 | Index construction | Top-500 index rebuilt quarterly; total return compared with a public large-cap series; survivorship gaps counted | 2 weeks |
| 4 | Risk model | Fundamental model and both baselines estimated; bias statistics and forecast-vs-realized tracking error reported | 4-5 weeks |
| 5 | Optimizer | Lot-level convex problem solves at 500 names; name-cap heuristic compared with exact solves on small cases; predicted tax matches the ledger | 3-4 weeks |
| 6 | Backtester | Weekly loop with cash flows and corporate actions; zero-tax and no-harvest sanity runs pass | 3 weeks |
| 7 | Study and write-up | Every figure rebuilt from one command; methods paper drafted | 3-4 weeks |
| 8 | Optional: MCP server | `explain_drift`, `propose_rebalance`, `harvest_report` tools over the engine | 1-2 weeks |

Phases 2-4 need real data. Phases 5 and 6 can be built on the synthetic market
in parallel with data collection, so slow data work does not block them.

## Phase 1: what is left

- Dividends and return of capital (basis reductions).
- Mergers, spin-offs and ticker changes as ledger events.
- An export of open lots to arrays for the optimizer.
- Check the citations in [tax-rules.md](tax-rules.md) against primary sources.

These wait until the backtester needs them, except the citation check.

## Phase 2: first steps

1. **Feasibility spike** (answers the *to verify* items in [data.md](data.md)):
   pick 30 companies that delisted between 2010 and 2024, mixed between
   mergers and failures, and check for each whether EDGAR still has its facts
   and whether each price source still has its history. Write the hit rates
   into `docs/data.md`.
2. Start the forward collector, even in rough form, so it begins accumulating.
3. Build the security master, then prices, then fundamentals.

Storage is Parquet read with polars.

## Before the repo goes public

- The owner confirms an employer outside-activity and IP policy check.
- Recheck the prior-art comparison in [design.md](design.md).
- Confirm no source's terms are breached by any published figure or table.
- Tax-rule citations checked; "not tax advice" notice in the README.
