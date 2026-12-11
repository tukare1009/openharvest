# Decisions

- **One repo, two pillars** (2026-12-11). The owner chose both the narrowed
  direct-indexing study and an equity risk model. They live together because
  the risk model's main test is forecasting tracking error for the study's
  portfolios. `openharvest.risk` should stay importable on its own so it can
  be split out later.
- **Ambitious data, synthetic first** (2026-12-11). The owner is willing to
  collect data for a long time. So: a forward collector, multi-source price
  reconciliation and a stretch goal of pre-2010 history, while a synthetic
  market keeps the engine work unblocked.
- **Exact rationals in the ledger.** `Fraction` lets tests assert conservation
  with `==`. A weekly backtest is a few hundred thousand events, so speed is
  not a concern there. The optimizer works in floats and converts at the edge.
- **Earlier purchases are replacements only while held.** See the
  simplifications in `docs/tax-rules.md`.
- **Same-purchase exclusion.** Selling part of one purchase at a loss is not
  washed by the remainder of that purchase.
- **Self-built index, sectors from SIC codes.** Avoids index and GICS licences.
- **No data in the repo, ever.** Price sources do not clearly allow
  redistribution.
- **MIT licence.** Chosen as the common default for a portfolio project; the
  GPL-licensed cvxportfolio is therefore not a dependency.
