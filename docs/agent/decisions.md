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
- **One agent at a time plus the lead** (owner, 2026-12-11). Streams run in
  sequence; a review is its own turn.
- **The owner asked the lead to run to completion unattended** (2026-12-18).
  The lead merges its own pull requests once CI passes and review findings are
  fixed. Owner-only choices (paid data, backup location, policy check, UI
  sign-off) are worked around on defaults and listed in `status.md`.
- **No fixed-point fast ledger** (2026-12-18). Measured: the exact ledger's
  buys and sells are about 5 s of a 15-year weekly run. The cost is exporting
  lots, which M2 makes incremental.
- **Point-in-time convention** (2026-12-18). A row dated `t` holds only what
  was public by the close of `t`. A fundamental's `available` date is the
  acceptance day in New York, or the next trading day if accepted after 16:00.
- **Fundamentals are keyed by the fact's own period** (`period_start`,
  `period_end`), plus acceptance time and filing. A quarterly report's
  three-month and year-to-date values are two rows.
- **Names stay strings in the contracts** (`model`, `factor`, `source`,
  `concept`). Long tables are for storage and exchange and are
  dictionary-encoded on disk; computation uses arrays (`FactorRisk`, panels).
- **Trades carry a surrogate `trade_id`**; no key column is ever nullable.
- **`lot_snapshot` is for reporting.** A run resumes from its own exact
  checkpoint, written by the backtester, not from float tables.
- **Share grid of one millionth.** Trades are rounded down to it; a sale
  within one part in a million of a whole lot sells the lot exactly.
- **Trade booking checks everything first.** `apply_trades` refuses a stale
  book, an oversized sale, a wrong date or an unaffordable buy before touching
  the ledger.
- **Costs at the optimizer seam.** `Optimizer.propose` takes no cost argument;
  an optimizer gets its cost model and tax rates when it is built.
  `apply_trades` books a proportional cost as fees. M5 may ask the lead to
  widen this.
- **A trade list says why.** `TradeList.reason` is text for any status other
  than `OK`; run reports read it, and nothing reads an optimizer's own state.
- **Identity groups and the wash window travel with the lot book.**
  `LotBook.group` and `LotBook.wash_window_days` are filled by `export_lots`
  from `Ledger.identity_group` and `Ledger.wash_window_days`, so an optimizer
  cannot be configured to disagree with the ledger.
- **New realizations are read by count.** `Ledger.n_realizations` before a
  batch and `Ledger.realizations_since(n)` after it; `Ledger.realizations`
  copies the whole history and is for reports.
- 2026-12-19, risk seam: on real data `FactorRisk.symbols`, `LotBook.symbols` and index targets are all `str(sid)`. The stored risk source serves the forecast dated the day before (`lag=1`); measured cost against same-day is under 1.3%. Baseline models are stored weekly by default. The eigenfactor adjustment waits for the full real panel.
