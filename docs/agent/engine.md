# Engine stream (M2)

Hand-over note for the ledger, lot export and tax core. Rules and their
sources are in [../tax-rules.md](../tax-rules.md); this note is how the code
is put together and what to watch for.

## What exists

- `ledger.py`: the exact ledger. Events, all on `Ledger`:
  `buy`, `sell`, `split`, `stock_dividend`, `dividend`, `return_of_capital`,
  `cash_merger`, `stock_merger` (optional `cash` with `into_price`, optional
  `cash_in_lieu`), `spin_off`, `rename`, `delist`, `worthless`.
  Totals: `cost_paid`, `proceeds_received`, `income_received`,
  `capital_returned`. Queries: `lots`, `realizations`, `income`, `position`,
  `basis`, `buy_blocked_until`, `recent_purchases`, `as_of`, `held`.
- `lots.py`: `Lot` (new field `wash_eligible`), `Realization` (new field
  `kind`), `Kind`, `Income`.
- `lotbook.py`: `export_lots` (incremental) and `apply_trades`.
- `tests/reference.py`: the per-share model, now for several securities and
  every event.

Cash identity, exact: cash received less cash paid is
`proceeds_received + capital_returned + income_received - cost_paid`.
Basis identity: open basis plus realized basis equals
`cost_paid + disallowed losses - capital_returned`.

## How to run it

    uv run pytest                                   # about 40 s
    uv run python -m benchmarks.run --only pipeline_500x3780 --repeats 1
    uv run python -m benchmarks.run                 # all scenarios, about 5 min

Coverage floor on the tax core: the command is in `.github/workflows/ci.yml`.

## Measured (2026-12-18, reference machine, best of three)

Before is `main` at the start of M2, measured in the same session.

| Scenario | Before | After |
|---|---|---|
| 15-year weekly pipeline, 500 stocks | 32.4 s, 72 MB | 6.3 s, 74 MB |
| Export 2,500 unchanged lots | 5.0 ms each | 1.2 ms each |
| 100 buys, 10 sales, then export 40,000 lots | not measured | 9.6 ms a step, 12 MB |
| 15 years of dividends and corporate actions, 500 stocks | did not exist | 1.2 s, 26,700 events/s |
| Ledger stress, 50,000 events | 35.6 s, 402 MB | 36.2 s, 407 MB |

What the pipeline profile showed before: `export_lots` was 83% of the run,
mostly `Fraction` to float conversion and date arithmetic for every open lot
at every step, plus a scan of every lot for `recent_purchases`. After: the
export is about a third of the run and `apply_trades` (the exact ledger's buys
and sells) is the larger half. The next gain there would have to come from the
ledger's arithmetic, which the plan says not to touch without a new reason.

## How the export stays incremental

- The ledger stamps each symbol with the `version` of the last event that
  changed its lots (`_changed`), and of the last that did anything other than
  add lots at the end (`_rewritten`). `Ledger.held()` exposes both.
- `lotbook` keeps one block of arrays per symbol per ledger, in a weak
  dictionary. A block is reused if nothing changed, extended if lots were only
  added, and otherwise rebuilt; a rebuild reuses a lot's floats when the lot's
  `qty` and `basis` are the same objects as before.
- `buy_blocked_until` and `recent_purchases` read only the tail of date-ordered
  lists.

**Any new ledger event must call `_touch(symbol)` for every symbol whose lots
it changes** (or leave `_rewritten` alone only if it purely appends, as `buy`
does). `tests/test_export_incremental.py` compares the export with a
from-scratch one on random streams, exporting after about one event in four
(for three universes), so the cache is usually several events behind. It
catches a missing stamp only if the new event is in its generator, and a
symbol that an event empties and a later event refills between two exports
deserves a directed test like the merger and rename ones there. An earlier
version exported after every event; a wrong `grown` test and missing stamps
in `stock_merger` and `rename` survived it.

**Every event resolves its identity keys (`self._identical(...)`) before
`_accept`**, and passes them to `_close` and `_receive`, so a mapping that
raises refuses the event with nothing changed. Keep to that in new events.

## Decisions made here

- **No fragment merging.** In the stress scenario (20,000 events) 2,980 lots
  were open at the end and 313 adjacent pairs could be merged without changing
  any result, about 10%. Another 2,480 pairs share a purchase but differ in
  basis per share or holding period, and merging those would average basis,
  which is not allowed for stock. The run's cost is the 167,000 sale records
  (19 per sale), not the open lots. Not built.
- **Shares received in a merger or spin-off are never used as replacement
  shares** (`Lot.wash_eligible`, exported in `LotBook.wash_eligible`). For a
  merger with cash this is a simplification marked "to verify" in
  `docs/tax-rules.md`: a lot whose whole gain was recognized may count as
  acquired.
- **A split restates a pending loss sale only inside its 30-day window**, so
  the record does not depend on when the pending list was last tidied.
- **The default ledger pickles** (the default identity is a module function).
  The export's derived arrays are not part of the ledger and are rebuilt.
- **Gains with no sale are realizations with zero basis** (`Kind.RETURN_OF_CAPITAL`,
  `Kind.BOOT`). Their `qty` is the shares the cash was paid on; use
  `kind.closes_shares` before adding up shares sold.
- **Dividends are recorded, not classified** as qualified or ordinary. The
  test is stated in `tax-rules.md`; it needs each dividend followed lot by lot
  past the ex-date.
- **Events on a symbol with no open lots are refused**, except `split`,
  `stock_dividend` and `rename`, which are accepted and change nothing held.
- **Queries and exports dated before the last event are refused.** The ledger
  forgets closed wash-sale windows.

## Mutation checks (2026-12-18)

47 deliberate wrong changes, one at a time; every one was caught by at least
one test and reverted. By area: dividend (3), return of capital and cash in a
merger (7), cash merger and close-outs (3), stock merger (4), cash in lieu (3),
spin-off (5), ticker change (5), worthless and delisting (2), stock dividend
(1), event counting (2), export stamps, reuse and date check (10), wash-sale queries (2).
The first run found two things the tests then missed or got wrong, both fixed:
a wash match in another symbol of an identity group was not checked by the
export test, and the property comparing a ledger with and without the wash
rule compared runs that had accepted different events.

Review round, 2026-12-19: an independent review found five wrong changes the
tests above let through. Each is now caught, checked with three or more
hypothesis seeds and an empty example database: a wrong `grown` test in the
export and a missing `_touch` in `stock_merger` and in `rename`
(`test_export_incremental.py`; the `rename` one by its directed test only),
`rename` leaving pending losses behind (the differential test, 12 seeds of
12), and a merger's stock value without the ratio (differential test and the
fractional-ratio worked example). The differential test reports how often
each hard case occurs: `uv run pytest tests/test_differential.py
--hypothesis-show-statistics`; each was in 2.5% to 8% of the 1,500 general
examples when measured, and a second test starts every example with a loss
sale followed by one event.

## Known gaps

- Nothing here was reviewed by a tax professional. Rows marked "to verify" in
  `tax-rules.md` are open.
- The `realization` contract has no `kind` column, and there is no contract
  table for dividend income. `lot_snapshot` has no `wash_eligible`.
- The per-share reference takes whole shares and whole-number ratios, so
  fractional ratios and cash in lieu are covered by worked examples and the
  conservation properties, not by the differential test.
- A ledger given its own `identical` pickles only if that callable does (a
  module function or a bound method of a picklable object, not a lambda).
- `synthetic.py` does not generate corporate actions yet; the pipeline in
  `smoke.py` never calls the new events.
- Cash in lieu exists for stock mergers only, not for spin-offs or splits.
- `rename` walks every realization; fine for rare events, not for bulk use.

## Gotchas

- Lots within a symbol are in purchase-date order and several things rely on
  it (FIFO, the tail reads, the append-only export path). Lots that arrive
  with old dates go through `_receive`, which keeps the order.
- A hypothesis test that draws events uniformly almost never follows a merger
  with a sale of the shares it produced. The generators aim most events at a
  security that is held; keep that when adding events.
- Do not run tests while a benchmark is timing.
