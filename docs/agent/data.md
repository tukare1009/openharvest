# Data stream (M1): hand-over

Reader-facing results are in [../data.md](../data.md). This note is how the
pipeline is laid out, how to run it, and what is known to be wrong or open.
Numbers are from 2026-12-19 on the owner's desktop unless a section says
otherwise. `build shares` takes 34 s and 2.8 GB, `build prices` from
scratch 10 s and 0.85 GB at 483 securities.

## Layout

Code: `src/openharvest/data/`. Data: under the data root, never in git.

| Env var | Default | Meaning |
|---|---|---|
| `OPENHARVEST_DATA` | `<repo>/data` | data root; set it when working from a worktree |
| `OPENHARVEST_ENV` | `<repo>/.env` | file holding the Tiingo key and the SEC contact string |

| Folder under the data root | Written by | Holds |
|---|---|---|
| `collected/` | nightly task only | daily snapshots; read-only for everything else |
| `sec/bulk/` | `data.sec fetch` | `companyfacts.zip` (1.4 GB), `submissions.zip` (1.6 GB) |
| `sec/cache/` | `data.sec fsds`, `data.build filings` | FSDS filing lists, `companies`, `filings`, `prefixes` parquet |
| `master/` | `data.build master` | `security`, `ticker_history`, `ticker_map`, `successor_candidates`, `sid_registry.json`, `company_links.json` |
| `fundamentals/` | `data.build fundamentals` | `fundamental_pit.parquet`, `quarantine.parquet` |
| `tiingo/` | `data.backfill run` | `raw/` (one gzip per symbol), `ledger.jsonl`, `budget.json`, `symbols.jsonl`, `meta_names.json` |
| `prices/` | `data.build prices` | `CURRENT` (one line naming the live version) and `v-*/`: `year=YYYY.parquet`, `corporate_action.parquet`, `quarantine.parquet`, `last.parquet`, `manifest.json`. The live version and the one before are kept. Read through `backfill.scan_prices`, `load_prices`, `load_actions`; do not build paths by hand. The old `actions/` folder is gone |
| `locks/` | every writer | `pipeline.lock`: one build or backfill at a time |
| `second_source/yahoo/` | `data.reconcile fetch` | raw chart responses |
| `reports/` | `data.report`, `data.reconcile run` | `quality.md`, `quality.json`, `reconciliation/*.parquet`, `runs.jsonl` (time and peak memory per build step) |

## Commands

All are `uv run python -m openharvest.data.<module> ...`.

```
sec fetch                  # bulk zips; resumable; skips files already complete
sec fsds                   # filing lists from the quarterly data sets (2 range requests a quarter)
build filings|master|fundamentals|prices|all
backfill plan --top 50     # who would be fetched next
backfill run --max-requests 40 [--ciks 1,2,3]
backfill status            # ledger usage against the budget
reconcile fetch --max 50   # second source, listed names that already have prices
reconcile run
report                     # writes reports/quality.md and .json; exit 1 if a table breaks its contract
sec shares --first 2009q2  # share counts by class from the quarterly data sets (2 requests a quarter)
shares cover --max-requests 2000   # cover pages of large issuers with no count; resumable
build shares               # share_count; run after fundamentals and prices
```

`build` and `backfill run` take `locks/pipeline.lock`. A second one started
meanwhile prints one line and exits 0. A lock is taken over when its process
is gone or it is more than six hours old. `backfill status`, `backfill plan`
and `report` only read and need no lock.

`backfill run` fetches, then rebuilds master and prices if anything arrived.
It is meant to run hourly as a scheduled task; the command lines for it and
for the nightly backup are in [collector.md](collector.md). `reconcile fetch`,
`reconcile run` and `report` are run by hand.

`build master` refuses to run (exit 2) if `security.parquet` exists but
`sid_registry.json` does not: restore the registry from a backup, or pass
`--new-registry` to renumber on purpose.

## Identity

- `sid = cik * 100 + slot`. Slot 0 is the first ticker registered for the
  company (the first common share, depositary share or fund in the SEC's
  list on the first day seen). Slots are stored in `master/sid_registry.json`
  keyed by (cik, ticker); a dead company's only security has the key `""`,
  cancelled shares `T:<symbol>`. A renamed ticker is an alias of the same
  slot. **Never delete that file.** The order of the SEC's list, a changed
  exchange description or a rebuild cannot move an id; a property test
  covers any reordering and any rebuild order.
- `master/company_links.json` is the append-only record of companies that
  changed CIK. `before` links: an old CIK replaced before the snapshots
  began reports for the holder's primary security until the date given.
  `after` links: a change seen in the snapshots (Sysco); the security keeps
  the id numbered under the first CIK and `security.cik` shows the current
  filer. **So `sid // 100` is not always the company's current CIK**; use
  `security.cik`. Fundamentals follow the links.
- One ticker, one owner: the SEC's map lists a parent's ticker under its
  subsidiaries. The ticker goes to the company that holds it in the map;
  other companies' claims on it are refused. `tests/test_data_master.py`
  has `assert_one_owner`, run on every scenario: no ticker with two
  securities on one day, every listed security with one open interval.
- `ticker_history.link`: `snapshot` (seen in the SEC's daily map),
  `confirmed` (vendor history, owner checked by name), `provisional` (fits
  by dates only). Overlaps are resolved in that order.
- **Ticker labels before 2026-12-11 are today's labels back-dated**, not the
  ticker of the day (META from 2012, no FB). Not resolved.
- **`security` holds current attributes** (name, exchange, SIC, type), not
  as-of values. M3 and M4 must not select on them as of a past date.
- Dead companies have no ticker in EDGAR. The ticker is recovered from the
  prefix of XBRL instance file names (`abcd-20190930.xml`), then matched to a
  row of the vendor's ticker list whose dates fit the filing history
  (`provisional`). The first price request for such a link also asks the
  vendor for the symbol's name (about 850 bytes): a match makes it
  `confirmed`, a mismatch `rejected`. Names match when they are the same
  words after legal forms are removed, and the same share class if both
  name one. Loose matches (a bankruptcy symbol with a different stem) stay
  `candidate` and get no prices until a name confirms.
- `shadowed` means a later vendor row reuses the symbol. The vendor's API
  serves only the newest owner (checked with MON), so these are unreachable
  on this source and are counted, not fetched.
- Shares cancelled in a reorganisation are a second security of the same
  company (`share_class = "old"`, registry key `T:<symbol>`).
- `backfill` checks every downloaded history against the link's dates and
  records `wrong_security` if they do not fit; the raw file is kept, nothing
  is built from it.

## Point-in-time rule

`accepted` is EDGAR's acceptance time (UTC) joined by accession number.
`available` is that day in New York if it is a trading day and the time is
before 16:00, otherwise the next trading day. Missing times (62,368 facts) and
exact-midnight placeholders (163) are treated as end of day, so they become
available the next trading day. A value repeated unchanged by a later filing
adds no row; a changed value adds a row. `fundamentals.as_of(table, day)` is
the reference reader. Facts attach to the company's primary security.
`accepted_estimated` is true on the 62,531 rows whose time was missing or a
placeholder. Half days count as full days (a 13:00 close is treated as
16:00). Facts a replaced CIK filed after its successor began are dropped
(818), so a subsidiary's later filings do not land on the parent's shares.

## Measured

Real data, 2026-12-19:

| Step | Time | Peak memory | Output |
|---|---|---|---|
| `build filings` | 37 s | 1.49 GB | 22,042 companies, 1,690,007 filings |
| `build master` | 2.7 s | 0.89 GB | 21,702 securities, 25,151 ticker intervals, 53 CIK links |
| `backfill run`, 40 requests | 39 s | 1.02 GB | then master and prices rebuilt in 3 s |
| `build fundamentals` | 282 s | 1.63 GB | 6,512,962 rows, 16,558 securities, 58 MB |
| `build prices` | 0.4 s | 0.13 GB | 190,288 rows, 40 securities |
| `report` | 2.4 s | not measured | validates all five tables |

Fundamentals is single-process and the time is JSON parsing; splitting the
archive across workers is the obvious next step and has not been done.

Synthetic panel at full plan size (12,309 symbols of invented prices shaped
like the vendor's files: 51.8 million rows, 1.04 GB of raw gzip, 0.90 GB of
parquet), same machine:

| Step | Time | Peak memory |
|---|---|---|
| `build prices`, everything parsed again | 191 s | 1.90 GB |
| `build prices` after 40 new symbols (what the hourly job does) | 5.9 s | 1.71 GB |
| `report` price and event sections, with validation | 7.5 s | 3.65 GB |
| `scan_prices`, one year, all columns | 0.04 s | |
| `scan_prices`, three columns, all years | 0.09 s | |
| `scan_prices`, everything collected | 0.38 s | 4.9 GB (the frame is 2.8 GB) |
| `load_prices` (read, sort, validate) | 4.8 s | 10.5 GB |
| the same without validation | 2.5 s | 10.5 GB |

**The one-second read budget in `docs/engineering.md` is not met by
`load_prices` at full size, and cannot be:** sorting 52 million rows alone
takes 1.6 s and validation another 2.3 s, and the peak is 10.5 GB. It is met
with room by `scan_prices` for any query that names its columns or its
dates. Proposed budget change, for the lead to decide: state the budget for
`scan_prices` (one year or three columns under 0.2 s), have the index, risk
and simulation stages read through `scan_prices` only, and keep
`load_prices` for tests and small panels, with its cost written down as
above. Validation of the stored files is done once, by `report`, file by
file.

Two things found by measuring at this size and fixed: the hourly rebuild
listed the raw folder once per symbol (235 s, now 5.9 s), and the report
sorted the whole panel at once (6.3 GB, now 3.65 GB in slices of whole
securities).

Tiingo: a full history from 2000 is 227 KB on average (368 KB for the
largest so far), CSV, not compressed on the wire; a name lookup is 0.9 KB.
Used on 2026-12-19: 80 requests, 11.1 MB, no refusals. Four of the 80 were
wasted on a `columns` list without `date` (fixed). `backfill status` has the
running totals. The plan is 12,162 symbols, about 2.8 GB.

## Limits that are enforced

`tiingo/budget.json` holds the caps; the ledger records every request before
it is sent and its result after. A request with no result line is counted at
`unfinished_bytes`. A 429 or a text refusal starts a 60-minute cool-off that
later runs honour. Requests are single-attempt: there is no retry inside a run.
A body is data if it is a CSV starting with `date,` or a JSON object with a
`ticker`; only other bodies are searched for refusal words, so a company
name containing "limit" cannot stop a run. Two processes can share the
ledger: each reads what the other appended before it checks the budget.
`status` and `report` open it read-only and never write.

Owner decision, 2026-12-19: free tier only (a paid plan is $30 a month
against a $20 ceiling). The universe estimate and the alternatives looked at
are in [../data.md](../data.md).

With no `budget.json` the defaults in `tiingo.Budget` apply: 40 requests an
hour, 900 a day, 1.8 GB in 30 days, each a little under the account's limit.
The first session ran under tighter caps (300 requests, 300 MB) and its file
was removed afterwards. Write a `budget.json` to tighten them again.

## Follow-up of 2026-12-20: what consumers do

Rules and counts are in [docs/data.md](../data.md) ("Follow-up") and the
generated report (`reports/quality.md`, sections "Invariants" and
"Survivorship"). No consumer was edited by this stream. The exact change
each needs:

- **Share counts (risk, index, study).** Read
  `data/shares/share_count.parquet` (contract `share_count`) with
  `shares.counts_on(table, day, splits)`, where
  `splits = shares.split_rows(load_actions(layout))`. Use `value_shares`
  for a security's own market value and `company_shares` times the
  security's price, summed over the issuer's securities, for a company's.
  `basis = ads` has no `value_shares`: skip it or weight it some other
  way, never count times price. **Make this switch after the invariants in
  the quality report read zero** (majority-corrected series, corrected
  rows agreeing with their series, look-ahead differences, exit dates,
  acquirers, stock mergers outside the band); today they do. Until the
  switch the `SharesOutstanding` rows of `fundamental_pit` are what
  consumers read: per company, unflagged, stale after a class change, and
  with the wrong-unit rows still in them.
- **Do not restate shares with every `split` row.** Rows whose source ends
  in `adjustment_factor` (43) are spin-off and merger adjustments.
  `shares.split_rows` leaves them out. Price adjustment and position
  scaling keep using all `split` rows.
- **Skip `suspect_price` closes (backtest, risk).** A row of `price_daily`
  whose source is `tiingo:suspect_price`: form no return from or to that
  close and do not trade at it. 20 rows today. The backtester's
  unexplained-move check should read the flag (it does not yet).
- **Unpriced acquirers (backtest).** A `merger_stock` row whose
  `other_sid` has no prices cannot be paid out in shares. Until it is
  fetched, book the exit at the target's last close and count it. The
  report lists them (seven today).
- **Same-day receipt ordering (backtest, ledger).** On an exit day apply
  the cash part and the share receipt of the `merger_stock` row before any
  action of the acquirer dated the same day (Kraft Heinz's first day), and
  read a same-day split and cash amount as cash per share after the split
  (`post_split`, the backtester's default).
- **Special dividends (tax).** `cash_dividend` rows with source
  `tiingo:confirmed_special` are ordinary taxable dividends.
  `return_of_capital` rows with `tiingo:distribution_confirmed` are
  spin-offs written as cash: pay the amount and lower basis; the tax is an
  approximation (stated in docs/data.md). `tiingo:suspect_distribution`
  still means do not pay.
- **Price floor (backtest, index).** No new position under a $1 close; no
  return from a close under $0.10; count what that excludes.
- **First counts.** A `share_count` row whose `reason` is `first count`
  on a security with no price that day has passed no check: skip it or
  cap its weight.
- **Old share lines.** `share_class = "old"` securities (Chesapeake,
  Mallinckrodt) end in a `worthless` row. A holder of the old line gets
  nothing; the company's first id is the new shares from their first day.

Files to back up nightly with the registry and the links (not in git, not
rebuildable): `data/curated/*.json` (including `classes.json`),
`data/master/cancelled_shares.json`, `data/master/continued_listings.json`,
`data/sec/cache/cover_counts.parquet` (11,700 requests). Curated entries
are written with `curated.Curation.add` from a scratch script;
`verified: false` means to verify.

The backfill and the monthly allowance: the vendor's free tier serves 500
distinct symbols a month. `tiingo.Ledger.check` raises
`SymbolAllowanceUsed` for a symbol not yet served this month once the
vendor has refused one; `backfill run` then asks for nothing new, prints
`new_symbols_resume` (the first of next month, UTC: to verify that the
vendor counts by calendar month), and only refreshes symbols already
served this month. No cool-off is started for this refusal. Queue order
(`backfill.plan`): unpriced acquirers of recorded stock mergers, ended
top-500 symbols, live top-500 symbols (each by years in the top 500),
top 1,000, the rest. **The hourly task runs the code of the main
checkout**, so none of this, nor parser version 7, is live until the
merge; the first run after it re-parses every symbol (about 10 s).

Roll back to the state before the review fixes: restore
`master/sid_registry.backup-20261220b.json` and
`master/company_links.backup-20261220b.json` over the live files, restore
`data/curated/` from `data/curated.backup-20261220b/`, delete
`master/cancelled_shares.json`, `master/continued_listings.json` and
`curated/classes.json`, restore `sec/cache/cover_counts.parquet` from
`cover_counts.backup-20261220b.parquet` beside it, check out the commit
before the fixes and run `build master`, `build prices`, `build shares`.
The two ids appended to the registry (89512601, 156789201) stay reserved.

## Known wrong or unresolved

- **A class count from the balance sheet can be shares issued, treasury
  shares included** (Schwab 2025 +17%, Accenture +4 to +24%): it stands
  when within 25% of the company count. Needs a rule that prefers the
  cover count for a single-class issuer.
- **Up-C vote-only classes are counted in full unless recorded** in
  `curated/classes.json` (four issuers recorded). The report's "classes
  over the company count" lists candidates (43 issuers in 2024).
- **A first count in the wrong unit is in force until the next filing**
  when the security has no price (396 series, 11 of them priced).
- **A real step in a share count lags one filing** unless the filing or
  the float supports it; a real change of a thousand times lags three.
- **46 spin-offs are paid as cash** (`return_of_capital`); 12 of 13
  special dividends, 7 of 45 exits and 3 hand-flagged closes are to
  verify; 7 distributions stay flagged; 13 exits are at the last close;
  57 large traded moves have no event found (the filings index holds few
  8-Ks before 2015).
- **ADR ratios are not in any source used**: depositary shares have no
  market value here.
- **Ferroglobe and ANGI links not applied**; see docs/data.md.
- **The store is survivor-biased** until the backfill reaches the ended
  names (table in docs/data.md): about two more months on the free tier.

- **Dead companies with no ticker found: 7,205 of 11,269.** Most left before
  about 2015, where the vendor's list is thin, or never filed XBRL. Among
  each year's 500 largest by public float the miss is 55 in 2009, 22 in
  2014, 5 in 2019 (see the report).
- **The M1 gate item "the 34-company set resolves end to end" is not met:
  23 of 34 priced.** What would meet it is in `../data.md`.
- **CIK changes:** 52 joined by rule, 1 from the snapshots; 1,156 other
  pairs refused, each with its reason in `successor_candidates.parquet`. The
  42 marked "names differ" or "more than one company fits" deserve a look by
  hand. The rule needs the old company to have reported for 180 days before
  the switch and within 200 days of it; a company that changed CIK and
  ticker at once is not found.
- **About 140 linked rows share a symbol with a later-ending, overlapping
  vendor row** (as `FTR` does). They are not marked `shadowed`; each will be
  checked against its dates when downloaded. Extending the shadow rule to
  them would save the requests but hide any that are in fact served: *to
  verify* on the first dozen the backfill reaches.
- **What an update request returns when nothing is new** has not been seen
  live (the refresh path is tested against a stand-in): *to verify* on the
  first scheduled refresh, in `symbols.jsonl` (outcome `update`).
- **Reused tickers: 336 dead companies** have a vendor row that the API will
  not serve. Includes Monsanto, EMC, Anadarko, SunTrust, old Diamond Offshore.
- **No vendor row at all:** Genzyme, J.C. Penney, pre-2013 Kodak, SunEdison
  before 2016. First Republic is not an SEC filer and is not in the master.
- **Reorganisations under one symbol.** Chesapeake and Mallinckrodt are
  separated (see above). Kodak has no row before 2013. Spirit (`SAVE`, `SAVEQ`, then new shares) and
  Sangamo (`SGMO` to `SGMOQ`, wrongly split) are known misses of the
  old-shares rule; its 30 results have not been checked one by one.
- **Frontier's old shares:** `FTR` is listed for 1990 to April 2020 but the
  API returns April 2020 to June 2021. Recorded as `wrong_security`.
- **Spin-offs are stored as cash dividends,** because the vendor reports
  them that way (Alphabet 2014, about the price of a share). The report counts dividends
  above 10% of the prior close: 7 in the first 40 securities, stored with
  `source = tiingo:suspect_distribution`. **M6 must refuse these rows as
  ordinary income.** Needs `spin_off` rows with `other_sid` and a basis
  split, from another source. KSU 2000-07-13 has no offsetting split factor
  in the raw file (cash about twice the close, factor 1.0, close down over 90%).
- **Delisting dates** for linked companies are the vendor's last price date;
  SIVBQ is still quoted, so it has none. For unlinked companies the date is
  the Form 25 or 15, or the last filing.
- **Delisting action cash** is the last close (`source = derived:last_close`),
  not the deal price or the recovery. Mergers paid in stock are not modelled.
- **`delist_reason`** is rule-based from 8-K items: 5,060 of 11,165 are `other`.
- **Share classes:** only classes that are listed today are separate
  securities. A dead company's classes are not told apart.
- **Fundamentals:** 568 companies with facts have no security (never had a
  ticker in any source); 29,147 facts dated after their own filing are
  quarantined; 1,564 public-float values look misreported by 1,000 and are
  corrected only for ranking, never in the table.
- **Which bytes Tiingo meters** (body or wire, month or rolling 30 days) is
  *to verify* on the account page. The ledger counts body bytes over 30 days.
- **Yahoo** answers an honest User-Agent today. It is an unofficial
  endpoint; its terms have not been checked against this use (*to verify*).
  Owner decision, 2026-12-19: private cross-checks only, never
  redistributed. Stop on any refusal.

## Needs from the lead

- `.gitignore`: the `data/` rule also hid `src/openharvest/data/` from git and
  ruff. This branch adds `!src/openharvest/data/`. That file is outside the
  stream's paths.
- `docs/agent/README.md` needs an index line for this note.
- Contract columns added with the lead's approval: `ticker_history.link`
  and `fundamental_pit.accepted_estimated`. Still missing: a column for the
  XBRL tag behind a concept; `fundamental_pit` is per security though facts
  are per company.
- `docs/engineering.md`: the read budget for prices (see "Measured").
- Two scheduled tasks to create after the merge (commands in
  `collector.md`). The backup command also copies the id registry and the
  company links.
- No new dependencies.
