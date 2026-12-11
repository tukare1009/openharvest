# Data sources and licensing

Rule: **the repo ships code, never data.** Everything downloaded or collected
lives under `data/`, which is git-ignored. Users fetch it themselves with their
own keys. Only derived figures and small aggregate tables are published, and
only where the source's terms allow it.

Items marked *to verify* have not been tested yet. The first feasibility spike
ran on 2026-12-11; its results are in the section below the table.

## Sources

| Source | Used for | Terms | Status |
|---|---|---|---|
| SEC EDGAR `companyfacts.zip` (XBRL facts) | Shares outstanding, fundamentals, each with its filing date | Free public access; follow the SEC fair-access rules (10 requests/s, a declared User-Agent) | **Tested.** Dead companies are kept: 33 of 34 found. Thin in 2009, usable from year-end 2010 |
| SEC EDGAR `submissions.zip` | Ticker and name history, SIC codes, exchanges | Same | **Tested.** SIC codes and delisting forms are there. Tickers of dead companies are *not* (the list is empty), and names are the current name only |
| SEC EDGAR Form 25 and Form 15 filings | Delisting and deregistration dates | Same | **Tested.** 33 of 34 show a Form 25 or 15 in their filing list. Dates not yet parsed |
| SEC EDGAR 10-K/10-Q cover pages, 2001-2009 | Shares outstanding before XBRL, by text extraction | Same | Stretch goal; needed only to extend history before 2010 |
| SEC Financial Statement Data Sets | Cross-check of the XBRL facts | Same | Quarterly files from 2009 |
| Tiingo end-of-day API | Primary daily prices, splits, dividends | Free tier with the user's own key; redistribution needs a separate licence, so no Tiingo data is committed or published | **Tested.** Real daily prices, splits and dividends for dead companies, see below. Free-tier caps (reported as 500 symbols a month) are *to verify* against the account page |
| Stooq bulk daily files | Second price source for reconciliation | Free download; redistribution terms unclear | **Dropped for automation.** Downloads now sit behind a browser check, which the project will not work around |
| Yahoo Finance (via `yfinance`) | Third price source, cross-checks only | Personal-use terms; never redistributed | **Tested.** No prices for 32 of 34 dead tickers; the 2 hits are other securities reusing the ticker. Cross-check of live stocks only |
| Nasdaq Trader symbol directories | Daily snapshot of every listed symbol, going forward | Public files | **Collecting** nightly since 2026-12-11 |
| Ken French data library | Benchmark factor returns for validating the risk model | Free for research with attribution | |
| FRED | Risk-free rate | Free with attribution; series-level terms vary | |
| Wikipedia S&P 500 change history | Rough cross-check of large-cap membership | CC BY-SA | Cross-check only; the index here is self-built |

No index provider's constituent data is used. The index is built from filings
and prices, so no index licence is involved.

## Feasibility spike, 2026-12-11

`scripts/feasibility_spike.py` checks 34 large companies that left the market
between 2010 and 2024: 18 by merger, 16 by failure. Rerun it to refresh.

| Question | Result |
|---|---|
| Does EDGAR still have share counts for dead companies? | 33 of 34. The miss is First Republic Bank, which filed with the FDIC, not the SEC. Banks that file with their regulator are a real gap |
| Do their filings show the delisting? | 33 of 34 have a Form 25 or Form 15 |
| Does Tiingo list price history up to the exit? | 30 of 34 by its public ticker list: 17 of 18 mergers and 13 of 16 failures. Missing: Genzyme (its ticker now belongs to an ETF), old Kodak, J.C. Penney, and MF Global before its bankruptcy |
| Does Yahoo? | No. 32 of 34 return nothing; the other 2 are reused tickers |
| Can Stooq be scripted? | No. It now requires a browser check |

Companies reporting shares outstanding in EDGAR's structured data, by year-end:

| 2009 | 2010 | 2011 | 2012 | 2014 | 2016 | 2018 | 2020 | 2022 | 2024 |
|---|---|---|---|---|---|---|---|---|---|
| 1,104 | 5,203 | 7,365 | 7,061 | 6,708 | 5,867 | 5,900 | 6,105 | 6,081 | 5,661 |

What this changes:

- **Identity must be the CIK, never the ticker or the name.** Tickers get
  reused (Sears' `SHLD` and Genzyme's `GENZ` are ETFs now). EDGAR shows only a
  company's current name (J.C. Penney is "Old Copper Company", Chesapeake is
  "Expand Energy"). The first version of the spike missed three companies for
  exactly this reason.
- **Bankrupt companies live under their final over-the-counter ticker.** Tiingo
  files Sears' whole history under `SHLDQ`. The security master needs a
  ticker-history table that links exchange ticker, final ticker and CIK. EDGAR
  does not supply it for dead companies, so it has to be built from the price
  vendor's list plus filings.
- **2010 is the earliest practical start,** as expected: 1,104 companies at
  year-end 2009 against 5,203 a year later.
- **Tiingo is now the only scriptable free source of dead-company prices,**
  so everything rests on what the key actually returns. That is the next test.
  A second source is needed for reconciliation; candidates that need a free
  key are still *to verify*.
- The sample is 34 hand-picked large companies. It shows what kinds of gap
  exist, not their rate across the whole universe; phase 3 counts that.

### Tiingo with a key

`scripts/tiingo_check.py` asked for daily prices from 2005 for seven dead
companies and one live one.

| Ticker asked | Company | Result |
|---|---|---|
| CELG | Celgene, merged 2019 | 3,749 days to 2019-11-22 |
| TWTR | Twitter, bought 2022 | 2,260 days to 2022-10-28 |
| SHLDQ | Sears, bankrupt 2018 | 4,489 days to 2022-10-31, down to cents |
| BBBYQ | Bed Bath & Beyond, bankrupt 2023 | 4,718 days to 2023-09-29, down to cents |
| RSH | RadioShack, bankrupt 2015 | 2,538 days to 2015-02-02, down to cents |
| SIVBQ | SVB Financial, failed 2023 | 5,204 days, still quoted, under a cent |
| AAPL | Apple, live | 5,520 days, 3 splits, 58 dividends |
| EMC | EMC, merged 2016 | **Wrong company:** 898 days from 2023, a newer security using the ticker |

- Failures are priced all the way down, which is what a harvesting study needs.
- Each row has raw and adjusted prices, a split factor and a cash dividend, so
  total returns can be rebuilt and checked rather than trusted.
- **A reused ticker returns only its newest owner.** EMC's history is listed in
  the ticker file but the API serves the later security. Whether the older one
  can be reached another way is *to verify*; if not, reused tickers are a
  counted gap.
- The API sends no limit headers. The free tier is reported to allow about 500
  distinct symbols a month, which would make a full backfill take several
  months. That fits a project happy to collect slowly, but it rules out
  snapshotting the whole market every night on the free tier.

## The survivorship problem

A backtest that only knows today's stocks overstates returns and understates
the losses available to harvest, because failed companies are missing.
Free data handles the two halves of this differently:

- **Which companies existed** is recoverable. EDGAR identifiers are permanent
  and filings of dead companies stay online, so the universe and the shares
  outstanding can be point-in-time.
- **Their prices** are the hard part. Free sources often drop a ticker when it
  delists.

The plan, in order of preference:

1. Take delisted price history from whichever source has it, reconciled across
   sources where more than one does.
2. Where the price history ends early but the exit is known (a Form 25, a
   merger filing), book the exit at the last price for mergers and at a stated
   haircut for failures, and flag the stock.
3. Where nothing exists, leave the stock out and **count it**: the share of
   index weight and of stock-months missing, by year. Results are reported with
   and without the affected periods.

## The forward collector

Free historical data has gaps that cannot be fixed after the fact, but data
collected from today onward has none. A small nightly job will snapshot:

- the full listed-symbol directories (running),
- the price vendor's ticker list with first and last price dates (running),
- the SEC's map of company number to ticker and exchange (running),
- end-of-day prices and corporate actions for every US common stock (needs a
  price source and key),
- nothing from EDGAR's filings themselves: the SEC keeps those permanently, so
  they are fetched when needed, not snapshotted.

Each snapshot is stored as written and never revised, which makes the
collected history truly point-in-time. `python -m openharvest.collect` takes the
snapshot and `--verify` checks every stored file against its recorded hash.
It has run nightly on the owner's PC since 2026-12-11
(see [agent/collector.md](agent/collector.md)). Within a few months
it supports a live out-of-sample track of the strategy next to the backtest.

## History depth

- **2010 onward:** the base case. Shares outstanding and fundamentals come
  from XBRL.
- **2001-2009:** stretch goal, by extracting shares outstanding from filing
  cover pages. It would add the 2008 crisis, the most interesting period for
  loss harvesting, so it is worth a serious attempt once the base case works.

## Privacy and access

The SEC asks automated clients to declare a contact in the User-Agent. Its
`data.sec.gov` API answers without one, and that is all the project uses so
far. The main site (bulk zips, filing indexes) refuses undeclared clients; when
those are needed the contact is read from an environment variable set in
`.env`, which is git-ignored. API keys are handled the same way. Nothing personal is committed.
