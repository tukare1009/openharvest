# Data sources and licensing

Rule: **the repo ships code, never data.** Everything downloaded or collected
lives under `data/`, which is git-ignored. Users fetch it themselves with their
own keys. Only derived figures and small aggregate tables are published, and
only where the source's terms allow it.

Items marked *to verify* have not been tested yet. Phase 2 starts with a
feasibility spike that settles them before anything is built on top.

## Sources

| Source | Used for | Terms | Status |
|---|---|---|---|
| SEC EDGAR `companyfacts.zip` (XBRL facts) | Shares outstanding, fundamentals, each with its filing date | Free public access; follow the SEC fair-access rules (10 requests/s, a declared User-Agent) | Structured data starts in 2009 for large filers. *To verify:* that companies which later delisted remain in the bulk file |
| SEC EDGAR `submissions.zip` | Ticker and name history, SIC codes, exchanges | Same | *To verify:* depth of ticker history |
| SEC EDGAR Form 25 and Form 15 filings | Delisting and deregistration dates | Same | *To verify:* coverage and parse quality |
| SEC EDGAR 10-K/10-Q cover pages, 2001-2009 | Shares outstanding before XBRL, by text extraction | Same | Stretch goal; needed only to extend history before 2010 |
| SEC Financial Statement Data Sets | Cross-check of the XBRL facts | Same | Quarterly files from 2009 |
| Tiingo end-of-day API | Primary daily prices, splits, dividends | Free tier with the user's own key; redistribution needs a separate licence, so no Tiingo data is committed or published | *To verify:* delisted-ticker coverage and free-tier request caps |
| Stooq bulk daily files | Second price source for reconciliation | Free download; redistribution terms unclear, so treated as not redistributable | *To verify:* delisted coverage |
| Yahoo Finance (via `yfinance`) | Third price source, cross-checks only | Personal-use terms; never redistributed | Drops delisted tickers, so cross-check only |
| Nasdaq Trader symbol directories | Daily snapshot of every listed symbol, going forward | Public files | Feeds the forward collector |
| Ken French data library | Benchmark factor returns for validating the risk model | Free for research with attribution | |
| FRED | Risk-free rate | Free with attribution; series-level terms vary | |
| Wikipedia S&P 500 change history | Rough cross-check of large-cap membership | CC BY-SA | Cross-check only; the index here is self-built |

No index provider's constituent data is used. The index is built from filings
and prices, so no index licence is involved.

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

- the full listed-symbol directories,
- end-of-day prices and corporate actions for every US common stock,
- the newest EDGAR facts and delisting filings.

Each snapshot is stored as written and never revised, which makes the
collected history truly point-in-time. It starts as early in phase 2 as
possible, because its value grows with every day it runs. Within a few months
it supports a live out-of-sample track of the strategy next to the backtest.

## History depth

- **2010 onward:** the base case. Shares outstanding and fundamentals come
  from XBRL.
- **2001-2009:** stretch goal, by extracting shares outstanding from filing
  cover pages. It would add the 2008 crisis, the most interesting period for
  loss harvesting, so it is worth a serious attempt once the base case works.

## Privacy and access

The SEC asks automated clients to declare a contact in the User-Agent. That
value is read from an environment variable set in `.env`, which is
git-ignored. API keys are handled the same way. Nothing personal is committed.
