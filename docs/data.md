# Data sources and licensing

Rule: **the repo ships code, never data.** Everything downloaded or collected
lives under `data/`, which is git-ignored. Users fetch it themselves with their
own keys. Only derived figures and small aggregate tables are published, and
only where the source's terms allow it.

Items marked *to verify* have not been tested yet. The first feasibility spike
ran on 2026-12-11; its results are below the table. The pipeline built on it
and what it measured on 2026-12-19 follow in "What is built".

## Sources

| Source | Used for | Terms | Status |
|---|---|---|---|
| SEC EDGAR `companyfacts.zip` (XBRL facts) | Shares outstanding, public float, fundamentals, each with the time its filing was accepted | Free public access; follow the SEC fair-access rules (10 requests/s, a declared User-Agent) | **Built.** Dead companies are kept: 33 of 34 found. Thin in 2009, usable from year-end 2010 |
| SEC EDGAR `submissions.zip` | Ticker and name history, SIC codes, exchanges | Same | **Built.** SIC codes, former names, delisting forms and filing acceptance times are read from it. Tickers of dead companies are *not* there (the list is empty) |
| SEC EDGAR Form 25 and Form 15 filings | Delisting and deregistration dates | Same | **Built.** Dates are read from the filing lists and used as the delisting date where no price history is linked |
| SEC EDGAR 10-K/10-Q cover pages, 2001-2009 | Shares outstanding before XBRL, by text extraction | Same | Stretch goal; needed only to extend history before 2010 |
| SEC Financial Statement Data Sets | XBRL instance file names, which carry a dead company's ticker; later a cross-check of the facts | Same | **Built** for the file names: only each quarter's filing list is read, by HTTP range (2 requests a quarter, 70 quarters). Fact cross-check not done |
| Tiingo end-of-day API | Primary daily prices, splits, dividends | Free tier with the user's own key; redistribution needs a separate licence, so no Tiingo data is committed or published | **Built.** Client with an on-disk request and byte ledger, resumable backfill. Caps on the account page: 50 requests an hour, 1,000 a day, 2 GB of bandwidth; whether that is per calendar month and which bytes are counted is *to verify* |
| Stooq bulk daily files | Second price source for reconciliation | Free download; redistribution terms unclear | **Dropped for automation.** Downloads now sit behind a browser check, which the project will not work around |
| Yahoo Finance chart endpoint | Second price source, cross-checks of listed stocks only | Unofficial endpoint. Its terms have not been read line by line against this use: *to verify*. Owner decision, 2026-12-19: accepted for private cross-checks only; nothing from it is stored in a contract table, published or redistributed. The client names itself honestly and stops at the first refusal | **Built.** No prices for 32 of 34 dead tickers, so it cannot check dead companies. No `yfinance` dependency: one plain request per symbol |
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
  the ticker file but the API serves the later security. Monsanto's `MON` was
  checked the same way on 2026-12-19 with the same result. Reused tickers are
  a counted gap: 336 dead companies.
- Free or under $20 a month alternatives were looked at on 2026-12-19; see
  "Other sources of dead-company prices" below.
- The API sends no limit headers. The limits shown on the account page (50
  requests an hour, 1,000 a day, 2 GB of bandwidth) replace the earlier
  report of 500 symbols a month; see "Prices and corporate actions" below.

## What is built (2026-12-19)

Commands and layout are in [agent/data.md](agent/data.md). Every number here
comes from `python -m openharvest.data.report`, which writes
`data/reports/quality.md`; rerun it rather than editing this section by hand.
All five contract tables pass `Table.validate`.

### Security master

Identity is the SEC company number: `sid = cik * 100 + slot`. Slots are
handed out once, in the order a company's tickers are first seen, and kept in
a registry keyed by ticker, so the order of the SEC's list or a changed
description cannot move an id. Tickers are dated attributes in
`ticker_history`.

| | Count |
|---|---|
| Securities | 21,702 (17,221 common, 681 ADR, 515 preferred, 204 ETF, the rest warrants, units and other) |
| Listed now | 10,537, each with exactly one open ticker interval |
| Left the market | 11,165 |
| Ticker intervals | 25,151; 230 tickers were used by more than one security at different times, never two on one day |

Each interval says how it is known (`link`): `snapshot` (10,404) was seen in
the SEC's daily map since 2026-12-11; `confirmed` (9,723) is a vendor price
history whose owner was checked by name; `provisional` (5,024) fits by dates
only. Where two claims overlap, the better-evidenced one keeps the days.

**One ticker, one owner.** The SEC's map lists a parent's ticker under its
subsidiaries too (a utility and its financing arm, a bank and its trusts).
A ticker now goes to the one company the map shows holding it, and 1,411
claims by other companies on a listed company's ticker are refused. A test
asserts the invariant on every build: no ticker belongs to two securities on
one day, and every listed security has one open interval.

**A company that changed its CIK is one security.** A holding-company
reorganisation gives the same shares a new SEC number (Disney in 2019,
Alphabet in 2015, Exxon, Medtronic, Sysco in December 2026). The old and the
new number are joined when the old company was reporting under the ticker
until the new one began, and either the names agree or the new company filed
a successor notice (8-K12B, 8-K12G3, 8-K15D5). The join is written to an
append-only file and applied on every later build. Fundamentals from the old
number count up to the new company's first report, so the old company's later
filings as a subsidiary are left out.

| Companies that once reported under a ticker another company holds today (1,146 companies, 1,208 pairs) | Pairs |
|---|---|
| Joined to the holder | 52 |
| Not joined: stopped filing more than 200 days before the holder began (a reused ticker) | 407 |
| Not joined: began reporting after the holder did (a subsidiary or affiliate) | 381 |
| Not joined: the ticker's price history only begins at the switch (newly listed shares) | 166 |
| Not joined: the holder has filed no periodic report | 59 |
| Not joined: used the ticker only after the holder began | 57 |
| Not joined: the old company filed no periodic report | 44 |
| Not joined: the dates fit but the names differ and there is no successor notice | 38 |
| Not joined: more than one company fits | 4 |

One more join comes from the daily snapshots themselves (Sysco: the ticker
moved to a number never seen before and the old one left the map), so 53 in
all. The 38 and the 4 are the ones worth a person's look; some will be real
successions under a new name. The rule prefers a counted miss to a wrong join.

How a dead company gets its ticker back, since EDGAR does not keep it: XBRL
instance files are named `ticker-date.xml`, so the prefix is the ticker the
company used when it filed. That prefix is matched to a row of the price
vendor's ticker list whose first and last price dates fit the company's
filing history, and the link is then confirmed by the vendor's own name for
the symbol. The name must be the same words after legal forms are dropped;
"First Financial Corp" does not match "First Financial Bancorp".

| Dead companies (11,269) | Count |
|---|---|
| Linked to a price history | 4,064 |
| of those, hidden because the ticker was reissued and the vendor serves only the newest owner | 336 |
| No ticker found | 7,205 |

The 7,205 are mostly small, or left before about 2015, where the vendor's
list is thin. What matters for an index is the large ones, so the report
ranks companies by reported public float each year:

| Year | Of the 500 largest, since gone | Usable price symbol | Hidden by ticker reuse | No ticker found |
|---|---|---|---|---|
| 2009 | 165 | 426 | 16 | 55 |
| 2011 | 146 | 448 | 12 | 39 |
| 2013 | 119 | 462 | 9 | 29 |
| 2015 | 99 | 476 | 8 | 15 |
| 2017 | 72 | 485 | 4 | 11 |
| 2019 | 44 | 495 | 0 | 5 |
| 2021 | 33 | 495 | 0 | 5 |
| 2023 | 20 | 497 | 0 | 3 |
| 2025 | 8 | 498 | 0 | 2 |

So on free data a 500-stock index would be missing about 15% of its names in
2009, 5% in 2015 and 1% from 2019. That is a count of names, not of index
weight; the weight figure needs the prices and is *to verify* once the
backfill is further along. "Usable" means a symbol exists, not that its
prices have been downloaded yet. A few rows have one to three names with
only an unconfirmed candidate symbol, so they do not add to 500.

**The M1 gate item "the 34-company set resolves end to end" is not met: 23
of 34.** Through `scripts/delisting_check.py`: 23 are priced to their last
day (all 13 reachable mergers, 10 failures), 5 are hidden by ticker reuse
(Monsanto, EMC, Anadarko, SunTrust, the old Diamond Offshore shares), 2 have
no price history listed (Genzyme, J.C. Penney), 2 reorganised companies have
old and new shares under one symbol (Kodak, Chesapeake), Frontier's old
shares are listed but the vendor serves a different history for the symbol,
and First Republic never filed with the SEC. The delisting year is within
one of the public record for 28 of 33 and the reason matches for 30 of 33.
The misses are bankrupt shares that kept trading over the counter for years
(Sears to 2022, MF Global to 2013), SVB, which is still quoted, and the two
reorganised companies.

What would meet it: a second source that serves a dead company's history
under a reused ticker (8 of the 11: the 5 hidden, Genzyme, J.C. Penney,
Frontier), a way to cut Kodak's and Chesapeake's series at the
reorganisation (a date from the plan's effective-date 8-K), and a bank
regulator's filings for First Republic. None of this is possible on the
current free source alone. Either the gate is restated as "every one of the
34 is priced or is a counted, explained gap" (which is met), or it waits for
a second source; see the table of alternatives below.

Not resolved, stated plainly:

- **Ticker labels before 2026-12-11 are not point-in-time.** The daily
  snapshots begin that day. For earlier dates a listed company's ticker is
  back-dated: the interval starts at the vendor's first price date and
  carries today's symbol. Meta's interval says `META` from 2012-05-18,
  although it traded as `FB` until June 2022, and there is no `FB` row at
  all. These rows are marked `link = confirmed` or `provisional`, never
  `snapshot`. The id is right; the label is today's. Anything that needs the
  ticker a stock had on a past date (matching an old news file, an old index
  list) cannot get it from this table yet. It would need a ticker-change
  history, which neither the SEC map nor the vendor list provides.
- **`security` describes each security as it is today**, not as of a past
  date: name, exchange, SIC code and type are current values (for a dead
  company, its last). The index and tax stages must not select on them as of
  a past date; only `listed`, `delisted` and the dated tables are historical.
- About 140 linked dead-company rows share their symbol with a row of the
  vendor's list that ends later and overlaps them. Frontier's `FTR` is one,
  and there the API served the other history. Each is checked against its
  dates when downloaded and refused if they do not fit, so the cost is a
  wasted request; how many will fail is *to verify* as the backfill reaches
  them.
- Old and new shares of a reorganised company are separated only when the
  vendor lists the old shares under their own symbol (30 cases). Otherwise
  the series runs straight through the reorganisation. The rule is a
  heuristic and the 30 have not been checked one by one.
- A dead company's share classes are not told apart; only classes listed
  today are separate securities.
- Why a company left is a rule over 8-K items and delisting forms: 3,245
  acquired, 653 bankrupt, 2,207 voluntary deregistrations, 5,060 "other".
- The delisting date of a linked company is its last price date. For a
  bankrupt company that is the end of over-the-counter trading, not the
  exchange delisting. 36 securities left the SEC's map during the eight days
  of snapshots while their company stayed listed (13 common, 9 warrants, 7
  preferred, the rest units and funds); they are dated to the last day seen.
- Banks that file with their regulator instead of the SEC are absent.

### Point-in-time fundamentals

15 concepts (shares outstanding, weighted shares, public float, equity, net
income, revenue, operating income, assets, liabilities, long-term and current
debt, cash, dividends paid and per share, operating cash flow), each from a
short list of XBRL tags in order of preference.

| | |
|---|---|
| Rows | 6,512,962 for 16,558 securities, from 15,056,497 raw facts |
| Reporting-period values later restated | 501,453 |
| Dropped as an unchanged repeat of an earlier filing | 6,411,339 |
| Kept out: dated after their own filing | 29,147 |
| Kept out: filed by a replaced company after its successor began | 818 |
| Acceptance time missing or a midnight placeholder | 62,531; treated as end of day and marked `accepted_estimated` |
| Companies with facts but no security | 568 |
| Build | 282 s, peak memory 1.63 GB, one process |

Each row carries the time EDGAR accepted the filing. `available` is that day
if it was a trading day and the filing arrived before 16:00 New York,
otherwise the next trading day. Half days are treated as full days: a filing
accepted between an early 13:00 close and 16:00 counts as public that day,
which is a few filings a year and errs by hours, not days. A restatement is a
later row; the earlier row stays. A company that changed its CIK has one
series: Disney's share counts run from 2009 to 2026 on one id. A test checks that the view on any day is unchanged by filings
accepted after it. Median time from period end to availability is 41 days for
a 10-Q and 78 for a 10-K.

Securities with shares outstanding by the year the period ended: 1,238 in
2009, 5,749 in 2010, 8,423 in 2011, 7,879 in 2014, 6,664 in 2019, 6,637 in
2023. Public float: 863, 2,358, 6,705, 6,697, 5,334, 5,449. So the start
date stays 2010 for share counts and 2011 for float.

Public float is misreported by a factor of 1,000 in about 1,564 filings
(reported in thousands against the rule). The table keeps what was filed; the
ranking that orders the price backfill corrects it.

### Prices and corporate actions

The Tiingo client asks for one symbol's whole history from 2000 as CSV with
eight columns (date, open, high, low, close, volume, cash dividend, split
factor). Prices are stored unadjusted; splits and cash dividends become rows
of `corporate_action` on their ex-dates, and a dead security gets a
`delisting` row the day after its last price, at its last close.

Measured on the account, 2026-12-19:

| | |
|---|---|
| One full history | 227 KB on average, 368 KB at most, not compressed in transit |
| One name lookup (used once to confirm a dead company's symbol) | 0.9 KB |
| Requests and bytes used so far | 80 requests, 11.1 MB (this session was capped at 300 requests and 300 MB) |
| Symbols in the plan | 12,162 (8,087 listed, 4,075 dead), about 2.8 GB |

The bandwidth cap binds, not the request caps: at 1.8 GB a month the whole
plan takes about seven weeks; the 2,000 largest names are 0.45 GB and take
about three days at 900 requests a day. The job fetches the largest companies first (by reported public float, dead ones
ranked by what they were), stops at its caps, and resumes on the next run.
Every request is written to a ledger before it is sent, so a rerun can never
exceed a cap, and a refusal (HTTP 429, or the vendor's text error in a 200)
stops the run and starts a cool-off. No refusal has been seen yet.

Stored so far: 190,288 daily rows for 40 securities (24 of them dead), and
1,511 corporate actions: 54 splits, 1,434 cash dividends, 23 delistings. That
is the reachable spike companies plus the largest listed names. The rest
comes from later runs of the same job, which is built to run every hour
unattended (see "Owner decisions" below).

Once every symbol has been fetched once, the same job refreshes listed
symbols, oldest first, asking only for the days since the last stored one. A
symbol is due after seven days. The report counts listed symbols stored and
how many are behind the vendor's latest day (16 stored, 0 behind today).
What an update request returns when there is nothing new has not been seen
on the live API yet: *to verify* on the first scheduled refresh.

The price tables are replaced as a whole: a new version folder is written
beside the old one and a one-line pointer is switched last, so a reader
never sees half a rebuild and one previous version is kept. A split factor
that is not positive or a negative dividend is kept out and written to a
quarantine file with the reason; none has occurred in the real data so far.

Each downloaded history is checked against the dates the vendor's own list
gives for that symbol. `FTR` failed this check: the list says 1990 to April
2020, the API returns April 2020 to June 2021, so nothing was built from it
and Frontier's old shares are unreachable.

Known issues in the price data:

- **Spin-offs and share distributions arrive as cash dividends.**
  Alphabet's 2014 class C distribution is a "dividend" of about the price
  of a share. Kansas City Southern shows one of about twice its close on
  2000-07-13; the raw file has a split factor of 1.0 on that day and the
  close falls by more than nine tenths, so nothing offsets it. It is probably the spin-off of that month combined
  with a reverse split (*to verify* against the company's filings). Seven
  cash amounts in the first 40 securities are above 10% of the prior close.
  Each is stored as given with `source = tiingo:suspect_distribution`, and
  **the return and tax stage (M6) must refuse to treat a row with that
  source as ordinary dividend income**: it has to be resolved (a spin-off
  row with the other security and a basis split, or a confirmed special
  dividend) or the security-day excluded and counted. The corporate-action
  table has no spin-off rows yet.
- **Delisting cash is the last close** only where no filing was read (14
  names, see the follow-up below); the others carry the deal terms.
- SVB's over-the-counter history has 316 missing trading days.

### Follow-up, 2026-12-20: share counts, exits and decisions from filings

Three later streams found defects in the first build, and an independent
review of the fixes found more (share counts rescaled to a wrong first
count, classes counted twice, exits on the wrong day, one wrong acquirer).
Each is fixed at the source by a stated rule; `python -m
openharvest.data.report` counts every rule by year and prints the
invariants a consumer relies on, and the figures below are from the store
on 2026-12-20 (483 priced securities; they move as the backfill continues).

**Share counts per security** (`data/shares.py`, table `share_count`).
`fundamental_pit` carries one company-level count on the issuer's first
security. The new table has one series per security and share class, from
three sources: the class-of-stock facts in the SEC's quarterly Financial
Statement Data Sets (balance-sheet counts), the undimensioned balance-sheet
count of an issuer that reports one figure, and, for large issuers that
still had no count, the cover page of each 10-K and 10-Q (`R1.htm`, one
small request per filing, cached). The company-facts archive drops every
dimensioned fact, which is why Brown-Forman, HEICO, Moog, Alphabet's class
C and others had nothing.

- A class goes to a security by label (the letter in the class member
  against the security's share class, listing name or ticker suffix), then
  by elimination when one class and one security are left. Nothing else is
  guessed. A class with no security is carried on the issuer's first listed
  security with `listed = false`: it counts toward the company's value at
  that security's price, one for one, which is an assumption (unlisted
  super-voting shares usually convert one for one; it is flagged so a
  reader can leave it out).
- An issuer with one security and several classes none of which carries its
  label (Class A and Class B, ticker with no suffix: Nike, UPS, Mastercard)
  gets the company total and no own-class count. `counts_on` says which
  basis each security has (`class` or `company`).
- A security's market value is its own class count times its own price
  (`value_shares`). A company's value is the sum over its securities of
  price times `company_shares` (the security's class plus the classes it
  carries that have no security of their own, without the classes that
  carry no economic interest).
- Plausibility, decided in filing order with nothing filed later
  (`shares.judge`). Within 1.5x of the count in force: accepted. A step
  that the filing itself states twice (cover page and balance sheet, two
  different figures) or that the public float over the price supports:
  accepted on the day. Any other step is held, and the next filing either
  confirms it (accepted from that day) or not (rejected from that day), so
  a real step nothing else supports is one filing late. A first count
  stands until the second filing; if that disagrees before anything
  confirmed the first, the second replaces it.
- Wrong units. The first build corrected a count that was 1,000 or
  1,000,000 times the count in force, which let a wrong first count rescale
  every right one after it (EOG, Crown Castle, Sanmina and others). Now a
  count is unit-corrected only when the count in force has been confirmed,
  four of the last six filings were on its scale as filed, and the filing's
  other statement shows the corrected figure. Against such a series a unit
  step with no price behind it is never taken, however often it is
  repeated, until the series as filed has moved (three filings): a filing
  in the wrong unit is wrong on every page. A count that at the day's close
  would be worth more than $10 trillion is rejected on the day; this is the
  one check a first count can fail, it needs a price, and it is what stops
  the first XBRL filings of Canadian National, Truist, EOG, Viacom, Sempra,
  Exelon, Chubb, American Electric Power and Oracle, which state the count
  a thousand or a million times too large on every page (traced: the
  figure is in the filing, not made by the parser). A count under 10,000
  shares that the filing does not repeat is rejected.
- The cover page states its unit in its heading ("shares in Millions").
  The first reader ignored it, so Alphabet's, Moody's, Prudential's and
  MSCI's cover counts were a million times too small; the reader now
  multiplies it out, and the small figures already stored were read again.
- Company count or class counts is decided again on every day from what
  was public that day (`shares.as_of`), and the company rows are always
  kept. The class counts stand when every class the issuer reported in the
  last three years has a count in force, they are not more than 200 days
  older than the company count, and their sum is within 1.25x of the
  company count or one class is within 1.1x of it; otherwise the company
  count stands. A class label that first appears in a later filing changes
  nothing before that filing.
- Nothing is counted twice. A class equal to another is left out; so is a
  class within 0.5% of the sum of the others; so is an unlettered "common
  stock" class within 20% of two or more lettered ones (the annual report
  tags the total, the quarterlies the classes, a quarter apart); so is a
  class that restates the rest when the company count says so. A lettered
  class with its own security is never treated as a total (Alphabet's class
  C was issued one for one and equals A plus B).
- Classes with votes and no economic interest (the Up-C classes of UWM,
  Symbotic and Rocket, Accenture's class X) are recorded with the sentence
  of the 10-K in `data/curated/classes.json`, kept in the table with
  `role = no_economic_interest` and left out of `company_shares`. Other
  Up-C issuers are not recorded yet and are counted in full: to verify one
  by one (the report lists issuers whose classes exceed the company count).
- A depositary share's count is in ordinary shares (`role = ads_ordinary`),
  and the ratio to the quoted share is not in any source used here, so
  `counts_on` gives `basis = ads` and no `value_shares`: count times price
  is not a market value for an ADR, and a consumer must not form one.
- Only real splits restate a count. The vendor's "split factor" also
  carries spin-off and merger adjustments (GE 1.281 in 2023, Exelon 1.402
  in 2022, DuPont 1.282 in 2017). A factor is a split when it is a whole
  number or its inverse, a ratio of whole numbers up to 12, or a stock
  dividend of 2, 3, 4, 5, 10, 15, 20, 25 or 50%; the other 43 rows keep
  `kind = split` (prices need them: the close moved by that factor) under
  the source `tiingo:adjustment_factor` and restate no share count. D.R.
  Horton's 11% stock dividend of 2001 and UGI's three for two of 2003
  (stored as 1.4925) fall on the wrong side: to verify, both before the
  first share count. Downstream: price adjustment and the backtester's
  position scaling use every `split` row, which is right (the holder's
  position is rescaled by the vendor's factor, an approximation for a
  spin-off: value that left as shares of another company is treated as
  more shares of this one); anything that restates shares outstanding must
  use `shares.split_rows`.
- A split between a count's period end and its filing may or may not be in
  the count; the reading closer to the count in force is taken and stored
  as `basis_date`. Readers restate for later splits.
- A count describing a day more than 550 days back is not in force.
- `flag` is the decision when the row became public, `final_flag` and
  `final_from` what a later filing made of it. `as_of(table, day)` reads
  the flag of that day.
- Look-ahead is checked two ways. A property test builds invented filings,
  appends later ones and checks that no earlier read changes; it covers
  `judge` and `as_of` on company-level series only. The build then cuts the
  real inputs at six dates (2011 to 2024), rebuilds, and counts securities
  whose count on that date differs from the full build: class mapping,
  roles and readers included. The quality report prints the six numbers;
  they are zero.

Coverage on 30 June of each year, common securities of the largest
issuers by public float, a count in force (own class or company total)
against the old reading (a company count no older than 550 days on the
issuer's first security): top 500, 502 of 508 against 472 in 2014, 507 of
512 against 465 in 2020, 505 of 509 against 450 in 2026; top 1,500, 1,497
of 1,516 against 1,395, 1,508 of 1,553 against 1,389, 1,505 of 1,553
against 1,343. The cover pages (10,610 filings of 232 issuers, 1,095 of
them read a second time for their unit) give 6,411 rows.

Having a count is not the same as having the right one, so the report also
checks size: for every priced issuer among the 1,500 largest of each year,
close times `company_shares` against the public float it reported. Over
5,277 issuer-years the median ratio is 1.01 to 1.03 in every year from
2010 and 40 fall outside (0.5, 25); those are listed in the report, and
most are floats filed in thousands (ratio 0.001). The band is wide because
a float leaves out insiders' shares; it catches a wrong unit, not a count
that is 20% off. A hand check of 39 large companies at three dates (111
values against market values remembered from public sources, so
approximate) has 104 within 3%. The misses that are the store's:
Accenture (1.04 to 1.24) and Schwab in 2025 (1.17), where the class count
on the balance sheet is shares issued, treasury shares included, and the
cover count is the right one; Comcast in 2014 lacks its second listed
class, which has no prices yet. **Known wrong, to fix:** when an issuer
has one class count and a company count that differ by 5 to 25%, the class
count stands and may include treasury shares.

What is still wrong at the start of a series and cannot be told on the
day: 396 series have an accepted count 300 times or more from the series
median, nearly all a first XBRL filing in the wrong unit for a security
with no price in the store (11 series belong to priced securities: Crown
Castle and Sanmina's first filings, Suburban Propane, small unlisted
classes). The next filing replaces each. As prices arrive the $10 trillion
ceiling removes the large ones; a consumer should also skip a count whose
`reason` is `first count` when the security has no price that day.

Counts held and then accepted: 8,184, usable a median of 90 days after
they were filed (nine in ten within 147). Until then `counts_on` returns
the count in force before the step, with its own `period_end` and
`available`, so a consumer can see its age. Before this rule set the same
steps were taken at once when they were unit multiples and held otherwise.

The risk stream's list of 71 counts it did not accept agrees with these
flags row for row except five: two belong to Frontier's cancelled shares
(now their own security), two to Alphabet (superseded by class counts) and
one unit error where the balance sheet of the same filing has the right
figure.

Still without a count among the 1,500 largest: issuers that tag neither
share concept and state no count per class on the cover in a form the
reader parses (Berkshire Hathaway reports equivalent class A shares in the
text), and preferred or debt lines the master types as common (Enbridge's
preferred series). To verify one by one.

**Exits.** A security whose prices stop got a `delisting` row at the last
close. For each one the completion 8-K (item 2.01) was read and the terms
recorded in `data/curated/terminal.json` with the accession number and the
sentence relied on: 17 cash mergers with the price, 25 stock or mixed
mergers with the ratio, cash part and the acquirer's id, 1 cancelled in
bankruptcy, 2 cancelled old share lines (45 entries; 44 have prices). The exit row carries the terms
under the source `sec:8-K`; the evidence is in the table
`action_provenance`.

- The exit takes effect on the trading day after the last day the shares
  traded, which is the completion date in the 8-K or the day before it,
  never the last day the vendor quoted. Of the 42 first recorded, 19 moved
  (Marathon Oil to 2024-11-22, Pioneer to 2024-05-03, Celgene to
  2019-11-21). Rows after the exit with no volume are the vendor repeating
  a close and are dropped (43 rows); a row with volume is never dropped: it
  is kept and flagged `suspect_price` (5 rows). The same holds for an ended
  security with no filing read: its repeated closes are dropped and the
  `delisting` row falls on the day after the last traded day.
- `verified: true` means the date, the terms and the counterparty were
  each read in the filing; 38 of 45 are. Not verified: Broadcom 2016,
  Kraft 2015, Mylan, Alexion, Diamond Offshore, Keenova (terms taken from
  the deal's public description, not the filing's sentence) and
  Knight-Swift.
- The acquirer is checked: `other_sid` must be a security of the company
  the filing names, listed on the exit day. Viacom's 2019 exit pointed at
  the wrong security; it now pays 0.59625 of a CBS share (the security
  that became Paramount Global, which the master ended in 2019 and now
  carries to 2025-08-06 under VIAC and PARA). The check reads zero.
- A stock merger must pay about what the target last traded at: ratio
  times the acquirer's close plus cash, within (0.95, 1.05) of the
  target's last close. 17 of the 24 built can be valued and all are inside
  (0.983 to 1.034). Kraft's holders get $16.50 a share on the exit row and
  the same amount no longer appears as a first-day dividend of Kraft
  Heinz; Kraft itself cannot be valued this way because Kraft Heinz first
  traded after Kraft's last day (against its first close the
  terms pay 1.014 times Kraft's last close). Seven name an acquirer with no prices yet, so the
  holder's proceeds cannot be valued until it is fetched: Baker Hughes
  Co, AstraZeneca, Noble, AT&T, Renasant, Viatris, and Knight into Swift.
  These are at the head of the fetch queue.
- Broadcom 2016: half the holders' consideration was cash and half shares
  by election with proration; the row pays every holder the blended terms.
  For tax that understates the gain recognised by a holder who took cash
  and overstates it for one who took shares. The row is marked to verify.
  The 2018 redomiciliation link rests on an 8-K12B: to verify.
- 13 ended names keep the last-close row (over-the-counter shares of
  bankrupt companies, Reynolds American). By last value 81% of ended
  history is settled from a filing, 9% from a filing but to verify, 10% is
  the last close.

**Wrong joins.** Where two symbols of one security both have a close on a
day and disagree (median gap above 2%), the earlier-ending symbol now keeps
those days: the later symbol's closes belong to whatever carried it before
(HRG Group and Spectrum Brands, 2,231 days). Decisions read against filings
are price rules in `data/curated/price_rules.json`: rows of another issuer
dropped (the earlier Williams Partners under WPZ, Edgewell under ENR before
the 2015 spin-off, stray CHK rows after the old shares were cancelled, a
preferred typed as common), and closes that cannot be stood behind kept
under the source `tiingo:suspect_price`. A close with no volume that jumps
outside (0.6, 1.7) and is back within three rows is flagged by rule. HRG's
2018 reverse split (0.16125, from the 8-K) is the one action added.

Shares cancelled in a reorganisation are their own security. Chesapeake's
old shares (last day 2021-02-09) and Mallinckrodt's (2022-06-16) each have
an id appended to the registry (`share_class = "old"`) with their prices
and a `worthless` exit the next day, read from the plan (old holders
received nothing; Chesapeake's received warrants for a sliver, not
modelled: to verify). The new shares start as a new listing on the
company's first id. A vendor file that holds two securities is cut by date
(`master/cancelled_shares.json`). Knight-Swift, by owner decision: no
company link. Swift's id continues (its 2017-09-11 reverse split of 0.72
is a curated action); the symbol KNX belonged to Knight before that day,
so those days go back to Knight's own security, which exits one for one
into Swift's. Neither has prices yet.

**Flagged distributions.** 72 cash amounts above 10% of the price were
flagged. Thirteen are special cash dividends (Microsoft 2004, TransDigm
2009, 2013 and 2014, Dr Pepper 2018 and eight more): curated as
`cash_dividend` under the source `tiingo:confirmed_special`, taxable as a
dividend. Only Dr Pepper's is read from a filing sentence; the other
twelve are older than the 8-Ks in the filings index and are marked to
verify. For the rest the rule is: if the close fell on the ex-date by 0.5
to 1.5 times the amount (after that day's split), value left the share,
and the row becomes a `return_of_capital` under
`tiingo:distribution_confirmed` (46 rows). **These 46 are spin-offs the
vendor wrote as cash.** The holder is paid the amount and basis falls by
it, which gets the wealth right and the tax wrong: a spin-off is not cash,
the new shares take part of the basis, and nothing is recognised. Turning
them into `spin_off` rows needs the spun company's id and the basis
split, which no source here gives; not done. If the amount is at least
the whole price and the price did not move, the row is removed (5). Seven
stay flagged (Canadian Pacific 2005, Ford 2000, Kansas City Southern 2000,
IDT 2013, Moody's 2000, TE Connectivity 2014, LyondellBasell 2019).

**Same-day split and cash.** Twelve pairs. In seven the two readings give
the same close within 1% (small stock dividends). In five they differ: the
vendor's amount fits the close as per share **after** the split for Tyco
2007, Motorola 2011, MetroPCS 2013 and DowDuPont 2019, and as per share
before the split for Windstream 2015 (restated by a curated entry, read
from prices, to verify). The backtester's default (`post_split`) is right.

**Company-id links.** Six links verified against the successor filing and
applied (Apache to APA, Avago to Broadcom Limited to Broadcom Inc., Texas
Pacific Land Trust, Sinclair, FMC Technologies to TechnipFMC); evidence in
`data/curated/company_links_evidence.json`. No security row, ticker
interval or registry entry changed; five never-listed rows of the old
filers went away. Not applied: Knight-Swift (handled as an exit, above), Ferroglobe and
ANGI (terms not found in the filings indexed: to verify). Antero Midstream
is a merger with an election (verified, recorded as an exit for when the
units are priced); Paramount Gold and Avidity are spin-offs, not links;
PDLB, Gyrodyne, ProCap and Supernus are unresolved. Five sampled ticker
reuse refusals are different companies by name and dates (not read from
filings).

**Security types.** The typing rule was one-directional (it only ever
made things common). It now reads the listing name both ways and shows
what it saw; 354 securities changed (284 common to other, 62 other to
common, 8 to preferred), 82 of them among issuers ever in a top 1,500
(44 common to other, 31 other to common, 7 to preferred), and no id
changed. Among those issuers: 3,246 common, 9 depositary, 310 preferred,
143 other, 33 units, 27 funds, 21 warrants.

**Unexplained moves.** Daily moves outside (0.6, 1.7) that no action
explains, by rule (`data/moves.py`), 270 in all: 17 are flagged closes, 1
a flagged distribution, 160 are quotes under a dollar where a cent is
several percent, 7 are last prints before an exit, 1 follows a gap. The
other 84 traded on volume. None is "taken as real" any more: 27 have an
8-K of the issuer within a day before to four days after (named in the
report), and 57 have no event found. Most of those 57 are before 2015,
where the filings index holds few 8-Ks, so "no event found" there means
not looked up, not unexplained (AIG in September 2008 is one). A close
with thin volume (2% of the 20-day median or less) that jumps and comes
back within three rows is now flagged like one with no volume; a traded
reversal on normal volume is never flagged. Three closes are flagged by
hand, to verify (IDT 2001-05-31, Canadian Pacific 2001-10-02, Liberty
Global class B 2024-11-13). A same-day split and cash amount is read as
cash per share after the split.

**Quotes under a dollar.** 160 of the 270 moves are there. Recommendation
to consumers: do not open a position in a security whose last close is
under $1, and form no return from a close under $0.10; count what that
leaves out. The store does not drop these rows.

### Second price source and reconciliation

Yahoo's chart endpoint is the only free source found that can be scripted
without a key, and it only has listed companies. Its prices come
split-adjusted, so they are un-adjusted with its own split list before
comparison. Its terms of use have not been checked against this use (*to
verify*); the owner accepted it on 2026-12-19 for private cross-checks only,
and nothing from it is published or redistributed. Sources that need a key
were read about, not tried; see the table of alternatives below.

Run on the 15 listed securities priced so far, 85,114 security-days:

| | |
|---|---|
| Closes more than 0.5% apart | 55 days (0.065%) |
| Closes more than 5% apart | 1 day (Procter & Gamble, 2000-01-24: about 7%) |
| Days in one source only | 0 |
| Splits | 28 events, 6 differences |
| Cash dividends | 918 events, 6 differences |

Every split difference is explained. Five are distributions the two sources
encode differently: Yahoo gives a split factor (GE 2019 at 1.04, Alphabet
2014 at 1.998 and 2.002, Alphabet 2015), Tiingo a cash dividend. One is
Nvidia's September 2001 split, dated to a day the market was closed by one
source and to the reopening by the other. The dividend differences are those
same distributions plus three ordinary ones (Johnson & Johnson 2000, Procter
& Gamble 2002, GE 2012) that are *to verify* against the companies' own
records.

Verdict: good enough to catch a wrong series or a missed split on listed
names, and it found the spin-off problem. It cannot say anything about dead
companies, and 15 names is a small sample; the count grows as the backfill
does.

A second check needs no second vendor: each company's reported public float
against price times reported shares on the same date. Over 437 float values
for 35 securities, dead ones included, the median ratio is 0.99. Seven are
flagged, and each is an error in the filing (a float or share count off by a
thousand or more) or a split between the two dates. None is a wrong price
series.

## Owner decisions, 2026-12-19

- **Stay on the free price tier.** The owner would pay up to $20 a month; the
  vendor's paid plan is $30, so no paid plan.
- **The backfill runs every hour** as a Windows scheduled task on the
  owner's desktop, created by the lead after this work merges. The command
  and its failure behaviour are in [agent/collector.md](agent/collector.md).
- **`data/collected/` is copied to `D:\Backups\openharvest` every night**
  by a second scheduled task (same note).
- **Yahoo is accepted for private cross-checks only,** never redistributed.

What the hourly job has to fetch for a 500-stock index: the companies that
were among the 500 largest by reported public float in any year from 2009 to
2026 number 1,287. Of those 1,138 have a usable price symbol, 1,220 symbols
in all (some companies have two). At 227 KB each that is 0.28 GB, and 1,183
of them are still to fetch. A dead company's first request is preceded by a
name lookup, so that is about 1,400 requests: 35 hourly runs of 40, under
two days with the PC on and well inside the 1.8 GB allowance. With a margin
for names near the cut (the 1,000 largest each year: 2,462 companies, 2,282
symbols, 0.52 GB, about 2,900 requests) it is a little over three days at
900 requests a day.

The queue is ordered for this: first every symbol of a company that was
among the 500 largest in any year from 2009 (best yearly rank first, the
more recent year first on a tie), then the 1,000 largest the same way, then
the rest by second-best yearly rank. The last top-500 symbol is at position
1,222 of 12,162 and the last top-1,000 symbol at 2,297. `backfill status`
prints how many of each group are fetched and remaining. A few companies are
in the first group only because of a misreported float the cleaning rule
did not catch; that costs their requests and nothing else. The whole plan is
2.8 GB: about seven weeks.

## Other sources of dead-company prices

Desk research on 2026-12-19: terms and documentation pages only, no account
opened, no key, nothing downloaded. Everything in this table is what the
vendor's own pages or third-party pages say and is *to verify* by trial
before any decision; prices and limits change.

| Source | Dead US names | History | Limits | Storage and redistribution | Verdict |
|---|---|---|---|---|---|
| Tiingo free (in use) | Yes, to the last quote, except tickers since reissued (336 companies here) | From 2000 here; longer exists | 50 requests an hour, 1,000 a day, 2 GB | Own use; no redistribution | Keep. The limits only make the first load slow |
| EODHD "EOD Historical All-World", $19.99 a month | Its pages say delisted tickers are in every package, "26,000+" US tickers "mostly from Jan 2000", end-of-day only for names delisted before 2018 | "30+ years" | 100,000 requests a day | Personal plan: store and analyse for private, non-commercial use; no redistribution or display. What happens to stored data after cancelling is not stated | **The one candidate worth a month's trial.** Its FAQ says a delisted company whose ticker was reissued keeps its history under a marked symbol (`ACR_old.US` is its example), which is exactly the gap here. Not confirmed on the live API, and whether prices come unadjusted with split and dividend lists needs checking. One month would cover the reused-ticker names and give a second source for every dead company |
| EODHD free | Same catalogue | One year only | 20 requests a day | Same | No use for dead companies: one year of history |
| Alpha Vantage free | A list of delisted symbols with dates exists (`LISTING_STATUS`); whether their prices are served is not documented | Full daily history and adjusted prices are premium | 25 requests a day | Not read | No. The free key gives 100 days per symbol; the cheapest paid plan is $49.99 a month |
| Polygon, now Massive, free "Basic" | Not stated | Two years | 5 requests a minute | Not read | No. Two years cannot reach a company that died in 2012. Paid plans with long history cost more than $20 (*to verify*) |
| Nasdaq Data Link free tables | The free WIKI prices table stopped updating in 2018 and is reported withdrawn | To 2018 | Free key | Was public-domain style; *to verify* | No for current use. An archived copy could cross-check 2000-2018 if one with a clear licence is found |
| Sharadar prices (sold on Nasdaq Data Link) | Yes, described as free of survivorship bias from 1998 | 1998 on | Bulk download | Personal licence; no redistribution | The best-regarded fit, but third-party pages put it at $39 a month or more for long history. One page mentions a cheaper five-year tier, which would not reach 2010. Above the budget unless that is wrong: *to verify* on the vendor's page |
| Stooq | Had US delisted files | Long | Downloads now sit behind a browser check | Unclear | Dropped. The project does not work around the check |
| Kaggle and Hugging Face mirrors | The common Kaggle sets hold only tickers trading when they were scraped. One Hugging Face set may include dead names | Varies | Bulk file | Licences are "other" or unstated; most are scrapes of a vendor whose terms forbid redistribution | No. Unknown provenance and no right to rely on them |
| SEC filings | No prices at all. Year-end public float and share counts give one implied price a year | 2009 on | None | Public | Already used, as a sanity check on price levels (median ratio 0.99) |

Verdict: nothing free does better than the source in use. The only thing
under $20 that might close the reused-ticker gap is one month of EODHD, and
the claim it rests on is unverified. The cheapest honest test is its free
key: 20 requests a day is enough to ask for five or six of the hidden names
(`MON_old`, `EMC_old` and so on) and see whether last year's window is even
defined for a company that died in 2018. That needs an account, so it is the
owner's call. The 7-day trial the owner mentioned at another data vendor was
not looked at: its product is options flow, not delisted daily history (*to
verify*).

## The survivorship problem

A backtest that only knows today's stocks overstates returns and understates
the losses available to harvest, because failed companies are missing.
Free data handles the two halves of this differently:

- **Which companies existed** is recoverable. EDGAR identifiers are permanent
  and filings of dead companies stay online, so the universe and the shares
  outstanding can be point-in-time.
- **Their prices** are the hard part. Free sources often drop a ticker when it
  delists.

Where the store stands, 2026-12-20 (generated by the quality report). Of
the 500 largest issuers by public float on 30 June of the year:

| Year | Listed that day | With prices | Ended since | Ended, with prices |
|---|---|---|---|---|
| 2010 | 444 | 227 | 93 | 24 |
| 2015 | 479 | 265 | 76 | 32 |
| 2020 | 491 | 265 | 35 | 11 |

(The rest of each 500 are floats of filers with no security listed that
day: subsidiaries, earlier filers of a renamed company, misreported
floats.) **A backtest run on the store today is survivor-biased:** it
holds about a quarter to two fifths of the companies that later ended and
about half of all of them, and the missing ones are not a random half. It
stays so until "ended, with prices" is close to "ended since". Results
from before then are for testing the machinery, not for reporting.

The price vendor's free tier serves 500 distinct symbols a month, which
was reached on 2026-12-20 at 483 securities. Owner decision: no paid plan.
The backfill asks for nothing more until the first of the month (it
records the refusal, reports the resume date, and takes no cool-off for
it), then fetches in this order: acquirers named by a stock merger and
not priced, ended companies among the top 500 of any year, the rest of
the top 500 (each by the number of years it was there), then the top
1,000, then everything else. About 740 top-500 symbols remain: two
months. Until then updates of the 480 symbols held compete with new ones
for the same 500, so in a month the job spends on new symbols first and
refreshes only symbols it has already been served that month. Whether the
vendor counts by calendar month is to verify on 2027-01-01.

The plan, in order of preference:

1. Take delisted price history from whichever source has it, reconciled across
   sources where more than one does.
2. Where the price history ends early but the exit is known (a Form 25, a
   merger filing), book the exit at the deal terms read from the filing,
   and at the last close where nothing was read, and flag the stock.
3. Where nothing exists, leave the stock out and **count it**: the share of
   index weight and of stock-months missing, by year. Results are reported with
   and without the affected periods.

## The forward collector

Free historical data has gaps that cannot be fixed after the fact, but data
collected from today onward has none. A small nightly job will snapshot:

- the full listed-symbol directories (running),
- the price vendor's ticker list with first and last price dates (running),
- the SEC's map of company number to ticker and exchange (running),
- end-of-day prices and corporate actions for every US common stock (not
  possible on the free tier's bandwidth; prices come from the resumable
  backfill instead, which refreshes each listed symbol about weekly),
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
