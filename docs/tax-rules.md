# Tax rules the ledger models

This describes a simulation model of US federal rules for one taxable account.
It is not tax advice, and it simplifies real law.

Every rule below carries a status. **Verified** means the cited text was read
on the date given, at the URL given in [Sources](#sources), and says what the
row says. **To verify** means it was not confirmed against a primary source;
the row says what is missing. Reading a statute is not the same as knowing how
it is applied, and nobody qualified has reviewed this document.

## Lots and holding period

| Rule | Behaviour | Source and status |
|---|---|---|
| Lot | Each purchase creates a lot with a cost basis: price times shares, plus fees. Sale fees reduce proceeds. | Pub 550, "Basis of Investment Property". To verify: the fee treatment was not read in the text. |
| Which shares are sold | The caller names lots, or picks a method (FIFO, LIFO, HIFO, lowest tax). Average cost is never used. | Verified 2026-12-18, Pub 550, "Identifying stock or bonds sold": specific shares if identified, otherwise the earliest acquired; average basis only for certain fund and dividend-reinvestment shares. Whether a broker would accept each method as an adequate identification is outside the model. |
| Holding period | Counted from the day after purchase. Long-term means held more than one year: shares bought on 2 January are long-term from 3 January of the next year. | Verified 2026-12-18, IRC §1222(1)-(4) ("more than 1 year") and Pub 550, "Long-term or Short-term" ("begin counting on the date after the day you acquired the property"). |

## Wash sales

A loss is disallowed if substantially identical stock is bought within 30 days
before or after the sale. The disallowed loss is added to the basis of the
replacement shares, and their holding period includes that of the shares sold.

| Point | Behaviour | Source and status |
|---|---|---|
| Window | Purchases from 30 days before to 30 days after the sale date, inclusive | Verified 2026-12-18, IRC §1091(a): "within a period beginning 30 days before the date of such sale or disposition and ending 30 days after such date"; Treas. Reg. §1.1091-1(a) calls it the 61-day period. |
| What counts as buying | A purchase. Shares received in a stock merger or a spin-off are not bought and are never replacement shares, though they keep their old purchase date | Verified 2026-12-18, IRC §1091(a): acquired "by purchase or by an exchange on which the entire amount of gain or loss was recognized by law"; Treas. Reg. §1.1091-1(f). That an exchange under §354 or a §355 distribution is therefore outside the rule is this model's reading of those words. |
| Shares received with cash in a merger | Treated like the row above: never replacement shares, whatever gain the cash made taxable. | To verify. §1091(a) counts "an exchange on which the entire amount of gain or loss was recognized". In a §356 exchange a lot whose gain is no more than the cash has all of its gain recognized, so the shares received for that lot may count as acquired and could be replacement shares for a loss on the acquirer sold within 30 days. The model does not do this. Worked case: lot `b` in `test_cash_and_stock_merger_with_a_fractional_ratio` (gain 293, cash 500). |
| Partial replacement | If fewer replacement shares than loss shares, the loss is disallowed pro rata by share | Verified 2026-12-18, Treas. Reg. §1.1091-1(c) and (h) Example 2 (100 sold, 75 bought back: the loss on 75 is disallowed); Pub 550, "More or less stock bought than sold". |
| Matching order | Loss sales are matched oldest first; replacement shares are matched in order of purchase | Verified 2026-12-18, Treas. Reg. §1.1091-1(b) (losses in order of disposition), (c) and (d) (acquisitions "in accordance with the order of their acquisition"). |
| One use each | A replacement share absorbs one disallowed loss and cannot be matched again | Verified 2026-12-18, Treas. Reg. §1.1091-1(e). |
| Basis | The disallowed loss is added to the cost of the matched replacement shares, which become a lot of their own | Verified 2026-12-18, IRC §1091(d) and Treas. Reg. §1.1091-2(a), which state it as the old basis adjusted by the difference between the two prices; that is the same number. Pub 550, "Wash Sales", Example 1. |
| Holding period | The replacement lot's holding start moves back by the number of days the sold shares were held | Verified 2026-12-18, IRC §1223(3); Pub 550, "Holding Period", "Wash sales". Counting it in days is this model's implementation. |
| Same purchase | Selling part of a single purchase at a loss is not treated as washed by the rest of that purchase | Rev. Rul. 56-602, 1956-2 C.B. 527. To verify: the ruling's full text was not read. A research-service excerpt and a practitioner article (The Tax Adviser, March 2012) both describe it as allowing the loss on a bona fide sale made to reduce holdings within 30 days of the purchase. |
| Deferral, not loss | When replacement shares are finally sold with no new purchase nearby, the deferred loss is recognized | Follows from the basis rule above. |
| Year boundary | A January purchase can disallow a December loss, so a year's figures are final 30 days after its last sale | Follows from the window. |

## Dividends and distributions

| Event | Behaviour | Source and status |
|---|---|---|
| Cash dividend | The amount is recorded as income on the shares held that day. Basis does not change. | Verified 2026-12-18, IRC §301(c)(1). |
| Qualified or ordinary | **Not classified.** The test is: the shares were held more than 60 days during the 121-day period that begins 60 days before the ex-dividend date, counting the day of disposal but not the day of purchase, and less any days on which the risk of loss was reduced. It looks up to 60 days past the ex-dividend date, so it cannot be decided when the dividend is paid, and it needs the dividend followed lot by lot until those shares are sold. | Test verified 2026-12-18, Pub 550, "Qualified Dividends", "Holding period". Out of scope for the ledger; whoever taxes dividends must choose a rate. To verify: whether a holding period carried over by a wash sale counts toward the 60 days. |
| Return of capital | The cash reduces each lot's basis, share for share. Cash beyond a lot's basis is a gain on that lot, long- or short-term by the lot's holding period. | The treatment of one lot is verified 2026-12-18: IRC §301(c)(2) and (c)(3)(A); Pub 550, "Nondividend Distributions", "Basis adjustment". Spreading the cash over the lots share for share is this model's choice, to verify. It assumes the shares the cash was paid on are known, which holds for a per-share distribution on shares held in one account. Where they cannot be identified, Pub 550 (same paragraph) says to "reduce the basis of your earliest purchases first". The two differ when lots have different basis. In `test_return_of_capital_above_basis_is_a_gain_lot_by_lot` $100 is paid on a lot with basis $20 and a lot with basis $100: the model reports a $30 gain and leaves basis of $0 and $50; earliest-first would report no gain and leave $0 and $20. |
| Stock dividend | Not income. Each lot's basis is spread over its old and new shares, and the new shares take the old shares' holding period. This is a split of one plus the rate, and `split` is what runs. | Verified 2026-12-18, IRC §305(a), §307(a), §1223(4); Pub 550, "Stocks and Bonds" ("divide the adjusted basis of the old stock by the number of shares of old and new stock") and "Holding Period", "Stock dividends". The taxable cases in §305(b) are not modelled. |
| Split | Share counts are restated; basis and holding period are unchanged. The unmatched shares of a loss sale still inside its window are restated too. | Verified 2026-12-18, Pub 550, "Stock splits" (basis as for stock dividends). Restating a pending loss is this model's implementation: it applies when the split is dated no more than 30 days after the sale, and a sale older than that is never restated, whatever happened in between (`test_a_split_restates_a_loss_sale_only_while_its_window_is_open`). |

## Reorganizations

| Event | Behaviour | Source and status |
|---|---|---|
| Cash merger | Every lot is sold at the cash price on the effective date. The wash-sale rule applies to the losses as to any sale. | A cash sale under the general rule; §1091(a) covers "any sale or other disposition". To verify: no source specific to cash mergers was read. |
| Stock merger | No gain or loss. Each lot moves to the acquirer's symbol at the exchange ratio with its basis, purchase date and holding period. | Verified 2026-12-18, IRC §354(a)(1) (no gain or loss), §358(a)(1) (same basis), §1223(1) (holding period); Pub 550, "Corporate reorganizations". Whether a given merger qualifies as a reorganization is a fact about the deal; the caller decides, and a taxable stock deal is a `cash_merger` followed by a `buy`. |
| Cash in lieu of a fractional share | When a price is given, the fractional part of the shares received is sold at that price, oldest lot first, as an ordinary sale. | Rev. Rul. 66-365 (cash paid to round off fractions is payment in exchange for the fractional share). To verify: read only in a search summary, not in full. Pub 550, "Fractional shares", verified 2026-12-18, says the same for stock dividends. "Oldest lot first" is this model's choice. A loss on the fraction is a loss on a sale of the acquirer's stock, so it is wash-matched like one: against shares of the acquirer bought directly in the 30 days before (and still held) or after. The shares received in the merger itself are not replacements. |
| Cash-and-stock merger | Lot by lot: the gain realized is the value of the stock received plus the cash, less basis. A gain is recognized up to the cash; a loss is not recognized. New basis is the old basis, less the cash, plus the gain recognized. Holding period carries over. | Verified 2026-12-18, IRC §356(a)(1) and (c), §358(a)(1); Pub 550, "Money or other property received". Verified 2026-12-19, Treas. Reg. §1.358-2(a)(2)(ii): unless the terms of the exchange say which shares the cash is paid for (and are economically reasonable), "a pro rata portion of the 'other property' and money received" is treated as received for each share surrendered, which is the even spread the model uses; terms that say otherwise are not modelled. To verify: that gain under §356 is likewise figured share by share (Treas. Reg. §1.356-1 was not read), and the case where the cash is taxed as a dividend under §356(a)(2), which the model ignores. Worked with a fractional ratio in `test_cash_and_stock_merger_with_a_fractional_ratio`. |
| Spin-off | A given fraction of each lot's basis moves to a new lot of the child; the rest stays. The child lot has the parent lot's purchase date and holding period. | Verified 2026-12-18, IRC §355(a)(1) (nothing recognized), §358(c) with (b) (basis allocated), §1223(1)(B) (holding period); Pub 550, "Corporate reorganizations", Example 2 (a stated percentage of the old basis). The fraction is an input: issuers publish it, and the model does not derive it from prices. Cash in lieu of fractional child shares is not modelled; fractions stay in the lot. |
| Ticker change | A rename. Lots, loss sales still inside their window, past realizations and dividends all move to the new symbol, and the security joins the identity group of its new symbol. | Not a tax event. The new symbol must not be in use. |
| Delisting | Every lot is closed at a given terminal value per share, as a sale on the given date. | The general rule for a sale. The terminal value is the caller's assumption about what a holder got. |
| Worthless security | Every lot is closed at zero. Long- or short-term is judged as if sold on 31 December of that year; the realization is dated the day given. | Verified 2026-12-18, IRC §165(g)(1) ("on the last day of the taxable year"); Pub 550, "Worthless Securities". A calendar tax year is assumed. So the record's date and its character disagree on purpose: `sold` is the day given, `long_term` is judged to 31 December. Anything that reads realizations must use the stored `long_term` flag and not work it out again from the dates. To verify: whether the wash-sale rule reaches a worthlessness loss; the model applies it, measuring the window from the day given. When such a loss is washed into replacement shares (bought shortly before, or shares of another member of the identity group), the holding period added to them counts days up to the day given, not to 31 December. |

## Simplifications

- **Earlier purchases count only while still held.** A purchase in the 30 days
  before a loss sale is a replacement only to the extent its shares are still
  open after the sale. Shares bought and already sold again are ignored. This
  matches common broker practice and keeps the basis adjustment well defined;
  the literal rule may reach further.
- **"Substantially identical" is a lookup.** By default each symbol is only
  identical to itself. A mapping can group symbols, for example two share
  classes of one company. Whether two different funds or stocks are
  substantially identical is a legal judgement the model does not make.
- **One account.** Purchases in a spouse's account, a controlled corporation or
  an IRA, which the real rule covers (Pub 550, "Wash Sales"), are outside the
  model.
- **Stock only.** Options, short sales and contracts to acquire are not modelled.
- **Loss sales do not follow a security through a merger or spin-off.** A loss
  on the target that is still inside its window stays with the target's symbol
  and is not washed by buying the acquirer. A pending loss on a parent is not
  restated for a spin-off.
- **Shares received in a merger or spin-off keep their purchase date.** The
  date is used for their age and holding period only; see "What counts as
  buying" above.
- **A wash-sale adjustment is the last part of a basis to be used.** When cash
  comes out of a lot's basis (return of capital, cash in a merger), the part
  of the basis that is a disallowed loss is reduced only after the rest. Basis
  is one number in law; this only decides how much of it the ledger still
  labels as deferred loss.
- **History is restated on a ticker change.** Past realizations and dividends
  show the current symbol.
- **Dividends are not classified** as qualified or ordinary (see above).
- **No state taxes, no alternative minimum tax, no foreign securities.**

Two more are the backtester's, made where the price store has no row or no
price for what really happened. The ledger books what it is told; the
simplification is in what the backtester tells it (`docs/backtest.md`).

- **A vendor price factor above 1 is booked as a return of capital.** Where
  the price vendor adjusted its series for value that left a share (a
  spin-off or a distribution in kind with no row of its own), the holder is
  paid `last close x (1 - 1/factor)` in cash per share and basis falls by
  it. Wealth is exact at the vendor's valuation. The tax is not what
  happened, and the bias has two directions. Later: the real holder received
  shares with a share of the old basis and their own later gain or loss, and
  here that company's subsequent gain is never taxed and its loss never
  harvested (deferral, and one name fewer to harvest). Sooner: on a lot whose
  basis is below the amount, the excess is a gain recognized that day, which
  a tax-free spin-off (IRC §355) would not have recognized. The amount is
  not income, so no dividend tax is charged on it; where the real
  distribution was taxable as a dividend, tax is understated. Not extended
  to factors under 1, which restate the share count instead (and are listed
  in the run manifest, since some are wrong: `docs/backtest.md`). 35 such
  rows on the stored panel of 459 stocks. To verify case by case against
  filings before any after-tax result is quoted.
- **A stock merger into an acquirer with no stored prices is booked as a
  sale.** The holder is cashed out at `ratio x stated price + cash`, or at
  the target's last close when no price is stated, and every lot realizes
  its gain or loss that day. The real exchange was in most cases a
  reorganization with no gain or loss recognized (IRC §354, §358, as the
  stock-merger row above), though an exchange into a foreign acquirer can
  be taxable (IRC §367(a); to verify per deal). Direction of bias: gains
  are taxed years early for every strategy alike, which lowers after-tax
  growth for all of them and understates the benefit of deferral; a loss
  realized this way is a harvest no strategy chose and the never-sell
  baseline gets it too, which narrows the measured gap between harvesting
  and not. Each is counted and listed in the manifest
  (`mergers_cashed_out`); 7 on the stored panel. It ends when the data
  layer carries the acquirers' prices.

## Turning results into tax

Two conventions, because the choice drives measured tax alpha:

- **Unlimited offset:** every loss offsets a gain of the same character
  elsewhere in the investor's finances. Tax is rate times net result, by
  character. Most published direct-indexing studies assume this.
- **Stand-alone account:** short- and long-term results net against each
  other; a net loss offsets at most $3,000 of ordinary income a year, short-term
  loss first; the rest carries forward keeping its character. Verified
  2026-12-18, IRC §1211(b) ($3,000, or $1,500 married filing separately, which
  the model does not use) and §1212(b)(1) and (2).

Default rates are the top federal brackets with the 3.8% net investment income
tax: 40.8% short-term, 23.8% long-term, 37% on the ordinary-income offset.
They are inputs; the study will report results across brackets. To verify: the
rates themselves were not checked against a current-year source.

## How it is tested

- `tests/test_wash_examples.py` and `tests/test_corporate_actions.py`: one
  worked example per rule above with hand-checked numbers, including the
  example in IRS Pub 550 (buy for $1,000, sell for $750, rebuy for $800: $250
  disallowed, new basis $1,050).
- `tests/test_properties.py`: laws that hold for any sequence of events. Shares,
  basis and cash are conserved exactly; wash sales defer losses but never
  destroy them, through every kind of event; no purchase near a loss means no
  disallowance; results scale with price and quantity; symbols do not interact.
- `tests/test_differential.py`: the ledger must agree exactly with
  `tests/reference.py`, a separate model that tracks every share individually,
  on generated streams of every event type.
- `tests/test_export_incremental.py`: the array export the optimizer reads must
  equal one rebuilt from nothing after every event.
- Mutation checks: deliberate rule-breaking edits are each caught by at least
  one test. The list for the corporate-action rules is in `docs/agent/engine.md`.

## Sources

All read 2026-12-18.

| Source | Where |
|---|---|
| IRC §165, §301, §305, §307, §354, §355, §356, §358, §1091, §1211, §1212, §1222, §1223 | `https://www.law.cornell.edu/uscode/text/26/<section>` (Legal Information Institute's copy of the US Code) |
| Treas. Reg. §1.1091-1, §1.1091-2 | `https://www.law.cornell.edu/cfr/text/26/1.1091-1`, `https://www.law.cornell.edu/cfr/text/26/1.1091-2` |
| Treas. Reg. §1.358-2 | `https://www.law.cornell.edu/cfr/text/26/1.358-2` |
| IRS Publication 550 (2025), Investment Income and Expenses | `https://www.irs.gov/publications/p550` |
| Rev. Rul. 56-602 (not read in full) | excerpt at `https://www.taxnotes.com/research/federal/irs-guidance/revenue-rulings/rev.-rul.-56-602/d1kt`; discussed in `https://www.thetaxadviser.com/issues/2012/mar/casestudy-mar2012/` |
| Rev. Rul. 66-365 (not read in full) | search summary only |

The statute and regulation texts were read on the Legal Information
Institute's site, not on an official government site, and through a tool that
returns excerpts and summaries rather than whole pages. Section numbers and
the quoted words were checked; surrounding conditions and cross-references
were not read exhaustively.
