# Tax rules the ledger models

This describes a simulation model of US federal rules for one taxable account.
It is not tax advice, and it simplifies real law. Citations are from memory of
the standard sources and **must be checked against the primary texts before
the write-up is published** (tracked in [plan.md](plan.md)).

## Lots and holding period

- Each purchase creates a lot with a cost basis (price times shares, plus fees).
- The holding period starts the day after purchase. A sale is long-term when
  the shares were held more than one year: shares bought on 2 January are
  long-term from 3 January of the next year. (IRC §1222; IRS Pub 550.)
- Sale fees reduce proceeds.

## Wash sales

The rule (IRC §1091; Treas. Reg. §1.1091-1 and §1.1091-2; IRS Pub 550): a loss
is disallowed if substantially identical stock is bought within 30 days before
or after the sale. The disallowed loss is added to the basis of the
replacement shares, and their holding period includes that of the shares sold
(IRC §1223).

How the ledger applies it:

| Point | Behaviour |
|---|---|
| Window | Purchases from 30 days before to 30 days after the sale date, inclusive |
| Partial replacement | If fewer replacement shares than loss shares, the loss is disallowed pro rata by share |
| Matching order | Loss sales are matched oldest first; replacement shares are matched in order of purchase |
| One use each | A replacement share absorbs one disallowed loss and cannot be matched again |
| Basis | The disallowed loss is added to the matched replacement shares, which become a lot of their own |
| Holding period | The replacement lot's holding start moves back by the number of days the sold shares were held |
| Same purchase | Selling part of a single purchase at a loss is not treated as washed by the rest of that purchase (understood to follow Rev. Rul. 56-602) |
| Deferral, not loss | When replacement shares are finally sold with no new purchase nearby, the deferred loss is recognized |
| Year boundary | A January purchase can disallow a December loss, so a year's figures are final 30 days after its last sale |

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
- **One account.** Purchases in a spouse's account or an IRA, which the real
  rule covers, are outside the model.
- **Stock only.** Options, short sales and contracts to acquire are not modelled.
- **Splits** restate share counts, including the unmatched shares of a loss
  sale that is still inside its 30-day window.

## Turning results into tax

Two conventions, because the choice drives measured tax alpha:

- **Unlimited offset:** every loss offsets a gain of the same character
  elsewhere in the investor's finances. Tax is rate times net result, by
  character. Most published direct-indexing studies assume this.
- **Stand-alone account:** short- and long-term results net against each
  other; a net loss offsets at most $3,000 of ordinary income a year; the rest
  carries forward keeping its character. (IRC §1211, §1212.)

Default rates are the top federal brackets with the 3.8% net investment income
tax: 40.8% short-term, 23.8% long-term, 37% on the ordinary-income offset.
They are inputs; the study will report results across brackets.

## How it is tested

- `tests/test_wash_examples.py`: one worked example per rule above, including
  the example in IRS Pub 550 (buy for $1,000, sell for $750, rebuy for $800:
  $250 disallowed, new basis $1,050).
- `tests/test_properties.py`: laws that hold for any trade sequence. Shares and
  dollars are conserved exactly; wash sales defer losses but never destroy
  them; no purchase near a loss means no disallowance; results scale with
  price and quantity; symbols do not interact.
- `tests/test_differential.py`: the ledger must agree exactly with
  `tests/reference.py`, a separate model that tracks every share individually.
- Mutation check: eight deliberate rule-breaking edits to the ledger were each
  caught by at least one test.
