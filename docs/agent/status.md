# Status

Updated 2026-12-11.

## Built

- Phase 0: design, data plan, phased plan.
- Phase 1: `ledger.py` (buy, sell, split, wash-sale rule), `selection.py`
  (FIFO, LIFO, HIFO, MIN_TAX, explicit picks), `tax.py` (unlimited and netted
  conventions), `synthetic.py`, `examples/naive_harvest.py`.
- Phase 2 so far: `scripts/feasibility_spike.py` (results in `docs/data.md`)
  and `collect.py`, the forward collector, with keyless sources only. First
  snapshot taken 2026-12-11 into `data/collected/`. 47 tests pass.

## Next

1. Get a Tiingo key and test what it really returns for the dead companies in
   the spike (prices, splits, dividends, request caps).
2. Schedule the collector nightly once the owner says which machine.
3. Build the security master keyed by CIK, with a ticker-history table
   (see the spike findings in `docs/data.md`).
4. Check the tax citations in `docs/tax-rules.md` against primary sources.

## Open questions for the owner

- Tiingo API key: needed for phase 2. Goes in `.env`.
- Where the nightly collector should run (it must be an always-on machine).
  The snapshots in `data/collected/` are irreplaceable once they build up, so
  that folder needs a backup too.
- A contact string for the SEC User-Agent, needed for bulk files on
  www.sec.gov. Do not send the owner's email without asking him.
- GitHub remote: private at github.com/tukare1009/openharvest (created 2026-12-11).
  Stays private until the owner confirms the policy check. Going public shows
  the full commit history and dates.

## Gotchas

- `www.sec.gov` rejects clients with no declared contact; `data.sec.gov` does not.
- Stooq is behind a browser check. Do not try to get around it.
- Multi-line text edits through `sed` break on Windows; use the editor.

## Not verified

- Prior-art search used web search only; GitHub's API was timing out.
