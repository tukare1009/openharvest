# Status

Updated 2026-12-11.

## Built

- Phase 0: design, data plan, phased plan.
- Phase 1: `ledger.py` (buy, sell, split, wash-sale rule), `selection.py`
  (FIFO, LIFO, HIFO, MIN_TAX, explicit picks), `tax.py` (unlimited and netted
  conventions), `synthetic.py`, `examples/naive_harvest.py`. 42 tests pass.

## Next

1. Phase 2 feasibility spike (see `docs/plan.md`): delisted-company coverage in
   EDGAR and in each price source. Nothing in `docs/data.md` marked "to
   verify" has been tested.
2. Start the forward collector early; it only gains value by running.
3. Check the tax citations in `docs/tax-rules.md` against primary sources.

## Open questions for the owner

- Tiingo API key: needed for phase 2. Goes in `.env`.
- Where the nightly collector should run (it must be an always-on machine).
- GitHub remote: none yet. `gh` auth for the owner's account was invalid on
  2026-12-11 and needs `gh auth login` first. Private only until cleared.

## Not verified

- The CI workflow in `.github/workflows/ci.yml` has never run (no remote).
- Prior-art search used web search only; GitHub's API was timing out.
