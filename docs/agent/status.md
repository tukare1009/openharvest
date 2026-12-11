# Status

Updated 2026-12-11.

## Built

- Phase 0: design, data plan, phased plan.
- Phase 1: `ledger.py` (buy, sell, split, wash-sale rule), `selection.py`
  (FIFO, LIFO, HIFO, MIN_TAX, explicit picks), `tax.py` (unlimited and netted
  conventions), `synthetic.py`, `examples/naive_harvest.py`.
- Phase 2 so far: `scripts/feasibility_spike.py` (results in `docs/data.md`)
  and `collect.py`, the forward collector, with keyless sources only. First
  snapshot taken 2026-12-11 into `data/collected/`; scheduled nightly on the
  owner's PC. `scripts/tiingo_check.py` confirmed dead-company prices. 47 tests pass.

## Next

The plan was expanded on 2026-12-11 into milestones M0-M10 with gates
(`docs/plan.md`), an engineering standard with budgets (`docs/engineering.md`),
a front-end standard (`docs/ui.md`) and a multi-session operating note
(`workstreams.md`). Nothing in M0 has been started.

1. M0, lead session alone: contracts (`schemas.py`, `docs/contracts.md`),
   seam protocols with synthetic implementations, synthetic factor market,
   benchmark harness and ledger baselines, CI hardening, pull-request flow.
2. Wave 1: data (M1), engine (M2) and the UI design brief.

## Open questions for the owner

- Backup location for `data/collected/` (see `collector.md`).
- Whether to pay for a price plan for a month or two. The free tier's symbol
  cap is unverified and is the main schedule risk.
- Settled 2026-12-11: one agent at a time plus the lead.
- Sign-off on the UI design brief once it exists.
- GitHub remote: private at github.com/tukare1009/openharvest (created 2026-12-11).
  Stays private until the owner confirms the policy check. Going public shows
  the full commit history and dates.

## Gotchas

- `.env` holds `TIINGO_API_KEY` and `OPENHARVEST_SEC_UA` (the owner approved
  that contact for SEC requests only). Never print or commit either.
- Shell-passed text turns a backslash-n into a real newline. Edit source files
  with the editor, not with inline shell patches.
- `www.sec.gov` rejects clients with no declared contact; `data.sec.gov` does not.
- Stooq is behind a browser check. Do not try to get around it.

## Not verified

- Prior-art search used web search only; GitHub's API was timing out.
