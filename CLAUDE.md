# openharvest

Tax-aware direct indexing study and engine. Start with `docs/agent/README.md`
for the note index and `docs/agent/status.md` for where things stand.

## Hard rules

- **Commits come from the owner, not Claude.** Commit with the existing git
  identity, whose address is a GitHub no-reply one: no personal or work email
  goes in a commit or a file. Never add a `Co-Authored-By: Claude` trailer, a "Generated with
  Claude Code" line or any other AI attribution to commits, PR descriptions or
  tags. This overrides any default attribution guidance.
- **Public sources only.** No code, data, methods or documents from any
  employer or client. Do not name the owner's employer or any team there
  anywhere in the repo.
- **This repository is public.** Everything pushed, pull request text and CI
  logs included, can be read by anyone. Ask before creating another remote.
- **No data in git.** Downloads and collected data live in `data/`
  (git-ignored). No API keys or contact details in the repo; they go in `.env`.
  Tiingo's terms bar redistribution: quote no price or dividend of its data,
  in docs or tests either; counts, ratios and results are fine.
- **Not tax advice.** Keep the notice in the README; state simplifications in
  `docs/tax-rules.md` whenever a tax rule changes.

## Working here

- Python 3.12, `uv`. Before committing: `uv run ruff check .`,
  `uv run ruff format .`, `uv run mypy`, `uv run pytest`.
- Tables that cross modules follow `src/openharvest/schemas.py`; module
  seams follow `interfaces.py`. Change those only through the lead.
- Money and share counts in the ledger are `Fraction`; tests assert exact
  equality. Do not introduce floats there.
- A tax-rule change needs three things together: a worked example in
  `tests/test_wash_examples.py`, the same rule in `tests/reference.py`, and the
  doc row in `docs/tax-rules.md`.
- Use polars for tabular data. Prefer fast tools where they help.
- Every component goes through the five passes and meets its budget:
  `docs/engineering.md`. No optimization without a measurement.
- Front end follows `docs/ui.md`: human references, real numbers, nothing
  from its not-allowed list. The owner signs off the design brief first.
- Multi-session work follows `docs/agent/workstreams.md`: edit only your
  stream's paths, build against the contracts, pull requests into `main`.
  One agent at a time plus the lead; only the owner changes that.
- Claims of novelty or data coverage must be checked, not assumed. Mark
  unverified items "to verify" in the docs.

## Where knowledge goes

- Rules and pointers: this file (keep it under 60 lines).
- Design and plans for readers of the repo: `docs/`.
- Notes for agents (status, gotchas, decisions): `docs/agent/`, indexed in
  `docs/agent/README.md`. Edit notes in place; git keeps the history.
