# Study (M8): running it, rebuilding it, moving it to real data

Reader-facing write-up: `docs/study.md`. Design fixed before the runs:
`src/openharvest/study/design.py` (`FULL`, `QUICK`). Site: `web/src/pages/study/`.

## Commands

All from the repo root; `--preset` is `full` (default) or `quick`; the folder
defaults to `data/study/<preset>` (git-ignored).

| Step | Command | What it writes |
|---|---|---|
| Everything | `uv run python -m openharvest.study build --preset P` | runner runs, custom runs, every figure, `web/.study/` |
| Runner grid only | write `design.runner_spec(FULL).to_json()` to a file, then `... study run data/study/full --spec FILE --workers 6` | `runs/<id>/`, `attempts.jsonl` |
| Custom runs (results 4, 5b) | `... study custom --preset P --workers 6` | `runs/<id>/` with the same manifest |
| One figure | `... study tax-alpha` (`decay`, `name-cap`, `onboarding`, `risk-accuracy`, `sensitivity`, `calibration`) | `results/<name>/{data.json,*.parquet,manifest.json}` |
| Figures only | `... study build --preset P --no-runs` | all `results/` and the site data |
| Site data | `... study site --preset P --out web/.study` | `site.json`, `manifests/` |
| Write-up | `... study doc --preset P` (`--check` fails on drift) | fills `<!-- gen -->` and `<!-- n -->` markers in `docs/study.md` |
| Check the figures | `... study verify --preset P` | nothing: rebuilds every figure from the runs in memory and lists where `results/` differs (about 4 min on full) |
| Pages | `cd web; npm run build` | `dist/study/`; builds quick data first if `web/.study/site.json` is missing |

Every step resumes: runs with a complete manifest are skipped, a figure is
rebuilt from what is on disk. Long runs: start them detached
(`Start-Process`), never as a session background job; progress is the count of
`done` lines in `attempts.jsonl`.

## Presets and times (this machine, 6 workers, another job on 6 threads)

| Preset | Runs | Runs time | Figures | Use |
|---|---|---|---|---|
| quick | 86 runner + 18 custom | about 75 s + 30 s with 2 workers | about 30 s | tests (`tests/test_study_quick.py`, marked slow), CI page build |
| full | 1,860 runner + 280 custom | runner 2 h 26 min (mean 28 s a run), custom 14 min | 3.7 min (risk accuracy 72 s, 30,480 forecasts) | the study |

Quick is 2 markets of 600 days: its numbers mean nothing and its tables say
so only by their market counts; every page of a site built from it carries a
banner. Never quote them.

## Traceability

- Every number in `docs/study.md` sits in a generated block or an inline
  marker inside `<!-- traced -->`; `tests/test_study_m8.py` fails on a typed
  number there, and on drift once full outputs exist.
- Every number on a study page goes through `<N>` (`data-n`);
  `web/e2e/study.spec.ts` fails on any other digit in a page's text.
- Each figure's manifest lists its run ids, the code shas of those runs and
  how many came from a dirty tree; the pages link it.
- A figure's manifest holds the hash of each of its files and the preset it
  was built for. `doc` and `site` refuse a figure whose files changed since or
  that belongs to another preset, so `doc --check` cannot pass on an edited
  `data.json`. Only `verify` checks the figures against the runs.
- Runs missing from a partial build and any evidence caveat are carried to
  `site.json` (a banner on every page) and to the `evidence` block at the top
  of `docs/study.md`.
- `tests/test_study_builders.py` checks each builder's arithmetic on tables
  made by hand; `tests/test_study_quick.py` recomputes H1 from run manifests and H3 from
  `daily.parquet` without the study code.

## Moving to real data

1. Replace `base_spec` in `design.py` (market kind and source), keep the grids.
   Seeds become start dates or universe draws; say which in `docs/study.md`.
2. Calibration (table 2.2) becomes the real market's statistics.
3. The exits sensitivity becomes survivor-biased store against the complete
   one; the runner already pairs by seed, change the pairing key.
4. A run's `evidence_caveat` (set by the data package on a survivor-biased or
   incomplete store) is gathered per figure into `manifest.json`
   (`evidence_caveats`) and `site.json`; the study layout shows it as a banner
   on every page. Do not remove it to make a page look clean.
5. Rewrite the finding titles' conditions only if the readings change kind;
   they are already data-driven (`web/src/study/findings.ts`).

## Open items

- Arnott, Berkin and Ye (2001) in `docs/study.md` 2.6 is to verify; Chaudhuri,
  Burnham and Lo (2020) was checked against the publisher's summary and the
  abstract, not the full text.
- **Later runs to make** (the review of 2026-12-21 asked for them; neither
  changes an existing run):
  - tax_aware with a fully invested constraint, at each name cap. Capped
    accounts hold much of their value in cash (4% at 60 names), which is most
    of their after-tax shortfall. Suspected cause: cash has no price in the
    optimizer except tracking error.
  - index_tracker with no smallest trade. Its cash (about 1% of the account)
    comes from the 100-dollar floor, so comparisons against it flatter
    tax_aware by about 6 bp a year.
- Result 5b uses five markets: enough to see a model far off, not to rank.
- The prose around the generated tables in `docs/study.md` and the page
  readings were written for these results. `doc --check` and the page tests
  catch changed numbers, not changed meaning: reread both after a rerun.
- Result 4's legacy portfolios ran from a 59% loss to a 49% gain, and only 7
  of 20 had a gain over 15%. A real legacy portfolio, or a generator option
  for one bought before a rise, is needed for more than those seven.
- `tests/test_data_master.py::test_ids_are_stable_under_any_reordering_and_any_rebuild`
  can hit its Hypothesis deadline under load (not study code).
