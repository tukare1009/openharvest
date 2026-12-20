# App stream (M7): the API and the workbench

Hand-over note. The design rules are in [../ui.md](../ui.md); this note is how
the application is put together, what was measured, and what the next stream
needs to know. Everything here runs on the synthetic market: it shows the
mechanics and says nothing about real markets.

## Layout

`src/openharvest/api/` (Python, the read and compute API):

- `app.py`: `create_app(runs, cache=, web=, hosts=)`. Routes, the columnar
  JSON responses (orjson), ETags, the `{error: {code, message, action}}`
  error shape, and `_Guard`, a plain ASGI class that refuses any host other
  than this machine and adds a `server-timing` header.
- `store.py`, `state.py`: finished runs read from their folders into memory;
  an account at a day is rebuilt by replaying the run's trades (seconds),
  then kept in memory and, with `--cache`, on disk.
- `compute.py`: lots, harvest candidates, drift and a rebalance proposal at
  any day, by calling the engine, optimizer and risk model as they are.
- `fixtures.py`: the runs the screens are built and tested on.
- `__main__.py`: the command line. Binds 127.0.0.1 only; there is no option
  to bind elsewhere because there is no authentication.

`web/` (the workbench; `web/brief/` is the signed-off design brief, untouched):

- `src/styles/tokens.css`: the brief's tokens, carried over exactly.
  `app.css`: everything else, hand-written.
- `src/lib/`: `format.ts` (every number, date and duration on screen goes
  through it), `api.ts`, `session.ts` (run and day live in the address),
  `keys.ts` (the shortcut tables the help dialog and the handlers share),
  `series.ts` (overview plus detail on zoom).
- `src/components/`: `DataTable` with `rows.ts`, `TimeSeries` (uPlot),
  `StatChart` (Observable Plot), `states`, `controls`, `Frame` (top bar,
  figures strip, shortcut dialog).
- `src/screens/`: Account, Lots, Harvest, Rebalance, Risk, Runs, and
  Reference (every primitive in every state, at `/reference/`).
- `src/api/schema.d.ts`: generated from `web/openapi.json`; never edited.
- `tests/unit/` (vitest), `e2e/` (Playwright: behaviour, keyboard, axe,
  visual), `screens/` (review screenshots), `scripts/` (size limits, budget
  measurements, small helpers).

## Commands

From the repo root unless a line starts in `web/`.

| To | Run |
|---|---|
| Make the review runs (about a minute) | `cd web && npm run fixtures:review` |
| Build the workbench | `cd web && npm ci && npm run build` |
| Install the API's packages | `uv sync --extra api` (fastapi, uvicorn and orjson are an optional extra; the engine does not need them) |
| Open it | `uv run --extra api python -m openharvest.api --runs web/.fixtures --web web/dist`, then http://127.0.0.1:8321 |
| Work on it with reload | the same server without `--web`, and `cd web && npm run dev` |
| Regenerate the schema and types after an API change | `uv run --extra api python -m openharvest.api --runs web/.fixtures-e2e --export-openapi web/openapi.json`, then `cd web && npm run types` |
| Check the front end | `cd web && npm run check && npm test && npm run build && npm run size` |
| End-to-end, keyboard, accessibility, visual | `cd web && npm run fixtures && npm run e2e` |
| Review screenshots into `web/.screenshots/` | `cd web && npm run screens` (needs the review runs) |
| Measure the interface budgets | serve the review runs on port 8398, then `cd web && npm run measure` |
| API budgets | `uv run --extra api python -m benchmarks.run --api` |

Playwright's own Chromium is used in CI. On a machine where it is not
downloaded, `PW_CHANNEL=chrome` uses the installed Chrome.

## Fixtures

`python -m openharvest.api.fixtures --out <folder> --preset small|review`
runs the real backtester on the synthetic market with fixed seeds and writes
`cases.json`: which run, day and settings show each hard case, as the engine
produced it (a failed run, a relaxed, fallback and hold proposal, a day when
every harvest candidate is blocked, a lot with no price, negative cash, the
largest account). A case the engine did not produce is recorded as missing,
never faked. Nothing generated is committed: `web/.fixtures` (review, nine
runs, the largest with 42,456 open lots) and `web/.fixtures-e2e` (small, for
tests and CI) are git-ignored.

## Dependencies and why

No component kit, no CSS framework, no icon font. Sizes are gzip -9 of what
the build ships (`npm run size` prints them and fails over the limits).

| Package | Why | Shipped |
|---|---|---|
| astro, @astrojs/react | Static pages with one React island each; the study site will share the project | no runtime of its own |
| react, react-dom | The islands | 64 KB, every page |
| @tanstack/react-table (v8) | Column model and sort, filter, sizing state | 27 KB with the next and the table itself, on the five table pages |
| @tanstack/react-virtual | Row virtualization | in the 27 KB |
| uplot | Time series on canvas | 21 KB, loaded when a chart is on the page |
| @observablehq/plot | Statistical charts in SVG | 122 KB, loaded on Risk and Reference only |
| IBM Plex Sans and Mono (files in `web/public/fonts`, OFL) | The brief's type | 122 KB, six woff2 files |
| Python: fastapi, uvicorn (the `api` extra) | The API and its server | |
| Python: orjson (the `api` extra) | A 42,456-lot payload serializes in 7.9 ms against 148 ms with `json` (measured in `benchmarks/run.py --api`) | |
| dev: typescript 5.9, vitest, @playwright/test, @axe-core/playwright, openapi-typescript, @types/*; Python httpx | Type check, unit tests, browser tests, the accessibility scan, generated API types, the API test client | not shipped |

## Decisions

- **TanStack Table holds the column model and state only.** Sorting,
  filtering and grouping run in `rows.ts` over the columnar payload (typed
  arrays of row indices and sort keys), because building 40,000 row objects
  for the library's row models cost more than the budget. Its manual modes
  are on and its `data` is empty.
- **Pinned majors.** TypeScript stays on 5.x: `openapi-typescript` needs the
  compiler API that 7 no longer exposes. TanStack Table stays on v8.
- **Readable text never uses `--text-3`.** On the light ground it is about
  3.9:1, under AA for small text, so labels and notes use `--text-2` and
  `--text-3` is left for disabled text. The token itself is the brief's and
  is unchanged; raising it is an open question for the owner.
- **Layout is reserved, not adjusted.** The top bar, the figures strip, row
  counts and every chart take their room before the data arrives; a chart's
  placeholder sets the chart's own subtitle and source so wrapped text takes
  the same lines.
- **Visual regression is per platform.** Text is drawn differently on each
  operating system, so baselines live in `web/e2e/snapshots/<platform>/` and
  a platform without one skips the comparison. Only win32 baselines exist;
  CI (Linux) therefore runs everything except the pixel comparison. To cover
  CI, generate Linux baselines there with
  `npm run e2e -- visual --update-snapshots` and commit them.
- **The reference page reads the largest account only when its table nears
  the screen**: 6.5 MB on load put the page's Lighthouse performance at 76.
- **One run on screen at a time.** `useApi` keeps the last answer while the
  next loads only when both are about the same run (`keep` in `lib/api.ts`):
  another day of a run dims the page as one block and says what it is
  waiting for in the top bar after 200 ms; another run shows placeholders.
  An answer to a question that has been replaced is dropped.
- **A day is rebuilt from kept states, not from the start.** `Replayer`
  (`api/state.py`) replays the engine once and keeps its state at regular
  days in memory, compressed; another day starts from the nearest kept state
  before it. `/api/progress` reports the days replayed so the top bar can
  say "day N of M". It reaches the engine through two private methods
  (`_attach`, `_step`); see the requests below.
- **The account cache on disk is not a pickle.** A file is a magic line, a
  JSON header and an `.npz` body of plain arrays, read with
  `allow_pickle=False`, in the user's own cache folder
  (`%LOCALAPPDATA%\openharvest\api-cache`, or `$XDG_CACHE_HOME/openharvest/api`;
  `--cache` moves it). A file that does not parse is rebuilt.
- **Tables are packed to the left at their content width** on a wide
  screen; they do not stretch, so a row is read across a short distance at
  1920 as at 1280. The last column takes the room that is left.
- **Column widths are cut for 1280.** Every table shows all its columns
  with no sideways scroll at 1280, 1440 and 1920, and no cell or header is
  cut short; `e2e/screens.spec.ts` measures the text to a fraction of a
  pixel on several sorts and on the largest run. Beside an open detail panel
  a table keeps the leading columns that fit whole (`trim`), since the panel
  shows the rest.
- **Below 1024 px the workbench is not laid out.** It says so in one line
  and shows the account's summary, read-only (`Narrow` in `Frame.tsx`).
- **Every figure states its source run, said once.** The run and day are in
  the top bar of every screen, and the first figure of a screen carries the
  full source line (run id, market and seed); the figures after it on the
  same screen are from the same run and do not repeat it.
- **Field edges use `--text-3`**, not `--rule-strong`: a control has to be
  told from the ground at 3:1 (WCAG 1.4.11), and the rule colours are
  fainter than that by design. Checked in `e2e/a11y.spec.ts`.
- **Bars in tables share one scale per column, set at the 95th percentile**
  of the magnitudes (`magnitudeAt`), and a value beyond it is drawn full
  with a gap before its end. A signed column diverges from a centre line.
- **"Loss would wash until" is said only of a lot at a loss.** The API marks
  `wash_if_sold` from the loss after trading cost, and gives the first day a
  loss sale would not wash; Harvest shows the same date.
- **No linter beyond the compiler.** There is no eslint in the project, so
  there are no lint directives in the source; `noUncheckedIndexedAccess` is
  on and `npm run check` is the gate.

## Budgets, measured

Reference machine: this Windows desktop (16 threads), Chrome stable,
headless, 1440 by 900, review fixtures, server on the same machine.
`npm run measure` drives the page once a frame and reads frame times from
`requestAnimationFrame`; an interaction is timed from the event to the
second frame after it. Headless Chrome is not held to the display's refresh,
so frame rates above 60 say there is headroom, not that anyone sees them.
Measured 2026-12-20, after the review fixes.

| Budget | Result | How measured |
|---|---|---|
| Initial script under 200 KB compressed | 85.6 KB (Account) to 120.3 KB (Reference) a page; CSS 5.4 KB | `npm run size`, gzip -9 of what each page loads |
| 10,000-row table scrolls at 60 fps | 165 fps at 60 px a frame, 89 fps at 900 px a frame; worst frame 24 ms, none over 25 ms (second of two runs; the first was the same) | `npm run measure` |
| 42,456 rows (stated, not a budget) | 165 and 89 fps; worst frame 30 ms, one frame in 358 over 25 ms on the fast scroll (37 ms and two frames in the other run) | the same |
| Chart of a 4,000-day run, pan and zoom, 60 fps | 163 and 165 fps; one 55 ms frame in 652 while panning, when a detail request lands (67 ms in the other run) | the same |
| Any interaction under 100 ms, on 42,456 lots | move a row 5 ms; re-sort 15 ms; first sort of a column 21 ms; filter as you type 21 ms; group 32 ms; losses only 21 ms; theme 8 ms (worst of seven each; the other run's worst was group, 42 ms) | the same, event to the second frame after it |
| The 42,456-lot payload, 6.6 MB | 37 ms to fetch and parse from the server's memory | the same |
| A rebalance proposal at new settings, 100 names | in the page: median 31 ms, worst 64 ms, solve included. At the API: median 12 ms, worst 20 ms over 20 settings | `npm run measure`; `benchmarks.run --api` |
| A rebalance proposal, 42,456 lots (exception, 500 ms) | worst 215 ms over 8 settings | `benchmarks.run --api` |
| Not modified (304) under 5 ms | worst p95 4.8 ms | `benchmarks.run --api`, loopback HTTP, p95 of repeated requests, worst endpoint |
| A read from memory under 20 ms | worst p95 7.1 ms; the 6.5 MB lots payload 10.6 ms against its own 30 ms | the same |
| A read, first build, under 60 ms | 49 ms (the 6.5 MB lots payload); harvest and drift 39 ms | the same, first request for a run and day once the account exists |
| **Another day, 100 names** (exception, 1 s) | 15 ms to 417 ms by where the day falls between kept states; the same day again 0.1 to 0.2 ms | `benchmarks.run --api`: after one replay of the run, the account is asked for at the first day, the middle, three quarters and the last day but one, each twice |
| **Another day, 42,456 lots** (exception, 3 s) | 33 ms to 1.9 s; again 0.1 to 0.2 ms | the same, on the largest run |
| **First visit to a run, 100 names** | replay 5.8 s once, shown as "day N of M" in the top bar; 0.01 s from the cache file afterwards | the same: the replay timed alone, then a new process reading the cache file |
| **First visit to a run, 42,456 lots** | replay 12.0 s once; 0.11 s from the cache file afterwards | the same |
| No layout shift after first paint | 0.0000 to 0.0022 on the seven pages at 1440 (Harvest 0.0022, Account 0.0008); the measure fails a page at 0.005 and prints what moved | `npm run measure`, cold load of each page, `layout-shift` entries summed |
| Lighthouse 12.8, desktop preset, each page | performance 100 (Reference 99); accessibility 100; best practices 100. Not run again after the review fixes | by hand, before the review |
| WCAG 2.2 AA | axe (2.0, 2.1, 2.2, A and AA): no violation on any screen at 1280, 1440 and 1920, on the hard-case states, or on the narrow page, in either theme | `e2e/a11y.spec.ts` |

The two exceptions to "under 100 ms" are stated, not hidden: rebuilding an
account for a day nobody has asked for yet replays the engine from the
nearest kept state, and the largest account's proposal solves a larger
problem. Both say what they are doing in the top bar after 200 ms.

Not the same as the budget's words, and worth knowing: the chart draws the
series the server has reduced to the pixels available (about 1,200 buckets),
not 4,000 raw points, as `ui.md` prescribes. Lighthouse was run by hand with
`npx lighthouse` and is not a dependency or a CI step. No screen reader was
run; the keyboard pass is automated in `e2e/tables.spec.ts` and
`e2e/screens.spec.ts` (every screen reached and operated without a pointer:
screen keys 1 to 6, run and day, table movement, sort, filter, group, open,
pick, the settings form, the shortcut dialog and Escape) and focus is always
drawn.

## Gotchas

- The static mount needs `<name>/index.html` pages: Astro's `trailingSlash`
  is `always`, and links carry the slash.
- Dates travel as days since 1970 in arrays and as ISO strings elsewhere.
- A blank field on Rebalance means the run's own setting. On the three
  limits (turnover cap, active bound, most names held) `none` takes the
  limit away: the screen sends `without=<name>` and keeps `<name>=none` in
  its address.
- Tax saved is known per settled tax year: on an earlier day the Account
  screen shows it "through" the last year that had ended, as the finished
  run settled it. Under the unlimited-loss convention nothing is carried
  forward and the figure equals the realized net loss at statutory rates.
- A proposal on Rebalance is worked out after the run's own trades of that
  day, so it comes on top of them; the screen says so.
- The effect of a trade on tracking error sums over the trades to the change
  in the summary, but for what trading cost does to every other weight:
  under a hundredth of a basis point.
- A lot bought today already shows a small loss: the trading cost. Day-one
  lots are therefore "at a loss".
- The synthetic market has no tickers or sector names: symbols are security
  ids and sectors read "Sector N".
- An ellipsis appears when text is wider than its cell by any fraction of
  a pixel, and `scrollWidth` is a whole number: measure a `Range` instead.
- The run picker has a fixed width. Sized to its text it moved the top bar
  when the run list arrived (layout shift 0.006 to 0.010).
- The Write-file tooling has turned ` ` and `−` escapes into the
  characters themselves before; `format.ts` keeps them as escapes on purpose.
- uPlot draws its direct labels on the canvas: read `uPlot.pxRatio` at draw
  time, not once, or labels shrink after a zoom of the page.

## Gaps and requests

- Wanted from lead-owned files: a public `Engine` method for the state at a
  day (the API replays through an adapter); the run's spec written into
  `FAILED.json` (a failed run shows no parameters); `wash_eligible` on
  `lot_snapshot`; a README link to "Running the workbench" in `ui.md`; an
  index line for this note in `README.md` here; component rows in
  `../engineering.md`.
- Not done: screens on real-data results (step 4 of the process), the study
  site (M8), a screen-reader pass, Linux visual baselines.
- The review fixtures have no run with a turnover cap, an active bound or a
  names limit of its own, so "a limit taken away with none" is covered by
  the end-to-end test on the small set and has no review screenshot.
