# Front end

Two surfaces share one design system.

| Surface | For | Form |
|---|---|---|
| **Study site** | A reader of the results: a hiring manager, a practitioner, a researcher | Static pages built from the study outputs. Article layout with interactive figures. Hostable anywhere. |
| **Workbench** | Someone exploring one account: lots, drift, what to harvest, what a rebalance would cost in tax | A local application over the API. Dense, keyboard-friendly, built for repeated use. |

Neither is a marketing page. Both exist to make numbers legible and
trustworthy.

## Screens

**Study site**

1. Summary: the six results, one figure each, with the caveat that matters
   most beside each number.
2. One page per result: the figure, controls for the assumptions that move it
   (start date, tax convention, cost model, name cap), method in brief, link to
   the run manifest.
3. Risk model: forecast against realized, the three models side by side.
4. Data: coverage, reconciliation and survivorship from the quality report.
5. Methods: the paper, typeset for the web.

**Workbench**

1. Account: value, tracking difference, realized and unrealized by term, tax
   saved to date.
2. Lots: every open lot with basis, holding period, gain, days to long-term,
   and wash-sale status. Sort, filter, group by security or sector.
3. Harvest: candidates ranked by tax value, with what blocks each one.
4. Rebalance: the proposed trades, and for each the effect on tracking error,
   tax and cost. Before and after shown together.
5. Risk: active exposures by factor and sector; what is driving tracking
   error.
6. Runs: backtest runs with parameters, status and manifests.

## Stack

| Layer | Choice | Reason |
|---|---|---|
| API | FastAPI, typed response models, results read from Parquet into memory at start | Small, typed, fast enough; compute endpoints call the engine directly |
| Site framework | Astro, static output, interactive parts as React islands in TypeScript | Study pages ship almost no script; the workbench is a client application in the same project |
| Time-series charts | uPlot | Canvas, small, handles long daily series without lag |
| Statistical charts | Observable Plot | Clear grammar, good defaults for scales and axes, SVG for print-quality figures |
| Tables | TanStack Table with row virtualization | Thousands of lots must scroll smoothly |
| Styling | Hand-written CSS with design tokens as custom properties | Full control of the look; no component kit's defaults |
| Type | IBM Plex Sans and IBM Plex Mono, self-hosted; a serif for the methods paper | Open licence, real tabular figures, designed for technical material |

The UI stream may change a choice in the design brief if it gives a reason and
a measurement. It may not add a component kit and ship its default look.

## Design standard

The look is taken from tools and publications people in finance and research
already trust, and studied before anything is drawn.

### References to study

Links and notes only. Screenshots of other products are not committed to the
repo; a local, git-ignored folder holds any that are collected.

| Reference | Take from it |
|---|---|
| Financial Times graphics and its Visual Vocabulary | Chart choice, titling that states the finding, annotation, restraint with colour |
| Our World in Data, Datawrapper | Self-explanatory charts: direct labels, sources, plain controls |
| Bloomberg Terminal, Koyfin | Information density, number formatting, keyboard use |
| Stripe Dashboard, Linear | Layout rhythm, quiet chrome, table and filter behaviour, speed as a feature |
| Edward Tufte; IBM Carbon data-visualization guidance | Ink that carries data; accessible palettes |
| Published papers from quantitative asset managers | Typography and figure style for the methods write-up |

### Rules

- **Data first.** The largest thing on a screen is data. Chrome is thin and
  grey. No decoration that carries no information.
- **Type.** Two families. A small fixed scale. Body text at a readable size
  with a measure of 60 to 75 characters in articles.
- **Numbers.** Tabular figures, right-aligned, same decimals within a column,
  units in the header, a true minus sign, thousands separators. Basis points
  and percentages never mixed in one column.
- **Colour.** Near-black text on an off-white ground, greys for structure, one
  accent. Gain and loss are distinguishable without colour vision: sign and
  position as well as hue. Categorical palettes are small and tested for
  colour-blind safety. Light and dark themes both designed, not inverted.
- **Charts.** A title that states the finding. Axes labelled with units. Series
  labelled directly where possible. No dual axes, no 3D, no pie charts beyond
  two or three parts, no gridlines heavier than the data. Uncertainty shown
  when it exists. Every figure states its source run.
- **Layout.** A consistent grid and spacing scale. Square or slightly rounded
  corners. Borders and whitespace for structure, not shadows.
- **Motion.** Only to explain a change of state, and short. Nothing animates
  on load.
- **Copy.** Plain, specific, sentence case. Labels are nouns; buttons are
  verbs. No exclamation marks, no greetings, no filler.
- **States.** Loading, empty, error and partial-data states are designed for
  every view. An error says what failed and what to do.
- **Real numbers only.** Screens are built and reviewed with engine output,
  never placeholder data.

### Not allowed

The generic generated look, and the habits that produce it:

- Purple or blue gradients, gradient text, glows, glass blur.
- Emoji or sparkle icons as interface elements.
- A centred hero with three feature cards. Cards with large radius and soft
  shadow as the default container.
- Pills and badges on everything. Animated counters. Decorative illustrations.
- A component library's stock theme, unchanged.
- Dark mode with neon accents as the primary look.
- Rainbow chart palettes. Charts without units or sources.
- Marketing voice anywhere.

## Budgets

| Measure | Target |
|---|---|
| Study page, largest contentful paint on a mid-range laptop | under 1.2 s |
| Study page script, compressed | under 60 KB before figures hydrate |
| Workbench initial script, compressed | under 200 KB |
| Response to any interaction | under 100 ms |
| Table of 10,000 rows | scrolls at 60 frames per second |
| Chart of 4,000 daily points, pan and zoom | 60 frames per second |
| Layout shift | none after first paint |
| Lighthouse performance, accessibility, best practices | 95 or higher each |
| Accessibility | WCAG 2.2 AA; full keyboard operation; visible focus |

How they are met: static pages wherever possible, figures hydrated only when
visible, series downsampled on the server to the pixels available, columnar
payloads, fonts subset and preloaded, no layout that depends on script.

## Process

1. **Design brief.** Reference study, tokens (type scale, spacing, colour),
   chart style sheet, and one fully worked screen for each surface. The owner
   signs this off before anything else is built.
   Signed off by the owner as drawn on 2026-12-19 (ink-blue accent, bluish
   green and vermilion for gain and loss, serif running text on study pages): open `web/brief/index.html` in a
   browser (rebuild it with `uv run python web/brief/build.py`).
2. **Design system.** Tokens, table, chart wrappers, form controls and layout
   primitives, each shown on a reference page with all its states.
3. **Screens on fixtures**, from real engine output on the synthetic market.
4. **Screens on live results.**
5. **Review of every screen** by a fresh session against the rules and the
   not-allowed list, from screenshots at 1280, 1440 and 1920 pixels wide and at
   phone width, in both themes, plus keyboard and screen-reader checks. Then
   the owner reviews.
6. **Checks in CI:** type check, unit tests for formatting functions,
   end-to-end tests of the main flows, accessibility scan, bundle-size limits,
   visual regression on the reference page.

## Running the workbench

It is a local application: nothing leaves the machine and it works offline.
It needs the Python environment with the API extra (`uv sync --extra api`)
and Node 20 or later.

```
cd web
npm ci
npm run build              # the static app into web/dist
npm run fixtures:review    # real engine runs on the synthetic market, about a minute
cd ..
uv run python -m openharvest.api --runs web/.fixtures --web web/dist
```

Then open http://127.0.0.1:8321. Press `?` on any screen for the keyboard
shortcuts; `/reference/` shows every primitive in every state. To look at
other runs, point `--runs` at any folder of backtest runs. The synthetic
market shows the mechanics only and is not tax advice. Commands for tests,
screenshots and measurements, and the measured budgets, are in
[agent/app.md](agent/app.md).

Process notes for the workbench (the rules above stand; these say how it
meets three of them):

- "Every figure states its source run" is met once a screen, not once a
  figure: the run and the day are in the top bar of every screen, and the
  first figure of a screen carries the full source line. The same line under
  each of four charts read as machine-made.
- The workbench is a desktop tool. Below 1024 px it shows one line saying
  so and the account's summary, read-only; that state is what the review at
  phone width looks at.
- Review screenshots come from `npm run screens`: every screen and hard case
  at 1280, 1440 and 1920, the narrow state at 900 and 390, both themes.
