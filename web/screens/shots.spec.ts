import { mkdirSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { test, type Page } from "@playwright/test";

// Review screenshots: npm run screens. Every screen and hard case at 1280,
// 1440 and 1920 wide, and the page shown below 1024 px at 900 and 390, in
// both themes, on the review fixture set. Files go to
// .screenshots/<theme>/<width>/<name>.png and .screenshots/<theme>/narrow/.
const root = fileURLToPath(new URL("../", import.meta.url));
const { runs, cases } = JSON.parse(readFileSync(root + ".fixtures/cases.json", "utf8"));

const SIZES = [
  { name: "1280", width: 1280, height: 800 },
  { name: "1440", width: 1440, height: 900 },
  { name: "1920", width: 1920, height: 1080 },
];
const NARROW = [
  { name: "900", width: 900, height: 800 },
  { name: "390", width: 390, height: 844 },
];

type After = (page: Page) => Promise<void>;
interface Shot {
  name: string;
  path: string;
  /** Grow the viewport to the content, for screens that scroll as a page. */
  tall?: boolean;
  after?: After;
  /** The view is a waiting state: do not wait for it to settle. */
  busy?: boolean;
}

const q = (params: Record<string, unknown>) =>
  Object.entries(params)
    .filter(([, v]) => v !== null && v !== undefined)
    .map(([k, v]) => `${k}=${v}`)
    .join("&");
const at = (c: { run: string; day?: string | null; settings?: Record<string, number> }) => q({ run: c.run, day: c.day, ...(c.settings ?? {}) });

const SHOTS: Shot[] = [
  { name: "account", path: `/account/?run=${runs.main}`, tall: true },
  { name: "account-unlimited-convention", path: `/account/?run=${runs.unlimited}`, tall: true },
  { name: "account-earlier-day", path: `/account/?run=${runs.main}&day=2012-06-08`, tall: true },
  {
    name: "account-run-switch",
    path: `/account/?run=${runs.main}`,
    after: async (page) => {
      // The other run's summary held back: what is on screen between two runs.
      await page.route(`**/api/runs/${runs.threshold}/summary*`, () => undefined);
      await page.getByLabel("Run", { exact: true }).selectOption(runs.threshold);
      await page.locator("figure.chart canvas").first().waitFor();
      await page.locator(".wb-top .waiting").waitFor();
    },
    busy: true,
  },
  { name: "account-negative-cash", path: `/account/?${at(cases.negative_cash)}`, tall: true },
  { name: "account-failed-run", path: `/account/?run=${runs.failed}` },
  { name: "account-not-a-trading-day", path: `/account/?run=${runs.main}&day=2012-06-09` },
  { name: "lots", path: `/lots/?run=${runs.main}` },
  { name: "lots-40000", path: `/lots/?run=${cases.many_lots.run}` },
  { name: "lots-missing-price", path: `/lots/?${at(cases.missing_price)}` },
  {
    name: "lots-grouped-filters",
    path: `/lots/?run=${runs.main}`,
    after: async (page) => {
      await page.getByLabel("Group by").selectOption("sector");
      await page.keyboard.press("f");
      await page.keyboard.press("j");
      await page.keyboard.press("Enter");
    },
  },
  {
    name: "lots-panel",
    path: `/lots/?run=${runs.main}`,
    after: async (page) => {
      await page.keyboard.press("j");
      await page.keyboard.press("j");
      await page.keyboard.press("Enter");
    },
  },
  {
    name: "lots-grouped-symbol",
    path: `/lots/?run=${runs.main}`,
    after: async (page) => {
      await page.getByLabel("Group by").selectOption("sid");
      await page.keyboard.press("Enter");
    },
  },
  {
    name: "lots-gains-first",
    path: `/lots/?run=${runs.main}`,
    after: async (page) => page.getByRole("columnheader", { name: /Unrealized/ }).first().getByRole("button").click(),
  },
  {
    name: "lots-day-loading",
    path: `/lots/?run=${runs.main}`,
    after: async (page) => {
      // Another day of the same run, held back: the page as it stands while it waits.
      await page.route(/\/api\/runs\/[^/]+\/(lots|summary)\?day=2012-06-08/, () => undefined);
      await page.getByLabel("Day", { exact: true }).fill("2012-06-08");
      await page.getByLabel("Day", { exact: true }).press("Enter");
      await page.locator(".screen.is-stale").waitFor();
      await page.locator(".wb-top .waiting").waitFor();
    },
    busy: true,
  },
  { name: "lots-no-match", path: `/lots/?run=${runs.main}`, after: async (page) => page.locator("input[data-search]").fill("no such symbol") },
  {
    name: "harvest",
    path: `/harvest/?run=${runs.main}`,
    after: async (page) => {
      await page.keyboard.press("Space");
      await page.keyboard.press("j");
      await page.keyboard.press("Space");
    },
  },
  { name: "harvest-all-blocked", path: `/harvest/?${at(cases.all_blocked)}` },
  { name: "rebalance", path: `/rebalance/?run=${runs.main}&risk_aversion=2000` },
  { name: "rebalance-own-settings", path: `/rebalance/?run=${runs.main}` },
  { name: "rebalance-relaxed", path: `/rebalance/?${at(cases.relaxed)}` },
  { name: "rebalance-fallback", path: `/rebalance/?${at(cases.fallback)}` },
  { name: "rebalance-hold", path: `/rebalance/?${at(cases.hold)}` },
  { name: "rebalance-field-error", path: `/rebalance/?run=${runs.main}&risk_aversion=2000`, after: async (page) => page.getByLabel("Tax weight").fill("1.5.") },
  { name: "rebalance-rail-hidden", path: `/rebalance/?run=${runs.main}&risk_aversion=2000`, after: async (page) => page.keyboard.press("e") },
  { name: "rebalance-solver-detail", path: `/rebalance/?run=${runs.main}&risk_aversion=2000`, after: async (page) => page.locator("details.solver summary").click() },
  { name: "rebalance-lots-sold", path: `/rebalance/?run=${runs.main}&risk_aversion=2000`, after: async (page) => page.keyboard.press("v") },
  { name: "risk", path: `/risk/?run=${runs.main}`, tall: true },
  { name: "runs", path: `/runs/` },
  { name: "runs-manifest", path: `/runs/?run=${runs.main}&open=1` },
  { name: "runs-failed", path: `/runs/?run=${runs.failed}&open=1` },
  { name: "shortcuts", path: `/lots/?run=${runs.main}`, after: async (page) => page.keyboard.press("?") },
  { name: "reference", path: `/reference/?run=${runs.main}`, tall: true },
];

async function ready(page: Page): Promise<void> {
  await page.waitForFunction(
    () => !document.querySelector('astro-island[ssr], [role="status"][aria-label^="Loading"]:not([data-demo] *), [role="status"][aria-label^="Working"], [aria-busy="true"]:not([data-demo] *)'),
    null,
    { timeout: 90_000 },
  );
  await page.evaluate(() => document.fonts.ready);
  await page.waitForTimeout(350);
}

for (const mode of ["light", "dark"] as const) {
  for (const size of SIZES) {
    test.describe(`${mode} ${size.name}`, () => {
      test.use({ viewport: { width: size.width, height: size.height }, colorScheme: mode, deviceScaleFactor: 1 });
      for (const shot of SHOTS) {
        test(shot.name, async ({ page }) => {
          await page.addInitScript((t) => localStorage.setItem("theme", t), mode);
          await page.goto(shot.path);
          await ready(page);
          if (shot.after) {
            await shot.after(page);
            if (shot.busy) await page.waitForTimeout(350);
            else await ready(page);
          }
          if (shot.tall) {
            const extra = await page.evaluate(() => {
              const s = document.querySelector(".scroll");
              return s ? s.scrollHeight - s.clientHeight : 0;
            });
            if (extra > 0) {
              await page.setViewportSize({ width: size.width, height: Math.min(size.height + extra + 4, 12_000) });
              // Give anything that loads when it comes on screen a moment to start.
              await page.waitForTimeout(250);
              await ready(page);
            }
          }
          const dir = `${root}.screenshots/${mode}/${size.name}`;
          mkdirSync(dir, { recursive: true });
          await page.screenshot({ path: `${dir}/${shot.name}.png` });
        });
      }
    });
  }
}

// Below 1024 px the workbench is one plain line and the account's summary.
for (const mode of ["light", "dark"] as const) {
  for (const size of NARROW) {
    test.describe(`${mode} narrow ${size.name}`, () => {
      test.use({ viewport: { width: size.width, height: size.height }, colorScheme: mode, deviceScaleFactor: 1, hasTouch: size.width < 600 });
      for (const [name, path] of [
        ["account", `/account/?run=${runs.main}`],
        ["lots", `/lots/?run=${runs.main}`],
        ["failed-run", `/account/?run=${runs.failed}`],
      ] as const) {
        test(name, async ({ page }) => {
          await page.addInitScript((t) => localStorage.setItem("theme", t), mode);
          await page.goto(path);
          await ready(page);
          const dir = `${root}.screenshots/${mode}/narrow`;
          mkdirSync(dir, { recursive: true });
          await page.screenshot({ path: `${dir}/${name}-${size.name}.png` });
        });
      }
    });
  }
}
