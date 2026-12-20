import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { expect, test } from "@playwright/test";
import { open, runs, theme } from "./support";

// Visual regression on the reference page. Text is drawn differently by each
// operating system, so a baseline belongs to one platform: baselines live in
// e2e/snapshots/<platform>/ and a platform without one skips these tests
// rather than comparing against another platform's pixels. Make or renew a
// baseline with: npm run e2e -- visual --update-snapshots
//
// Only the parts that do not depend on which run is loaded are compared:
// tokens, type, controls and the described states. Tables and charts on real
// data are covered by the behaviour tests.
const dir = fileURLToPath(new URL(`./snapshots/${process.platform}/`, import.meta.url));

for (const mode of ["light", "dark"] as const) {
  test.describe(`reference page, ${mode}`, () => {
    test.use({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });

    test("its fixed sections look as they did", async ({ page }, info) => {
      const updating = info.config.updateSnapshots === "all" || info.config.updateSnapshots === "changed";
      test.skip(!updating && !existsSync(`${dir}reference-tokens-${mode}.png`), `no baseline for ${process.platform}`);
      await theme(page, mode);
      await open(page, "reference", { run: runs.main });
      await page.evaluate(() => document.fonts.ready);
      for (const name of ["tokens", "type", "numbers", "controls", "states", "keyboard"]) {
        const part = page.locator(`[data-ref="${name}"]`);
        await part.scrollIntoViewIfNeeded();
        await expect(part).toHaveScreenshot(`reference-${name}-${mode}.png`, { maxDiffPixelRatio: 0.002, animations: "disabled" });
      }
    });
  });
}
