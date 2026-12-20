import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import { SCREENS, WIDTHS, address, cases, open, runs, theme } from "./support";

// WCAG 2.2 AA, automated part: axe-core's A and AA rules for WCAG 2.0, 2.1
// and 2.2 on every screen in both themes and in the states that change the
// page most. What axe cannot judge (focus order, keyboard reach, whether
// names make sense) is covered by the manual pass in docs/agent/app.md and by
// the keyboard tests.
const TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"];

async function scan(page: Page): Promise<void> {
  const result = await new AxeBuilder({ page }).withTags(TAGS).analyze();
  const found = result.violations.map((v) => `${v.id} (${v.impact}): ${v.help}\n    ${v.nodes.slice(0, 4).map((n) => n.target.join(" ")).join("\n    ")}`);
  expect(found, found.join("\n")).toEqual([]);
}

for (const mode of ["light", "dark"] as const) {
  test.describe(`${mode} theme`, () => {
    test.beforeEach(async ({ page }) => theme(page, mode));

    // Every screen at each width it is laid out for: a layout that wraps or
    // clips at one width can fail contrast or target size only there.
    for (const size of WIDTHS) {
      for (const screen of [...SCREENS, "reference"] as const) {
        test(`${screen} at ${size.width} px has no WCAG A or AA violation`, async ({ page }) => {
          await page.setViewportSize(size);
          await open(page, screen, { run: runs.main });
          await expect(page.locator("html")).toHaveClass(`theme-${mode}`);
          await scan(page);
        });
      }
    }

    test("the page shown below 1024 px has none", async ({ page }) => {
      await page.setViewportSize({ width: 900, height: 800 });
      await page.goto(address("account", { run: runs.main }));
      await expect(page.locator(".narrow-facts")).toBeVisible();
      await scan(page);
    });

    test("a field is told from the ground by its edge: 3 to 1 or better", async ({ page }) => {
      await open(page, "rebalance", { run: runs.main });
      const ratio = await page.getByLabel("Risk aversion").evaluate((el) => {
        const parse = (c: string) => (c.match(/[\d.]+/g) ?? []).slice(0, 3).map(Number);
        const lum = (c: string) => {
          const [r, g, b] = parse(c).map((v) => {
            const s = v / 255;
            return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
          });
          return 0.2126 * (r ?? 0) + 0.7152 * (g ?? 0) + 0.0722 * (b ?? 0);
        };
        const edge = lum(getComputedStyle(el).borderTopColor);
        const ground = lum(getComputedStyle(document.body).backgroundColor);
        return (Math.max(edge, ground) + 0.05) / (Math.min(edge, ground) + 0.05);
      });
      expect(ratio).toBeGreaterThanOrEqual(3);
    });

    test("the shortcut list has none", async ({ page }) => {
      await open(page, "lots", { run: runs.main });
      await page.keyboard.press("?");
      await expect(page.getByRole("dialog")).toBeVisible();
      await scan(page);
    });

    test("a failed run's page has none", async ({ page }) => {
      await open(page, "account", { run: runs.failed });
      await scan(page);
    });

    test("lots with filters, a group open and the lot panel has none", async ({ page }) => {
      await open(page, "lots", { run: runs.main });
      await page.keyboard.press("f");
      await page.keyboard.press("Enter");
      await expect(page.getByRole("complementary", { name: "Lot detail" })).toBeVisible();
      await page.getByLabel("Group by").selectOption("sector");
      await page.keyboard.press("Enter");
      await scan(page);
    });

    test("a rebalance that was relaxed, and one with a field in error, have none", async ({ page }) => {
      const c = cases.relaxed;
      await open(page, "rebalance", { run: c.run, day: c.day, ...c.settings });
      await scan(page);
      await page.getByLabel("Risk aversion").fill("lots");
      await scan(page);
      await page.locator("details.solver summary").click();
      await scan(page);
      await page.keyboard.press("Escape");
      await page.locator("body").click({ position: { x: 5, y: 400 } });
      await page.keyboard.press("e");
      await expect(page.getByRole("button", { name: "Settings" })).toBeVisible();
      await scan(page);
    });

    test("harvest with every lot blocked, and runs with the manifest open, have none", async ({ page }) => {
      const c = cases.all_blocked;
      await open(page, "harvest", { run: c.run, day: c.day });
      await scan(page);
      await open(page, "runs", { run: runs.main, open: 1 });
      await scan(page);
    });
  });
}
