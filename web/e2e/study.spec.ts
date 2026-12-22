import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import { WIDTHS, theme, watch } from "./support";

// The study site: static pages built from the study's outputs. Each page
// loads with no error and no request leaving the machine, passes axe in both
// themes at every width it is read at, does not shift once drawn, and states
// no number that was not read from the outputs.
const PAGES = ["", "tax-alpha", "decay", "name-cap", "onboarding", "risk-models", "sensitivity", "methods", "limits"];
const SIZES = [...WIDTHS, { width: 390, height: 844 }];
const TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"];
const url = (slug: string) => `/study/${slug ? slug + "/" : ""}`;

async function scan(page: Page): Promise<void> {
  const result = await new AxeBuilder({ page }).withTags(TAGS).analyze();
  const found = result.violations.map((v) => `${v.id} (${v.impact}): ${v.help}\n    ${v.nodes.slice(0, 4).map((n) => n.target.join(" ")).join("\n    ")}`);
  expect(found, found.join("\n")).toEqual([]);
}

test.describe("study pages", () => {
  for (const slug of PAGES) {
    test(`${slug || "landing"} loads, stays on this machine and logs no error`, async ({ page }) => {
      const seen = watch(page);
      await page.goto(url(slug));
      await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
      if (slug) await expect(page.getByRole("navigation", { name: "Study" }).getByRole("link", { name: /./ }).and(page.locator("[aria-current=page]"))).toHaveAttribute("href", url(slug));
      // No island and no script beyond the theme switch.
      await expect(page.locator("astro-island")).toHaveCount(0);
      expect(await page.locator("script[src]").count()).toBe(0);
      expect(seen.problems).toEqual([]);
    });

    test(`${slug || "landing"} states no number that was not read from the outputs`, async ({ page }) => {
      await page.goto(url(slug));
      const stray = await page.locator("main").evaluate((main) => {
        const copy = main.cloneNode(true) as HTMLElement;
        // Numbers read from the outputs, figures, commands and run ids, and labels.
        copy.querySelectorAll("[data-n], svg, code, pre, .kicker, style").forEach((el) => el.remove());
        const text = (copy.textContent ?? "")
          .replace(/95% (?:t-)?(?:intervals?|band)/g, "")
          .replace(/\b[Rr]esults? \d(?:(?:, | and )\d)*/g, "");
        return text.split(/(?<=[.;:])\s+/).filter((s) => /\d/.test(s));
      });
      expect(stray).toEqual([]);
    });
  }

  test("a build from the test preset says on every page that its numbers mean nothing", async ({ page }) => {
    for (const slug of PAGES) {
      await page.goto(url(slug));
      const full = /preset full\./.test((await page.locator("footer").textContent()) ?? "");
      await expect(page.getByRole("note").filter({ hasText: "The numbers mean nothing" }), slug).toHaveCount(full ? 0 : 1);
    }
  });

  test("a figure's views change with its buttons, by keyboard", async ({ page }) => {
    await page.goto(url("tax-alpha"));
    const fig = page.locator("#by-start");
    const visible = () => fig.locator(".v:visible").getAttribute("data-v");
    expect(await visible()).toBe("netted");
    await fig.getByRole("radio", { name: "Netted" }).focus();
    await page.keyboard.press("ArrowRight");
    await expect(fig.getByRole("radio", { name: "Unlimited" })).toBeChecked();
    expect(await visible()).toBe("unlimited");
    await expect(fig.locator(".v:visible")).toHaveCount(1);
  });

  test("the theme link switches the theme and keeps it", async ({ page }) => {
    await page.emulateMedia({ colorScheme: "light" });
    await page.goto(url("decay"));
    await page.getByRole("button", { name: "Dark theme" }).click();
    await expect(page.locator("html")).toHaveClass("theme-dark");
    await page.reload();
    await expect(page.locator("html")).toHaveClass("theme-dark");
    await expect(page.getByRole("button", { name: "Light theme" })).toBeVisible();
  });

  test("nothing moves once the page is drawn", async ({ page }) => {
    for (const slug of PAGES) {
      await page.goto(url(slug));
      await page.evaluate(() => document.fonts.ready);
      const shift = await page.evaluate(
        () =>
          new Promise<number>((done) => {
            let total = 0;
            new PerformanceObserver((list) => {
              for (const e of list.getEntries() as unknown as { value: number; hadRecentInput: boolean }[]) if (!e.hadRecentInput) total += e.value;
            }).observe({ type: "layout-shift", buffered: true });
            setTimeout(() => done(total), 300);
          }),
      );
      expect(shift, slug).toBeLessThan(0.01);
    }
  });

  test("each figure's manifest is served beside its page", async ({ request }) => {
    for (const name of ["tax_alpha", "decay", "name_cap", "onboarding", "risk_accuracy", "sensitivity"]) {
      const res = await request.get(`/study/manifests/${name}.json`);
      expect(res.ok(), name).toBe(true);
      const m = await res.json();
      expect(m.runs.length, name).toBe(m.run_count);
      expect(m.command, name).toMatch(/^python -m openharvest\.study /);
    }
  });
});

for (const mode of ["light", "dark"] as const) {
  test.describe(`study, ${mode} theme`, () => {
    test.beforeEach(async ({ page }) => theme(page, mode));
    for (const size of SIZES) {
      test(`every page at ${size.width} px has no WCAG A or AA violation`, async ({ page }) => {
        await page.setViewportSize(size);
        for (const slug of PAGES) {
          await page.goto(url(slug));
          await expect(page.locator("html")).toHaveClass(`theme-${mode}`);
          await scan(page);
          // Nothing wider than the window.
          const wide = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
          expect(wide, slug).toBeLessThanOrEqual(0);
        }
      });
    }
  });
}
