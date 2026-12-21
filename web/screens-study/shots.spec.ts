import { mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { test } from "@playwright/test";

// Every study page at each width it is read at, in both themes, full length.
// Files go to .screenshots/study/<theme>/<width>/<page>.png.
const out = fileURLToPath(new URL("../.screenshots/study/", import.meta.url));

const PAGES = ["", "tax-alpha", "decay", "name-cap", "onboarding", "risk-models", "sensitivity", "methods", "limits"];
const SIZES = [
  { name: "1280", width: 1280, height: 800 },
  { name: "1440", width: 1440, height: 900 },
  { name: "1920", width: 1920, height: 1080 },
  { name: "phone", width: 390, height: 844 },
];

for (const theme of ["light", "dark"] as const) {
  for (const size of SIZES) {
    for (const slug of PAGES) {
      test(`${theme} ${size.name} ${slug || "index"}`, async ({ page }) => {
        await page.addInitScript((t) => localStorage.setItem("theme", t), theme);
        await page.setViewportSize({ width: size.width, height: size.height });
        await page.goto(`/study/${slug ? slug + "/" : ""}`);
        await page.evaluate(() => document.fonts.ready);
        const dir = `${out}${theme}/${size.name}/`;
        mkdirSync(dir, { recursive: true });
        await page.screenshot({ path: `${dir}${slug || "index"}.png`, fullPage: true });
      });
    }
  }
}
