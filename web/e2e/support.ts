import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { expect, type Page } from "@playwright/test";

interface Case {
  run: string;
  day?: string | null;
  found: boolean;
  settings?: Record<string, number>;
  [key: string]: unknown;
}

const file = fileURLToPath(new URL(`../${process.env.OH_FIXTURES ?? ".fixtures-e2e"}/cases.json`, import.meta.url));
type RunName = "main" | "failed" | "threshold" | "many_lots" | "no_harvest" | "quiet" | "unlimited" | "withdrawal";
type CaseName = "negative_cash" | "missing_price" | "all_blocked" | "many_lots" | "relaxed" | "fallback" | "hold";
export const fixtures = JSON.parse(readFileSync(file, "utf8")) as { runs: Record<RunName, string>; cases: Record<CaseName, Case> };
export const runs = fixtures.runs;
export const cases = fixtures.cases;

/** The widths the workbench is laid out for and reviewed at. */
export const WIDTHS = [
  { width: 1280, height: 800 },
  { width: 1440, height: 900 },
  { width: 1920, height: 1080 },
] as const;

export const SCREENS = ["account", "lots", "harvest", "rebalance", "risk", "runs"] as const;

export function address(screen: string, params: Record<string, string | number | null | undefined> = {}): string {
  const q = Object.entries(params)
    .filter(([, v]) => v !== null && v !== undefined)
    .map(([k, v]) => `${k}=${encodeURIComponent(String(v))}`)
    .join("&");
  return `/${screen}/${q ? "?" + q : ""}`;
}

/** Fail the test on a page error, a console error, a failed request or any request that leaves this machine. */
export function watch(page: Page): { problems: string[] } {
  const problems: string[] = [];
  page.on("pageerror", (e) => problems.push(`page error: ${e.message}`));
  page.on("console", (m) => {
    if (m.type() === "error") problems.push(`console: ${m.text()}`);
  });
  page.on("request", (r) => {
    const host = new URL(r.url()).hostname;
    if (r.url().startsWith("http") && host !== "127.0.0.1") problems.push(`request left the machine: ${r.url()}`);
  });
  page.on("response", (r) => {
    if (r.status() >= 500) problems.push(`${r.status()} from ${r.url()}`);
  });
  return { problems };
}

/** Open a screen and wait until nothing on it is loading. */
export async function open(page: Page, screen: string, params: Record<string, string | number | null | undefined> = {}): Promise<void> {
  await page.goto(address(screen, params));
  await settled(page);
  if (screen === "reference") {
    // Its big table is read only once it nears the screen.
    await page.locator("[data-ref-table]").scrollIntoViewIfNeeded();
    await expect(page.locator("[data-ref-table] .dt")).toBeVisible();
    await settled(page);
  }
}

export async function settled(page: Page): Promise<void> {
  await expect(page.locator("astro-island[ssr]")).toHaveCount(0);
  await expect(page.locator('[role="status"][aria-label^="Loading"], [role="status"][aria-label^="Working"], [aria-busy="true"]').and(page.locator(":not([data-demo] *)"))).toHaveCount(0);
}

export async function theme(page: Page, to: "light" | "dark"): Promise<void> {
  await page.addInitScript((t) => localStorage.setItem("theme", t), to);
}
