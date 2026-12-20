import { expect, test } from "@playwright/test";
import { cases, open, runs, settled } from "./support";

const rowCount = async (page: import("@playwright/test").Page) => Number(await page.getByRole("grid").getAttribute("aria-rowcount")) - 1;

test.describe("lots", () => {
  test("opens on the largest loss and sorts from the keyboard", async ({ page }) => {
    await open(page, "lots", { run: runs.main });
    const grid = page.getByRole("grid");
    const sorted = page.getByRole("columnheader", { name: /Unrealized.*\$/ }).first();
    await expect(sorted).toHaveAttribute("aria-sort", "ascending");
    const first = page.locator(".dt-row").first();
    await expect(first).toHaveAttribute("aria-selected", "true");
    const loss = await first.locator(".dt-td.neg").first().textContent();
    expect(loss).toMatch(/^−[\d,]+$/);

    // The keys work from load: nothing has been clicked and the grid does not have focus.
    await expect(grid).not.toBeFocused();
    await expect(page.locator(".dt-row.cur")).toHaveCount(1);
    await page.keyboard.press("j");
    await page.keyboard.press("j");
    await expect(page.locator(".dt-row").nth(2)).toHaveAttribute("aria-selected", "true");
    await page.keyboard.press("k");
    await expect(page.locator(".dt-row").nth(1)).toHaveAttribute("aria-selected", "true");

    // One mark in the header until a column is chosen: the sort arrow.
    await expect(page.locator(".dt-th.cur")).toHaveCount(0);
    await expect(page.locator(".dt-th .dt-dir")).toHaveCount(1);
    // The first arrow key shows the column cursor where it is; three more reach Acquired.
    for (let k = 0; k < 4; k++) await page.keyboard.press("ArrowRight");
    await expect(page.locator(".dt-th.cur")).toContainText("Acquired");
    await page.keyboard.press("s");
    const acquired = page.getByRole("columnheader", { name: /Acquired/ });
    await expect(acquired).toHaveAttribute("aria-sort", "descending");
    const newest = await page.locator(".dt-row").first().locator(".dt-td").nth(3).textContent();
    await page.keyboard.press("s");
    await expect(acquired).toHaveAttribute("aria-sort", "ascending");
    const oldest = await page.locator(".dt-row").first().locator(".dt-td").nth(3).textContent();
    expect((oldest ?? "") <= (newest ?? "")).toBe(true);

    await page.keyboard.press("End");
    await expect(grid).toHaveAttribute("aria-activedescendant", new RegExp(`-r${(await rowCount(page)) - 1}$`));
    await page.keyboard.press("Home");
    await expect(grid).toHaveAttribute("aria-activedescendant", /-r0$/);
  });

  test("filters with / and the toggles, and says how many rows are shown", async ({ page }) => {
    await open(page, "lots", { run: runs.main });
    const all = await rowCount(page);
    await page.keyboard.press("/");
    const box = page.getByLabel("Filter lots");
    await expect(box).toBeFocused();
    const symbol = (await page.locator(".dt-row").first().locator(".dt-td").first().textContent()) ?? "";
    await box.fill(symbol);
    await expect(page.locator(".count")).toContainText(/showing \d+$/);
    const some = await rowCount(page);
    expect(some).toBeGreaterThan(0);
    expect(some).toBeLessThan(all);
    for (const cell of await page.locator(".dt-row .dt-td:first-child").allTextContents()) expect(cell).toContain(symbol);
    await box.press("Escape");
    await expect(box).toHaveValue("");
    await box.press("Escape");
    await expect(page.getByRole("grid")).toBeFocused();

    await page.getByLabel("Losses only").check();
    const losses = await rowCount(page);
    await expect(page.locator(".count")).toContainText(`${losses} at a loss · showing ${losses}`);
    await page.getByLabel("Term").getByRole("button", { name: "Long" }).click();
    for (const cell of await page.locator(".dt-row .dt-td:nth-child(6)").allTextContents()) expect(cell).toBe("Long");
    // Days to long-term has its own column, blank for a lot that is long-term already.
    for (const cell of await page.locator(".dt-row .dt-td:nth-child(7)").allTextContents()) expect(cell).toBe("");

    await box.fill("no such symbol");
    await expect(page.getByText("No lots match the filters.")).toBeVisible();
  });

  test("per-column filters take comparisons", async ({ page }) => {
    await open(page, "lots", { run: runs.main });
    const all = await rowCount(page);
    await page.keyboard.press("f");
    await page.getByLabel("Filter unrealized, $").fill(">1");
    await expect.poll(() => rowCount(page)).toBeLessThan(all);
    for (const cell of await page.locator(".dt-row .dt-td:nth-child(12)").allTextContents()) expect(cell).toMatch(/^\+/);
    await page.getByLabel("Filter unrealized, $").fill(">");
    await expect.poll(() => rowCount(page)).toBe(all);
  });

  test("groups, with totals on the group rows, and opens a group with Enter", async ({ page }) => {
    await open(page, "lots", { run: runs.main });
    const all = await rowCount(page);
    await page.getByLabel("Group by").selectOption("sector");
    const groups = page.locator(".dt-row.grp");
    await expect(groups.first()).toBeVisible();
    const tree = page.getByRole("treegrid");
    const count = async () => Number(await tree.getAttribute("aria-rowcount")) - 1;
    const n = await count();
    expect(n).toBeLessThan(20);
    await expect(groups.first()).toHaveAttribute("aria-expanded", "false");
    await expect(groups.first()).toContainText(/Sector \d+ · \d+/);
    await page.keyboard.press("Enter");
    await expect(groups.first()).toHaveAttribute("aria-expanded", "true");
    expect(await count()).toBeGreaterThan(n);
    expect(await count()).toBeLessThanOrEqual(all + n);
    await page.keyboard.press("g");
    await expect(page.getByLabel("Group by")).toHaveValue("term");
  });

  test("a grouped table does not repeat the grouping column, and its groups follow the sort", async ({ page }) => {
    await open(page, "lots", { run: runs.main });
    await expect(page.getByRole("columnheader", { name: /^Symbol/ })).toHaveCount(1);
    await page.getByLabel("Group by").selectOption("sid");
    const tree = page.getByRole("treegrid");
    await expect(tree).toBeVisible();
    await expect(page.getByRole("columnheader", { name: /^Symbol/ })).toHaveCount(0);
    await expect(page.getByRole("columnheader", { name: /^Sector/ })).toHaveCount(1);
    // Sorted by unrealized gain, ascending: the groups are in the order of their own totals.
    const totals = async () =>
      (await page.locator(".dt-row.grp").evaluateAll((rows) => rows.map((r) => [...r.querySelectorAll(".dt-td")].map((c) => c.textContent ?? "")))).map((cells) => {
        const text = cells.find((c) => /^[+\u2212]?[\d,]+$/.test(c) && /^[+\u2212]/.test(c)) ?? cells[cells.length - 4] ?? "0";
        return Number(text.replace(/,/g, "").replace("\u2212", "-").replace("+", ""));
      });
    const up = await totals();
    expect(up.length).toBeGreaterThan(3);
    for (let k = 1; k < up.length; k++) expect(up[k] as number).toBeGreaterThanOrEqual(up[k - 1] as number);
    await page.getByRole("columnheader", { name: /Unrealized/ }).first().getByRole("button").click();
    const down = await totals();
    for (let k = 1; k < down.length; k++) expect(down[k] as number).toBeLessThanOrEqual(down[k - 1] as number);
    // Grouped by term, the Term column goes and days-to-long-term stays.
    await page.getByLabel("Group by").selectOption("term");
    await expect(page.getByRole("columnheader", { name: /^Term/ })).toHaveCount(0);
    await expect(page.getByRole("columnheader", { name: /^Long in/ })).toHaveCount(1);
  });

  test("the bar column diverges from a centre line and marks what is beyond its scale", async ({ page }) => {
    await open(page, "lots", { run: runs.main });
    const bars = page.locator(".dt-row .dbar .bar");
    await expect(bars.first()).toBeVisible();
    await expect(page.locator(".dt-row .dbar .bar.neg.right, .dt-row .dbar .bar.pos.left")).toHaveCount(0);
    // Losses are sorted first: their bars end at the centre line.
    const edge = await page.locator(".dt-row .dbar").first().evaluate((cell) => {
      const bar = cell.querySelector(".bar")?.getBoundingClientRect();
      const box = cell.getBoundingClientRect();
      return bar ? Math.abs(bar.right - (box.left + box.width / 2)) : 99;
    });
    expect(edge).toBeLessThanOrEqual(1.5);
    await page.getByRole("columnheader", { name: /Unrealized/ }).first().getByRole("button").click();
    await expect(page.locator(".dt-row .dbar .bar.pos.right.clipped").first()).toBeVisible();
    await expect(page.getByRole("columnheader", { name: "Unrealized, as a bar" })).toHaveAttribute("title", /95th percentile/);
  });

  test("only a lot at a loss says its loss would wash, and Harvest gives the same date", async ({ page }) => {
    const c = cases.all_blocked;
    test.skip(!c.found, "the fixture set has no all-blocked day");
    await open(page, "lots", { run: c.run, day: c.day });
    await page.keyboard.press("f");
    await page.getByLabel("Filter status").fill("wash");
    await expect(page.locator(".dt-row").first()).toContainText(/Loss would wash until \d{4}-\d{2}-\d{2}/);
    const rows = await page.locator(".dt-row").evaluateAll((all) => all.map((r) => [...r.querySelectorAll(".dt-td")].map((c) => c.textContent ?? "")));
    expect(rows.length).toBeGreaterThan(0);
    const dates = new Set<string>();
    for (const cells of rows) {
      // At a loss after trading cost: never a gain, though a loss of cents can show as 0.
      expect(cells[11] ?? "").not.toMatch(/^\+/);
      dates.add((/until (\d{4}-\d{2}-\d{2})/.exec(cells[cells.length - 1] ?? "") ?? [])[1] ?? "");
    }
    // A lot at a gain never carries the note.
    await page.getByLabel("Filter status").fill("");
    await page.getByLabel("Filter unrealized, $").fill(">0");
    for (const text of await page.locator(".dt-row .dt-td:last-child").allTextContents()) expect(text).not.toContain("wash");
    await open(page, "harvest", { run: c.run, day: c.day });
    const clear = new Set((await page.locator(".dt-row .dt-td:last-child").allTextContents()).map((t) => (/clear (\d{4}-\d{2}-\d{2})/.exec(t) ?? [])[1] ?? ""));
    for (const d of dates) expect(clear.has(d), `Harvest has no lot that clears on ${d}`).toBe(true);
  });

  test("Enter opens the lot, h shows its security in Harvest", async ({ page }) => {
    await open(page, "lots", { run: runs.main });
    const symbol = (await page.locator(".dt-row").first().locator(".dt-td").first().textContent()) ?? "";
    await page.keyboard.press("Enter");
    const panel = page.getByRole("complementary", { name: "Lot detail" });
    await expect(panel).toContainText(`· ${symbol}`);
    await expect(panel).toContainText("Wash sale position");
    await page.keyboard.press("Escape");
    await expect(panel).toBeHidden();
    await page.keyboard.press("h");
    await page.waitForURL(new RegExp(`/harvest/\\?run=${runs.main}&sid=${symbol}`));
    await settled(page);
    await expect(page.getByLabel("Filter harvest candidates")).toHaveValue(symbol);
  });

  test("the run with the most lots scrolls to its last row", async ({ page }) => {
    await open(page, "lots", { run: cases.many_lots.run });
    const n = await rowCount(page);
    expect(n).toBeGreaterThan(300);
    await expect(page.locator(".dt-row")).not.toHaveCount(n);
    await page.keyboard.press("End");
    await expect(page.locator(`.dt-row[aria-rowindex="${n + 1}"]`)).toBeVisible();
    await expect(page.locator(".dt-row.cur")).toHaveAttribute("aria-rowindex", String(n + 1));
  });
});

test.describe("harvest", () => {
  test("ranks by tax value and totals the picked lots", async ({ page }) => {
    await open(page, "harvest", { run: runs.main });
    await expect(page.getByRole("columnheader", { name: /Tax value.*\$/ }).first()).toHaveAttribute("aria-sort", "descending");
    const values = (await page.locator(".dt-row .dt-td:nth-child(12)").allTextContents()).map((t) => Number(t.replace(/,/g, "")));
    expect(values.length).toBeGreaterThan(0);
    for (let k = 1; k < values.length; k++) expect(values[k] as number).toBeLessThanOrEqual(values[k - 1] as number);
    // Five headline figures; the rates are context and sit in the count line.
    await expect(page.locator("dl.kpis > div")).toHaveCount(5);
    await expect(page.locator("dl.kpis")).not.toContainText("Tax rates");
    await expect(page.locator(".count")).toContainText(/taxed at [\d.]+% short, [\d.]+% long · cost \d+\u00a0bp/);

    await page.keyboard.press("Space");
    await page.keyboard.press("j");
    await page.keyboard.press("Space");
    await expect(page.locator(".hints .sel")).toContainText(/2 lots picked · loss \$[\d,]+ · tax value \$[\d,]+/);
    await page.keyboard.press("x");
    await expect(page.locator(".hints .sel")).toHaveCount(0);
    await page.keyboard.press("a");
    await expect(page.locator(".hints .sel")).toContainText(/lots? picked/);
    await expect(page.locator(".hints .sel")).not.toContainText("blocked");
  });

  test("every row says why it is blocked, in words", async ({ page }) => {
    await open(page, "harvest", { run: runs.main });
    await page.getByLabel("Availability").getByRole("button", { name: "Blocked" }).click();
    const status = await page.locator(".dt-row .dt-td:last-child").allTextContents();
    for (const s of status) expect(s).toMatch(/purchase, clear \d{4}-\d{2}-\d{2}|Below \$[\d,]+ minimum trade|No price|Not tradable/);
  });

  test("a day when every candidate is blocked says so and when the first frees up", async ({ page }) => {
    const c = cases.all_blocked;
    test.skip(!c.found, "the fixture set has no all-blocked day");
    await open(page, "harvest", { run: c.run, day: c.day });
    await expect(page.getByText("Nothing can be harvested today.")).toBeVisible();
    await expect(page.locator(".notice")).toContainText(/The first frees up on \d+ \w+ \d{4}\./);
    await expect(page.locator("dl.kpis")).toContainText("0 lots free to sell");
    await page.getByLabel("Availability").getByRole("button", { name: "Available" }).click();
    await expect(page.getByText("No lot at a loss is free to sell today.")).toBeVisible();
  });
});

test.describe("rebalance", () => {
  test("shows the account before and after together, and the trades", async ({ page }) => {
    await open(page, "rebalance", { run: runs.main, risk_aversion: 2000 });
    await expect(page.locator(".status strong")).toHaveText(/^\d+ trades? proposed$/);
    await expect(page.locator(".status p")).toContainText("on top of what the run itself traded that day");
    const table = page.getByRole("table", { name: "Account before and after" });
    await expect(table.getByRole("columnheader", { name: "Before" })).toBeVisible();
    await expect(table.getByRole("columnheader", { name: "After" })).toBeVisible();
    await expect(table.getByRole("row", { name: /Tracking error/ })).toContainText(/[\d.]+\s*[\d.]+\s*[+−]?[\d.]+/);
    // The columns, in the order a trade is read; no Side, one Realized.
    const heads = await page.locator(".dt-th > button").evaluateAll((all) => all.map((b) => (b.firstChild?.textContent ?? "").trim()));
    expect(heads).toEqual(["Symbol", "Shares", "Price", "Value", "Realized gain", "Tax", "Weight", "Weight", "Weight", "TE effect", "Cost", "Sector"]);
    await page.keyboard.press("v");
    await expect(page.getByRole("grid", { name: "Lots the proposal sells" })).toBeVisible();
    await expect(page.getByLabel("Risk aversion")).toHaveValue("2000");
  });

  test("every figure in the summary is one whole-dollar value on its own row", async ({ page }) => {
    await open(page, "rebalance", { run: runs.main, risk_aversion: 2000 });
    const sum = page.locator(".rb-sum");
    for (const label of ["Tax, short-term", "Tax, long-term", "Gains realized", "Losses realized", "Sold", "Bought", "Trading cost"]) {
      const cell = sum.getByRole("row", { name: new RegExp(`^${label}`) }).locator("td");
      await expect(cell).toHaveCount(1);
      await expect(cell).toHaveText(/^−?[\d,]+$/);
    }
    await expect(sum).not.toContainText("·");
    await expect(sum).not.toContainText("saved");
    // The trades table too: cost and tax in whole dollars.
    for (const cell of await page.locator(".dt-row .dt-td:nth-child(11)").allTextContents()) expect(cell).toMatch(/^[\d,]+$/);
    // The objective is behind a disclosure, in basis points to one decimal.
    const detail = page.locator("details.solver");
    await expect(detail.locator("dl")).toBeHidden();
    await detail.locator("summary").click();
    await expect(detail).toContainText(/Objective improvement\s*−?[\d,]+\.\d bp/);
    await expect(detail).toContainText("Iterations");
  });

  test("the effect on tracking error sums over the trades to the change in the summary", async ({ page }) => {
    await open(page, "rebalance", { run: runs.main, risk_aversion: 2000 });
    const body = await page.evaluate(async (path) => (await fetch(path)).json(), `/api/runs/${runs.main}/rebalance?risk_aversion=2000`);
    const total = (body.trades.te_effect as number[]).reduce((a, b) => a + b, 0);
    const change = body.after.tracking_error - body.before.tracking_error;
    // Exact but for the cost's rescaling of untraded weights: far below the two decimals shown, in basis points.
    expect(Math.abs(total - change)).toBeLessThan(5e-7);
    const shown = (await page.locator(".dt-row .dt-td:nth-child(10)").allTextContents()).map((t) => Number(t.replace("\u2212", "-")));
    expect(shown.length).toBe(body.trades.n);
    expect(Math.abs(shown.reduce((a, b) => a + b, 0) - change * 1e4)).toBeLessThan(0.005 * shown.length + 0.01);
  });

  test("at the run's own settings on its last day it says why nothing is traded", async ({ page }) => {
    await open(page, "rebalance", { run: runs.main });
    const head = (await page.locator(".status strong").textContent()) ?? "";
    expect(head).toMatch(/^(No trades proposed|\d+ trades? proposed)$/);
    if (head.startsWith("No trades")) await expect(page.getByText("No trades at these settings.")).toBeVisible();
    await expect(page.getByText("At the run's own settings.")).toBeVisible();
  });

  const HEADS = { relaxed: /proposed, with a limit loosened$/, fallback: /proposed by the threshold rule, not the optimizer$/, hold: /^No trades: the optimizer is holding$/ };
  for (const name of ["relaxed", "fallback", "hold"] as const) {
    test(`a ${name} proposal says so in words, with no setting's raw name`, async ({ page }) => {
      const c = cases[name];
      test.skip(!c.found, `the fixture set has no ${name} case`);
      await open(page, "rebalance", { run: c.run, day: c.day, ...c.settings });
      const status = page.locator(".status");
      await expect(status.locator("strong")).toHaveText(HEADS[name]);
      await expect(status).toHaveClass(new RegExp(name));
      const text = (await status.textContent()) ?? "";
      expect(text).not.toMatch(/_|^(Ok|Relaxed|Fallback|Hold):/);
      if (name === "relaxed") await expect(status.locator("p")).toContainText(/Most names held \(\d+\) could not be met: \d+ held after trading\./);
      else await expect(status.locator("p")).toContainText("The solver ran out of iterations");
    });
  }

  test("a field that cannot be used says so beside its label, moves nothing, and marks the result as not its own", async ({ page }) => {
    await open(page, "rebalance", { run: runs.main });
    const field = page.getByLabel("Risk aversion");
    const button = page.getByRole("button", { name: "Propose trades" });
    await expect(button).toBeEnabled();
    const place = async () => JSON.stringify([await button.boundingBox(), await page.getByLabel("Solver iterations").boundingBox()]);
    const before = await place();
    await field.fill("lots");
    await expect(field).toHaveAttribute("aria-invalid", "true");
    await expect(page.locator("label.field .err")).toHaveText("not a number");
    expect(await place()).toBe(before);
    // The button stays enabled; pressing it goes to the field in error and asks for nothing.
    await expect(button).toBeEnabled();
    await expect(page.locator(".tabs .apart")).toContainText("not for the settings in the form");
    await button.click();
    await expect(field).toBeFocused();
    await expect(page).not.toHaveURL(/risk_aversion/);
    // Helper text is on two fields only, and the rule for blanks is said once.
    await expect(page.locator("label.field .hint")).toHaveCount(2);
    await expect(page.getByText("Blank uses the run's setting.")).toHaveCount(1);

    await field.fill("2000");
    await expect(page.locator(".tabs .apart")).toBeVisible();
    await field.press("Enter");
    await expect(page).toHaveURL(/risk_aversion=2000/);
    await settled(page);
    await expect(page.locator(".tabs .apart")).toHaveCount(0);
    await expect(page.getByText("At settings that differ from the run's own.")).toBeVisible();
    await page.getByRole("button", { name: "Reset" }).click();
    await expect(page).not.toHaveURL(/risk_aversion/);
    await settled(page);
    await expect(page.getByText("At the run's own settings.")).toBeVisible();
  });

  test("a limit can be taken away with none, and given back with a blank", async ({ page }) => {
    const c = cases.relaxed;
    test.skip(!c.found || c.settings?.max_names === undefined, "the fixture set has no names limit to remove");
    await open(page, "rebalance", { run: c.run, day: c.day, ...c.settings });
    const names = page.getByLabel("Most names held");
    await expect(names).toHaveValue(String(c.settings?.max_names));
    const asked = page.waitForRequest(/\/rebalance\?.*without=max_names/);
    await names.fill("none");
    await names.press("Enter");
    await asked;
    await settled(page);
    await expect(page).toHaveURL(/max_names=none/);
    await expect(names).toHaveValue("none");
    await expect(page.locator(".status")).not.toContainText("Most names held");
    // The link reproduces it.
    await page.reload();
    await settled(page);
    await expect(page.getByLabel("Most names held")).toHaveValue("none");
    // A blank field asks for the run's own again.
    await page.getByLabel("Most names held").fill("");
    await page.getByLabel("Most names held").press("Enter");
    await settled(page);
    await expect(page).not.toHaveURL(/max_names/);
  });

  test("e hides the settings rail and brings it back with the cursor in the first field", async ({ page }) => {
    await open(page, "rebalance", { run: runs.main, risk_aversion: 2000 });
    const rail = page.getByRole("form", { name: "Optimizer settings" });
    await expect(rail).toBeVisible();
    expect((await rail.boundingBox())?.width).toBe(220);
    await page.keyboard.press("e");
    await expect(rail).toBeHidden();
    await expect(page.getByRole("button", { name: "Settings" })).toBeVisible();
    await page.keyboard.press("e");
    await expect(page.getByLabel("Risk aversion")).toBeFocused();
  });
});

test.describe("risk", () => {
  test("explains the drift by factor, sector and name", async ({ page }) => {
    await open(page, "risk", { run: runs.main });
    await expect(page.locator("dl.kpis")).toContainText("bp");
    // Four headline figures: the split by source is the first chart, not two more cells.
    await expect(page.locator("dl.kpis > div")).toHaveCount(4);
    const charts = page.locator("figure.chart");
    await expect(charts).toHaveCount(3);
    await expect(charts.nth(0).locator("svg")).toBeVisible();
    await expect(charts.nth(0).locator(".title")).toContainText("of forecast tracking variance");
    await expect(charts.nth(1).locator("svg")).toContainText(/[+−]\d\.\d\d/);
    await expect(charts.nth(2).locator("canvas")).toBeVisible();
    await expect(charts.nth(2).locator(".title")).toContainText(/at the latest decision, on \d+ \w+ \d{4}; half the decisions were at \d+ or less/);
    await expect(page.locator("figcaption")).toHaveCount(1);
    const grid = page.getByRole("grid", { name: "Drift by name" });
    await expect(grid.getByRole("columnheader", { name: /Share of variance/ })).toHaveAttribute("aria-sort", "descending");
    await expect(grid.getByRole("columnheader", { name: "Position" })).toHaveCount(0);
    // Every weight to two decimals, the active weight with its sign.
    const rows = await grid.locator(".dt-row").evaluateAll((all) => all.slice(0, 12).map((r) => [...r.querySelectorAll(".dt-td")].map((c) => c.textContent ?? "")));
    for (const cells of rows) {
      expect(cells[2]).toMatch(/^\d+\.\d\d$/);
      expect(cells[3]).toMatch(/^\d+\.\d\d$/);
      expect(cells[4]).toMatch(/^([+−]\d+\.\d\d|0\.00)$/);
    }
    await expect(grid.locator(".dbar .bar.left").first()).toBeVisible();
    // The table answers its keys without being clicked, though the page also has charts.
    await page.keyboard.press("j");
    await expect(grid.locator(".dt-row").nth(1)).toHaveAttribute("aria-selected", "true");
  });
});

test.describe("table keys without focus", () => {
  test("keys reach the screen's table from the page, and stay out of fields, charts and dialogs", async ({ page }) => {
    await open(page, "harvest", { run: runs.main });
    const grid = page.getByRole("grid");
    await expect(grid).not.toBeFocused();
    await page.keyboard.press("j");
    await expect(page.locator(".dt-row").nth(1)).toHaveClass(/cur/);
    await page.keyboard.press("Space");
    await expect(page.locator(".dt-row.picked")).toHaveCount(1);
    await page.keyboard.press("End");
    await expect(grid).toHaveAttribute("aria-activedescendant", new RegExp(`-r${(await rowCount(page)) - 1}$`));
    await page.keyboard.press("Home");

    // In the filter box the same keys are text.
    await page.keyboard.press("/");
    await page.keyboard.type("jk");
    await expect(page.getByLabel("Filter harvest candidates")).toHaveValue("jk");
    await expect(page.getByText("No lots match the filters.")).toBeVisible();
    await page.keyboard.press("Escape");
    await page.keyboard.press("Escape");

    // A pressed button keeps Enter and Space for itself, and passes the rest on.
    const all = page.getByLabel("Availability").getByRole("button", { name: "All" });
    await all.focus();
    await page.keyboard.press("j");
    await expect(page.locator(".dt-row").nth(1)).toHaveClass(/cur/);
    const picked = await page.locator(".dt-row.picked").count();
    await page.keyboard.press("Space");
    await expect(page.locator(".dt-row.picked")).toHaveCount(picked);

    // With the shortcut list open the table does not move.
    await page.keyboard.press("?");
    await expect(page.getByRole("dialog")).toBeVisible();
    await page.keyboard.press("j");
    await page.keyboard.press("Escape");
    await expect(page.locator(".dt-row").nth(1)).toHaveClass(/cur/);
  });

  test("on Runs, Enter opens the row under the cursor straight after load", async ({ page }) => {
    await open(page, "runs");
    const first = (await page.locator(".dt-row.cur .dt-td").first().textContent()) ?? "";
    await page.keyboard.press("j");
    const second = (await page.locator(".dt-row.cur .dt-td").first().textContent()) ?? "";
    expect(second).not.toBe(first);
    await page.keyboard.press("Enter");
    await expect(page.getByRole("complementary", { name: "Run detail" }).locator("h2")).toContainText(second);
  });
});
