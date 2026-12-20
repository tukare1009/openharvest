import { expect, test } from "@playwright/test";
import { SCREENS, WIDTHS, address, cases, open, runs, settled, watch } from "./support";

test.describe("every screen", () => {
  for (const screen of [...SCREENS, "reference"] as const) {
    test(`${screen} loads on real data, stays on this machine and logs no error`, async ({ page }) => {
      const seen = watch(page);
      await open(page, screen, { run: runs.main });
      const title = screen.charAt(0).toUpperCase() + screen.slice(1);
      await expect(page.getByRole("heading", { level: 1 })).toHaveText(title);
      await expect(page.getByRole("link", { name: title, exact: false }).first()).toHaveAttribute("aria-current", "page");
      // The run and its manifest are on every view.
      await expect(page.getByLabel("Run", { exact: true })).toHaveValue(runs.main);
      await expect(page.getByRole("link", { name: "Manifest" })).toHaveAttribute("href", new RegExp(`/runs/\\?run=${runs.main}`));
      await expect(page.locator(".state.err:not([data-demo] *)")).toHaveCount(0);
      expect(seen.problems).toEqual([]);
    });
  }

  test("the bare address opens the account of a finished run", async ({ page }) => {
    await page.goto("/");
    await settled(page);
    await expect(page.getByRole("heading", { level: 1 })).toHaveText("Account");
    await expect(page.locator("dl.kpis dd").first()).toContainText("$");
  });
});

test.describe("keyboard", () => {
  test("number keys move between screens and keep the run and day", async ({ page }) => {
    await open(page, "account", { run: runs.threshold });
    const order = ["lots", "harvest", "rebalance", "risk", "runs", "account"];
    const keys = ["2", "3", "4", "5", "6", "1"];
    for (let k = 0; k < keys.length; k++) {
      await page.keyboard.press(keys[k] as string);
      await page.waitForURL(new RegExp(`/${order[k]}/\\?run=${runs.threshold}`));
      await settled(page);
    }
  });

  test("? lists the shortcuts and Escape closes the list", async ({ page }) => {
    await open(page, "lots", { run: runs.main });
    await page.keyboard.press("?");
    const help = page.getByRole("dialog");
    await expect(help).toBeVisible();
    await expect(help).toContainText("Sort by the chosen column");
    await expect(help).toContainText("Show the lot's security in Harvest");
    // No key overprints its description, on any row.
    const overlaps = await help.locator("dl > div").evaluateAll((rows) =>
      rows.filter((row) => {
        const key = row.querySelector("dt")?.lastElementChild?.getBoundingClientRect();
        const does = row.querySelector("dd")?.getBoundingClientRect();
        return !key || !does || key.right > does.left;
      }).length,
    );
    expect(overlaps).toBe(0);
    await page.keyboard.press("Escape");
    await expect(help).toBeHidden();
  });

  test("the shortcut list fits a short window and scrolls inside it", async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 560 });
    await open(page, "lots", { run: runs.main });
    await page.keyboard.press("?");
    const help = page.getByRole("dialog");
    await expect(help).toBeVisible();
    const box = await help.boundingBox();
    expect(box).not.toBeNull();
    expect(box?.y ?? -1).toBeGreaterThanOrEqual(0);
    expect((box?.y ?? 0) + (box?.height ?? 0)).toBeLessThanOrEqual(560);
    await help.getByText("Open the row, or open and close a group").scrollIntoViewIfNeeded();
    await expect(help.getByText("Open the row, or open and close a group")).toBeInViewport();
  });

  test("t switches the theme and the choice survives a reload", async ({ page }) => {
    await open(page, "lots", { run: runs.main });
    await expect(page.locator("html")).toHaveClass("theme-light");
    await page.keyboard.press("t");
    await expect(page.locator("html")).toHaveClass("theme-dark");
    await page.reload();
    await expect(page.locator("html")).toHaveClass("theme-dark");
  });

  test("r and d reach the run and the day, and a day that is not a trading day offers the nearest", async ({ page }) => {
    await open(page, "lots", { run: runs.main });
    await page.keyboard.press("r");
    await expect(page.getByLabel("Run", { exact: true })).toBeFocused();
    await page.keyboard.press("Escape");
    await page.keyboard.press("d");
    const day = page.getByLabel("Day", { exact: true });
    await expect(day).toBeFocused();
    await day.fill("2010-01-09");
    await day.press("Enter");
    const alert = page.getByRole("alert");
    await expect(alert).toContainText("2010-01-09 is not a trading day");
    await alert.getByRole("button", { name: "Go to 2010-01-08" }).click();
    await settled(page);
    await expect(page).toHaveURL(/day=2010-01-08/);
    await expect(page.locator(".wb-top .asof")).toContainText("As of 2010-01-08 close");
    await page.getByRole("button", { name: "Go to run end" }).click();
    await expect(page).not.toHaveURL(/day=/);
  });
});

test.describe("runs that cannot be shown", () => {
  test("a failed run says what failed and where to look, on every account screen", async ({ page }) => {
    for (const screen of ["account", "lots", "harvest", "rebalance", "risk"]) {
      await open(page, screen, { run: runs.failed });
      const alert = page.getByRole("alert");
      await expect(alert).toContainText("This run did not finish");
      await expect(alert).toContainText("refuse_flagged");
      await expect(alert).not.toContainText("BacktestError");
      await expect(alert.getByRole("link", { name: "Open it in Runs" })).toBeVisible();
    }
  });

  test("a run that is not in the folder offers the latest finished one", async ({ page }) => {
    await open(page, "lots", { run: "bt-000000000000" });
    await expect(page.getByText("Run bt-000000000000 is not in this folder.")).toBeVisible();
    await page.getByRole("button", { name: "Show the latest finished run" }).click();
    await settled(page);
    await expect(page.getByRole("grid")).toBeVisible();
  });

  test("the Runs screen lists the failed run and shows its error", async ({ page }) => {
    await open(page, "runs");
    const grid = page.getByRole("grid");
    await expect(grid).toContainText("Did not finish");
    await page.getByLabel("Status").getByRole("button", { name: "Not finished" }).click();
    await expect(page.locator(".count")).toContainText("showing 1");
    // The filter button just pressed keeps Enter for itself; the row is opened as a reader would, with a double click.
    await page.locator(".dt-row").first().dblclick();
    const panel = page.getByRole("complementary", { name: "Run detail" });
    await expect(panel).toContainText(runs.failed);
    await expect(panel).toContainText("refuse_flagged");
    await expect(panel).not.toContainText("BacktestError:");
    await page.keyboard.press("Escape");
    await expect(panel).toBeHidden();
  });

  test("a run opened by its address is the row under the cursor, finished or not", async ({ page }) => {
    for (const id of [runs.main, runs.failed, runs.threshold]) {
      await open(page, "runs", { run: id, open: 1 });
      const panel = page.getByRole("complementary", { name: "Run detail" });
      await expect(panel.locator("h2")).toContainText(id);
      await expect(page.locator(".dt-row.cur")).toContainText(id);
    }
    // With the panel open the cursor and the panel are one selection.
    const before = await page.locator(".dt-row.cur .dt-td").first().textContent();
    await page.keyboard.press("k");
    const now = (await page.locator(".dt-row.cur .dt-td").first().textContent()) ?? "";
    expect(now).not.toBe(before);
    await expect(page.getByRole("complementary", { name: "Run detail" }).locator("h2")).toContainText(now);
  });

  test("a finished run's manifest opens beside the table and its files check out", async ({ page }) => {
    await open(page, "runs", { run: runs.main, open: 1 });
    const panel = page.getByRole("complementary", { name: "Run detail" });
    await expect(panel).toContainText("Finished.");
    await expect(page.locator(".dt-row.cur")).toContainText(runs.main);
    // Beside the open panel the table keeps the columns that fit whole and does not scroll sideways.
    const fit = await page.locator(".dt").evaluate((el) => el.scrollWidth <= el.clientWidth);
    expect(fit).toBe(true);
    await expect(page.getByRole("columnheader", { name: /^Run/ })).toBeVisible();
    await expect(panel).toContainText("Inputs hash");
    await panel.getByRole("button", { name: "Check files" }).click();
    await expect(panel).toContainText(/All \d+ files match their recorded hashes\./);
    await expect(panel.getByRole("link", { name: "Open account" })).toHaveAttribute("href", `/account/?run=${runs.main}`);
  });
});

test.describe("account", () => {
  test("negative cash is stated above the account, not only coloured", async ({ page }) => {
    const c = cases.negative_cash;
    test.skip(!c.found, "the fixture set has no negative-cash day");
    await open(page, "account", { run: c.run, day: c.day });
    await expect(page.getByText(/Cash is negative: −\$[\d,]+\./)).toBeVisible();
    await expect(page.locator("dl.kpis")).toContainText(/cash −\$/);
    await open(page, "lots", { run: c.run, day: c.day });
    await expect(page.getByText(/Cash is negative/)).toBeVisible();
  });

  test("a day with a missing price says which lots are valued at an earlier close", async ({ page }) => {
    const c = cases.missing_price;
    test.skip(!c.found, "the fixture set has no missing-price day");
    await open(page, "lots", { run: c.run, day: c.day });
    await expect(page.getByText(/had no price on this day/)).toBeVisible();
    await expect(page.getByRole("grid")).toBeVisible();
    await page.locator("input[data-search]").press("Escape");
    await page.getByRole("grid").press("f");
    await page.getByLabel("Filter status").fill("earlier close");
    await expect(page.locator(".dt-row").first()).toContainText("Valued at an earlier close");
  });

  test("the charts draw, state a finding and name their run", async ({ page }) => {
    await open(page, "account", { run: runs.main });
    const charts = page.locator("figure.chart");
    await expect(charts).toHaveCount(3);
    // The lead chart is the relative return; growth is one of the two small ones.
    await expect(charts.first().locator(".title")).toContainText(/The account is [\d.]+% (ahead of|behind) the index/);
    await expect(charts.first().locator(".read")).toContainText(/Relative [+−]/);
    await expect(charts.first().locator("canvas")).toBeVisible();
    await expect(charts.nth(1).locator(".read")).toContainText(/Index .*Account /);
    // The source is stated once on the screen, under the first figure.
    await expect(page.locator("figcaption")).toHaveCount(1);
    await expect(charts.first().locator("figcaption")).toContainText(`Run ${runs.main}`);
    await expect(page.getByRole("table")).toContainText("All years");
    await expect(page.locator("dl.kpis")).toContainText("Relative return");
    await expect(page.locator("dl.kpis")).toContainText("Tax saved");
    await expect(page.locator("main")).not.toContainText("Tax value of losses");
    await expect(page.locator("main")).not.toContainText("Against index");
    await expect(page.locator("main")).not.toContainText("Account rebuilt");
  });

  test("the two small charts start at the same height at every width", async ({ page }) => {
    for (const size of WIDTHS) {
      await page.setViewportSize(size);
      await open(page, "account", { run: runs.main });
      const tops = await page.locator(".figs figure.chart .plot").evaluateAll((plots) => plots.map((p) => Math.round(p.getBoundingClientRect().top)));
      expect(tops).toHaveLength(2);
      expect(tops[0]).toBe(tops[1]);
    }
  });

  test("the tax years table states a level, not a change, and hides a total of one row", async ({ page }) => {
    await open(page, "account", { run: runs.main });
    const table = page.getByRole("table");
    const tax = await table.locator("tbody tr td:nth-child(7)").allTextContents();
    expect(tax.length).toBeGreaterThan(1);
    for (const cell of tax) expect(cell).not.toMatch(/^\+/);
    expect((await table.boundingBox())?.width ?? 0).toBeLessThanOrEqual(920);
  });

  test("a chart zooms and pans from the keyboard and zero restores it", async ({ page }) => {
    await open(page, "account", { run: runs.main });
    const plot = page.locator("figure.chart .plot").first();
    await expect(plot.locator("canvas")).toBeVisible();
    const read = page.locator("figure.chart .read").first();
    const whole = await read.textContent();
    await plot.focus();
    await page.keyboard.press("+");
    await page.keyboard.press("+");
    await page.keyboard.press("ArrowLeft");
    await page.keyboard.press("ArrowLeft");
    await page.keyboard.press("ArrowLeft");
    await expect(read).not.toHaveText(whole ?? "");
    await page.keyboard.press("0");
    await expect(read).toHaveText(whole ?? "");
  });
});

test.describe("changing the run or the day", () => {
  test("a run switch never shows two runs at once, however slowly the new one answers", async ({ page }) => {
    await open(page, "account", { run: runs.main });
    const kpis = page.locator("dl.kpis");
    const before = (await kpis.textContent()) ?? "";
    const firstValue = (await kpis.locator("dd span").first().textContent()) ?? "";

    // Hold the other run's summary back; its series and tax years answer at once.
    let release: () => void = () => undefined;
    const held = new Promise<void>((done) => (release = done));
    await page.route(`**/api/runs/${runs.threshold}/summary*`, async (route) => {
      await held;
      await route.continue();
    });
    await page.getByLabel("Run", { exact: true }).selectOption(runs.threshold);
    await expect(page).toHaveURL(new RegExp(`run=${runs.threshold}`));

    // While it is held: the figures and the facts are placeholders, not the old run's.
    await expect(kpis).toHaveAttribute("aria-busy", "true");
    await expect(kpis).not.toContainText(firstValue);
    await expect(page.locator(".facts-groups[role=status]")).toBeVisible();
    // Nothing that names a run names the old one.
    await expect(page.locator("figcaption")).not.toContainText(runs.main);
    await expect(page.locator(".wb-top .asof")).not.toContainText("As of");
    // The new run's charts may already be there; they are the new run's.
    await expect(page.locator("figure.chart figcaption").first()).toContainText(runs.threshold);

    release();
    await settled(page);
    await expect(kpis).not.toHaveAttribute("aria-busy", "true");
    expect(await kpis.textContent()).not.toBe(before);
    await expect(page.locator("figcaption")).toContainText(`Run ${runs.threshold}`);
  });

  test("an answer that arrives after its question was replaced is dropped", async ({ page }) => {
    await open(page, "account", { run: runs.main });
    const settledText = (await page.locator("dl.kpis").textContent()) ?? "";
    let release: () => void = () => undefined;
    const held = new Promise<void>((done) => (release = done));
    await page.route(`**/api/runs/${runs.threshold}/summary*`, async (route) => {
      await held;
      await route.continue().catch(() => undefined);
    });
    const pick = page.getByLabel("Run", { exact: true });
    await pick.selectOption(runs.threshold);
    await expect(page.locator("dl.kpis")).toHaveAttribute("aria-busy", "true");
    await pick.selectOption(runs.main);
    await settled(page);
    release();
    await page.waitForTimeout(300);
    await expect(page.locator("dl.kpis")).toHaveText(settledText);
    await expect(page.locator("figcaption")).toContainText(`Run ${runs.main}`);
  });

  test("another day of the same run keeps the page, dimmed as one, until the new day answers", async ({ page }) => {
    await open(page, "lots", { run: runs.main });
    let release: () => void = () => undefined;
    const held = new Promise<void>((done) => (release = done));
    await page.route(/\/api\/runs\/[^/]+\/(lots|summary)\?day=2010-01-08/, async (route) => {
      await held;
      await route.continue();
    });
    const day = page.getByLabel("Day", { exact: true });
    await day.fill("2010-01-08");
    await day.press("Enter");
    const screen = page.locator(".screen.is-stale");
    await expect(screen).toBeVisible();
    // One element carries the dimming, and every block that depends on the day is inside it.
    await expect(screen.locator(".wide-only dl.kpis")).toBeVisible();
    await expect(screen.locator(".wide-only .dt")).toBeVisible();
    expect(await screen.locator(".wide-only").evaluate((el) => getComputedStyle(el).opacity)).not.toBe("1");
    // After 200 ms the top bar says it is working.
    await expect(page.locator(".wb-top .asof")).toContainText(/Loading|Rebuilding the account/);
    release();
    await settled(page);
    await expect(page.locator(".screen.is-stale")).toHaveCount(0);
    await expect(page.locator(".wb-top .asof")).toContainText("As of 2010-01-08 close");
  });

  test("Back steps through the runs and days chosen", async ({ page }) => {
    await open(page, "lots", { run: runs.main });
    await page.getByLabel("Run", { exact: true }).selectOption(runs.threshold);
    await settled(page);
    const day = page.getByLabel("Day", { exact: true });
    await day.fill("2010-01-08");
    await day.press("Enter");
    await settled(page);
    await expect(page).toHaveURL(/day=2010-01-08/);
    await page.goBack();
    await settled(page);
    await expect(page).not.toHaveURL(/day=/);
    await expect(page.getByLabel("Run", { exact: true })).toHaveValue(runs.threshold);
    await page.goBack();
    await settled(page);
    await expect(page.getByLabel("Run", { exact: true })).toHaveValue(runs.main);
    await expect(page.locator(".wb-top .asof")).toContainText("As of");
  });

  test("the run list leads with what a run is and ends with its id", async ({ page }) => {
    await open(page, "account", { run: runs.main });
    const label = (await page.getByLabel("Run", { exact: true }).locator("option:checked").textContent()) ?? "";
    expect(label).toMatch(new RegExp(`^[a-z ]+ · \\d+ stocks · \\d{4}(\u2013\\d{4})? · .*${runs.main}$`));
  });
});

test.describe("layout", () => {
  for (const size of WIDTHS) {
    test(`at ${size.width} px no table loses a column, a header or a status`, async ({ page }) => {
      await page.setViewportSize(size);
      const views: [string, Record<string, string | number | null | undefined>, ((p: typeof page) => Promise<void>)?][] = [
        ["lots", { run: runs.main }],
        ["lots", { run: runs.main }, async (p) => p.getByRole("columnheader", { name: /Unrealized/ }).first().getByRole("button").click()],
        ["lots", { run: runs.many_lots }],
        ["lots", { run: runs.many_lots }, async (p) => p.getByRole("columnheader", { name: /^Shares/ }).getByRole("button").click()],
        ["lots", { run: cases.missing_price.run, day: cases.missing_price.day }],
        ["harvest", { run: runs.many_lots }],
        ["harvest", { run: runs.main }],
        ["harvest", { run: cases.all_blocked.run, day: cases.all_blocked.day }],
        ["rebalance", { run: runs.main, risk_aversion: 2000 }],
        ["rebalance", { run: runs.main, risk_aversion: 2000 }, async (p) => p.keyboard.press("v")],
        ["rebalance", { run: cases.relaxed.run, day: cases.relaxed.day, ...cases.relaxed.settings }],
        ["risk", { run: runs.main }],
        ["runs", {}],
        [
          "reference",
          {},
          async (p) => {
            await p.getByRole("heading", { name: "Data table" }).scrollIntoViewIfNeeded();
            await expect(p.locator(".dt .dt-row").first()).toBeVisible();
          },
        ],
      ];
      for (const [screen, params, then] of views) {
        await open(page, screen, params);
        if (then) await then(page);
        const what = `${address(screen, params)}${then ? " after a step" : ""} at ${size.width}`;
        const grid = page.locator(".dt").first();
        await expect(grid, what).toBeVisible();
        const fit = await grid.evaluate((el) => ({ scroll: el.scrollWidth, client: el.clientWidth }));
        expect(fit.scroll, `${what}: the table is wider than its frame`).toBeLessThanOrEqual(fit.client);
        // Measured as text, to a fraction of a pixel: an ellipsis appears when the text is wider than its box by any amount.
        const cut = await grid.evaluate((el) =>
          [...el.querySelectorAll<HTMLElement>(".dt-th > button, .dt-row:not(.grp) .dt-td")]
            .filter((c) => {
              const style = getComputedStyle(c);
              const room = c.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
              const text = document.createRange();
              text.selectNodeContents(c);
              return text.getBoundingClientRect().width > room + 0.01 || c.scrollWidth > c.clientWidth + 1;
            })
            .map((c) => (c.textContent ?? "").slice(0, 60)),
        );
        expect(cut, `${what}: text cut short`).toEqual([]);
      }
    });

    test(`at ${size.width} px no headline note is cut short and the summary labels keep to one line`, async ({ page }) => {
      await page.setViewportSize(size);
      for (const [screen, params] of [
        ["account", { run: runs.main }],
        ["account", { run: runs.unlimited }],
        ["account", { run: cases.negative_cash.run, day: cases.negative_cash.day }],
        ["harvest", { run: runs.main }],
        ["risk", { run: runs.main }],
      ] as const) {
        await open(page, screen, params);
        const cut = await page.locator("dl.kpis").evaluate((el) =>
          [...el.querySelectorAll<HTMLElement>("dt, dd, small")].filter((c) => c.scrollWidth > c.clientWidth + 1).map((c) => c.textContent),
        );
        expect(cut, `${screen} at ${size.width}`).toEqual([]);
      }
      await open(page, "rebalance", { run: runs.main, risk_aversion: 2000 });
      const rows = await page.locator(".rb-sum tbody th").evaluateAll((cells) => cells.map((c) => Math.round(c.getBoundingClientRect().height)));
      expect(Math.max(...rows) - Math.min(...rows)).toBeLessThanOrEqual(1);
      // The settings rail shows all of itself: nothing is clipped below its last line.
      const rail = await page.locator(".rb-form").evaluate((el) => ({ scroll: el.scrollHeight, client: el.clientHeight }));
      expect(rail.scroll).toBeLessThanOrEqual(rail.client);
    });
  }

  for (const width of [390, 900, 1023]) {
    test(`below 1024 px (${width}) there is one plain line and the account's summary, read-only`, async ({ page }) => {
      await page.setViewportSize({ width, height: 800 });
      for (const screen of ["account", "lots", "rebalance"]) {
        await page.goto(address(screen, { run: runs.main }));
        await expect(page.getByText("The workbench needs a window at least 1024 px wide.")).toBeVisible();
        const facts = page.locator(".narrow-facts");
        await expect(facts).toContainText("Account value");
        await expect(facts).toContainText("Relative return");
        // Nothing to operate, no table, no key hints, and no sideways scroll.
        await expect(page.locator(".dt")).toHaveCount(0);
        await expect(page.locator("kbd:visible")).toHaveCount(0);
        await expect(page.locator("main").locator("input:visible, select:visible, button:visible")).toHaveCount(0);
        expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
      }
    });
  }

  test("at 1024 px the workbench is laid out", async ({ page }) => {
    await page.setViewportSize({ width: 1024, height: 768 });
    await open(page, "lots", { run: runs.main });
    await expect(page.getByRole("grid")).toBeVisible();
    await expect(page.getByText("The workbench needs a window")).toHaveCount(0);
  });
});
