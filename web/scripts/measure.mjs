// Measures the interface budgets of docs/ui.md on the review fixture set and
// prints a table. Not a test: run it by hand after a change to a primitive.
//
//   npm run build && npm run fixtures:review
//   npm run serve -- --port 8398        (in another terminal)
//   PW_CHANNEL=chrome npm run measure
//
// Frame times come from requestAnimationFrame in the page while it is
// driven; an interaction is timed from the event to the second frame after
// it (the first frame that can show its result). Numbers depend on the
// machine; docs/agent/app.md records the reference machine's.
import { readFileSync } from "node:fs";
import { chromium } from "@playwright/test";

const BASE = process.env.OH_BASE ?? "http://127.0.0.1:8398";
const cases = JSON.parse(readFileSync(new URL("../.fixtures/cases.json", import.meta.url), "utf8"));
const runs = cases.runs;
const HEADED = process.env.OH_HEADED === "1";

const browser = await chromium.launch({ channel: process.env.PW_CHANNEL || undefined, headless: !HEADED });
const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, colorScheme: "light" });
const out = [];
const row = (what, value, budget, ok) => out.push({ what, value, budget, ok: ok ? "met" : "MISSED" });

async function open(path) {
  const page = await context.newPage();
  await page.addInitScript(() => {
    window.__cls = 0;
    new PerformanceObserver((list) => {
      for (const e of list.getEntries()) {
        if (e.hadRecentInput) continue;
        window.__cls += e.value;
        // What moved, for the line printed when the budget is missed.
        for (const s of e.sources ?? []) {
          const n = s.node?.nodeType === 1 ? s.node : s.node?.parentElement;
          if (n) (window.__moved ??= []).push(`${n.tagName.toLowerCase()}.${String(n.className).split(" ")[0]} ${Math.round(s.previousRect.x)},${Math.round(s.previousRect.y)} to ${Math.round(s.currentRect.x)},${Math.round(s.currentRect.y)}`);
        }
      }
    }).observe({ type: "layout-shift", buffered: true });
  });
  await page.goto(BASE + path);
  await page.waitForFunction(() => !document.querySelector('astro-island[ssr], [role="status"][aria-label^="Loading"]:not([data-demo] *), [role="status"][aria-label^="Working"], [aria-busy="true"]:not([data-demo] *)'), null, { timeout: 60000 });
  return page;
}

/** Run `drive` (in the page, once per frame) for `ms` and return frame statistics. */
async function frames(page, ms, drive, arg) {
  return page.evaluate(
    async ({ ms, drive, arg }) => {
      const step = new Function("i", "arg", drive);
      const times = [];
      let last = performance.now();
      const start = last;
      let i = 0;
      await new Promise((done) => {
        const tick = (now) => {
          times.push(now - last);
          last = now;
          if (now - start > ms) return done();
          step(i++, arg);
          requestAnimationFrame(tick);
        };
        requestAnimationFrame(tick);
      });
      times.shift();
      times.sort((a, b) => a - b);
      const total = times.reduce((a, b) => a + b, 0);
      return {
        fps: (times.length / total) * 1000,
        median: times[Math.floor(times.length / 2)],
        p95: times[Math.floor(times.length * 0.95)],
        worst: times[times.length - 1],
        slow: times.filter((t) => t > 25).length / times.length,
        n: times.length,
      };
    },
    { ms, drive, arg },
  );
}

/** Time an action in the page from the call to the second frame after it, best of `n` after a warm-up. */
async function timed(page, action, n = 7) {
  const all = await page.evaluate(
    async ({ action, n }) => {
      const act = new Function("i", action);
      const out = [];
      for (let i = 0; i < n + 1; i++) {
        const t0 = performance.now();
        act(i);
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        out.push(performance.now() - t0);
        await new Promise((r) => setTimeout(r, 120));
      }
      return out.slice(1);
    },
    { action, n },
  );
  all.sort((a, b) => a - b);
  return { median: all[Math.floor(all.length / 2)], worst: all[all.length - 1] };
}

const f1 = (x) => x.toFixed(1);
const fpsText = (s) => `${f1(s.fps)} fps; frame median ${f1(s.median)} ms, p95 ${f1(s.p95)} ms, worst ${f1(s.worst)} ms; ${f1(s.slow * 100)}% over 25 ms (${s.n} frames)`;
const KEY = (key, shift = false) => `document.querySelector('.dt').dispatchEvent(new KeyboardEvent('keydown', { key: ${JSON.stringify(key)}, shiftKey: ${shift}, bubbles: true }));`;

// ---------- table: scrolling ----------
{
  const page = await open(`/reference/?run=${runs.main}`);
  await page.locator("[data-ref-table]").scrollIntoViewIfNeeded();
  await page.locator("[data-ref-table] .dt").waitFor();
  const scroll = "const g = document.querySelector('[data-ref-table] .dt'); g.scrollTop = (i * arg) % (g.scrollHeight - g.clientHeight);";
  const rows10 = await page.locator("[data-ref-table] .dt").getAttribute("aria-rowcount");
  let s = await frames(page, 4000, scroll, 60);
  row(`Table scroll, ${Number(rows10) - 1} rows, 60 px a frame (2.4 rows)`, fpsText(s), "60 fps", s.fps >= 58 && s.p95 <= 20);
  s = await frames(page, 4000, scroll, 900);
  row(`Table scroll, ${Number(rows10) - 1} rows, 900 px a frame (a page and a half)`, fpsText(s), "60 fps", s.fps >= 58 && s.p95 <= 20);
  await page.getByRole("button", { name: "Every lot" }).click();
  await page.waitForFunction(() => Number(document.querySelector("[data-ref-table] .dt").getAttribute("aria-rowcount")) > 10001);
  const rowsAll = Number(await page.locator("[data-ref-table] .dt").getAttribute("aria-rowcount")) - 1;
  s = await frames(page, 4000, scroll, 60);
  row(`Table scroll, ${rowsAll} rows, 60 px a frame`, fpsText(s), "60 fps (stated, not a budget)", s.fps >= 58 && s.p95 <= 20);
  s = await frames(page, 4000, scroll, 900);
  row(`Table scroll, ${rowsAll} rows, 900 px a frame`, fpsText(s), "60 fps (stated, not a budget)", s.fps >= 58 && s.p95 <= 20);
  await page.close();
}

// ---------- table: interactions on the largest account ----------
{
  const page = await open(`/lots/?run=${runs.many_lots}`);
  const n = Number(await page.locator(".dt").getAttribute("aria-rowcount")) - 1;
  await page.locator(".dt").focus();
  let t = await timed(page, KEY("j"));
  row(`Move one row, ${n} lots`, `median ${f1(t.median)} ms, worst ${f1(t.worst)} ms`, "< 100 ms", t.worst < 100);
  t = await timed(page, KEY("s"));
  row(`Re-sort by the current column, ${n} lots`, `median ${f1(t.median)} ms, worst ${f1(t.worst)} ms`, "< 100 ms", t.worst < 100);
  for (let k = 0; k < 9; k++) await page.keyboard.press("ArrowRight");
  t = await timed(page, KEY("s"));
  row(`Sort by a column not sorted before (value), ${n} lots`, `median ${f1(t.median)} ms, worst ${f1(t.worst)} ms`, "< 100 ms", t.worst < 100);
  const type = `const el = document.querySelector('input[data-search]'); const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set; set.call(el, i % 2 ? '10' : '1'); el.dispatchEvent(new Event('input', { bubbles: true }));`;
  t = await timed(page, type);
  row(`Filter as you type, ${n} lots`, `median ${f1(t.median)} ms, worst ${f1(t.worst)} ms`, "< 100 ms", t.worst < 100);
  await page.locator("input[data-search]").fill("");
  const group = `const el = document.querySelector('.wb-filters select'); const set = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set; set.call(el, i % 2 ? '' : 'sid'); el.dispatchEvent(new Event('change', { bubbles: true }));`;
  t = await timed(page, group);
  row(`Group by symbol and back, ${n} lots`, `median ${f1(t.median)} ms, worst ${f1(t.worst)} ms`, "< 100 ms", t.worst < 100);
  t = await timed(page, `document.querySelector('.wb-filters .check input').click();`);
  row(`Losses only on and off, ${n} lots`, `median ${f1(t.median)} ms, worst ${f1(t.worst)} ms`, "< 100 ms", t.worst < 100);
  t = await timed(page, `document.dispatchEvent(new KeyboardEvent('keydown', { key: 't', bubbles: true }));`);
  row("Switch theme", `median ${f1(t.median)} ms, worst ${f1(t.worst)} ms`, "< 100 ms", t.worst < 100);
  const parse = await page.evaluate(async (run) => {
    const t0 = performance.now();
    const r = await fetch(`/api/runs/${run}/lots`);
    const t1 = performance.now();
    const text = await r.text();
    const t2 = performance.now();
    JSON.parse(text);
    return { fetch: t1 - t0, read: t2 - t1, parse: performance.now() - t2, mb: text.length / 1e6 };
  }, runs.many_lots);
  row(`Lots payload, ${n} lots (${f1(parse.mb)} MB of JSON, from the server's memory)`, `headers ${f1(parse.fetch)} ms, body ${f1(parse.read)} ms, JSON.parse ${f1(parse.parse)} ms`, "< 100 ms together", parse.fetch + parse.read + parse.parse < 100);
  await page.close();
}

// ---------- chart ----------
{
  const page = await open(`/reference/?run=${runs.main}`);
  await page.locator("[data-ref-chart] canvas").scrollIntoViewIfNeeded();
  const points = await page.evaluate(() => 0);
  const drive = `const el = document.querySelector('[data-ref-chart] .plot'); const keys = arg; el.dispatchEvent(new KeyboardEvent('keydown', { key: keys[Math.floor(i / 12) % keys.length], bubbles: true }));`;
  await page.locator("[data-ref-chart] .plot").focus();
  await page.keyboard.press("+");
  await page.keyboard.press("+");
  let s = await frames(page, 4000, drive, ["ArrowLeft", "ArrowRight"]);
  row("Chart pan, 4,000-day run, one step a frame", fpsText(s), "60 fps", s.fps >= 58 && s.p95 <= 20);
  s = await frames(page, 4000, drive, ["+", "-"]);
  row("Chart zoom in and out, 4,000-day run, one step a frame", fpsText(s), "60 fps", s.fps >= 58 && s.p95 <= 20);
  void points;
  await page.close();
}

// ---------- layout shift and time to data, every screen ----------
for (const screen of ["account", "lots", "harvest", "rebalance", "risk", "runs", "reference"]) {
  const t0 = Date.now();
  const page = await open(`/${screen}/?run=${runs.main}`);
  const ready = Date.now() - t0;
  await page.waitForTimeout(1200);
  const cls = await page.evaluate(() => window.__cls);
  const moved = cls < 0.005 ? "" : `; moved: ${[...new Set(await page.evaluate(() => window.__moved ?? []))].slice(0, 6).join(" | ")}`;
  row(`Layout shift, ${screen} (cold load to data in ${ready} ms)`, `CLS ${cls.toFixed(4)}${moved}`, "0 after first paint", cls < 0.005);
  await page.close();
}

// ---------- a proposal ----------
{
  const page = await open(`/rebalance/?run=${runs.main}`);
  const times = [];
  for (const ra of [150, 300, 600, 1200, 2400]) {
    const t0 = Date.now();
    await page.getByLabel("Risk aversion").fill(String(ra));
    await page.getByLabel("Risk aversion").press("Enter");
    await page.waitForFunction((v) => document.querySelector('.rb-out [aria-busy="false"]') && new URLSearchParams(location.search).get("risk_aversion") === v && document.querySelector(".rb-form input").value === v, String(ra));
    times.push(Date.now() - t0);
  }
  times.sort((a, b) => a - b);
  row("Propose trades at new settings, 100 names (solve included)", `median ${times[2]} ms, worst ${times[4]} ms`, "< 100 ms", times[4] < 100);
  await page.close();
}

await browser.close();
const w = Math.max(...out.map((r) => r.what.length));
for (const r of out) console.log(`${r.what.padEnd(w)}  ${r.ok.padEnd(6)}  ${r.value}   [budget: ${r.budget}]`);
