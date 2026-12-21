// Bundle-size limits, checked on the built site (npm run build first).
//
// "Initial script" is everything a page runs before it can be used: the
// inline scripts in its HTML, the island's component and renderer modules,
// and every module those import statically. Modules reached only through
// import() (uPlot, Observable Plot) load on demand and are reported, not
// counted. Sizes are gzip -9, the encoding the API serves.
import { readFileSync, readdirSync, statSync } from "node:fs";
import { dirname, join, posix } from "node:path";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";

const dist = fileURLToPath(new URL("../dist/", import.meta.url));
const LIMITS = { script: 200 * 1024, css: 24 * 1024, html: 8 * 1024, lazy: 160 * 1024 };
// Study pages carry their figures as SVG in the HTML and run no island: the
// page is the figure. Script is the theme switch alone.
// html: the largest full-data page was 13.9 KB gzip (2026-12-21); 24 KB leaves room.
const STUDY = { script: 60 * 1024, css: 8 * 1024, html: 24 * 1024, lazy: 0 };
const limitsFor = (name) => (name.startsWith("/study") ? STUDY : LIMITS);

const gz = (buf) => gzipSync(buf, { level: 9 }).length;
const kb = (n) => (n / 1024).toFixed(1).padStart(7) + " KB";
const read = (url) => readFileSync(join(dist, url.replace(/^\//, "")));

function pages(dir = dist, out = []) {
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) pages(path, out);
    else if (name.endsWith(".html")) out.push(path);
  }
  return out;
}

/** Follow static imports from `url`; collect dynamic ones apart. */
function walk(url, seen, lazy) {
  if (seen.has(url)) return;
  seen.add(url);
  const code = read(url).toString("utf8");
  const base = posix.dirname(url);
  for (const m of code.matchAll(/(?:import|export)\s*(?:[^"'()]*?from\s*)?["'](\.{1,2}\/[^"']+)["']/g)) {
    walk(posix.join(base, m[1]), seen, lazy);
  }
  for (const m of code.matchAll(/import\(\s*["'`](\.{1,2}\/[^"'`]+)["'`]\s*\)/g)) lazy.add(posix.join(base, m[1]));
}

let failed = false;
const rows = [];
const lazyAll = new Set();
for (const page of pages()) {
  const html = readFileSync(page, "utf8");
  const name = "/" + posix.relative(dist.replace(/\\/g, "/"), dirname(page).replace(/\\/g, "/"));
  const seen = new Set();
  const lazy = new Set();
  for (const m of html.matchAll(/(?:component-url|renderer-url|before-hydration-url)="([^"]+)"/g)) walk(m[1], seen, lazy);
  for (const m of html.matchAll(/<script[^>]*\ssrc="([^"]+)"/g)) walk(m[1], seen, lazy);
  for (const m of html.matchAll(/<link[^>]*rel="modulepreload"[^>]*href="([^"]+)"/g)) walk(m[1], seen, lazy);
  const inline = [...html.matchAll(/<script(?![^>]*\ssrc=)[^>]*>([\s\S]*?)<\/script>/g)].map((m) => m[1]).join("\n");
  // Static chunks compress together on the wire only per file: sum per-file gzip.
  let script = gz(Buffer.from(inline));
  let raw = Buffer.byteLength(inline);
  for (const url of seen) {
    const buf = read(url);
    script += gz(buf);
    raw += buf.length;
  }
  let css = 0;
  for (const m of html.matchAll(/<link[^>]*rel="stylesheet"[^>]*href="([^"]+)"/g)) css += gz(read(m[1]));
  for (const m of html.matchAll(/<style[^>]*>([\s\S]*?)<\/style>/g)) css += gz(Buffer.from(m[1]));
  // A chunk loaded on demand may itself import statically: count the lot once per page.
  const lazySeen = new Set();
  for (const url of lazy) if (!seen.has(url)) walk(url, lazySeen, new Set());
  let lazySize = 0;
  for (const url of lazySeen) if (!seen.has(url)) lazySize += gz(read(url));
  for (const url of lazySeen) if (!seen.has(url)) lazyAll.add(url);
  const htmlSize = gz(Buffer.from(html));
  const L = limitsFor(name);
  const over = script > L.script || css > L.css || htmlSize > L.html || lazySize > L.lazy;
  failed ||= over;
  rows.push({ name: name === "/" ? "/ (account)" : name, script, raw, css, html: htmlSize, lazy: lazySize, files: seen.size, over });
}

console.log("page                  initial script       raw   files        css       html   on demand");
for (const r of rows.sort((a, b) => a.name.localeCompare(b.name))) {
  console.log(`${r.name.padEnd(20)} ${kb(r.script)}${kb(r.raw)} ${String(r.files).padStart(7)} ${kb(r.css)} ${kb(r.html)} ${kb(r.lazy)}${r.over ? "   OVER" : ""}`);
}
console.log(`limits               ${kb(LIMITS.script)}                    ${kb(LIMITS.css)} ${kb(LIMITS.html)} ${kb(LIMITS.lazy)}`);
console.log(`study limits         ${kb(STUDY.script)}                    ${kb(STUDY.css)} ${kb(STUDY.html)} ${kb(STUDY.lazy)}`);
console.log("\nchunks loaded on demand:");
for (const url of [...lazyAll].sort()) console.log(`  ${url.padEnd(40)} ${kb(gz(read(url)))}`);
let fonts = 0;
let fontFiles = 0;
for (const name of readdirSync(join(dist, "fonts"))) if (name.endsWith(".woff2")) (fonts += statSync(join(dist, "fonts", name)).size), (fontFiles += 1);
console.log(`\nfonts (woff2, ${fontFiles} files, already compressed): ${kb(fonts)}`);
if (failed) {
  console.error("\nA bundle is over its limit.");
  process.exit(1);
}
