// The study's figures, one function per figure. Each returns the Plot
// options for a width; render.ts draws them at build time. House style, as
// in the workbench: no frame, a light grid on the value axis only, a zero
// rule where a sign matters, direct labels instead of legends, the mean as
// a dot and its 95% interval over markets as a rule through it.

import type * as PlotNS from "@observablehq/plot";
import { MINUS, dateText, int, num, numSigned } from "../lib/format";
import type { Interval, Point, Row } from "./load";
import { NARROW, around, type Options } from "./render";

type Plot = typeof PlotNS;
const C1 = "var(--series-1)";
const C2 = "var(--series-2)";
const C3 = "var(--series-3)";
const NEUTRAL = "var(--neutral-series)";
const GRID = { stroke: "var(--rule)", strokeOpacity: 1 };
const ZERO = { stroke: "var(--text-3)" };
const TEXT = { fill: "var(--text)", fontSize: 12 };
const MUTED = { fill: "var(--text-2)", fontSize: 11 };

const narrow = (w: number) => w <= NARROW + 40;
const signedTick = (x: number) => (x === 0 ? "0" : numSigned(x, 0));
const plainTick = (x: number) => int(x);

/** A value axis's title: the unit, above the axis. */
const unit = (label: string) => ({ label, labelAnchor: "top" as const, labelArrow: "none" as const });
/** Room above the plot for that title. */
const TOP = 26;

export interface Labeled {
  key: string;
  label: string;
}

/**
 * Direct labels that do not overprint: the values moved apart until each is
 * at least `gap` pixels from the next, on a linear axis of `domain` drawn
 * `height` pixels tall (less the default margins). Order is kept.
 */
export function spread(values: (number | null)[], domain: [number, number], height: number, gap = 14, log = false): (number | null)[] {
  const f = (v: number) => (log ? Math.log(v) : v);
  const g = (v: number) => (log ? Math.exp(v) : v);
  const per = (f(domain[1]) - f(domain[0])) / Math.max(height - 36, 1);
  const idx = values.map((v, i) => [v, i] as const).filter((x): x is readonly [number, number] => x[0] !== null).sort((a, b) => a[0] - b[0]);
  const pos = idx.map(([v]) => f(v));
  for (let k = 1; k < pos.length; k++) pos[k] = Math.max(pos[k] as number, (pos[k - 1] as number) + gap * per);
  // Re-centre the group so it sits on the values, not above them.
  const shift = (pos.reduce((a, b) => a + b, 0) - idx.reduce((a, [v]) => a + f(v), 0)) / Math.max(pos.length, 1);
  const out: (number | null)[] = values.map(() => null);
  idx.forEach(([, i], k) => (out[i] = g((pos[k] as number) - shift)));
  return out;
}

// ---------- result 1 ----------

export interface StartRow {
  date: Date;
  label: string;
  post: Interval;
  pre: Interval;
}

/** Advantage by start date: after liquidation (with each market's value) and before. */
export function byStart(rows: StartRow[], height: number): (plot: Plot, width: number) => Options {
  return (Plot, width) => {
    const small = narrow(width);
    const labels = rows.map((r) => r.label);
    const dots = rows.flatMap((r) => (r.post.values ?? []).map((v) => ({ label: r.label, v })));
    const all = [...rows.flatMap((r) => [r.post.lo, r.post.hi, r.pre.lo, r.pre.hi]), ...dots.map((d) => d.v)];
    const last = rows[rows.length - 1];
    const off = small ? 5 : 7;
    const domain = around(all);
    const [yPost, yPre] = last ? spread([last.post.mean, last.pre.mean], domain, height) : [null, null];
    return {
      marginTop: TOP,
      marginLeft: 40,
      marginRight: small ? 64 : 128,
      x: { type: "point", domain: labels, padding: 0.4, label: null, tickFormat: (d: string, i: number) => (small && i % 2 ? "" : d) },
      y: { domain, ...unit("Advantage, bp a year"), tickFormat: signedTick, ticks: 5 },
      marks: [
        Plot.gridY({ ...GRID, ticks: 5 }),
        Plot.ruleY([0], ZERO),
        Plot.dot(dots, { x: "label", y: "v", r: 1.6, fill: NEUTRAL, fillOpacity: 0.55, dx: -off }),
        Plot.ruleX(rows, { x: "label", y1: (r: StartRow) => r.pre.lo, y2: (r: StartRow) => r.pre.hi, stroke: C2, strokeWidth: 1.5, dx: off }),
        Plot.dot(rows, { x: "label", y: (r: StartRow) => r.pre.mean, r: 3.2, fill: C2, dx: off }),
        Plot.ruleX(rows, { x: "label", y1: (r: StartRow) => r.post.lo, y2: (r: StartRow) => r.post.hi, stroke: C1, strokeWidth: 1.5, dx: -off }),
        Plot.dot(rows, { x: "label", y: (r: StartRow) => r.post.mean, r: 3.2, fill: C1, dx: -off }),
        ...(last
          ? [
              Plot.text([last], { x: "label", y: () => yPost, text: () => (small ? "after" : "after liquidation"), textAnchor: "start", dx: off + 12, ...TEXT, fill: C1 }),
              Plot.text([last], { x: "label", y: () => yPre, text: () => (small ? "before" : "before liquidation"), textAnchor: "start", dx: off + 12, ...TEXT, fill: C2 }),
            ]
          : []),
      ],
    } as Options;
  };
}

export interface Part {
  name: string;
  /** The label on a phone. */
  short: string;
  iv: Interval;
  total: boolean;
}

/** The advantage in parts: horizontal dots with intervals, totals in the series colour. */
export function parts(rows: Part[]): (plot: Plot, width: number) => Options {
  return (Plot, width) => {
    const small = narrow(width);
    const all = rows.flatMap((r) => [r.iv.lo, r.iv.hi, r.iv.mean]);
    return {
      marginLeft: small ? 104 : 204,
      marginRight: 48,
      marginBottom: 40,
      height: 34 * rows.length + 48,
      y: { type: "band", domain: rows.map((r) => r.name), label: null, padding: 0.3, tickFormat: (n: string) => (small ? (rows.find((r) => r.name === n)?.short ?? n) : n) },
      x: { domain: around(all), label: "bp a year", labelAnchor: "right", labelArrow: "none", labelOffset: 36, tickFormat: signedTick, ticks: small ? 3 : 6 },
      marks: [
        Plot.gridX({ ...GRID, ticks: small ? 3 : 6 }),
        Plot.ruleX([0], ZERO),
        Plot.ruleY(rows, { y: "name", x1: (r: Part) => r.iv.lo, x2: (r: Part) => r.iv.hi, stroke: (r: Part) => (r.total ? C1 : NEUTRAL), strokeWidth: 1.5 }),
        Plot.dot(rows, { y: "name", x: (r: Part) => r.iv.mean, r: 3.5, fill: (r: Part) => (r.total ? C1 : NEUTRAL) }),
        Plot.text(rows, { y: "name", frameAnchor: "right", text: (r: Part) => numSigned(r.iv.mean, 0), textAnchor: "end", dx: 44, ...MUTED, fill: (r: Part) => (r.total ? "var(--text)" : "var(--text-2)") }),
      ],
    } as Options;
  };
}

// ---------- result 2 ----------

export interface Curve {
  key: string;
  label: string;
  colour: string;
  rows: { year: number; iv: Interval }[];
}

/** Losses harvested each year as a share of the account, one line per deposit pattern. */
export function decay(curves: Curve[], lumpYear: number | null, height: number): (plot: Plot, width: number) => Options {
  return (Plot, width) => {
    const small = narrow(width);
    const flat = curves.flatMap((c) => c.rows.map((r) => ({ ...r.iv, key: c.key, colour: c.colour, year: r.year })));
    const hi = Math.max(...flat.map((r) => r.hi ?? r.mean ?? 0), 0.001);
    const years = [...new Set(flat.map((r) => r.year))].sort((a, b) => a - b);
    const lo = Math.min(0, ...flat.map((r) => r.lo ?? 0));
    const domain: [number, number] = [lo, hi * 1.1];
    const ends0 = curves.map((c) => ({ ...c, end: c.rows[c.rows.length - 1] })).filter((c) => c.end);
    const ys = spread(ends0.map((c) => c.end?.iv.mean ?? null), domain, height);
    const ends = ends0.map((c, i) => ({ ...c, y: ys[i] ?? null, x: c.end?.year ?? 0 }));
    return {
      marginTop: TOP,
      marginLeft: 40,
      marginRight: small ? 76 : 120,
      x: { domain: [years[0] ?? 1, years[years.length - 1] ?? 1], label: null, ticks: years.filter((y, i) => !small || i % 2 === 0), tickFormat: (y: number) => `Year ${y}` },
      y: { domain, ...unit("Losses, % of the account"), tickFormat: (x: number) => num(100 * x, domain[1] - domain[0] > 0.05 ? 0 : 1), ticks: 5 },
      marks: [
        Plot.gridY({ ...GRID, ticks: 5 }),
        Plot.ruleY([0], ZERO),
        ...(lumpYear !== null
          ? [Plot.ruleX([lumpYear], { stroke: "var(--rule-strong)", strokeDasharray: "3,3" }), Plot.text([lumpYear], { x: (d: number) => d, frameAnchor: "top", text: () => "lump sum", textAnchor: "start", dx: 4, dy: 2, ...MUTED })]
          : []),
        ...curves.map((c) => Plot.areaY(flat.filter((r) => r.key === c.key), { x: "year", y1: "lo", y2: "hi", fill: c.colour, fillOpacity: 0.1 })),
        ...curves.map((c) => Plot.line(flat.filter((r) => r.key === c.key), { x: "year", y: "mean", stroke: c.colour, strokeWidth: 1.75 })),
        ...curves.map((c) => Plot.dot(flat.filter((r) => r.key === c.key), { x: "year", y: "mean", r: 2.4, fill: c.colour })),
        Plot.text(ends, { x: "x", y: "y", text: "label", fill: (c: (typeof ends)[number]) => c.colour, textAnchor: "start", dx: 8, fontSize: 12 }),
      ],
    } as Options;
  };
}

// ---------- result 3 ----------

export interface CapRow {
  cap: number;
  realized: Interval;
  forecast: Interval;
}

/** Tracking error against the most names held, on a log axis of names. */
export function capTe(rows: CapRow[], full: number, height: number): (plot: Plot, width: number) => Options {
  return (Plot, width) => {
    const small = narrow(width);
    const hi = Math.max(...rows.flatMap((r) => [r.realized.hi ?? 0, r.forecast.mean ?? 0]));
    const last = rows[rows.length - 1];
    const domain: [number, number] = [0, hi * 1.1];
    const [yR, yF] = last ? spread([last.realized.mean, last.forecast.mean], domain, height) : [null, null];
    return {
      marginTop: TOP,
      marginBottom: 42,
      marginLeft: 44,
      marginRight: small ? 64 : 100,
      x: { type: "log", domain: [Math.min(...rows.map((r) => r.cap)) * 0.8, full * 1.2], label: "Most names held, log scale", labelAnchor: "right", labelArrow: "none", labelOffset: 38, ticks: rows.map((r) => r.cap), tickFormat: (x: number) => (x === full ? (small ? int(x) : `${int(x)} (all)`) : int(x)) },
      y: { domain, ...unit("Tracking error, bp a year"), tickFormat: plainTick, ticks: 5 },
      marks: [
        Plot.gridY({ ...GRID, ticks: 5 }),
        Plot.ruleY([0], ZERO),
        Plot.line(rows, { x: "cap", y: (r: CapRow) => r.forecast.mean, stroke: C2, strokeWidth: 1.5, strokeDasharray: "4,3" }),
        Plot.dot(rows, { x: "cap", y: (r: CapRow) => r.forecast.mean, r: 2.4, fill: C2 }),
        Plot.line(rows, { x: "cap", y: (r: CapRow) => r.realized.mean, stroke: C1, strokeWidth: 1.75 }),
        Plot.ruleX(rows, { x: "cap", y1: (r: CapRow) => r.realized.lo, y2: (r: CapRow) => r.realized.hi, stroke: C1, strokeWidth: 1.5 }),
        Plot.dot(rows, { x: "cap", y: (r: CapRow) => r.realized.mean, r: 3.2, fill: C1 }),
        ...(last
          ? [
              Plot.text([last], { x: "cap", y: () => yR, text: () => "realized", textAnchor: "start", dx: 10, ...TEXT, fill: C1 }),
              Plot.text([last], { x: "cap", y: () => yF, text: () => "forecast", textAnchor: "start", dx: 10, ...TEXT, fill: C2 }),
            ]
          : []),
      ],
    } as Options;
  };
}

/** After-tax advantage against the most names held. */
export function capAlpha(rows: { cap: number; iv: Interval }[], full: number): (plot: Plot, width: number) => Options {
  return (Plot, width) => {
    const small = narrow(width);
    return {
      height: 230,
      marginTop: TOP,
      marginBottom: 42,
      marginLeft: 44,
      marginRight: small ? 64 : 100,
      x: { type: "log", domain: [Math.min(...rows.map((r) => r.cap)) * 0.8, full * 1.2], label: "Most names held, log scale", labelAnchor: "right", labelArrow: "none", labelOffset: 38, ticks: rows.map((r) => r.cap), tickFormat: (x: number) => (x === full ? (small ? int(x) : `${int(x)} (all)`) : int(x)) },
      y: { domain: around(rows.flatMap((r) => [r.iv.lo, r.iv.hi])), ...unit("Advantage, bp a year"), tickFormat: signedTick, ticks: 4 },
      marks: [
        Plot.gridY({ ...GRID, ticks: 4 }),
        Plot.ruleY([0], ZERO),
        Plot.ruleX(rows, { x: "cap", y1: (r: { iv: Interval }) => r.iv.lo, y2: (r: { iv: Interval }) => r.iv.hi, stroke: C1, strokeWidth: 1.5 }),
        Plot.dot(rows, { x: "cap", y: (r: { iv: Interval }) => r.iv.mean, r: 3.2, fill: C1 }),
        Plot.text(rows, { x: "cap", y: (r: { iv: Interval }) => r.iv.mean, text: (r: { iv: Interval }) => numSigned(r.iv.mean, 0), textAnchor: "start", dx: 7, ...MUTED }),
      ],
    } as Options;
  };
}

// ---------- result 4 ----------

export interface FrontierPoint {
  strategy: string;
  label: string;
  tax: Interval;
  te: Interval;
  kind: "aversion" | "sell" | "keep";
}

/** Tax paid against tracking error after the handover; tracking error on a log axis. */
export function frontier(points: FrontierPoint[]): (plot: Plot, width: number) => Options {
  return (Plot, width) => {
    const small = narrow(width);
    const curve = points.filter((p) => p.kind === "aversion");
    const xs = points.flatMap((p) => [p.tax.lo ?? p.tax.mean, p.tax.hi ?? p.tax.mean]).filter((v): v is number => v !== null);
    const ys = points.flatMap((p) => [p.te.lo ?? p.te.mean, p.te.hi ?? p.te.mean]).filter((v): v is number => v !== null && v > 0);
    const xlo = Math.min(0, ...xs);
    const xhi = Math.max(0, ...xs);
    const pad = (xhi - xlo || 1) * 0.08;
    const colour = (p: FrontierPoint) => (p.kind === "aversion" ? C1 : p.kind === "sell" ? C2 : C3);
    const ends = [curve[0], curve[curve.length - 1]].filter((p): p is FrontierPoint => p !== undefined);
    const named = points.filter((p) => p.kind !== "aversion");
    const yDomain: [number, number] = [Math.min(...ys) * 0.7, Math.max(...ys) * 1.4];
    const logTicks = [1, 3, 10, 30, 100, 300, 1000, 3000, 10000].filter((v) => v >= yDomain[0] && v <= yDomain[1]);
    return {
      height: small ? 318 : 358,
      marginTop: TOP,
      marginLeft: 48,
      marginRight: small ? 24 : 40,
      marginBottom: 36,
      x: { domain: [xlo - pad, xhi + pad], label: small ? "Tax, % of value" : "Tax on the sales, % of the account", labelAnchor: "right", labelArrow: "none", labelOffset: 32, tickFormat: (x: number) => num(x, xhi - xlo > 5 ? 0 : 1), ticks: small ? 4 : 6 },
      y: { type: "log", domain: yDomain, ...unit("Tracking error, bp a year, log scale"), tickFormat: plainTick, ticks: logTicks },
      marks: [
        Plot.gridY(logTicks, GRID),
        Plot.ruleX([0], ZERO),
        Plot.line(curve, { x: (p: FrontierPoint) => p.tax.mean, y: (p: FrontierPoint) => p.te.mean, stroke: C1, strokeWidth: 1.5 }),
        Plot.ruleY(points, { y: (p: FrontierPoint) => p.te.mean, x1: (p: FrontierPoint) => p.tax.lo, x2: (p: FrontierPoint) => p.tax.hi, stroke: colour, strokeOpacity: 0.6 }),
        Plot.ruleX(points.filter((p) => (p.te.lo ?? 0) > 0), { x: (p: FrontierPoint) => p.tax.mean, y1: (p: FrontierPoint) => p.te.lo, y2: (p: FrontierPoint) => p.te.hi, stroke: colour, strokeOpacity: 0.6 }),
        Plot.dot(points, { x: (p: FrontierPoint) => p.tax.mean, y: (p: FrontierPoint) => p.te.mean, r: 3.4, fill: colour }),
        // The curve falls to the right: below and left of a point is clear of it and of its intervals.
        Plot.text(ends, { x: (p: FrontierPoint) => p.tax.mean, y: (p: FrontierPoint) => p.te.mean, text: "label", textAnchor: "end", dx: -8, dy: 12, ...MUTED, fill: C1 }),
        Plot.text(named, { x: (p: FrontierPoint) => p.tax.mean, y: (p: FrontierPoint) => p.te.mean, text: "label", textAnchor: "start", dx: 8, dy: -9, ...TEXT, fill: colour }),
      ],
    } as Options;
  };
}

// ---------- result 5 ----------

export interface ModelRow {
  name: string;
  bias: Interval;
  ratio: Interval;
}

/** The bias statistic by model with its interval, and the same pooled; the control's mean is the reference. */
export function bias(rows: ModelRow[], control: number | null): (plot: Plot, width: number) => Options {
  return (Plot, width) => {
    const small = narrow(width);
    const vals = rows.flatMap((r) => [r.bias.lo, r.bias.hi, r.bias.mean, r.ratio.lo, r.ratio.hi, r.ratio.mean]).filter((v): v is number => v !== null);
    const lo = Math.min(1, ...vals);
    const hi = Math.max(1, ...vals);
    const pad = (hi - lo) * 0.08;
    return {
      height: 44 * rows.length + 54,
      marginBottom: 40,
      marginLeft: small ? 138 : 172,
      marginRight: 20,
      y: { type: "band", domain: rows.map((r) => r.name), label: null, padding: 0.3 },
      x: { domain: [lo - pad, hi + pad], label: "Realized over forecast", labelAnchor: "right", labelArrow: "none", labelOffset: 36, tickFormat: (x: number) => num(x, 2), ticks: small ? 4 : 6 },
      marks: [
        Plot.gridX({ ...GRID, ticks: small ? 4 : 6 }),
        ...(control !== null ? [Plot.ruleX([control], ZERO)] : []),
        Plot.ruleY(rows, { y: "name", x1: (r: ModelRow) => r.bias.lo, x2: (r: ModelRow) => r.bias.hi, stroke: C1, strokeWidth: 1.5, dy: -6 }),
        Plot.dot(rows, { y: "name", x: (r: ModelRow) => r.bias.mean, r: 3.5, fill: C1, dy: -6 }),
        Plot.ruleY(rows, { y: "name", x1: (r: ModelRow) => r.ratio.lo, x2: (r: ModelRow) => r.ratio.hi, stroke: C2, strokeWidth: 1.5, dy: 6 }),
        Plot.dot(rows, { y: "name", x: (r: ModelRow) => r.ratio.mean, r: 3.5, stroke: C2, strokeWidth: 1.5, fill: "var(--ground)", dy: 6 }),
      ],
    } as Options;
  };
}

// ---------- result 6 ----------

export interface CostSeries {
  key: string;
  label: string;
  colour: string;
  /** Cost in bp. */
  rows: { cost: number; iv: Interval }[];
}

/** After-tax advantage against trading cost, on a true scale, one line per strategy. */
export function costs(series: CostSeries[], order: number[], height: number): (plot: Plot, width: number) => Options {
  return (Plot, width) => {
    const small = narrow(width);
    const flat = series.flatMap((s, i) => s.rows.map((r) => ({ ...r.iv, key: s.key, colour: s.colour, cost: r.cost, i })));
    const off = (i: number) => (i - (series.length - 1) / 2) * (small ? 6 : 9);
    const domain = around(flat.flatMap((r) => [r.lo, r.hi]));
    const ends = series.map((s) => flat.filter((r) => r.key === s.key).at(-1));
    const ys = spread(ends.map((e) => e?.mean ?? null), domain, height);
    const labels = series.map((s, i) => ({ cost: ends[i]?.cost, y: ys[i], label: s.label, colour: s.colour, i })).filter((l) => l.cost !== undefined && l.y !== null);
    return {
      marginTop: TOP,
      marginBottom: 42,
      marginLeft: 44,
      marginRight: small ? 92 : 120,
      x: { domain: [Math.min(...order), Math.max(...order)], inset: 14, ticks: order, tickFormat: (x: number) => (x === 0 ? "none" : num(x, 0)), label: "Trading cost, bp of each trade", labelAnchor: "right", labelArrow: "none", labelOffset: 38 },
      y: { domain, ...unit("Advantage, bp a year"), tickFormat: signedTick, ticks: 5 },
      marks: [
        Plot.gridY({ ...GRID, ticks: 5 }),
        Plot.ruleY([0], ZERO),
        ...series.map((s, i) => Plot.line(flat.filter((r) => r.key === s.key), { x: "cost", y: "mean", stroke: s.colour, strokeWidth: 1.5, dx: off(i) })),
        ...series.map((s, i) => Plot.ruleX(flat.filter((r) => r.key === s.key), { x: "cost", y1: "lo", y2: "hi", stroke: s.colour, strokeWidth: 1.5, dx: off(i) })),
        ...series.map((s, i) => Plot.dot(flat.filter((r) => r.key === s.key), { x: "cost", y: "mean", r: 3, fill: s.colour, dx: off(i) })),
        Plot.text(labels, { x: "cost", y: "y", text: "label", fill: (l: (typeof labels)[number]) => l.colour, textAnchor: "start", dx: off(series.length - 1) + 12, fontSize: 12 }),
      ],
    } as Options;
  };
}

// ---------- helpers for pages ----------

export function startLabel(iso: string): string {
  const parts = dateText(iso).split(" ");
  return `${parts[1]} ${parts[2]}`;
}

export function rowIv(r: Row | undefined): Interval {
  return (r ?? { n: 0, dropped: 0, mean: null, sd: null, se: null, lo: null, hi: null, boot_lo: null, boot_hi: null, ahead: 0, behind: 0, min: null, max: null }) as Interval;
}

export function pointIv(p: Point | undefined, key: string): Interval {
  return rowIv((p?.[key] as Row | undefined) ?? undefined);
}

export { MINUS };
