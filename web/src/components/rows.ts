// The table's row pipeline: filter, sort and group over columnar data.
//
// Data arrives as one array per column, so a row is an index. The pipeline
// never builds row objects: it filters to an Int32Array of indices, sorts
// that against Float64Array keys, and groups by bucketing the sorted
// indices. On 42,456 lots a re-sort is a few milliseconds (see
// docs/agent/app.md), which is what keeps every table interaction inside
// the 100 ms budget. Pure functions, no React: tested in tests/rows.test.ts.

import { epochDay } from "../lib/format";

export interface SortKey {
  id: string;
  desc: boolean;
}

export interface RowSource {
  id: string;
  type: "num" | "text";
  text: (i: number) => string;
  num?: (i: number) => number | null | undefined;
  /** Multiplier from what the reader types to the stored value: 0.01 for a percent column. */
  scale?: number;
  /** Stored values are epoch days; operands are ISO dates. */
  date?: boolean;
  group?: (i: number) => string;
}

export interface Group {
  key: string;
  rows: Int32Array;
}

export interface Model {
  /** Row indices that pass the filters, sorted. */
  rows: Int32Array;
  groups: Group[] | null;
  /** What is drawn: a row index, or −(g + 1) for the header of group g. */
  items: Int32Array;
}

export type Test = (i: number) => boolean;

/** Sort keys for a column: numbers as they are, text as its rank. Missing is NaN. */
export function sortKeys(col: RowSource, n: number): Float64Array {
  const out = new Float64Array(n);
  if (col.type === "num" && col.num) {
    for (let i = 0; i < n; i++) {
      const v = col.num(i);
      out[i] = v === null || v === undefined ? NaN : v;
    }
    return out;
  }
  const texts = new Array<string>(n);
  const seen = new Set<string>();
  for (let i = 0; i < n; i++) {
    const text = col.text(i);
    texts[i] = text;
    seen.add(text);
  }
  const order = [...seen].sort((a, b) => a.localeCompare(b, "en", { numeric: true }));
  const rank = new Map<string, number>();
  order.forEach((t, k) => rank.set(t, t === "" ? NaN : k));
  for (let i = 0; i < n; i++) out[i] = rank.get(texts[i] as string) as number;
  return out;
}

/** Sort `rows` in place. Missing values go last whichever way the column runs; ties keep row order. */
export function sortRows(rows: Int32Array, keys: { values: Float64Array; desc: boolean }[]): Int32Array {
  if (keys.length === 0) return rows;
  const [first, ...rest] = keys;
  if (!first) return rows;
  const k0 = first.values;
  const d0 = first.desc ? -1 : 1;
  // A row index outside a key column cannot happen; NaN sorts it last if it does.
  return rows.sort((a, b) => {
    const c = compare(k0[a] ?? NaN, k0[b] ?? NaN, d0);
    if (c !== 0) return c;
    for (const k of rest) {
      const r = compare(k.values[a] ?? NaN, k.values[b] ?? NaN, k.desc ? -1 : 1);
      if (r !== 0) return r;
    }
    return a - b;
  });
}

function compare(x: number, y: number, dir: number): number {
  if (x === y) return 0;
  const xn = x !== x;
  const yn = y !== y;
  if (xn || yn) return xn && yn ? 0 : xn ? 1 : -1;
  return x < y ? -dir : dir;
}

const OPERATOR = /^\s*(>=|<=|<>|!=|>|<|=)\s*(.+)$/;
const RANGE = /^\s*(.+?)\s*\.\.\s*(.+)$/;

function operand(raw: string, col: RowSource): number | null {
  const text = raw.trim();
  if (col.date) return epochDay(text);
  const cleaned = text.replace(/[$,%\s]/g, "").replace(/−/g, "-");
  if (cleaned === "" || Number.isNaN(Number(cleaned))) return null;
  return Number(cleaned) * (col.scale ?? 1);
}

/**
 * A column filter as the reader types it.
 *
 * On a number or date column: `>100`, `>=100`, `<0`, `<=0`, `=5`, `<>5`,
 * `10..20` (both ends included). Anything else, on any column, matches rows
 * whose shown text contains it, ignoring case. Returns null for an empty
 * filter and for an operator still missing its operand, so a half-typed
 * filter does not empty the table.
 */
export function parseFilter(input: string, col: RowSource): Test | null {
  const text = input.trim();
  if (text === "") return null;
  if (col.type === "num" && col.num) {
    const value = col.num;
    const range = RANGE.exec(text);
    if (range) {
      const lo = operand(range[1] ?? "", col);
      const hi = operand(range[2] ?? "", col);
      if (lo === null || hi === null) return null;
      return (i) => {
        const v = value(i);
        return v !== null && v !== undefined && v >= lo && v <= hi;
      };
    }
    const op = OPERATOR.exec(text);
    if (op) {
      const x = operand(op[2] ?? "", col);
      if (x === null) return null;
      const eps = Math.abs(x) * 1e-9 + 1e-12;
      const check: (v: number) => boolean =
        op[1] === ">" ? (v) => v > x
        : op[1] === ">=" ? (v) => v >= x
        : op[1] === "<" ? (v) => v < x
        : op[1] === "<=" ? (v) => v <= x
        : op[1] === "=" ? (v) => Math.abs(v - x) <= eps
        : (v) => Math.abs(v - x) > eps;
      return (i) => {
        const v = value(i);
        return v !== null && v !== undefined && !Number.isNaN(v) && check(v);
      };
    }
    if (/^[<>=!]+$/.test(text)) return null;
  }
  const needle = text.toLowerCase();
  return (i) => col.text(i).toLowerCase().includes(needle);
}

/** Indices of the rows every test passes. */
export function filterRows(n: number, tests: Test[]): Int32Array {
  const out = new Int32Array(n);
  let m = 0;
  outer: for (let i = 0; i < n; i++) {
    for (const t of tests) if (!t(i)) continue outer;
    out[m++] = i;
  }
  return out.slice(0, m);
}

/** Bucket sorted rows by key. Groups come in the order their first row sorts, rows keep their order. */
export function groupRows(rows: Int32Array, key: (i: number) => string): Group[] {
  const buckets = new Map<string, number[]>();
  for (const row of rows) {
    const g = key(row);
    const b = buckets.get(g);
    if (b) b.push(row);
    else buckets.set(g, [row]);
  }
  return [...buckets].map(([k, r]) => ({ key: k, rows: Int32Array.from(r) }));
}

/**
 * Put groups in the order of a figure of each group (the sum the group's
 * header shows for the sorted column). Groups without a figure go last;
 * ties keep the order they had.
 */
export function orderGroups(groups: Group[], figure: (rows: Int32Array) => number | null, desc: boolean): Group[] {
  const keyed = groups.map((g, k) => ({ g, k, v: figure(g.rows) }));
  keyed.sort((a, b) => {
    const [x, y] = [a.v, b.v];
    const [nx, ny] = [x === null || Number.isNaN(x), y === null || Number.isNaN(y)];
    if (nx || ny) return nx === ny ? a.k - b.k : nx ? 1 : -1;
    const d = desc ? (y as number) - (x as number) : (x as number) - (y as number);
    return d || a.k - b.k;
  });
  return keyed.map((e) => e.g);
}

/** The drawn list: every row, or each group's header followed by its rows when open. */
export function layout(rows: Int32Array, groups: Group[] | null, open: (key: string) => boolean): Int32Array {
  if (!groups) return rows;
  let size = groups.length;
  for (const g of groups) if (open(g.key)) size += g.rows.length;
  const out = new Int32Array(size);
  let m = 0;
  groups.forEach((g, k) => {
    out[m++] = -(k + 1);
    if (open(g.key)) {
      out.set(g.rows, m);
      m += g.rows.length;
    }
  });
  return out;
}
