// Number, date and duration formatting. One rule set for every screen:
//
//   money     whole dollars with separators; cents only for prices and
//             per-share figures
//   signed    gains carry "+", losses the true minus sign (U+2212); a value
//             that rounds to zero carries no sign
//   percent   the caller fixes the decimals per column
//   shares    three decimals
//   dates     ISO in tables, "25 Oct 2019" in running text
//   missing   an en dash; never a zero
//
// Every function takes null, undefined, NaN and the infinities and returns
// the missing mark: a figure that is not a finite number is not shown as one.

export const MINUS = "\u2212";
export const MISSING = "\u2013";
export const NBSP = "\u00a0";

type Num = number | null | undefined;

const fixed: Intl.NumberFormat[] = [];
function grouped(dp: number): Intl.NumberFormat {
  return (fixed[dp] ??= new Intl.NumberFormat("en-US", {
    minimumFractionDigits: dp,
    maximumFractionDigits: dp,
  }));
}

function missing(x: Num): x is null | undefined {
  return x === null || x === undefined || !Number.isFinite(x);
}

/** Absolute value to `dp` decimals with separators, and whether it rounds to zero. */
function magnitude(x: number, dp: number): [string, boolean] {
  const text = grouped(dp).format(Math.abs(x));
  return [text, Number(text.replace(/,/g, "")) === 0];
}

function sign(x: number, zero: boolean, plus: boolean): string {
  if (zero) return "";
  return x < 0 ? MINUS : plus ? "+" : "";
}

/** 1234.5 → "1,235"; −3 → "−3". */
export function int(x: Num): string {
  if (missing(x)) return MISSING;
  const [m, zero] = magnitude(x, 0);
  return sign(x, zero, false) + m;
}

/** A plain number to `dp` decimals: 16.412 → "16.41". */
export function num(x: Num, dp = 2): string {
  if (missing(x)) return MISSING;
  const [m, zero] = magnitude(x, dp);
  return sign(x, zero, false) + m;
}

/** The same with "+" on positives. */
export function numSigned(x: Num, dp = 2): string {
  if (missing(x)) return MISSING;
  const [m, zero] = magnitude(x, dp);
  return sign(x, zero, true) + m;
}

/** Whole dollars: 985108.4 → "$985,108"; −148441 → "−$148,441". */
export function money(x: Num): string {
  if (missing(x)) return MISSING;
  const [m, zero] = magnitude(x, 0);
  return sign(x, zero, false) + "$" + m;
}

/** Whole dollars with a sign on gains: "+$33,018", "−$417,879", "$0". */
export function moneySigned(x: Num): string {
  if (missing(x)) return MISSING;
  const [m, zero] = magnitude(x, 0);
  return sign(x, zero, true) + "$" + m;
}

/** Dollars and cents, for prices and per-share figures: "$16.41". */
export function moneyCents(x: Num): string {
  if (missing(x)) return MISSING;
  const [m, zero] = magnitude(x, 2);
  return sign(x, zero, false) + "$" + m;
}

/** A price in a column whose header carries the unit: "16.41". */
export function price(x: Num): string {
  return num(x, 2);
}

/** Dollars in a column whose header carries the unit: "3,024", "−82". */
export function dollars(x: Num): string {
  return int(x);
}

/** The same with "+" on gains. */
export function dollarsSigned(x: Num): string {
  return numSigned(x, 0);
}

/** Money for an axis tick or a tight label: "$1.2M", "$985K", "−$12K", "$640". */
export function moneyShort(x: Num): string {
  if (missing(x)) return MISSING;
  const a = Math.abs(x);
  const s = x < 0 && a >= 0.5 ? MINUS : "";
  // Each unit starts where the one below would round up to a thousand of itself.
  if (a >= 999.5e9) return `${s}$${trim(a / 1e12)}T`;
  if (a >= 999.5e6) return `${s}$${trim(a / 1e9)}B`;
  if (a >= 999.5e3) return `${s}$${trim(a / 1e6)}M`;
  if (a >= 9_995) return `${s}$${Math.round(a / 1e3)}K`;
  if (a >= 999.5) return `${s}$${trim(a / 1e3)}K`;
  return `${s}$${Math.round(a)}`;
}

function trim(x: number): string {
  return x >= 99.95 ? grouped(0).format(Math.round(x)) : x.toFixed(1).replace(/\.0$/, "");
}

/** Share counts: three decimals. 42.4019 → "42.402". */
export function shares(x: Num): string {
  return num(x, 3);
}

/** A fraction as a percent: 0.0545 → "5.45%". */
export function pct(x: Num, dp = 2): string {
  if (missing(x)) return MISSING;
  const [m, zero] = magnitude(x * 100, dp);
  return sign(x, zero, false) + m + "%";
}

/** A fraction as a signed percent: 0.0545 → "+5.45%", −0.106 → "−10.60%". */
export function pctSigned(x: Num, dp = 2): string {
  if (missing(x)) return MISSING;
  const [m, zero] = magnitude(x * 100, dp);
  return sign(x, zero, true) + m + "%";
}

/** A fraction as a percent without the unit, for a column headed "%". */
export function pctBare(x: Num, dp = 2, signed = false): string {
  if (missing(x)) return MISSING;
  const [m, zero] = magnitude(x * 100, dp);
  return sign(x, zero, signed) + m;
}

/** A fraction in basis points: 0.0005 → "5.0 bp". */
export function bp(x: Num, dp = 1): string {
  if (missing(x)) return MISSING;
  const [m, zero] = magnitude(x * 1e4, dp);
  return sign(x, zero, false) + m + NBSP + "bp";
}

/** Signed basis points: "+12.5 bp", "−3.0 bp". */
export function bpSigned(x: Num, dp = 1): string {
  if (missing(x)) return MISSING;
  const [m, zero] = magnitude(x * 1e4, dp);
  return sign(x, zero, true) + m + NBSP + "bp";
}

// ---------- dates ----------

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const DAY_MS = 86_400_000;
// The widest span a Date can hold, in days either side of 1970.
const DAY_LIMIT = 100_000_000;
const isoCache = new Map<number, string>();

/** A whole day number a Date can hold, or null. */
function dayNumber(day: Num): number | null {
  if (missing(day)) return null;
  const n = Math.round(day);
  return Math.abs(n) <= DAY_LIMIT ? n : null;
}

function two(n: number): string {
  return n < 10 ? "0" + n : String(n);
}

/** Days since 1970-01-01 → "2019-10-25". Negative days mean "no date". */
export function isoDay(day: Num): string {
  const n = dayNumber(day);
  if (n === null || n < 0) return MISSING;
  let s = isoCache.get(n);
  if (s === undefined) {
    const d = new Date(n * DAY_MS);
    s = `${d.getUTCFullYear()}-${two(d.getUTCMonth() + 1)}-${two(d.getUTCDate())}`;
    if (isoCache.size < 50_000) isoCache.set(n, s);
  }
  return s;
}

/** "2019-10-25" → days since 1970-01-01, or null if it is not a real date. */
export function epochDay(iso: string | null | undefined): number | null {
  if (!iso) return null;
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(iso);
  if (!m) return null;
  const [y, mo, d] = [Number(m[1]), Number(m[2]), Number(m[3])];
  const t = Date.UTC(y, mo - 1, d);
  const back = new Date(t);
  if (back.getUTCFullYear() !== y || back.getUTCMonth() !== mo - 1 || back.getUTCDate() !== d) {
    return null;
  }
  return Math.round(t / DAY_MS);
}

/** An ISO date or an epoch day → "25 Oct 2019", for running text. */
export function dateText(day: string | Num): string {
  const n = dayNumber(typeof day === "string" ? epochDay(day.slice(0, 10)) : day);
  if (n === null || n < 0) return MISSING;
  const d = new Date(n * DAY_MS);
  return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`;
}

/** An epoch day → "Oct 2019", for a chart axis. */
export function monthText(day: Num): string {
  const n = dayNumber(day);
  if (n === null) return MISSING;
  const d = new Date(n * DAY_MS);
  return `${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`;
}

/**
 * An ISO timestamp → "2026-12-19 14:05" in UTC. A timestamp that names no
 * zone is taken as UTC, as the backtester writes them, not as the reader's
 * local time.
 */
export function stamp(iso: string | null | undefined): string {
  if (!iso) return MISSING;
  const zoned = /(Z|[+-]\d{2}:?\d{2})$/i.test(iso) || !iso.includes("T");
  const d = new Date(zoned ? iso : iso + "Z");
  if (Number.isNaN(d.getTime())) return MISSING;
  return `${d.getUTCFullYear()}-${two(d.getUTCMonth() + 1)}-${two(d.getUTCDate())} ${two(d.getUTCHours())}:${two(d.getUTCMinutes())}`;
}

// ---------- durations ----------

/** A count of days in a table: "241 d". */
export function days(n: Num): string {
  if (missing(n)) return MISSING;
  return int(n) + NBSP + "d";
}

/** A span of calendar days in running text: "12 days", "7 months", "5.0 years". */
export function span(n: Num): string {
  if (missing(n)) return MISSING;
  const a = Math.abs(Math.round(n));
  if (a < 60) return `${a} ${a === 1 ? "day" : "days"}`;
  if (a < 548) {
    const m = Math.round(a / 30.4375);
    return `${m} months`;
  }
  return `${(a / 365.25).toFixed(1)} years`;
}

/** Elapsed seconds: "0.4 ms", "12 ms", "4.8 s", "1 min 12 s", "2 h 05 min". */
export function elapsed(seconds: Num): string {
  if (missing(seconds) || seconds < 0) return MISSING;
  if (seconds < 0.00095) return `${(seconds * 1000).toFixed(1)}${NBSP}ms`;
  if (seconds < 0.9995) return `${Math.round(seconds * 1000)}${NBSP}ms`;
  if (seconds < 59.95) return `${seconds.toFixed(1)}${NBSP}s`;
  const total = Math.round(seconds);
  if (total < 3600) return `${Math.floor(total / 60)}${NBSP}min ${two(total % 60)}${NBSP}s`;
  const minutes = Math.round(total / 60);
  return `${Math.floor(minutes / 60)}${NBSP}h ${two(minutes % 60)}${NBSP}min`;
}

/** A count with its noun: plural(1, "lot") → "1 lot"; plural(907, "lot") → "907 lots". */
export function plural(n: number, one: string, many = one + "s"): string {
  // The noun agrees with the number as it is shown, which is a whole one.
  const shown = Math.round(n);
  return `${int(shown)} ${Math.abs(shown) === 1 ? one : many}`;
}

/**
 * The value below which `q` of the magnitudes fall (0.95: all but the
 * largest twentieth). Scales a column of bars so that one outlier does not
 * flatten the rest. Null and non-finite values are left out; 0 when none remain.
 */
export function magnitudeAt(values: ArrayLike<number | null | undefined>, q: number): number {
  const kept: number[] = [];
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (v !== null && v !== undefined && Number.isFinite(v)) kept.push(Math.abs(v));
  }
  if (kept.length === 0) return 0;
  kept.sort((a, b) => a - b);
  const at = Math.min(kept.length - 1, Math.max(0, Math.ceil(q * kept.length) - 1));
  return kept[at] as number;
}

/** Tone class for a signed figure: gains and losses also differ by their sign. */
export function tone(x: Num, dp = 0): "pos" | "neg" | "" {
  if (missing(x)) return "";
  const half = 0.5 / 10 ** dp;
  return x >= half ? "pos" : x <= -half ? "neg" : "";
}
