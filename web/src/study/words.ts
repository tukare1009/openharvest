// Numbers and findings in words. Every sentence on the study pages that
// states a result is built here from the outputs, so a rebuilt study cannot
// keep a stale claim: the verdicts follow docs/study.md section 2.5.

import { MINUS, MISSING, NBSP, int, num, numSigned } from "../lib/format";
import type { Interval } from "./load";

export type Verdict = "positive" | "negative" | "zero" | "negligible" | "none";

/** The pre-registered reading of an interval in bp a year (negligible: inside ±5). */
export function verdict(iv: Partial<Interval> | undefined, negligible = 5): Verdict {
  if (!iv || iv.lo === null || iv.lo === undefined || iv.hi === null || iv.hi === undefined) return "none";
  if (-negligible < iv.lo && iv.hi < negligible) return "negligible";
  if (iv.lo <= 0 && 0 <= iv.hi) return "zero";
  return iv.lo > 0 ? "positive" : "negative";
}

/** "+21.0 bp a year" style figure; `dp` decimals, signed. */
export function bp(x: number | null | undefined, dp = 0): string {
  return x === null || x === undefined ? MISSING : `${numSigned(x, dp)}${NBSP}bp`;
}

/** "12 to 30": the interval's ends, signed when `signed`. */
export function ends(iv: Partial<Interval> | undefined, dp = 0, signed = true): string {
  if (!iv || iv.lo === null || iv.lo === undefined || iv.hi === null || iv.hi === undefined) return MISSING;
  const f = signed ? numSigned : num;
  return `${f(iv.lo, dp)} to ${f(iv.hi, dp)}`;
}

/** The value and its interval: "+21 bp (95% interval +12 to +30)". */
export function withInterval(iv: Partial<Interval> | undefined, unit: "bp" | "" | "%" = "bp", dp = 0, signed = true): string {
  if (!iv || iv.mean === null || iv.mean === undefined) return MISSING;
  const f = signed ? numSigned : num;
  const u = unit === "bp" ? `${NBSP}bp` : unit === "%" ? "%" : "";
  return `${f(iv.mean, dp)}${u} (95% interval ${ends(iv, dp, signed)})`;
}

/** "18 of 20 markets". */
export function ahead(iv: Partial<Interval> | undefined): string {
  if (!iv || iv.n === undefined) return MISSING;
  return `${int(iv.ahead ?? 0)} of ${int(iv.n)} markets`;
}

/** How a signed advantage reads in a sentence. */
export function direction(v: Verdict, gain: string, loss: string, nil: string): string {
  if (v === "positive") return gain;
  if (v === "negative") return loss;
  return nil;
}

/** Absolute value with a true minus elsewhere: for "cost 12 bp" after the sign is in the words. */
export function size(x: number | null | undefined, dp = 0): string {
  return x === null || x === undefined ? MISSING : num(Math.abs(x), dp);
}

/** A cost rate as basis points: 0.0005 → "5 bp", 0 → "no". */
export function bps(rate: number): string {
  return `${num(rate * 1e4, 0)}${NBSP}bp`;
}

export { MINUS, NBSP };
