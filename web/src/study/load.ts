// The study's outputs, read once at build time. The pages are static: nothing
// here runs in the browser. The file is written by
//   uv run python -m openharvest.study build --preset full   (or: site --preset full)
// and its path can be changed with OH_STUDY.

import { existsSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";

export interface Interval {
  n: number;
  dropped: number;
  mean: number | null;
  sd: number | null;
  se: number | null;
  lo: number | null;
  hi: number | null;
  boot_lo: number | null;
  boot_hi: number | null;
  ahead: number;
  behind: number;
  min: number | null;
  max: number | null;
  /** Market means behind the interval, when the builder kept them. */
  values?: number[];
  markets?: number[];
}

export type Row = Interval & Record<string, unknown>;

export interface Manifest {
  command: string;
  run_count: number;
  run_code: string[];
  runs_from_dirty_tree: number;
  evidence_caveats: string[];
  missing_runs: number;
  built: string;
}

export interface Result<D = Record<string, unknown>> {
  title: string;
  data: D;
  numbers: Record<string, number | string | null>;
  manifest: Manifest;
  code: { git_sha: string; dirty: boolean };
}

export interface Preset {
  name: string;
  n_index: number;
  market_days: number;
  horizon: number;
  starts: number;
  step: number;
  seeds: number[];
  caps: number[];
  lump_day: number;
  legacy_names: number;
  hold_days: number;
  after_days: number;
  aversions: number[];
  cost_aversions: number[];
  risk_seeds: number[];
  risk_start: number;
  risk_days: number;
  eval_every: number;
  eval_ahead: number;
  cap_cost: number;
}

export interface Site {
  built: string;
  code: { git_sha: string; dirty: boolean };
  preset: string;
  market: string;
  amounts: { initial_cash: number; deposit: number; lump: number; cost: number; costs: number[]; equal_rate: number; min_trade: number; wash_days: number };
  readings: { level: number; negligible_bp: number; boot: number };
  tax: { short_term: number; long_term: number; ordinary: number; dividend: number; loss_cap: number };
  design: { preset: Preset; runner_runs: number; onboarding_runs: number; risk_runs: number; study_id: string };
  evidence_caveats: string[];
  /** Runs of the design that were not finished when the figures were built. */
  missing_runs: number;
  results: {
    calibration: Result<{ table: Record<"base" | "noexit", Record<string, { mean: number; min: number; max: number }>> }>;
    tax_alpha: Result<TaxAlpha>;
    decay: Result<Decay>;
    name_cap: Result<NameCap>;
    onboarding: Result<Onboarding>;
    risk_accuracy: Result<RiskAccuracy>;
    sensitivity: Result<Sensitivity>;
  };
}

export interface TaxAlpha {
  summary: Record<"a_post" | "a_pre" | "pre_tax" | "tax_part", Row[]>;
  /** Post hoc, netted: each strategy's pre-tax return less the index's, in parts, bp a year. */
  split_index: Record<"total" | "cost" | "cash" | "held" | "compounding" | "cash_share", Row[]>;
  /** The same less no_harvest's; `adjusted` is a_post less what was held. */
  split_versus: Record<"total" | "cost" | "cash" | "held" | "compounding" | "adjusted", Row[]>;
  tracking_error: Row[];
  by_start: Row[];
  by_start_pre: Row[];
  decomposition: Record<string, Row[]>;
  start_dates: string[];
  carry: Row[];
  carry_after: Row[];
}
export interface Decay {
  curves: Row[];
  halves: Row[];
  /** Quarterly deposits less none, by market (post hoc). */
  deposit_diff: Row[];
  lump: Row[];
  lump_year: number;
  cost: string;
}
export interface NameCap {
  rows: Record<string, Row[]>;
  caps: number[];
}
export interface Point {
  strategy: string;
  [measure: string]: Interval | string;
}
export interface Onboarding {
  points: Record<string, Point[]>;
  /** First year, split by the embedded gain at the handover (post hoc). */
  by_gain: Record<"gain" | "rest", Point[]>;
  order: string[];
  aversions: number[];
  hold_days: number;
  after_days: number;
  legacy_names: number;
}
export interface RiskAccuracy {
  bias: Row[];
  inside: Row[];
  ratio: Row[];
  /** Each fitted model less the control on the same markets (post hoc). */
  excess: Row[];
  excess_ratio: Row[];
  by_family: Row[];
  loop: Record<string, Row[]>;
  own: Row[];
  band: [number, number];
  scatter: { model: string; family: string; forecast: number; realized: number }[];
}
export interface Sensitivity {
  costs: Record<string, Row[]>;
  cost_shift: Row[];
  exits: Record<string, Row[]>;
  cap: Record<string, Row[]>;
  cap_name: string;
}

let cached: Site | null = null;

/** The path the site data is read from: OH_STUDY, or web/.study/site.json. */
export function studyPath(): string {
  return resolve(process.env.OH_STUDY ?? join(process.cwd(), ".study", "site.json"));
}

export function site(): Site {
  if (cached) return cached;
  const path = studyPath();
  if (!existsSync(path)) {
    throw new Error(
      `No study data at ${path}. Build it first: uv run python -m openharvest.study build --preset quick --out web/.study`,
    );
  }
  cached = JSON.parse(readFileSync(path, "utf8")) as Site;
  return cached;
}

/** The first row whose fields equal `want`. */
export function pick<T extends Record<string, unknown>>(rows: T[], want: Record<string, unknown>): T | undefined {
  return rows.find((r) => Object.entries(want).every(([k, v]) => r[k] === v));
}
