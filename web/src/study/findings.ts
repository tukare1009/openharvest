// The finding each result page states in its title, built from the outputs.
// A finding is a list of text and numbers; <Say> renders the numbers as
// traced values. Each sentence is chosen by the pre-registered reading of
// the interval (docs/study.md section 2.5), so it stays true when the study
// is run again on other data.

import { int, num, pct } from "../lib/format";
import { pointIv, rowIv } from "./figures";
import { pick, type Interval, type Site } from "./load";
import { bps, verdict } from "./words";

export type Segment = string | { n: string };
export type Finding = Segment[];

const n = (v: string) => ({ n: v });
const abs0 = (x: number | null) => num(Math.abs(x ?? 0), 0);

export function taxAlpha(s: Site): Finding {
  const h1 = rowIv(pick(s.results.tax_alpha.data.summary.a_post, { strategy: "tax_aware", baseline: "no_harvest", convention: "netted" }));
  const tail = "counting the tax on selling everything at the end";
  switch (verdict(h1)) {
    case "positive":
      return ["Harvesting added ", n(num(h1.mean, 0)), ` bp a year after tax, even ${tail}`];
    case "negative": {
      // Say why when the tax part is a gain: trading and cash cost more.
      const taxPart = rowIv(pick(s.results.tax_alpha.data.summary.tax_part ?? [], { strategy: "tax_aware", baseline: "no_harvest", convention: "netted" }));
      const preTax = rowIv(pick(s.results.tax_alpha.data.summary.pre_tax ?? [], { strategy: "tax_aware", baseline: "no_harvest", convention: "netted" }));
      if (verdict(taxPart) === "positive" && verdict(preTax) === "negative") {
        return ["Harvesting cost ", n(abs0(h1.mean)), " bp a year after tax: it saved ", n(num(taxPart.mean, 0)), " bp of tax and lost ", n(abs0(preTax.mean)), " bp before tax"];
      }
      return [`Harvesting cost `, n(abs0(h1.mean)), ` bp a year after tax, ${tail}`];
    }
    case "negligible":
      return [`Harvesting's after-tax gain is negligible, ${tail}`];
    default:
      return [`Harvesting's after-tax gain cannot be told from zero, ${tail}`];
  }
}

export function decay(s: Site): Finding {
  const h = rowIv(pick(s.results.decay.data.halves, { strategy: "tax_aware", deposit: "none" }));
  if (h.hi !== null && h.hi < 1) {
    return ["Harvesting dries up: the second half of a run finds ", n(pct(h.mean, 0)), " of the losses the first half did"];
  }
  if (h.lo !== null && h.lo > 1) {
    return ["The losses to harvest grow as a run goes on: its second half finds ", n(pct(h.mean, 0)), " of what the first half did"];
  }
  return ["The losses harvested in a run's second half cannot be told from those in its first"];
}

export function nameCap(s: Site): Finding {
  const nums = s.results.name_cap.numbers;
  const cap = nums["H3_cap"] as number;
  const ratio = nums["H3.te_ratio.mean"] as number | null;
  const te = nums["H3.te.mean"] as number | null;
  return ["Holding at most ", n(int(cap)), " names multiplies tracking error by ", n(num(ratio, 1)), ", to ", n(num(te, 0)), " bp a year"];
}

export function onboarding(s: Site): Finding {
  const pts = s.results.onboarding.data.points[costKey(s.amounts.cost)] ?? [];
  const mid = pts.find((p) => p.strategy === `tax_aware_ra${s.results.onboarding.numbers["H4.aversion"]}`);
  const sell = pts.find((p) => p.strategy === "index_tracker");
  const keep = pts.find((p) => p.strategy === "hold");
  const te = pointIv(mid, "te1");
  const keepTe = pointIv(keep, "te1");
  const sellTax = pointIv(sell, "tax1");
  const share = pointIv(mid, "tax1_share");
  if (sellTax.mean !== null && sellTax.lo !== null && sellTax.lo > 0 && share.mean !== null) {
    return ["Moving a legacy portfolio in gradually pays ", n(pct(share.mean, 0)), " of the tax of selling it all in the first year, at ", n(num(te.mean, 0)), " bp of tracking error"];
  }
  return ["A gradual move cuts first-year tracking error from ", n(num(keepTe.mean, 0)), " bp, keeping the legacy portfolio, to ", n(num(te.mean, 0)), " bp"];
}

const MODEL: Record<string, string> = { truth: "the generator's own covariance", fundamental: "the fundamental model", pca: "principal components", ledoit_wolf: "Ledoit-Wolf" };

export function riskModels(s: Site): Finding {
  const d = s.results.risk_accuracy.data;
  const [lo, hi] = d.band;
  const fitted = ["fundamental", "pca", "ledoit_wolf"];
  const inside = fitted.filter((m) => {
    const b = rowIv(pick(d.bias, { model: m }));
    return b.mean !== null && b.mean >= lo && b.mean <= hi;
  });
  // Trading on a model is a harder test: the optimizer leans on its errors.
  const worst = fitted
    .map((m) => ({ m, r: rowIv(pick(d.loop["ratio"] ?? [], { risk: m })) }))
    .filter(({ r }) => r.lo !== null && r.lo > 1.1)
    .sort((a, b) => (b.r.mean ?? 0) - (a.r.mean ?? 0))[0];
  if (inside.length === fitted.length && worst) {
    return ["All three fitted risk models forecast held portfolios about right; trading on ", MODEL[worst.m] ?? worst.m, ", the optimizer ran ", n(pct((worst.r.mean ?? 1) - 1, 0)), " more tracking error than it forecast"];
  }
  if (inside.length === fitted.length) return ["All three fitted risk models forecast tracking error about right on these markets"];
  if (inside.length === 0) return ["None of the three fitted risk models forecasts tracking error within the band a right forecast falls in"];
  const named = inside.map((m) => MODEL[m] ?? m).join(" and ");
  return [`Of the three fitted risk models, only ${named} forecast${inside.length === 1 ? "s" : ""} tracking error within the band a right forecast falls in`];
}

export function sensitivity(s: Site): Finding {
  const high = s.amounts.costs[s.amounts.costs.length - 1] ?? 0;
  const shift = rowIv(pick(s.results.sensitivity.data.cost_shift, { strategy: "tax_aware", cost: costKey(high) }));
  const v = verdict(shift);
  const lead: Finding = ["Trading at ", n(bps(high)), " instead of ", n(bps(s.amounts.cost))];
  if (v === "negative") return [...lead, " costs tax_aware ", n(abs0(shift.mean)), " bp a year of its after-tax advantage"];
  if (v === "positive") return [...lead, " raises tax_aware's after-tax advantage by ", n(num(shift.mean, 0)), " bp a year"];
  return [...lead, v === "negligible" ? " leaves tax_aware's after-tax advantage about where it was" : " does not clearly change tax_aware's after-tax advantage"];
}

/** A cost rate as the outputs key it: 0.002 → "0.002", 0 → "0" (Python's "g" format). */
export function costKey(rate: number): string {
  return String(rate);
}

export const FINDINGS: Record<string, (s: Site) => Finding> = {
  "tax-alpha": taxAlpha,
  decay,
  "name-cap": nameCap,
  onboarding,
  "risk-models": riskModels,
  sensitivity,
};

/** The finding as plain text, for a page's <title> or description. */
export function plain(f: Finding): string {
  return f.map((x) => (typeof x === "string" ? x : x.n)).join("");
}

export type { Interval };
