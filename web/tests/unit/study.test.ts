import { describe, expect, it } from "vitest";
import { spread } from "../../src/study/figures";
import { costKey, plain, riskModels, sensitivity, taxAlpha } from "../../src/study/findings";
import type { Site } from "../../src/study/load";
import { bps, ends, verdict, withInterval } from "../../src/study/words";

const iv = (mean: number, lo: number, hi: number) => ({ n: 20, dropped: 0, mean, sd: 1, se: 1, lo, hi, boot_lo: lo, boot_hi: hi, ahead: 0, behind: 0, min: lo, max: hi });

describe("readings", () => {
  it("follow the pre-registered rules", () => {
    expect(verdict(iv(1, -3, 4))).toBe("negligible");
    expect(verdict(iv(1, -30, 4))).toBe("zero");
    expect(verdict(iv(20, 6, 40))).toBe("positive");
    expect(verdict(iv(-20, -60, -6))).toBe("negative");
    expect(verdict(undefined)).toBe("none");
  });

  it("write intervals with true minus signs", () => {
    expect(ends(iv(0, -12.34, 5.6), 1)).toBe("−12.3 to +5.6");
    expect(withInterval(iv(21, 12, 30))).toBe("+21 bp (95% interval +12 to +30)");
    expect(bps(0.0005)).toBe("5 bp");
  });

  it("key costs as the outputs do", () => {
    expect([0, 0.0005, 0.002].map(costKey)).toEqual(["0", "0.0005", "0.002"]);
  });
});

describe("findings", () => {
  const site = (h1: ReturnType<typeof iv>, shift: ReturnType<typeof iv>) =>
    ({
      amounts: { cost: 0.0005, costs: [0, 0.002] },
      results: {
        tax_alpha: { data: { summary: { a_post: [{ ...h1, strategy: "tax_aware", baseline: "no_harvest", convention: "netted" }] } } },
        sensitivity: { data: { cost_shift: [{ ...shift, strategy: "tax_aware", cost: "0.002" }] } },
      },
    }) as unknown as Site;

  it("state a gain only when the interval is above zero", () => {
    expect(plain(taxAlpha(site(iv(21.4, 12, 30), iv(0, -1, 1))))).toMatch(/^Harvesting added 21 bp a year after tax/);
    expect(plain(taxAlpha(site(iv(-15, -320, 290), iv(0, -1, 1))))).toMatch(/cannot be told from zero/);
    expect(plain(taxAlpha(site(iv(-15, -30, -6), iv(0, -1, 1))))).toMatch(/^Harvesting cost 15 bp/);
  });

  const split = (s: Site, held: ReturnType<typeof iv>, adjusted: ReturnType<typeof iv>) =>
    Object.assign(s.results.tax_alpha.data, { split_versus: { held: [{ ...held, strategy: "tax_aware" }], adjusted: [{ ...adjusted, strategy: "tax_aware" }] } });

  it("say how much of a loss is left without what was held, where that is chance by construction", () => {
    const s = Object.assign(site(iv(-10, -19, -2), iv(0, -1, 1)), { market: "synthetic" });
    split(s, iv(-6, -16, 4), iv(-3.8, -5.9, -1.8));
    expect(plain(taxAlpha(s))).toBe("Harvesting trailed by 10 bp a year after tax; without what looks like chance, by 4 bp");
  });

  it("do not call it chance on real prices, or when what was held clearly mattered", () => {
    const real = Object.assign(site(iv(-10, -19, -2), iv(0, -1, 1)), { market: "store" });
    split(real, iv(-6, -16, 4), iv(-3.8, -5.9, -1.8));
    expect(plain(taxAlpha(real))).toMatch(/^Harvesting cost 10 bp/);
    const clear = Object.assign(site(iv(-10, -19, -2), iv(0, -1, 1)), { market: "synthetic" });
    split(clear, iv(-6, -9, -3), iv(-3.8, -5.9, -1.8));
    expect(plain(taxAlpha(clear))).toMatch(/^Harvesting cost 10 bp/);
  });

  it("measure the risk models against the control, and name the one the optimizer strained", () => {
    const row = (model: string, mean: number) => ({ ...iv(mean, mean - 0.01, mean + 0.01), model });
    const loop = (risk: string, mean: number, lo: number) => ({ ...iv(mean, lo, mean + 0.1), risk });
    const s = (lw: ReturnType<typeof loop>) =>
      ({ results: { risk_accuracy: { data: { excess: [row("pca", -0.012), row("ledoit_wolf", -0.038)], loop: { ratio: [loop("pca", 1.06, 1.0), lw] } } } } }) as unknown as Site;
    expect(plain(riskModels(s(loop("ledoit_wolf", 1.32, 1.27))))).toBe(
      "On portfolios already held, the fitted risk models forecast tracking error within 4% of the control; trading on Ledoit-Wolf, the optimizer ran 32% more than it forecast",
    );
    expect(plain(riskModels(s(loop("ledoit_wolf", 1.05, 0.98))))).toMatch(/of the control$/);
  });

  it("read the costs from the outputs", () => {
    expect(plain(sensitivity(site(iv(0, -1, 1), iv(-23, -40, -8))))).toBe("Trading at 20 bp instead of 5 bp costs tax_aware 23 bp a year of its after-tax advantage");
  });
});

describe("direct labels", () => {
  it("are moved apart until they clear each other, in order", () => {
    const [a, b] = spread([10, 10.5], [0, 100], 236, 14) as [number, number];
    // 200 px for 100 units: 14 px is 7 units.
    expect(b - a).toBeCloseTo(7, 6);
    expect((a + b) / 2).toBeCloseTo(10.25, 6);
  });

  it("leave labels that already clear alone", () => {
    expect(spread([10, 60, null], [0, 100], 236, 14)).toEqual([10, 60, null]);
  });
});
