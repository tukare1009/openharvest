import { describe, expect, it } from "vitest";
import { extremes, splice, type Frame } from "../../src/lib/series";

const overview: Frame = { t: [0, 10, 20, 30, 40, 50], columns: { a: [1, 2, 3, 4, 5, 6], b: [null, 0, 0, 0, 0, null] } };

describe("splice", () => {
  it("returns the overview when there is no detail", () => {
    expect(splice(overview, null)).toBe(overview);
    expect(splice(overview, { t: [], columns: { a: [], b: [] } })).toBe(overview);
  });
  it("replaces the overview rows inside the detail's span", () => {
    const detail: Frame = { t: [18, 20, 22, 25, 31], columns: { a: [9, 9, 9, 9, 9], b: [7, 7, 7, 7, 7] } };
    const out = splice(overview, detail);
    expect(out.t).toEqual([0, 10, 18, 20, 22, 25, 31, 40, 50]);
    expect(out.columns.a).toEqual([1, 2, 9, 9, 9, 9, 9, 5, 6]);
    expect(out.columns.b).toEqual([null, 0, 7, 7, 7, 7, 7, 0, null]);
  });
  it("keeps time strictly ascending wherever the detail falls", () => {
    for (const [lo, hi] of [[-5, 3], [0, 50], [45, 60], [10, 10], [11, 19]] as [number, number][]) {
      const t = [lo, (lo + hi) / 2, hi].filter((v, i, a) => a.indexOf(v) === i);
      const out = splice(overview, { t, columns: { a: t.map(() => 0), b: t.map(() => 0) } });
      for (let i = 1; i < out.t.length; i++) expect(out.t[i]).toBeGreaterThan(out.t[i - 1] as number);
      for (const c of Object.values(out.columns)) expect(c.length).toBe(out.t.length);
    }
  });
  it("fills a column the detail lacks with gaps, not zeros", () => {
    const out = splice(overview, { t: [20, 30], columns: { a: [8, 8] } });
    expect(out.columns.b).toEqual([null, 0, null, null, 0, null]);
  });
});

describe("extremes", () => {
  it("finds the lowest, highest and last value and their days, skipping gaps", () => {
    expect(extremes([1, 2, 3, 4, 5], [null, 4, -2, 9, null])).toEqual({ min: -2, minDay: 3, max: 9, maxDay: 4, last: 9, lastDay: 4 });
  });
  it("is null when nothing has a value", () => {
    expect(extremes([1, 2], [null, null])).toBeNull();
    expect(extremes([], [])).toBeNull();
  });
});
