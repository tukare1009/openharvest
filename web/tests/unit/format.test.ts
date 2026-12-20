import { describe, expect, it } from "vitest";
import * as f from "../../src/lib/format";

const M = "\u2212";
const DASH = "\u2013";
const NB = "\u00a0";

describe("missing values", () => {
  const all: [string, (x: number | null | undefined) => string][] = [
    ["int", f.int],
    ["num", f.num],
    ["numSigned", f.numSigned],
    ["money", f.money],
    ["moneySigned", f.moneySigned],
    ["moneyCents", f.moneyCents],
    ["price", f.price],
    ["dollars", f.dollars],
    ["dollarsSigned", f.dollarsSigned],
    ["moneyShort", f.moneyShort],
    ["shares", f.shares],
    ["pct", f.pct],
    ["pctSigned", f.pctSigned],
    ["pctBare", f.pctBare],
    ["bp", f.bp],
    ["bpSigned", f.bpSigned],
    ["isoDay", f.isoDay],
    ["dateText", f.dateText],
    ["monthText", f.monthText],
    ["days", f.days],
    ["span", f.span],
    ["elapsed", f.elapsed],
  ];
  for (const [name, fn] of all) {
    it(`${name} shows a dash for null, undefined and NaN, never a zero`, () => {
      expect(fn(null)).toBe(DASH);
      expect(fn(undefined)).toBe(DASH);
      expect(fn(NaN)).toBe(DASH);
    });
  }
  it("tone is empty for a missing value", () => {
    expect(f.tone(null)).toBe("");
    expect(f.tone(undefined)).toBe("");
    expect(f.tone(NaN)).toBe("");
  });
});

describe("money", () => {
  it.each([
    [985108.4, "$985,108"],
    [0, "$0"],
    [0.49, "$0"],
    [0.5, "$1"],
    [999.5, "$1,000"],
    [1234567.89, "$1,234,568"],
    [-148441.4982709963, `${M}$148,441`],
    [-0.4, "$0"],
    [-0, "$0"],
    [1e12, "$1,000,000,000,000"],
  ])("money(%s) is %s", (x, out) => expect(f.money(x)).toBe(out));

  it.each([
    [33018, "+$33,018"],
    [-417879, `${M}$417,879`],
    [0, "$0"],
    [0.2, "$0"],
    [-0.2, "$0"],
    [0.5, "+$1"],
    [-0.5, `${M}$1`],
  ])("moneySigned(%s) is %s", (x, out) => expect(f.moneySigned(x)).toBe(out));

  it.each([
    [16.412, "$16.41"],
    [16.415000001, "$16.42"],
    [0, "$0.00"],
    [-0.004, "$0.00"],
    [-86.8619, `${M}$86.86`],
    [1234.5, "$1,234.50"],
  ])("moneyCents(%s) is %s", (x, out) => expect(f.moneyCents(x)).toBe(out));

  it.each([
    [0, "$0"],
    [640, "$640"],
    [999, "$999"],
    [1000, "$1K"],
    [1264, "$1.3K"],
    [9994, "$10K"],
    [24621, "$25K"],
    [985108, "$985K"],
    [999499, "$999K"],
    [999500, "$1M"],
    [999950, "$1M"],
    [1197730, "$1.2M"],
    [123456789, "$123M"],
    [2.5e9, "$2.5B"],
    [-148441, `${M}$148K`],
    [-0.2, "$0"],
  ])("moneyShort(%s) is %s", (x, out) => expect(f.moneyShort(x)).toBe(out));

  it("never uses the hyphen for a negative", () => {
    for (const fn of [f.money, f.moneySigned, f.moneyCents, f.moneyShort, f.int, f.num, f.pct, f.bp, f.shares]) {
      expect(fn(-1234.5)).not.toContain("-");
      expect(fn(-1234.5)).toContain(M);
    }
  });
});

describe("plain numbers", () => {
  it.each([
    [0, "0"],
    [1234.5, "1,235"],
    [-3, `${M}3`],
    [-0.3, "0"],
    [42456, "42,456"],
  ])("int(%s) is %s", (x, out) => expect(f.int(x)).toBe(out));

  it.each([
    [16.412, 2, "16.41"],
    [1234.5678, 1, "1,234.6"],
    [-0.001, 2, "0.00"],
    [-0.006, 2, `${M}0.01`],
    [7.818, 3, "7.818"],
  ])("num(%s, %s) is %s", (x, dp, out) => expect(f.num(x, dp)).toBe(out));

  it.each([
    [1.2, 1, "+1.2"],
    [-10, 0, `${M}10`],
    [0, 0, "0"],
    [0.04, 1, "0.0"],
    [-0.04, 1, "0.0"],
  ])("numSigned(%s, %s) is %s", (x, dp, out) => expect(f.numSigned(x, dp)).toBe(out));

  it("shares have three decimals", () => {
    expect(f.shares(42.4019)).toBe("42.402");
    expect(f.shares(3000.1034)).toBe("3,000.103");
    expect(f.shares(0)).toBe("0.000");
    expect(f.shares(-77.873447)).toBe(`${M}77.873`);
  });

  it("price is two decimals without a currency sign; dollars is whole", () => {
    expect(f.price(16.412)).toBe("16.41");
    expect(f.price(1173.5)).toBe("1,173.50");
    expect(f.dollars(3024.4)).toBe("3,024");
    expect(f.dollars(-82.3)).toBe(`${M}82`);
    expect(f.dollarsSigned(57.2)).toBe("+57");
    expect(f.dollarsSigned(-0.2)).toBe("0");
  });

  it("an infinite value is missing: it is not a number to show", () => {
    expect(f.num(Infinity)).toBe(DASH);
    expect(f.money(-Infinity)).toBe(DASH);
  });
});

describe("percent and basis points", () => {
  it.each([
    [0.0545, 2, "5.45%"],
    [-0.106, 2, `${M}10.60%`],
    [0, 2, "0.00%"],
    [0.00004, 2, "0.00%"],
    [-0.00004, 2, "0.00%"],
    [1, 0, "100%"],
    [0.954, 1, "95.4%"],
    [12.5, 0, "1,250%"],
  ])("pct(%s, %s) is %s", (x, dp, out) => expect(f.pct(x, dp)).toBe(out));

  it.each([
    [0.0545, 2, "+5.45%"],
    [-0.0024, 2, `${M}0.24%`],
    [0, 2, "0.00%"],
    [-0.00001, 2, "0.00%"],
  ])("pctSigned(%s, %s) is %s", (x, dp, out) => expect(f.pctSigned(x, dp)).toBe(out));

  it("pctBare leaves the unit to the column header", () => {
    expect(f.pctBare(0.107, 1)).toBe("10.7");
    expect(f.pctBare(-0.106, 1, true)).toBe(`${M}10.6`);
    expect(f.pctBare(0.106, 1, true)).toBe("+10.6");
    expect(f.pctBare(0.0003, 1, true)).toBe("0.0");
  });

  it.each([
    [0.0005, 1, `5.0${NB}bp`],
    [0.0028003, 1, `28.0${NB}bp`],
    [0.0056, 0, `56${NB}bp`],
    [-0.00012, 1, `${M}1.2${NB}bp`],
    [0, 1, `0.0${NB}bp`],
  ])("bp(%s, %s) is %s", (x, dp, out) => expect(f.bp(x, dp)).toBe(out));

  it("bpSigned carries a plus", () => {
    expect(f.bpSigned(0.00125)).toBe(`+12.5${NB}bp`);
    expect(f.bpSigned(-0.0003)).toBe(`${M}3.0${NB}bp`);
    expect(f.bpSigned(0)).toBe(`0.0${NB}bp`);
  });
});

describe("dates", () => {
  it.each([
    [0, "1970-01-01"],
    [18194, "2019-10-25"],
    [14613, "2010-01-04"],
    [11016, "2000-02-29"],
    [19782, "2024-02-29"],
    [16435, "2014-12-31"],
  ])("isoDay(%s) is %s", (day, iso) => {
    expect(f.isoDay(day)).toBe(iso);
    expect(f.epochDay(iso)).toBe(day);
  });

  it("isoDay and epochDay are inverse over forty years of days", () => {
    for (let day = 10957; day < 10957 + 14610; day += 7) expect(f.epochDay(f.isoDay(day))).toBe(day);
  });

  it("a negative day means no date", () => {
    expect(f.isoDay(-1)).toBe(DASH);
    expect(f.dateText(-1)).toBe(DASH);
  });

  it.each([["2019-02-30"], ["2019-13-01"], ["2019-1-1"], ["25 Oct 2019"], [""], ["2019-10-25T00:00"], ["2023-02-29"]])("epochDay(%j) is null", (text) =>
    expect(f.epochDay(text)).toBeNull(),
  );
  it("epochDay takes null and undefined", () => {
    expect(f.epochDay(null)).toBeNull();
    expect(f.epochDay(undefined)).toBeNull();
  });

  it("dateText is day, short month, year, from a day number or an ISO date or stamp", () => {
    expect(f.dateText(18194)).toBe("25 Oct 2019");
    expect(f.dateText("2015-01-02")).toBe("2 Jan 2015");
    expect(f.dateText("2026-12-20T14:25:18.398081+00:00")).toBe("20 Dec 2026");
    expect(f.dateText("not a date")).toBe(DASH);
    expect(f.dateText(null)).toBe(DASH);
  });

  it("monthText names the month", () => {
    expect(f.monthText(18194)).toBe("Oct 2019");
    expect(f.monthText(0)).toBe("Jan 1970");
  });

  it("stamp is the UTC minute", () => {
    expect(f.stamp("2026-12-20T14:22:21.166951+00:00")).toBe("2026-12-20 14:22");
    expect(f.stamp("2026-12-20T23:59:59-05:00")).toBe("2026-12-21 04:59");
    expect(f.stamp(null)).toBe(DASH);
    expect(f.stamp("nonsense")).toBe(DASH);
  });
});

describe("durations", () => {
  it("days in a table", () => {
    expect(f.days(241)).toBe(`241${NB}d`);
    expect(f.days(0)).toBe(`0${NB}d`);
    expect(f.days(1461)).toBe(`1,461${NB}d`);
  });

  it.each([
    [0, "0 days"],
    [1, "1 day"],
    [12, "12 days"],
    [59, "59 days"],
    [60, "2 months"],
    [213, "7 months"],
    [547, "18 months"],
    [548, "1.5 years"],
    [1826, "5.0 years"],
    [5599, "15.3 years"],
    [-30, "30 days"],
  ])("span(%s) is %s", (n, out) => expect(f.span(n)).toBe(out));

  it.each([
    [0, `0.0${NB}ms`],
    [0.0004, `0.4${NB}ms`],
    [0.012, `12${NB}ms`],
    [0.0834, `83${NB}ms`],
    [0.9994, `999${NB}ms`],
    [0.9996, `1.0${NB}s`],
    [4.82, `4.8${NB}s`],
    [59.94, `59.9${NB}s`],
    [59.96, `1${NB}min 00${NB}s`],
    [72, `1${NB}min 12${NB}s`],
    [3599.4, `59${NB}min 59${NB}s`],
    [3600, `1${NB}h 00${NB}min`],
    [7500, `2${NB}h 05${NB}min`],
  ])("elapsed(%s) is %s", (s, out) => expect(f.elapsed(s)).toBe(out));

  it("a negative elapsed time is missing", () => expect(f.elapsed(-1)).toBe(DASH));
});

describe("plural and tone", () => {
  it("plural picks the noun and separates thousands", () => {
    expect(f.plural(1, "lot")).toBe("1 lot");
    expect(f.plural(0, "lot")).toBe("0 lots");
    expect(f.plural(42456, "lot")).toBe("42,456 lots");
    expect(f.plural(2, "retry", "retries")).toBe("2 retries");
  });

  it("tone follows what the figure shows after rounding", () => {
    expect(f.tone(0.5)).toBe("pos");
    expect(f.tone(0.49)).toBe("");
    expect(f.tone(-0.49)).toBe("");
    expect(f.tone(-0.5)).toBe("neg");
    expect(f.tone(0.0004, 3)).toBe("");
    expect(f.tone(0.0005, 3)).toBe("pos");
    expect(f.tone(-0.0024, 4)).toBe("neg");
  });

  it("a toned figure always has a sign and an untoned one never does", () => {
    for (const x of [-1e6, -82.4, -0.5, -0.49, 0, 0.49, 0.5, 57, 1e6]) {
      const text = f.moneySigned(x);
      const signed = text.startsWith("+") || text.startsWith(M);
      expect(signed).toBe(f.tone(x) !== "");
    }
  });
});
