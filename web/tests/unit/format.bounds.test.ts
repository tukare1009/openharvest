import { describe, expect, it } from "vitest";
import * as f from "../../src/lib/format";

// Properties that must hold at every boundary, not just at hand-picked
// values: where a unit changes, at negative zero, and for anything that is
// not a finite number.

const DASH = "–";
const M = "−";

/** A deterministic spread of magnitudes around every power of ten and unit change. */
function boundaries(): number[] {
  const out: number[] = [0, -0, 0.004, 0.005, 0.049, 0.05, 0.49, 0.5, 0.51];
  for (let e = 0; e <= 13; e++) {
    const p = 10 ** e;
    for (const k of [0.9994, 0.9995, 0.99951, 0.9996, 0.99994, 0.99995, 0.99996, 1, 1.0004, 1.0005, 1.049, 1.05, 9.994, 9.995, 9.996]) {
      out.push(p * k);
    }
  }
  // A fixed pseudo-random fill, so a failure can be reproduced.
  let seed = 20261220;
  for (let i = 0; i < 400; i++) {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    out.push(10 ** ((seed / 2 ** 32) * 13) * (1 + ((seed >>> 8) % 1000) / 1000));
  }
  return out;
}

const NUMBERS = [
  f.int,
  f.num,
  f.numSigned,
  f.money,
  f.moneySigned,
  f.moneyCents,
  f.price,
  f.dollars,
  f.dollarsSigned,
  f.moneyShort,
  f.shares,
  f.pct,
  f.pctSigned,
  f.pctBare,
  f.bp,
  f.bpSigned,
  f.days,
  f.span,
  f.elapsed,
  f.isoDay,
  f.dateText,
  f.monthText,
] as const;

describe("anything that is not a finite number is the missing mark", () => {
  for (const fn of NUMBERS) {
    it(fn.name, () => {
      for (const x of [null, undefined, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
        const text = (fn as (x: number | null | undefined) => string)(x);
        expect(text, `${fn.name}(${String(x)})`).toBe(DASH);
        expect(text).not.toMatch(/NaN|Infinity|undefined|null/);
      }
    });
  }

  it("no formatter ever prints NaN, Infinity or undefined for a finite number", () => {
    for (const fn of NUMBERS) {
      for (const x of boundaries()) {
        for (const v of [x, -x]) {
          expect((fn as (x: number) => string)(v), `${fn.name}(${v})`).not.toMatch(/NaN|Infinity|undefined|null/);
        }
      }
    }
  });

  it("tone of a non-finite figure is none", () => {
    for (const x of [null, undefined, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) expect(f.tone(x)).toBe("");
  });
});

describe("negative zero and values that round to zero carry no sign", () => {
  it("every signed formatter", () => {
    for (const fn of [f.int, f.num, f.numSigned, f.money, f.moneySigned, f.dollars, f.dollarsSigned, f.moneyShort, f.pct, f.pctSigned, f.pctBare, f.bp, f.bpSigned]) {
      for (const x of [0, -0, 1e-9, -1e-9]) {
        const text = (fn as (x: number) => string)(x);
        expect(text.startsWith(M) || text.startsWith("+") || text.startsWith("-"), `${fn.name}(${x}) = ${text}`).toBe(false);
      }
    }
  });
});

describe("moneyShort across unit changes", () => {
  it("the cases that were wrong", () => {
    expect(f.moneyShort(999.6)).toBe("$1K");
    expect(f.moneyShort(999.4)).toBe("$999");
    expect(f.moneyShort(1e12)).toBe("$1T");
    expect(f.moneyShort(999.6e9)).toBe("$1T");
    expect(f.moneyShort(2.5e15)).toBe("$2,500T");
    expect(f.moneyShort(-999.6)).toBe(`${M}$1K`);
  });

  it("never shows four digits before a unit below a trillion, and never '1000' of anything", () => {
    for (const x of boundaries()) {
      const text = f.moneyShort(x);
      const m = /^\$([\d,.]+)([KMBT]?)$/.exec(text);
      expect(m, `${x} → ${text}`).not.toBeNull();
      const [, digits, unit] = m as RegExpExecArray;
      const value = Number((digits as string).replace(/,/g, ""));
      if (unit !== "T") expect(value, `${x} → ${text}`).toBeLessThan(1000);
      if (unit !== "") expect(value, `${x} → ${text}`).toBeGreaterThanOrEqual(1);
    }
  });

  it("is within half a unit of the last digit shown of the value, and grows with it", () => {
    const scale: Record<string, number> = { "": 1, K: 1e3, M: 1e6, B: 1e9, T: 1e12 };
    const sorted = boundaries()
      .filter((x) => x > 0)
      .sort((a, b) => a - b);
    let last = -1;
    for (const x of sorted) {
      const m = /^\$([\d,.]+)([KMBT]?)$/.exec(f.moneyShort(x)) as RegExpExecArray;
      const digits = (m[1] as string).replace(/,/g, "");
      const shown = Number(digits) * (scale[m[2] as string] as number);
      const step = (digits.includes(".") ? 0.1 : 1) * (scale[m[2] as string] as number);
      expect(Math.abs(shown - x), `${x} → ${m[0]}`).toBeLessThanOrEqual(step / 2 + x * 1e-12);
      expect(shown, `${x} → ${m[0]}`).toBeGreaterThanOrEqual(last);
      last = shown;
    }
  });

  it("negatives mirror positives", () => {
    for (const x of boundaries()) {
      const pos = f.moneyShort(x);
      const neg = f.moneyShort(-x);
      expect(neg === M + pos || (neg === pos && pos === "$0"), `${x}: ${pos} / ${neg}`).toBe(true);
    }
  });
});

describe("rounding at a change of magnitude keeps the separators and decimals", () => {
  it("money and int never show a digit group of four", () => {
    for (const x of boundaries()) {
      for (const fn of [f.money, f.int, f.dollars]) {
        const text = fn(x);
        expect(text, `${fn.name}(${x})`).toMatch(/^\$?\d{1,3}(,\d{3})*$/);
      }
    }
  });

  it("a column's decimals are the same whatever the value", () => {
    for (const x of boundaries().filter((v) => v < 1e9)) {
      expect(f.num(x, 2)).toMatch(/\.\d{2}$/);
      expect(f.pct(x / 1e6, 2)).toMatch(/\.\d{2}%$/);
      expect(f.shares(x)).toMatch(/\.\d{3}$/);
      expect(f.bp(x / 1e6, 1)).toMatch(/\.\d bp$/);
    }
  });
});

describe("plural agrees with the number shown", () => {
  it("fractions near one", () => {
    expect(f.plural(1.4, "lot")).toBe("1 lot");
    expect(f.plural(0.6, "lot")).toBe("1 lot");
    expect(f.plural(1.5, "lot")).toBe("2 lots");
    expect(f.plural(0.4, "lot")).toBe("0 lots");
    expect(f.plural(-1, "day")).toBe(`${M}1 day`);
  });

  it("the noun is singular exactly when the figure reads 1", () => {
    for (let x = 0; x < 3; x += 0.01) {
      const text = f.plural(x, "lot");
      expect(text.endsWith(" lot")).toBe(text.startsWith("1 "));
    }
  });
});

describe("dates", () => {
  it("an epoch day too large for a date is missing, not 'NaN-NaN-NaN'", () => {
    for (const x of [1e9, 1e15, -1e9, Number.MAX_SAFE_INTEGER]) {
      expect(f.isoDay(x)).toBe(DASH);
      expect(f.dateText(x)).toBe(DASH);
      expect(f.monthText(x)).toBe(DASH);
    }
  });

  it("isoDay and epochDay are inverses over five centuries", () => {
    for (let day = 0; day < 180_000; day += 37) expect(f.epochDay(f.isoDay(day))).toBe(day);
  });

  it("a fractional day number is read as its nearest day", () => {
    expect(f.isoDay(18194.0000001)).toBe(f.isoDay(18194));
  });

  it("text that is not a date is missing", () => {
    for (const x of ["", "2019-13-01", "2019-02-30", "tomorrow", "20191025"]) expect(f.dateText(x)).toBe(DASH);
  });
});

describe("stamp", () => {
  it("reads a timestamp without a zone as UTC, wherever the reader is", () => {
    expect(f.stamp("2026-12-19T14:05:09")).toBe("2026-12-19 14:05");
    expect(f.stamp("2026-12-19T14:05:09.123456")).toBe("2026-12-19 14:05");
  });

  it("honours a zone that is given", () => {
    expect(f.stamp("2026-12-19T14:05:09Z")).toBe("2026-12-19 14:05");
    expect(f.stamp("2026-12-19T14:05:09+00:00")).toBe("2026-12-19 14:05");
    expect(f.stamp("2026-12-19T09:05:09-05:00")).toBe("2026-12-19 14:05");
  });

  it("text that is not a time is missing", () => {
    expect(f.stamp("yesterday")).toBe(DASH);
    expect(f.stamp(null)).toBe(DASH);
  });
});

describe("elapsed", () => {
  it("crosses each unit without printing 1000 ms or 60.0 s", () => {
    for (let s = 0.0005; s < 8000; s *= 1.013) {
      const text = f.elapsed(s);
      expect(text, String(s)).not.toMatch(/^1000|^60\.0|\b60 s|\b60 min/);
    }
  });
});

describe("the scale of a column of bars", () => {
  it("is the magnitude below which the asked share of values fall", () => {
    const values = Array.from({ length: 100 }, (_, k) => (k % 2 ? -1 : 1) * (k + 1));
    expect(f.magnitudeAt(values, 0.95)).toBe(95);
    expect(f.magnitudeAt(values, 1)).toBe(100);
    expect(f.magnitudeAt(values, 0.5)).toBe(50);
  });
  it("is not moved by one outlier", () => {
    expect(f.magnitudeAt([...Array.from({ length: 99 }, () => 10), 1e9], 0.95)).toBe(10);
  });
  it("skips what is not a finite number and is zero for nothing", () => {
    expect(f.magnitudeAt([null, undefined, Number.NaN, Infinity, 3], 0.95)).toBe(3);
    expect(f.magnitudeAt([], 0.95)).toBe(0);
    expect(f.magnitudeAt([null], 0.95)).toBe(0);
  });
  it("with one value is that value", () => expect(f.magnitudeAt([-7], 0.95)).toBe(7));
});
