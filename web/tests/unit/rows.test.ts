import { describe, expect, it } from "vitest";
import { filterRows, groupRows, layout, orderGroups, parseFilter, sortKeys, sortRows, type RowSource } from "../../src/components/rows";

const gain = [5, null, -82, 0, -82, 17.5, null, -3];
const sym = ["1074", "1071", "1074", "1052", "", "1015", "1052", "1074"];
const day = [18194, 18000, 18194, 17000, 16000, 18250, 18251, 15000];

const gainCol: RowSource = { id: "gain", type: "num", num: (i) => gain[i], text: (i) => (gain[i] === null ? "" : String(gain[i])) };
const pctCol: RowSource = { id: "pct", type: "num", num: (i) => (gain[i] === null ? null : (gain[i] as number) / 100), text: () => "", scale: 0.01 };
const symCol: RowSource = { id: "sym", type: "text", text: (i) => sym[i] ?? "" };
const dayCol: RowSource = { id: "day", type: "num", date: true, num: (i) => day[i], text: (i) => String(day[i]) };
const all = () => Int32Array.from(gain.map((_, i) => i));

function order(col: RowSource, desc: boolean, then?: [RowSource, boolean]): number[] {
  const keys = [{ values: sortKeys(col, gain.length), desc }];
  if (then) keys.push({ values: sortKeys(then[0], gain.length), desc: then[1] });
  return [...sortRows(all(), keys)];
}

describe("sorting", () => {
  it("sorts numbers ascending with missing values last and ties in row order", () => {
    expect(order(gainCol, false)).toEqual([2, 4, 7, 3, 0, 5, 1, 6]);
  });
  it("sorts numbers descending, missing values still last", () => {
    expect(order(gainCol, true)).toEqual([5, 0, 3, 7, 2, 4, 1, 6]);
  });
  it("sorts text by its natural order, blanks last", () => {
    expect(order(symCol, false)).toEqual([5, 3, 6, 1, 0, 2, 7, 4]);
    expect(order(symCol, true)).toEqual([0, 2, 7, 1, 3, 6, 5, 4]);
  });
  it("orders numbers inside text as numbers", () => {
    const names = ["sector 10", "sector 2", "sector 1"];
    const keys = sortKeys({ id: "s", type: "text", text: (i) => names[i] ?? "" }, 3);
    expect([...sortRows(Int32Array.from([0, 1, 2]), [{ values: keys, desc: false }])]).toEqual([2, 1, 0]);
  });
  it("uses the second key inside ties of the first", () => {
    expect(order(symCol, false, [gainCol, false])).toEqual([5, 3, 6, 1, 2, 7, 0, 4]);
    expect(order(symCol, false, [gainCol, true])).toEqual([5, 3, 6, 1, 0, 7, 2, 4]);
  });
  it("leaves rows alone with no keys", () => {
    expect([...sortRows(all(), [])]).toEqual([0, 1, 2, 3, 4, 5, 6, 7]);
  });
  it("is a permutation and is ordered, on 40,000 random rows", () => {
    const n = 40_000;
    let seed = 7;
    const rand = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
    const values = Array.from({ length: n }, () => (rand() < 0.02 ? null : Math.round((rand() - 0.5) * 2000)));
    const keys = sortKeys({ id: "v", type: "num", num: (i) => values[i], text: () => "" }, n);
    const rows = sortRows(Int32Array.from({ length: n }, (_, i) => i), [{ values: keys, desc: false }]);
    expect(new Set(rows).size).toBe(n);
    let seenMissing = false;
    for (let k = 1; k < n; k++) {
      const a = values[rows[k - 1] as number];
      const b = values[rows[k] as number];
      if (b === null) seenMissing = true;
      else {
        expect(seenMissing).toBe(false);
        expect(a as number).toBeLessThanOrEqual(b as number);
        if (a === b) expect(rows[k - 1]).toBeLessThan(rows[k] as number);
      }
    }
  });
});

describe("column filters", () => {
  const pass = (text: string, col: RowSource) => {
    const test = parseFilter(text, col);
    return test ? [...filterRows(gain.length, [test])] : null;
  };
  it("an empty filter is no filter", () => {
    expect(parseFilter("", gainCol)).toBeNull();
    expect(parseFilter("   ", gainCol)).toBeNull();
  });
  it("compares numbers; missing values never pass", () => {
    expect(pass("<0", gainCol)).toEqual([2, 4, 7]);
    expect(pass("< 0", gainCol)).toEqual([2, 4, 7]);
    expect(pass("<=0", gainCol)).toEqual([2, 3, 4, 7]);
    expect(pass(">0", gainCol)).toEqual([0, 5]);
    expect(pass(">=17.5", gainCol)).toEqual([5]);
    expect(pass("=-82", gainCol)).toEqual([2, 4]);
    expect(pass("<>-82", gainCol)).toEqual([0, 3, 5, 7]);
    expect(pass("!=-82", gainCol)).toEqual([0, 3, 5, 7]);
  });
  it("takes a range with both ends included", () => {
    expect(pass("-3..5", gainCol)).toEqual([0, 3, 7]);
    expect(pass("-82 .. -82", gainCol)).toEqual([2, 4]);
  });
  it("reads operands the way figures are written", () => {
    expect(pass("<\u221250", gainCol)).toEqual([2, 4]);
    expect(pass(">$1,000", gainCol)).toEqual([]);
    expect(pass(">=17.5%", gainCol)).toEqual([5]);
  });
  it("scales the operand on a percent column", () => {
    expect(pass("<-50", pctCol)).toEqual([2, 4]);
    expect(pass(">10", pctCol)).toEqual([5]);
  });
  it("takes ISO dates on a date column", () => {
    expect(pass(">2019-10-25", dayCol)).toEqual([5, 6]);
    expect(pass(">=2019-10-25", dayCol)).toEqual([0, 2, 5, 6]);
    expect(pass("2016-07-18..2019-10-25", dayCol)).toEqual([0, 1, 2, 3]);
  });
  it("does not empty the table on a half-typed operator", () => {
    expect(parseFilter("<", gainCol)).toBeNull();
    expect(parseFilter(">=", gainCol)).toBeNull();
    expect(parseFilter(">abc", gainCol)).toBeNull();
    expect(parseFilter("1..", gainCol)).not.toBeNull();
    expect(parseFilter(">2019-13-45", dayCol)).toBeNull();
  });
  it("matches shown text otherwise, ignoring case", () => {
    expect(pass("107", symCol)).toEqual([0, 1, 2, 7]);
    expect(pass("82", gainCol)).toEqual([2, 4]);
    const names = ["Sector 3", "sector 30", "Market"];
    const test = parseFilter("SECTOR 3", { id: "n", type: "text", text: (i) => names[i] ?? "" });
    expect([...filterRows(3, [test!])]).toEqual([0, 1]);
  });
  it("applies every test", () => {
    const a = parseFilter("<0", gainCol)!;
    const b = parseFilter("1074", symCol)!;
    expect([...filterRows(gain.length, [a, b])]).toEqual([2, 7]);
    expect([...filterRows(gain.length, [])]).toEqual([0, 1, 2, 3, 4, 5, 6, 7]);
  });
});

describe("grouping", () => {
  const sorted = Int32Array.from(order(gainCol, false));
  const groups = groupRows(sorted, (i) => sym[i] ?? "");
  it("orders groups by their first row and keeps row order inside", () => {
    expect(groups.map((g) => g.key)).toEqual(["1074", "", "1052", "1015", "1071"]);
    expect([...(groups[0]?.rows ?? [])]).toEqual([2, 7, 0]);
    expect([...(groups[2]?.rows ?? [])]).toEqual([3, 6]);
  });
  it("keeps every row exactly once", () => {
    expect(groups.flatMap((g) => [...g.rows]).sort()).toEqual([0, 1, 2, 3, 4, 5, 6, 7]);
  });
  it("lays out headers alone when closed and with their rows when open", () => {
    expect([...layout(sorted, groups, () => false)]).toEqual([-1, -2, -3, -4, -5]);
    expect([...layout(sorted, groups, (k) => k === "1052")]).toEqual([-1, -2, -3, 3, 6, -4, -5]);
    expect(layout(sorted, groups, () => true).length).toBe(8 + 5);
    expect(layout(sorted, null, () => true)).toBe(sorted);
  });
});

describe("group order", () => {
  const groups = [
    { key: "a", rows: Int32Array.from([0, 1]) },
    { key: "b", rows: Int32Array.from([2]) },
    { key: "c", rows: Int32Array.from([3]) },
    { key: "d", rows: Int32Array.from([4]) },
  ];
  const total: Record<string, number | null> = { a: 5, b: -20, c: null, d: 5 };
  const figure = (rows: Int32Array) => total[groups.find((g) => g.rows[0] === rows[0])?.key ?? ""] ?? null;
  it("follows the figure each group shows for the sorted column", () => {
    expect(orderGroups(groups, figure, false).map((g) => g.key)).toEqual(["b", "a", "d", "c"]);
    expect(orderGroups(groups, figure, true).map((g) => g.key)).toEqual(["a", "d", "b", "c"]);
  });
  it("keeps a group without a figure last either way, and ties in the order given", () => {
    expect(orderGroups(groups, figure, true).at(-1)?.key).toBe("c");
    expect(orderGroups(groups, () => 1, false).map((g) => g.key)).toEqual(["a", "b", "c", "d"]);
  });
});
