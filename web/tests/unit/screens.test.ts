import { describe, expect, it } from "vitest";
import { describe as describe_, plainError } from "../../src/components/Frame";
import { keep, subject, type Harvest, type Lots, type Rebalance, type RunRow, type Summary } from "../../src/lib/api";
import { harvestStatus } from "../../src/screens/Harvest";
import { lotStatus } from "../../src/screens/Lots";
import { FIELDS, parseField, reasonText, relaxedText, verdict, type Spec } from "../../src/screens/Rebalance";
import { accountFigures, pretty, sectorName, sum, taxSaved } from "../../src/screens/shared";

describe("lot status", () => {
  const d = {
    price: [10, null, 10, 10, 10],
    stale: [false, false, true, false, true],
    wash_if_sold: [false, false, false, true, true],
    wash_clear: [-1, -1, -1, 18194, 18194],
    is_replacement: [false, true, false, true, false],
  } as unknown as Lots;
  it("is blank for an ordinary lot", () => expect(lotStatus(d, 0)).toBe(""));
  it("says a lot has no price before anything else", () => expect(lotStatus(d, 1)).toBe("No price"));
  it("says the mark is from an earlier close", () => expect(lotStatus(d, 2)).toBe("Valued at an earlier close"));
  it("names the day a loss stops being a wash sale", () => expect(lotStatus(d, 3)).toBe("Loss would wash until 2019-10-25; Replacement lot"));
  it("joins every note that applies", () => expect(lotStatus(d, 4)).toBe("Valued at an earlier close; Loss would wash until 2019-10-25"));
});

describe("harvest status", () => {
  const d = { blocks: [0, 1, 2, 4, 8, 16, 5, 24], clear: [-1, 18194, 18194, -1, -1, -1, 18194, -1], wash_window_days: 30, min_trade: 100 } as unknown as Harvest;
  it.each([
    [0, "Available"],
    [1, "Recent purchase, clear 2019-10-25"],
    [2, "Similar purchase, clear 2019-10-25"],
    [3, "Below $100 minimum trade"],
    [4, "No price today"],
    [5, "Not tradable today"],
    [6, "Recent purchase, clear 2019-10-25; below $100 minimum trade"],
    [7, "No price today; not tradable today"],
  ])("row %s reads %s", (i, text) => expect(harvestStatus(d, i)).toBe(text));
});

describe("rebalance settings", () => {
  const plain: Spec = { key: "risk_aversion", label: "", name: "", scale: 1, min: 0, positive: true };
  const percent: Spec = { key: "cash_buffer", label: "", name: "", scale: 100, min: 0 };
  const whole: Spec = { key: "max_names", label: "", name: "", scale: 1, whole: true, optional: true, min: 1 };
  const ok = (value: number | null) => ({ value, none: false, error: null });
  it("reads a number", () => expect(parseField(" 2,000 ", plain)).toEqual(ok(2000)));
  it("stores a percent as a fraction", () => expect(parseField("0.1", percent)).toEqual(ok(0.001)));
  it("a blank field asks for the run's own setting, on any field", () => {
    expect(parseField("", plain)).toEqual(ok(null));
    expect(parseField("  ", whole)).toEqual(ok(null));
  });
  it("none takes a limit away, and only a limit", () => {
    expect(parseField("none", whole)).toEqual({ value: null, none: true, error: null });
    expect(parseField(" None ", whole).none).toBe(true);
    expect(parseField("none", plain).error).toBe("not a number");
  });
  it("refuses what is not a number", () => {
    expect(parseField("1.5.", plain).error).toBe("not a number");
    expect(parseField("abc", whole).error).toBe("number or none");
    expect(parseField("Infinity", plain).error).toBe("not a number");
  });
  it("refuses a fraction where a whole number is needed", () => expect(parseField("49.5", whole).error).toBe("whole number"));
  it("refuses values under the least allowed", () => {
    expect(parseField("0", plain).error).toBe("above 0");
    expect(parseField("-1", percent).error).toBe("0 or more");
    expect(parseField("0", whole).error).toBe("1 or more");
    expect(parseField("0", percent)).toEqual(ok(0));
  });
  it("every error is short enough to share the label's line", () => {
    for (const f of FIELDS) for (const text of ["x", "-1", "0", "1.5", "1e999"]) expect((parseField(text, f).error ?? "").length).toBeLessThanOrEqual(14);
  });
});

describe("rebalance wording", () => {
  const sides = { after: { names: 89 }, settings: {} } as unknown as Rebalance;
  it("says a names limit could not be met without the engine's names", () => {
    expect(relaxedText("max_names 49 not reached, 89 allowed today: leaving more names does not fit the other limits", sides)).toBe(
      "Most names held (49) could not be met: 89 held after trading.",
    );
    expect(relaxedText("max_names dropped", sides)).toBe("Most names held could not be met and was set aside: 89 held after trading.");
  });
  it("names the other limits in words", () => {
    expect(relaxedText("active_bound dropped", sides)).toBe("The active bound could not be met and was set aside.");
    expect(relaxedText("turnover_cap dropped", sides)).toBe("The turnover cap could not be met and was set aside.");
    expect(relaxedText("solver settings", sides)).toBe("The solver needed looser tolerances to finish.");
    expect(relaxedText("a limit was exceeded to cover negative cash", sides)).toBe("A limit was exceeded to cover negative cash.");
  });
  it("never lets a setting's raw name through", () => {
    for (const f of FIELDS) {
      expect(relaxedText(`${f.key} something new`, sides)).not.toContain("_");
      expect(reasonText(`solver failed: ${f.key} too tight`)).not.toContain("_");
    }
  });
  it("gives the reasons as sentences", () => {
    expect(reasonText("threshold rule beat the solver")).toBe("The threshold rule's trades scored better than the solver's.");
    expect(reasonText("nothing can be traded today")).toBe("Nothing can be traded today.");
  });

  const result = (over: Partial<Rebalance>): Rebalance => ({ status: "ok", reason: "", relaxed: [], trades: { n: 55 }, after: { names: 89 }, settings: {}, ...over }) as unknown as Rebalance;
  it("heads a proposal with what was proposed, not with a status word", () => {
    expect(verdict(result({})).head).toBe("55 trades proposed");
    expect(verdict(result({ trades: { n: 1 } as Rebalance["trades"] })).head).toBe("1 trade proposed");
    expect(verdict(result({ trades: { n: 0 } as Rebalance["trades"] })).head).toBe("No trades proposed");
    for (const status of ["ok", "relaxed", "fallback", "hold"] as const) {
      const v = verdict(result({ status, reason: "max_names dropped", relaxed: ["max_names dropped"] }));
      expect(v.head + v.body).not.toMatch(/^(Ok|Relaxed|Fallback|Hold):|_/);
    }
  });
  it("says a proposal comes on top of the run's own trades", () => {
    expect(verdict(result({})).body).toContain("on top of what the run itself traded that day");
    expect(verdict(result({ status: "relaxed", relaxed: ["turnover_cap dropped"] })).body).toContain("on top of what the run itself traded that day");
  });
});

describe("headline figures", () => {
  const base = {
    day: "2014-12-31",
    first_day: "2010-01-04",
    value: 1_200_000,
    cash: 5_000,
    relative: 0.012,
    unrealized_short: 10,
    unrealized_long: -10,
    lots_short: 1,
    lots_long: 2,
    realized_short: -400_000,
    realized_long: -50_000,
    convention: "netted",
    tax_saved: 5550,
    tax_saved_through: 2014,
    carry_left: 423_739,
  } as unknown as Summary;
  it("the sixth figure is the tax actually saved, with what is carried forward", () => {
    expect(taxSaved(base)).toEqual({ label: "Tax saved to date", value: "$5,550", note: "$423,739 loss carried forward" });
  });
  it("on a day inside a tax year it says which years it counts", () => {
    expect(taxSaved({ ...base, day: "2014-06-30", tax_saved_through: 2013 }).label).toBe("Tax saved through 2013");
  });
  it("before the first year end there is no figure", () => {
    expect(taxSaved({ ...base, tax_saved: null, tax_saved_through: null, carry_left: null })).toEqual({ label: "Tax saved to date", value: "–", note: "no tax year has ended yet" });
  });
  it("under another convention it says so", () => {
    expect(taxSaved({ ...base, convention: "unlimited", tax_saved: 158_997, carry_left: 0 }).note).toBe("unlimited-loss convention");
  });
  it("calls the comparison with the index one thing", () => {
    const labels = accountFigures(base).map((f) => f.label);
    expect(labels).toContain("Relative return");
    expect(labels).not.toContain("Against index");
    expect(labels).not.toContain("Tax value of losses");
    expect(accountFigures(base)[2]?.note).toBe("1 lot");
  });
});

describe("the run picker", () => {
  const run = { run_id: "bt-0e15aa", status: "done", strategy: "tax_aware", stocks: 100, first_day: "2010-01-04", last_day: "2014-12-31", seed: 7 } as unknown as RunRow;
  it("leads with what the run is and ends with its id", () => {
    expect(describe_(run)).toBe("tax aware · 100 stocks · 2010–2014 · seed 7 · bt-0e15aa");
  });
  it("says first when a run cannot be opened", () => {
    expect(describe_({ ...run, status: "failed" })).toMatch(/^did not finish · /);
  });
  it("drops the exception's class from an engine error", () => {
    expect(plainError("BacktestError: no prices for 2012-03-09")).toBe("no prices for 2012-03-09");
    expect(plainError("openharvest.backtest.BacktestError: boom")).toBe("boom");
    expect(plainError("The account ran out of cash: 3 days")).toBe("The account ran out of cash: 3 days");
    expect(plainError(null)).toBe("");
  });
});

describe("shared helpers", () => {
  it("pretty turns a risk-model name into a label", () => {
    expect(pretty("sector_3")).toBe("Sector 3");
    expect(pretty("market")).toBe("Market");
  });
  it("sum skips missing values", () => {
    expect(sum([1, null, 2.5, 4], [0, 1, 2])).toBe(3.5);
    expect(sum([1, 2], [])).toBe(0);
  });
});

describe("sector names", () => {
  const d = { sector: [0, -1, 5], sectors: ["sector_1"] };
  it("is blank where the risk model gives none, or the index is out of range", () => {
    expect(sectorName(d, 0)).toBe("Sector 1");
    expect(sectorName(d, 1)).toBe("");
    expect(sectorName(d, 2)).toBe("");
    expect(sectorName(d, 9)).toBe("");
  });
});

describe("which answer may stay on screen while another loads", () => {
  const held = { data: { run: "a" }, error: null, loading: false, stale: false };
  it("two runs are two subjects; a day or a setting is the same one", () => {
    expect(subject("/api/runs/bt-aa/summary?day=2012-01-03")).toBe(subject("/api/runs/bt-aa/summary"));
    expect(subject("/api/runs/bt-aa/summary")).not.toBe(subject("/api/runs/bt-bb/summary"));
    expect(subject("/api/runs/bt-aa/summary")).not.toBe(subject("/api/runs/bt-aa/lots"));
  });
  it("keeps the answer, marked stale, for another day of the same run", () => {
    expect(keep(held, "/api/runs/bt-aa/summary?day=2012-01-03", "/api/runs/bt-aa/summary")).toEqual({ ...held, loading: true, stale: true });
  });
  it("drops it at once for another run, before any request has started", () => {
    expect(keep(held, "/api/runs/bt-bb/summary", "/api/runs/bt-aa/summary")).toEqual({ data: null, error: null, loading: true, stale: false });
  });
  it("leaves the state alone when it is the answer to this question", () => {
    expect(keep(held, "/api/runs/bt-aa/summary", "/api/runs/bt-aa/summary")).toBe(held);
  });
  it("shows nothing when nothing is asked", () => {
    expect(keep(held, null, "/api/runs/bt-aa/summary")).toEqual({ data: null, error: null, loading: false, stale: false });
  });
});
