// Reference: every primitive, in every state, in both themes, on real
// engine output at real sizes. This is the page the visual regression test
// photographs and the page to check a change to a primitive against.

import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { DataTable } from "../components/DataTable";
import { Figures, Frame, sourceText } from "../components/Frame";
import { StatChart } from "../components/StatChart";
import { TimeSeries } from "../components/TimeSeries";
import { Check, Field, Pick, Search, Segmented } from "../components/controls";
import { ChartSkeleton, Empty, Failed, Notice, TableSkeleton } from "../components/states";
import { ApiFailure, useApi, type Drift, type Lots as LotsData, type Summary } from "../lib/api";
import * as fmt from "../lib/format";
import { CHART, GLOBAL, TABLE } from "../lib/keys";
import { useSeries } from "../lib/series";
import { useSession } from "../lib/session";
import { lotColumns } from "./Lots";
import { accountFigures, pretty } from "./shared";

const COLOURS = ["ground", "surface", "sunken", "rule", "rule-strong", "text", "text-2", "text-3", "accent", "accent-soft", "gain", "loss", "series-1", "series-2", "series-3", "series-4", "neutral-series", "focus"];
const TYPE: [string, string, string][] = [
  ["--t-11", "11", "Unit lines, source lines, key caps"],
  ["--t-12", "12", "Table cells, hints, labels"],
  ["--t-13", "13", "Body of the workbench"],
  ["--t-14", "14", "Chart titles, status lines"],
  ["--t-16", "16", "Screen titles, headline figures"],
  ["--t-20", "20", "Not used in the workbench"],
];
const SPACE = [4, 8, 12, 16, 24, 32, 48, 64];

const SAMPLES: [string, string, string][] = [
  ["money(985108.4)", fmt.money(985108.4), "Whole dollars"],
  ["money(-148441.5)", fmt.money(-148441.5), "True minus sign, before the currency"],
  ["moneySigned(33018)", fmt.moneySigned(33018), "Gains carry a plus"],
  ["moneySigned(-0.2)", fmt.moneySigned(-0.2), "Rounds to zero: no sign"],
  ["moneyCents(16.412)", fmt.moneyCents(16.412), "Prices and per-share figures only"],
  ["moneyShort(1197730)", fmt.moneyShort(1197730), "Axis ticks"],
  ["moneyShort(999.6)", fmt.moneyShort(999.6), "A unit starts where the one below would round up to it"],
  ["shares(42.4019)", fmt.shares(42.4019), "Three decimals"],
  ["pctSigned(0.0545)", fmt.pctSigned(0.0545), "A fraction as a percent"],
  ["pctBare(-0.106, 1, true)", fmt.pctBare(-0.106, 1, true), "Under a header that carries the unit"],
  ["bp(0.0028, 1)", fmt.bp(0.0028, 1), "Basis points"],
  ["isoDay(18194)", fmt.isoDay(18194), "Dates in tables"],
  ["dateText(18194)", fmt.dateText(18194), "Dates in running text"],
  ["days(241)", fmt.days(241), "A count of days in a table"],
  ["span(1826)", fmt.span(1826), "A span in running text"],
  ["elapsed(0.0834)", fmt.elapsed(0.0834), "Elapsed time"],
  ["elapsed(72)", fmt.elapsed(72), ""],
  ["plural(1, \"lot\")", fmt.plural(1, "lot"), "The noun agrees with the number shown"],
  ["money(null)", fmt.money(null), "Missing is a dash, never zero"],
  ["pct(Infinity)", fmt.pct(Infinity), "So is anything that is not a finite number"],
];

const SIZES = [
  { value: "1000", label: "1,000 rows" },
  { value: "10000", label: "10,000 rows" },
  { value: "all", label: "Every lot" },
];

function Both({ children }: { children: ReactNode }): ReactNode {
  return (
    <div className="pair">
      <div className="theme-light">{children}</div>
      <div className="theme-dark">{children}</div>
    </div>
  );
}

function Controls(): ReactNode {
  const [seg, setSeg] = useState("all");
  const [on, setOn] = useState(true);
  const [pick, setPick] = useState("sid");
  const [text, setText] = useState("1042");
  const [good, setGood] = useState("100");
  const [bad, setBad] = useState("1.5.");
  return (
    <div style={{ display: "grid", gap: 16 }}>
      <div className="row">
        <button type="button" className="btn">Retry</button>
        <button type="button" className="btn primary">Propose trades</button>
        <button type="button" className="btn" disabled>Reset</button>
        <button type="button" className="btn primary" disabled>Propose trades</button>
        <button type="button" className="btn link">Show the latest finished run</button>
      </div>
      <div className="row">
        <Segmented label="Term" value={seg} onChange={setSeg} options={[{ value: "all", label: "All" }, { value: "short", label: "Short" }, { value: "long", label: "Long" }]} />
        <Check label="Losses only" checked={on} onChange={setOn} />
        <Check label="Unavailable" checked={false} onChange={() => undefined} disabled />
        <Pick label="Group by" value={pick} onChange={setPick} options={[{ value: "", label: "None" }, { value: "sid", label: "Symbol" }, { value: "sector", label: "Sector" }]} />
      </div>
      <div className="row">
        <Search label="Filter (reference)" placeholder="Filter by symbol or sector" value={text} onChange={setText} />
        <span>Key caps: <kbd>/</kbd> <kbd>j</kbd> <kbd>k</kbd> <kbd>Enter</kbd></span>
      </div>
      <div className="row" style={{ alignItems: "start" }}>
        <div style={{ width: 220 }}><Field label="Risk aversion" value={good} onChange={setGood} hint="Higher holds closer to the index." /></div>
        <div style={{ width: 220 }}><Field label="Tax weight" value={bad} onChange={setBad} error={Number.isFinite(Number(bad)) && bad.trim() !== "" ? null : "not a number"} /></div>
        <div style={{ width: 220 }}><Field label="Most names held" value="" onChange={() => undefined} disabled /></div>
      </div>
    </div>
  );
}

function States(): ReactNode {
  const failure = new ApiFailure(409, "replay_mismatch", "Replaying the run to 2012-03-09 gave a value of $1,004,112 where the run recorded $1,004,318.", "The engine has changed since the run was written. Run it again, or check out the commit in its manifest.");
  return (
    <div className="states">
      <div className="box" style={{ height: 250 }}>
        <TableSkeleton rows={7} label="Loading (reference)" />
      </div>
      <Empty boxed title="No lot is at a loss on this day.">
        There is nothing to harvest: every open lot is worth at least its basis after trading cost. Choose another day to look for losses.
      </Empty>
      <Failed boxed what="The account could not be rebuilt for this day." error={failure} retry={() => undefined} />
      <div className="box">
        <Notice>
          <b>3 lots had no price on this day.</b> They are valued at their last earlier close and cannot be traded today.
        </Notice>
        <Notice warn>
          <b>Cash is negative: {fmt.money(-148441)}.</b> A withdrawal came due before sales could cover it.
        </Notice>
        <div style={{ padding: 16 }}>
          <ChartSkeleton height={60} />
        </div>
      </div>
    </div>
  );
}

export default function Reference(): ReactNode {
  const session = useSession();
  const runs = session.runs;
  const done = useMemo(() => (runs ?? []).filter((r) => r.status === "done"), [runs]);
  const biggest = useMemo(() => done.reduce<(typeof done)[0] | null>((a, r) => (!a || (r.open_lots ?? 0) > (a.open_lots ?? 0) ? r : a), null), [done]);
  const longest = useMemo(() => done.reduce<(typeof done)[0] | null>((a, r) => (!a || (r.days ?? 0) > (a.days ?? 0) ? r : a), null), [done]);
  const main = session.run?.status === "done" ? session.run : (done[0] ?? null);

  // The largest account is megabytes of lots: asked for when its table nears the screen, not on load.
  const tableBox = useRef<HTMLDivElement | null>(null);
  const [near, setNear] = useState(false);
  useEffect(() => {
    const el = tableBox.current;
    if (!el || near) return;
    const seen = new IntersectionObserver((e) => e.some((x) => x.isIntersecting) && setNear(true), { rootMargin: "300px" });
    seen.observe(el);
    return () => seen.disconnect();
  }, [near]);
  const lots = useApi<LotsData>(near && biggest ? `/api/runs/${biggest.run_id}/lots` : null);
  const summary = useApi<Summary>(main ? `/api/runs/${main.run_id}/summary` : null);
  const drift = useApi<Drift>(main ? `/api/runs/${main.run_id}/drift` : null);
  const series = useSeries(longest?.run_id ?? null, ["growth", "relative"], null);

  const [size, setSize] = useState("10000");
  const [group, setGroup] = useState("");
  const d = lots.data;
  const cols = useMemo(() => (d ? lotColumns(d, group as "" | "sid" | "sector" | "term") : []), [d, group]);
  const n = d ? (size === "all" ? d.n : Math.min(d.n, Number(size))) : 0;

  const f = series.frame;
  const ended = f?.columns.relative?.[f.t.length - 1] ?? 0;
  const lines = useMemo(() => {
    if (!f) return null;
    const growth = f.columns.growth ?? [];
    const relative = f.columns.relative ?? [];
    return {
      account: growth.map((g) => (g === null ? null : g - 1)),
      index: growth.map((g, i) => {
        const r = relative[i] ?? null;
        return g === null || r === null ? null : g / (1 + r) - 1;
      }),
      relative,
    };
  }, [f]);
  const factors = useMemo(() => {
    const x = drift.data;
    if (!x) return [];
    return x.factors.name.map((name, i) => ({ name: pretty(name), share: x.factors.share[i] ?? 0 })).sort((a, b) => b.share - a.share);
  }, [drift.data]);

  return (
    <Frame title="Reference" session={session} uses={["table", "chart"]} noDay>
      <div className="scroll">
        <div className="ref">
          {session.error ? <Failed boxed what="The reference page needs the API for its real data." error={session.error} retry={session.reload} /> : null}

          <section data-ref="tokens">
            <h2>Colour</h2>
            <p>Eighteen tokens, the same names in both themes. Gain and loss are never the only signal: a sign, a word or a position says the same thing.</p>
            <h3>tokens.css</h3>
            <Both>
              {COLOURS.map((c) => (
                <div className="sw" key={c}>
                  <i style={{ background: `var(--${c})` }} />
                  <span className="mono">--{c}</span>
                  <span className={c === "gain" ? "pos" : c === "loss" ? "neg" : undefined}>{c === "gain" ? "+$33,018" : c === "loss" ? "−$417,879" : ""}</span>
                </div>
              ))}
            </Both>
          </section>

          <section data-ref="type">
            <h2>Type and spacing</h2>
            <p>IBM Plex Sans for everything, IBM Plex Mono for identifiers and key caps. Numbers are tabular everywhere.</p>
            <h3>type scale</h3>
            {TYPE.map(([token, px, use]) => (
              <div className="specimen" key={token}>
                <span className="mono quiet" style={{ fontSize: "var(--t-12)" }}>{token} · {px} px</span>
                <span style={{ fontSize: `var(${token})` }}>Unrealized, short-term +$33,018 · 204 lots <span className="quiet" style={{ marginLeft: 12 }}>{use}</span></span>
              </div>
            ))}
            <h3>spacing scale</h3>
            <div className="spacing">
              {SPACE.map((s, k) => (
                <div key={s}>
                  <div style={{ width: s, height: s }} />
                  <span>--s-{k + 1} · {s}</span>
                </div>
              ))}
            </div>
          </section>

          <section data-ref="numbers">
            <h2>Numbers, dates and durations</h2>
            <p>One function per kind of figure, in lib/format.ts. The examples are the functions' own output.</p>
            <h3>format.ts</h3>
            <table className="plain" style={{ maxWidth: 760 }}>
              <thead>
                <tr>
                  <th className="l" scope="col">Call</th>
                  <th scope="col">Shown as</th>
                  <th className="l" scope="col">Rule</th>
                </tr>
              </thead>
              <tbody>
                {SAMPLES.map(([call, out, rule]) => (
                  <tr key={call}>
                    <td className="l mono">{call}</td>
                    <td>{out}</td>
                    <td className="l quiet">{rule}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>

          <section data-ref="controls">
            <h2>Controls</h2>
            <p>Native elements: default, pressed, checked, disabled, with a hint, with an error. An error sits on the label's line, so nothing moves when it appears. Tab through them to see the focus ring.</p>
            <h3>controls.tsx</h3>
            <Both>
              <Controls />
            </Both>
          </section>

          <section data-ref="states">
            <h2>States</h2>
            <p>Loading reserves the layout it will fill. Empty says why and what to do. An error says what failed and what to do, with a button that does it. Partial data says what is missing, above the data that is there.</p>
            <h3>loading · empty · error · partial</h3>
            <div data-demo>
              <Both>
                <States />
              </Both>
            </div>
          </section>

          <section>
            <h2>Figures strip</h2>
            <p>A screen's headline figures with a qualifier under each. Loading keeps the same cells.</p>
            <h3>loaded{main ? `: run ${main.run_id}` : ""}</h3>
            <div className="box">
              <Figures items={summary.data ? accountFigures(summary.data) : null} />
            </div>
            <h3>loading</h3>
            <div className="box" data-demo>
              <Figures items={null} />
            </div>
          </section>

          <section>
            <h2>Data table</h2>
            <p>
              Virtualized rows, sort (click a header or press s; Shift adds a second key), per-column filters (f), grouping, bars that diverge from a centre line, column resize (drag a header edge, or Alt
              with the arrow keys), full keyboard movement. The rows are the open lots of the run with the most lots.
            </p>
            <h3>
              {d ? `run ${d.run_id}: ${fmt.int(d.n)} lots, showing ${fmt.int(n)}` : near ? "loading" : "the largest account, read when this table is on screen"}
            </h3>
            <div className="row" style={{ marginBottom: 8 }}>
              <Segmented label="Rows" value={size} onChange={setSize} options={SIZES} />
              <Pick label="Group by" value={group} onChange={setGroup} options={[{ value: "", label: "None" }, { value: "sid", label: "Symbol" }, { value: "sector", label: "Sector" }, { value: "term", label: "Term" }]} />
            </div>
            <div className="box" style={{ height: 420 }} data-ref-table ref={tableBox}>
              {!near ? null : lots.error ? (
                <Failed what="The lots could not be read." error={lots.error} retry={lots.reload} />
              ) : !d ? (
                <TableSkeleton label="Loading lots (reference)" />
              ) : (
                <DataTable
                  label="Reference table: open lots"
                  n={n}
                  columns={cols}
                  version={d}
                  sort={[{ id: "gain", desc: false }]}
                  groupBy={group || null}
                  keepKey={size}
                  trim
                  empty={<Empty title="No lots match the filters.">Clear the column filters with f.</Empty>}
                />
              )}
            </div>
            <h3>no rows after filtering</h3>
            <div className="box" style={{ height: 190 }}>
              {d ? (
                <DataTable label="Reference table: no rows" n={Math.min(d.n, 50)} columns={cols} version={d} sort={[]} keep={() => false} keepKey="none" trim empty={<Empty title="No lots match the filters.">Clear the filter box, set the term back to All, or untick Losses only.</Empty>} />
              ) : near ? (
                <TableSkeleton rows={3} label="Loading (reference, empty table)" />
              ) : null}
            </div>
          </section>

          <section>
            <h2>Time series</h2>
            <p>
              uPlot under the chart style sheet: the title states the finding, the subtitle what is drawn and its unit, series are named at their right-hand end, the
              reference is grey, there is one value axis and a source line. Drag to zoom, Shift and drag to pan, double-click for the whole run. The run drawn is the
              longest in the folder.
            </p>
            <h3>{longest ? `run ${longest.run_id}: ${fmt.int(longest.days)} days` : "loading"}</h3>
            <div className="box" style={{ padding: 16 }} data-ref-chart>
              {series.error ? (
                <Failed boxed what="The daily series could not be read." error={series.error} retry={series.reload} />
              ) : !f || !lines ? (
                <ChartSkeleton height={260} />
              ) : (
                <TimeSeries
                  level={3}
                  title={`Over ${fmt.span((f.t[f.t.length - 1] ?? 0) - (f.t[0] ?? 0))} the account ended ${fmt.pct(Math.abs(ended))} ${ended >= 0 ? "ahead of" : "behind"} the index`}
                  sub="Cumulative time-weighted return before tax, percent"
                  source={sourceText(longest, "Daily closes.")}
                  t={f.t}
                  lines={[
                    { label: "Index", color: "--neutral-series", values: lines.index },
                    { label: "Account", color: "--series-1", values: lines.account },
                  ]}
                  format={(v) => fmt.pct(v, 0)}
                  height={260}
                  reset={longest?.run_id}
                  zero
                  onRange={series.setRange}
                />
              )}
            </div>
            <h3>the same chart on the other ground</h3>
            <div className="pair">
              {["theme-light", "theme-dark"].map((theme) => (
                <div className={theme} key={theme}>
                  {f && lines ? (
                    <TimeSeries
                  level={3}
                      title="Relative return against the index"
                      sub="Account growth over index growth, less one; percent"
                      source={sourceText(longest, "Daily closes.")}
                      t={f.t}
                      lines={[{ label: "Relative", color: "--series-1", values: lines.relative }]}
                      format={(v) => fmt.pctSigned(v, 1)}
                      height={150}
                      reset={longest?.run_id}
                      zero
                    />
                  ) : (
                    <ChartSkeleton height={150} />
                  )}
                </div>
              ))}
            </div>
          </section>

          <section>
            <h2>Statistical chart</h2>
            <p>Observable Plot under the same style sheet. Values are written at the bar ends, so no reader has to estimate against the axis.</p>
            <h3>{main ? `run ${main.run_id}` : "loading"}</h3>
            <Both>
              {factors.length ? (
                <StatChart
                  level={3}
                  title={`${factors[0]?.name} is the largest factor bet at ${fmt.pct(factors[0]?.share, 1)} of tracking variance`}
                  sub="Share of forecast tracking variance by factor, percent"
                  source={sourceText(main, "Risk model of the run's last day.")}
                  height={factors.length * 22 + 36}
                  data={factors}
                  describe={factors.map((x) => `${x.name} ${fmt.pct(x.share, 1)}`).join(", ")}
                  draw={(Plot) => ({
                    marginLeft: 76,
                    marginRight: 48,
                    x: { label: null, tickFormat: (v: number) => fmt.pct(v, 1), ticks: 4, nice: true },
                    y: { label: null, domain: factors.map((x) => x.name), tickSize: 0 },
                    marks: [
                      Plot.gridX({ stroke: "var(--rule)", strokeOpacity: 1, ticks: 4 }),
                      Plot.barX(factors, { x: "share", y: "name", fill: "var(--series-1)", insetTop: 3, insetBottom: 3 }),
                      Plot.ruleX([0], { stroke: "var(--rule-strong)" }),
                      Plot.text(factors, { x: "share", y: "name", text: (x: (typeof factors)[0]) => fmt.pct(x.share, 1), textAnchor: "start", dx: 5, fill: "var(--text)" }),
                    ],
                  })}
                />
              ) : (
                <ChartSkeleton height={factors.length * 22 + 36 || 234} readout={false} />
              )}
            </Both>
          </section>

          <section data-ref="keyboard">
            <h2>Keyboard</h2>
            <p>Every screen lists its keys under the table and in the dialog that ? opens. These are the shared ones.</p>
            <h3>keys.ts</h3>
            <table className="plain" style={{ maxWidth: 760 }}>
              <thead>
                <tr>
                  <th className="l" scope="col">Keys</th>
                  <th className="l" scope="col">Does</th>
                </tr>
              </thead>
              <tbody>
                {[...GLOBAL, ...TABLE, ...CHART].map((s) => (
                  <tr key={s.keys + s.does}>
                    <td className="l mono">{s.keys}</td>
                    <td className="l">{s.does}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        </div>
      </div>
    </Frame>
  );
}
