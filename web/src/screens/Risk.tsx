// Risk: how far the account sits from the index and what the distance is
// made of, by factor, by sector and by name.

import { useCallback, useMemo, type ReactNode } from "react";
import { DataTable, type Col } from "../components/DataTable";
import { AccountFailed, Figures, Frame, blocked, sourceText, type Figure } from "../components/Frame";
import { StatChart } from "../components/StatChart";
import { TimeSeries } from "../components/TimeSeries";
import { ChartSkeleton, Empty, Failed } from "../components/states";
import { useApi, type Drift } from "../lib/api";
import { bp, dateText, int, magnitudeAt, num, numSigned, pct, pctBare } from "../lib/format";
import { extremes, useSeries } from "../lib/series";
import { useSession } from "../lib/session";
import { pretty } from "./shared";

const BAR = 22;

function figures(d: Drift): Figure[] {
  return [
    { label: "Tracking error, forecast", value: bp(d.tracking_error, 1), note: `a year; risk model of ${dateText(d.risk_as_of)}` },
    { label: "Active share", value: pct(d.active_share, 2), note: "half the sum of weight differences" },
    { label: "Cash", value: pct(d.cash_weight, 2), note: "of account value" },
    { label: "Names held", value: int(d.names_held), note: `of ${int(d.names_in_index)} in the index` },
  ];
}

function nameColumns(d: Drift): Col[] {
  const n = d.names;
  const scale = Math.max(1e-9, magnitudeAt(n.active, 0.95));
  const at = (v: number[], i: number): number => v[i] ?? 0;
  return [
    { id: "sid", label: "Symbol", type: "text", width: 76, text: (i) => String(n.sid[i]), tone: () => "strong" },
    { id: "sector", label: "Sector", type: "text", width: 92, text: (i) => (at(n.sector, i) < 0 ? "" : pretty(d.sector_names[at(n.sector, i)] ?? "")), tone: () => "soft" },
    { id: "weight", label: "Weight", unit: "%", type: "num", scale: 0.01, width: 80, num: (i) => n.weight[i], text: (i) => pctBare(n.weight[i], 2) },
    { id: "target", label: "Index", unit: "weight, %", type: "num", scale: 0.01, width: 80, num: (i) => n.target[i], text: (i) => pctBare(n.target[i], 2) },
    { id: "active", label: "Active", unit: "% points", type: "num", scale: 0.01, width: 84, num: (i) => n.active[i], text: (i) => pctBare(n.active[i], 2, true) },
    {
      id: "bar",
      label: "Active",
      type: "num",
      align: "l",
      width: 96,
      text: () => "",
      diverge: true,
      barNote: `Active weight: underweight left of the centre line, overweight right. Full width is ${num(scale * 100, 2)} points, the 95th percentile; a broken bar is beyond it.`,
      bar: (i) => {
        const a = at(n.active, i);
        return Math.abs(a) < 5e-5 ? null : { frac: a / scale, tone: "plain", clipped: Math.abs(a) > scale };
      },
    },
    { id: "share", label: "Share of variance", unit: "%", type: "num", scale: 0.01, width: 140, num: (i) => n.share[i], text: (i) => pctBare(n.share[i], 2, true), tone: () => "strong" },
    { id: "specific", label: "Of it specific", unit: "%", type: "num", scale: 0.01, width: 104, num: (i) => n.specific_share[i], text: (i) => pctBare(n.specific_share[i], 2) },
  ];
}

const SUB_TE = "Forecast at each decision day, before trading; basis points a year";

export default function Risk(): ReactNode {
  const session = useSession();
  const drift = useApi<Drift>(session.at("drift"));
  const usable = session.run?.status === "done";
  const series = useSeries(usable ? session.runId : null, ["forecast_te"], session.day);
  const d = drift.data;
  const cols = useMemo(() => (d ? nameColumns(d) : []), [d]);
  const noop = useCallback(() => undefined, []);
  const stop = blocked(session);
  const source = sourceText(session.run, `Risk model of ${d ? dateText(d.risk_as_of) : "the day"}.`);

  const factors = useMemo(() => {
    if (!d) return [];
    return d.factors.name
      .map((name, i) => ({ name: pretty(name), share: d.factors.share[i] ?? 0, active: d.factors.active[i] ?? 0 }))
      .concat([{ name: "Single names", share: d.specific_share, active: 0 }])
      .sort((a, b) => b.share - a.share);
  }, [d]);
  const sectors = useMemo(() => {
    if (!d) return [];
    return d.sectors.name.map((name, i) => ({ name: pretty(name), active: d.sectors.active[i] ?? 0 })).sort((a, b) => b.active - a.active);
  }, [d]);

  const f = series.frame;
  const te = f ? extremes(f.t, f.columns.forecast_te ?? []) : null;
  // The middle of the forecasts: the first decision, made from cash, is far from typical.
  const typical = f ? magnitudeAt(f.columns.forecast_te ?? [], 0.5) : 0;

  let body: ReactNode;
  if (stop) body = stop;
  else if (drift.error) body = <AccountFailed what="The drift could not be worked out." error={drift.error} session={session} retry={drift.reload} />;
  else if (!d)
    body = (
      <div className="scroll">
        <div className="pad stack">
          <div className="cols-2">
            <ChartSkeleton height={10 * BAR + 36} readout={false} />
            <ChartSkeleton height={10 * BAR + 36} readout={false} />
          </div>
          <ChartSkeleton height={170} sub={SUB_TE} />
        </div>
      </div>
    );
  else {
    const top = factors[0] ?? { name: "", share: 0, active: 0 };
    const over = sectors[0] ?? { name: "", active: 0 };
    const under = sectors[sectors.length - 1] ?? over;
    const flat = d.tracking_variance < 1e-14;
    body = (
      <div className="scroll">
        <div className="pad stack">
          {flat ? (
            <Empty boxed title="The account matches the index on this day.">
              Forecast tracking error is zero, so there is no drift to explain. It appears once the account has traded away from index weights.
            </Empty>
          ) : (
            <div className="cols-2">
              <StatChart
                title={`${top.name} ${top.name === "Single names" ? "account" : "accounts"} for ${pct(top.share, 0)} of forecast tracking variance`}
                sub="Share of tracking variance by source, percent; the bars sum to 100"
                source={source}
                height={factors.length * BAR + 36}
                data={factors}
                describe={factors.map((x) => `${x.name} ${pct(x.share, 1)}`).join(", ")}
                draw={(Plot) => ({
                  marginLeft: 92,
                  marginRight: 56,
                  x: { label: null, tickFormat: (v: number) => pct(v, 0), grid: true, ticks: 5, nice: true },
                  y: { label: null, domain: factors.map((x) => x.name), tickSize: 0 },
                  marks: [
                    Plot.gridX({ stroke: "var(--rule)", strokeOpacity: 1, ticks: 5 }),
                    Plot.barX(factors, { x: "share", y: "name", fill: (x: (typeof factors)[0]) => (x.name === "Single names" ? "var(--neutral-series)" : "var(--series-1)"), insetTop: 3, insetBottom: 3 }),
                    Plot.ruleX([0], { stroke: "var(--rule-strong)" }),
                    Plot.text(factors, { x: (x: (typeof factors)[0]) => Math.max(x.share, 0), y: "name", text: (x: (typeof factors)[0]) => pct(x.share, 1), textAnchor: "start", dx: 5, fill: "var(--text)" }),
                  ],
                })}
              />
              <StatChart
                title={
                  Math.max(over.active, -under.active) < 5e-5
                    ? "Every sector is within half a basis point of its index weight"
                    : `Largest sector bets: ${over.name} ${numSigned(over.active * 100, 2)} points, ${under.name} ${numSigned(under.active * 100, 2)}`
                }
                sub="Account weight less index weight by sector, percentage points"
                height={factors.length * BAR + 36}
                data={sectors}
                describe={sectors.map((x) => `${x.name} ${numSigned(x.active * 100, 2)}`).join(", ")}
                draw={(Plot) => ({
                  marginLeft: 92,
                  marginRight: 48,
                  x: { label: null, tickFormat: (v: number) => numSigned(v * 100, 1), ticks: 5, nice: true, insetLeft: 44, insetRight: 44 },
                  y: { label: null, domain: sectors.map((x) => x.name), tickSize: 0 },
                  marks: [
                    Plot.gridX({ stroke: "var(--rule)", strokeOpacity: 1, ticks: 5 }),
                    Plot.barX(sectors, { x: "active", y: "name", fill: "var(--series-1)", insetTop: 3, insetBottom: 3 }),
                    Plot.ruleX([0], { stroke: "var(--rule-strong)" }),
                    Plot.text(sectors.filter((x) => x.active >= 0), { x: "active", y: "name", text: (x: (typeof sectors)[0]) => numSigned(x.active * 100, 2), textAnchor: "start", dx: 5, fill: "var(--text)" }),
                    Plot.text(sectors.filter((x) => x.active < 0), { x: "active", y: "name", text: (x: (typeof sectors)[0]) => numSigned(x.active * 100, 2), textAnchor: "end", dx: -5, fill: "var(--text)" }),
                  ],
                })}
              />
            </div>
          )}
          {series.error ? (
            <Failed boxed what="The tracking-error history could not be read." error={series.error} retry={series.reload} />
          ) : !f ? (
            <ChartSkeleton height={170} sub={SUB_TE} />
          ) : !te ? (
            <Empty boxed title="No decision has been made yet.">
              Forecast tracking error is recorded at each decision. Choose a later day.
            </Empty>
          ) : (
            <TimeSeries
              title={`Forecast tracking error was ${num(te.last * 1e4, 0)} bp a year at the latest decision, on ${dateText(te.lastDay)}; half the decisions were at ${num(typical * 1e4, 0)} or less`}
              sub={SUB_TE}
              t={f.t}
              lines={[{ label: "Forecast", color: "--series-1", values: f.columns.forecast_te ?? [], step: true }]}
              format={(v) => num(v * 1e4, 0)}
              height={170}
              reset={session.runId}
              onRange={series.setRange}
            />
          )}
          <section className="sect">
            <h2>By name: {int(d.names.n)} securities held or in the index</h2>
            <div className="box" style={{ display: "flex", flexDirection: "column", borderTop: "1px solid var(--rule)" }}>
              <DataTable
                label="Drift by name"
                n={d.names.n}
                columns={cols}
                version={d}
                sort={[{ id: "share", desc: true }]}
                height={Math.min(520, d.names.n * 25 + 47)}
                onOpen={noop}
                main
                empty={<Empty title="No names match the filters.">Clear the column filters with f.</Empty>}
              />
            </div>
            <p className="fine">
              Active is account weight less index weight. A name's share of variance can be negative: it offsets other bets. Shares sum to 100% across names.
            </p>
          </section>
        </div>
      </div>
    );
  }

  return (
    <Frame title="Risk" session={session} uses={["table", "chart"]} busy={drift.loading || series.loading} stale={drift.stale || series.stale}>
      {(stop && session.ready) || drift.error ? null : <Figures items={d && !stop ? figures(d) : null} n={4} />}
      {body}
    </Frame>
  );
}
