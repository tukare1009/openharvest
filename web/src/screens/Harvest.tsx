// Harvest: lots at a loss, ranked by what selling them is worth in tax, with
// what stands in the way of each.

import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { DataTable, type Col } from "../components/DataTable";
import { AccountFailed, Figures, Frame, blocked, type Figure } from "../components/Frame";
import { Pick, Search, Segmented, focusSearch } from "../components/controls";
import { Empty, Notice, TableSkeleton } from "../components/states";
import { useApi, type Harvest as HarvestData } from "../lib/api";
import { bp, dateText, dollars, int, isoDay, magnitudeAt, money, pct, pctBare, plural, shares } from "../lib/format";
import { useKeys, type Shortcut } from "../lib/keys";
import { useSession } from "../lib/session";
import { sectorName, sum } from "./shared";

type Show = "all" | "available" | "blocked";
type GroupBy = "" | "sid" | "sector" | "status";

const SHORTCUTS: Shortcut[] = [
  { keys: "Space  or  Enter", does: "Pick or unpick the lot; picked lots are totalled under the table" },
  { keys: "a", does: "Pick every available lot shown" },
  { keys: "x", does: "Clear the picks" },
  { keys: "g", does: "Group by symbol, then sector, then status, then nothing" },
  { keys: "b", does: "Show all lots, then available, then blocked" },
];

const REASONS: [number, (d: HarvestData, i: number) => string][] = [
  [8, () => "No price today"],
  [16, () => "Not tradable today"],
  [1, (d, i) => `Recent purchase, clear ${isoDay(d.clear[i])}`],
  [2, (d, i) => `Similar purchase, clear ${isoDay(d.clear[i])}`],
  [4, (d) => `Below ${money(d.min_trade)} minimum trade`],
];
const KINDS: [number, string][] = [
  [8, "No price"],
  [16, "Not tradable"],
  [1, "Recent purchase"],
  [2, "Similar security bought"],
  [4, "Below the minimum trade"],
];

export function harvestStatus(d: HarvestData, i: number): string {
  const b = d.blocks[i] ?? 0;
  if (b === 0) return "Available";
  // The first reason in full; a second one, which is rare, in lower case after it.
  return REASONS.filter(([bit]) => b & bit)
    .map(([, say], k) => (k === 0 ? say(d, i) : say(d, i).charAt(0).toLowerCase() + say(d, i).slice(1)))
    .join("; ");
}

function kind(d: HarvestData, i: number): string {
  const b = d.blocks[i] ?? 0;
  if (b === 0) return "Available";
  return "Blocked: " + (KINDS.find(([bit]) => b & bit)?.[1] ?? "other").toLowerCase();
}

function columns(d: HarvestData, groupBy: GroupBy): Col[] {
  const scale = Math.max(1, magnitudeAt(d.tax_value, 0.95));
  const sector = (i: number) => sectorName(d, i);
  return [
    { id: "sid", label: "Symbol", type: "text", width: 82, text: (i) => String(d.sid[i]), tone: () => "strong" },
    { id: "sector", label: "Sector", type: "text", width: 66, text: sector, tone: () => "soft" },
    { id: "lot", label: "Lot", type: "num", width: 58, num: (i) => d.lot_id[i], text: (i) => String(d.lot_id[i]) },
    { id: "acquired", label: "Acquired", type: "num", date: true, width: 86, num: (i) => d.acquired[i], text: (i) => isoDay(d.acquired[i]) },
    { id: "term", label: "Term", type: "text", width: 50, text: (i) => (d.long_term[i] ? "Long" : "Short") },
    {
      id: "to_long",
      label: "Long in",
      unit: "days",
      type: "num",
      width: 60,
      num: (i) => (d.long_term[i] ? null : d.days_to_long_term[i]),
      text: (i) => (d.long_term[i] ? "" : int(d.days_to_long_term[i])),
      hint: "<30",
    },
    {
      id: "shares",
      label: "Shares",
      type: "num",
      width: 84,
      num: (i) => d.shares[i],
      text: (i) => shares(d.shares[i]),
      total: groupBy === "sid" ? (rows) => shares(sum(d.shares, rows)) : undefined,
    },
    { id: "basis", label: "Basis", unit: "$", type: "num", width: 66, num: (i) => d.basis[i], text: (i) => dollars(d.basis[i]), total: (rows) => dollars(sum(d.basis, rows)) },
    { id: "value", label: "Value", unit: "$", type: "num", width: 66, num: (i) => d.value[i], text: (i) => dollars(d.value[i]), total: (rows) => dollars(sum(d.value, rows)) },
    { id: "loss", label: "Loss", unit: "after cost, $", type: "num", width: 78, num: (i) => d.loss[i], text: (i) => dollars(d.loss[i]), total: (rows) => dollars(sum(d.loss, rows)) },
    { id: "loss_pct", label: "Loss", unit: "% of basis", type: "num", scale: 0.01, width: 68, num: (i) => d.loss_pct[i], text: (i) => pctBare(d.loss_pct[i], 1), hint: ">5" },
    {
      id: "tax_value",
      label: "Tax value",
      unit: "$",
      type: "num",
      width: 88,
      num: (i) => d.tax_value[i],
      text: (i) => dollars(d.tax_value[i]),
      tone: () => "strong",
      total: (rows) => dollars(sum(d.tax_value, rows)),
    },
    {
      id: "bar",
      label: "Tax value",
      type: "num",
      align: "l",
      width: 44,
      text: () => "",
      barNote: `Tax value. Full width is ${money(scale)}, the 95th percentile; a broken bar is beyond it. Grey: the lot is blocked.`,
      bar: (i) => {
        const v = d.tax_value[i] ?? 0;
        return v < 0.5 ? null : { frac: v / scale, tone: d.blocks[i] ? "plain" : "neg", clipped: v > scale };
      },
    },
    { id: "status", label: "Status", type: "text", width: 200, text: (i) => harvestStatus(d, i), group: (i) => kind(d, i), tone: (i) => (d.blocks[i] ? "soft" : "") },
  ];
}

function figures(d: HarvestData): Figure[] {
  const t = d.totals;
  return [
    { label: "Loss available", value: money(t.loss_available), note: `${plural(t.available, "lot")} free to sell` },
    { label: "Tax value available", value: money(t.tax_value_available), note: "at the run's rates" },
    { label: "Loss blocked", value: money(t.loss_blocked), note: plural(t.blocked, "lot") },
    { label: "Tax value blocked", value: money(t.tax_value_blocked), note: t.blocked ? "not available today" : "nothing is blocked" },
    { label: "Next lot frees up", value: t.first_clear ? dateText(t.first_clear) : "none waiting", note: `wash window ${d.wash_window_days} days each side` },
  ];
}

export default function Harvest(): ReactNode {
  const session = useSession();
  const harvest = useApi<HarvestData>(session.at("harvest"));
  const grid = useRef<HTMLDivElement | null>(null);
  const [text, setText] = useState("");
  const [show, setShow] = useState<Show>("all");
  const [groupBy, setGroupBy] = useState<GroupBy>("");
  const [shown, setShown] = useState<Int32Array | null>(null);
  const [picked, setPicked] = useState<ReadonlySet<number>>(new Set());

  const d = harvest.data;
  const sid = session.params.get("sid");
  useEffect(() => {
    if (sid) setText(sid);
  }, [sid]);
  useEffect(() => setPicked(new Set()), [d]);

  const cols = useMemo(() => (d ? columns(d, groupBy) : []), [d, groupBy]);
  const needle = text.trim().toLowerCase();
  const keep = d
    ? (i: number) =>
        (show === "all" || (d.blocks[i] === 0) === (show === "available")) &&
        (needle === "" || String(d.sid[i]).includes(needle) || sectorName(d, i).toLowerCase().includes(needle))
    : null;

  const pick = useCallback((i: number) => {
    setPicked((was) => {
      const next = new Set(was);
      if (next.has(i)) next.delete(i);
      else next.add(i);
      return next;
    });
  }, []);
  const pickAvailable = () => {
    if (!d || !shown) return;
    const next = new Set<number>();
    for (const i of shown) if (d.blocks[i] === 0) next.add(i);
    setPicked(next);
  };
  useKeys(
    {
      "/": focusSearch,
      g: () => setGroupBy((g) => (g === "" ? "sid" : g === "sid" ? "sector" : g === "sector" ? "status" : "")),
      b: () => setShow((s) => (s === "all" ? "available" : s === "available" ? "blocked" : "all")),
      a: pickAvailable,
      x: () => setPicked(new Set()),
    },
    [d, shown],
  );

  const stop = blocked(session);
  const t = d?.totals;
  let body: ReactNode;
  if (stop) body = stop;
  else if (harvest.error) body = <AccountFailed what="The harvest list could not be worked out." error={harvest.error} session={session} retry={harvest.reload} />;
  else if (!d || !t) body = <TableSkeleton label="Loading harvest candidates" />;
  else if (d.n === 0)
    body = (
      <Empty title="No lot is at a loss on this day.">
        There is nothing to harvest: every open lot is worth at least its basis after trading cost. Losses appear when prices fall below
        what was paid; choose another day to look for them.
      </Empty>
    );
  else
    body = (
      <DataTable
        label={`Lots at a loss in run ${d.run_id} on ${d.day}`}
        n={d.n}
        columns={cols}
        version={d}
        sort={[{ id: "tax_value", desc: true }]}
        keep={keep}
        keepKey={`${show}|${needle}`}
        groupBy={groupBy || null}
        grid={grid}
        onShown={setShown}
        picked={picked}
        onPick={pick}
        onOpen={pick}
        main
        empty={
          <Empty title="No lots match the filters.">
            {show === "available" && t.available === 0 ? "No lot at a loss is free to sell today. " : ""}
            Clear the filter box or show all lots.
          </Empty>
        }
      />
    );

  const usable = !stop && d && t && d.n > 0;
  const picks = usable ? [...picked] : [];
  const pickedBlocked = usable ? picks.filter((i) => d.blocks[i] !== 0).length : 0;
  return (
    <Frame title="Harvest" session={session} shortcuts={SHORTCUTS} uses={["table"]} busy={harvest.loading} stale={harvest.stale}>
      {stop && session.ready ? null : <Figures items={d && !stop ? figures(d) : null} n={5} />}
      {usable && t.available === 0 ? (
        <Notice warn>
          <b>Nothing can be harvested today.</b> All {plural(t.lots, "lot")} at a loss {t.lots === 1 ? "is" : "are"} blocked
          {t.by_block.recent_purchase?.lots === t.lots ? `: the account bought each security within the last ${d.wash_window_days} days, so a sale would be a wash sale` : ""}.
          {t.first_clear ? ` The first frees up on ${dateText(t.first_clear)}.` : ""}
        </Notice>
      ) : null}
      <div className="wb-filters">
        <Search label="Filter harvest candidates" placeholder="Filter by symbol or sector" value={text} onChange={setText} onLeave={() => grid.current?.focus()} />
        <Segmented
          label="Availability"
          value={show}
          onChange={setShow}
          options={[
            { value: "all", label: "All" },
            { value: "available", label: "Available" },
            { value: "blocked", label: "Blocked" },
          ]}
        />
        <Pick
          label="Group by"
          value={groupBy}
          onChange={setGroupBy}
          options={[
            { value: "", label: "None" },
            { value: "sid", label: "Symbol" },
            { value: "sector", label: "Sector" },
            { value: "status", label: "Status" },
          ]}
        />
        <span className="count" role="status">
          {usable
            ? `${plural(t.lots, "lot")} at a loss · ${int(t.available)} available · showing ${int(shown?.length ?? d.n)} · taxed at ${pct(d.rates.short_term, 1)} short, ${pct(d.rates.long_term, 1)} long · cost ${bp(d.cost_rate, 0)}`
            : "\u00a0"}
        </span>
      </div>
      <div className="screen">{body}</div>
      <p className="hints">
        <span><kbd>/</kbd> filter</span>
        <span><kbd>j</kbd> <kbd>k</kbd> move</span>
        <span><kbd>Space</kbd> pick lot</span>
        <span><kbd>a</kbd> pick available</span>
        <span><kbd>x</kbd> clear picks</span>
        <span><kbd>g</kbd> group</span>
        <span><kbd>?</kbd> all shortcuts</span>
        {usable && picks.length ? (
          <span className="sel" role="status">
            {plural(picks.length, "lot")} picked · loss {money(sum(d.loss, picks))} · tax value {money(sum(d.tax_value, picks))}
            {pickedBlocked ? ` · ${int(pickedBlocked)} blocked` : ""}
          </span>
        ) : null}
      </p>
    </Frame>
  );
}
