// Lots: every open tax lot of the account on one day. The default order puts
// the largest loss first, because that is the question the screen answers.

import { useCallback, useMemo, useRef, useState, type ReactNode } from "react";
import { DataTable, type Col } from "../components/DataTable";
import { AccountFailed, Figures, Frame, blocked } from "../components/Frame";
import { Check, Pick, Search, Segmented, focusSearch } from "../components/controls";
import { Empty, TableSkeleton } from "../components/states";
import { useApi, type Lots as LotsData, type Summary } from "../lib/api";
import { days, dollars, dollarsSigned, int, isoDay, magnitudeAt, money, moneyCents, moneySigned, pctBare, pctSigned, plural, price, shares, tone } from "../lib/format";
import { useKeys, type Shortcut } from "../lib/keys";
import { link, useSession } from "../lib/session";
import { Cautions, accountFigures, sectorName, sum } from "./shared";

type Term = "all" | "short" | "long";
type GroupBy = "" | "sid" | "sector" | "term";

const SHORTCUTS: Shortcut[] = [
  { keys: "Enter", does: "Open the lot beside the table; Esc closes it" },
  { keys: "g", does: "Group by symbol, then sector, then term, then nothing" },
  { keys: "l", does: "Show losses only" },
  { keys: "h", does: "Show the lot's security in Harvest" },
];

export function lotStatus(d: LotsData, i: number): string {
  if (d.price[i] === null) return "No price";
  const notes: string[] = [];
  if (d.stale[i]) notes.push("Valued at an earlier close");
  // Only a lot at a loss can wash: the API marks no other.
  if (d.wash_if_sold[i]) notes.push(`Loss would wash until ${isoDay(d.wash_clear[i])}`);
  if (d.is_replacement[i]) notes.push("Replacement lot");
  return notes.join("; ");
}

export function lotColumns(d: LotsData, groupBy: GroupBy): Col[] {
  // Bars are scaled to the 95th percentile of the gains and losses, so the
  // few largest lots do not flatten the rest; those are drawn full and broken.
  const scale = Math.max(1, magnitudeAt(d.gain, 0.95));
  const sector = (i: number) => sectorName(d, i);
  const term = (i: number) => (d.long_term[i] ? "Long" : "Short");
  return [
    { id: "sid", label: "Symbol", type: "text", width: 60, text: (i) => String(d.sid[i]), tone: () => "strong" },
    { id: "sector", label: "Sector", type: "text", width: 66, text: sector, tone: () => "soft" },
    { id: "lot", label: "Lot", type: "num", width: 60, num: (i) => d.lot_id[i], text: (i) => String(d.lot_id[i]) },
    { id: "acquired", label: "Acquired", type: "num", date: true, width: 86, num: (i) => d.acquired[i], text: (i) => isoDay(d.acquired[i]) },
    { id: "age", label: "Held", unit: "days", type: "num", width: 50, num: (i) => d.age_days[i], text: (i) => int(d.age_days[i]) },
    { id: "term", label: "Term", type: "text", width: 48, text: term },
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
    { id: "cost", label: "Cost", unit: "$ a share", type: "num", width: 66, num: (i) => d.cost[i], text: (i) => price(d.cost[i]) },
    { id: "price", label: "Price", unit: "$", type: "num", width: 56, num: (i) => d.price[i], text: (i) => price(d.price[i]) },
    { id: "value", label: "Value", unit: "$", type: "num", width: 66, num: (i) => d.value[i], text: (i) => dollars(d.value[i]), total: (rows) => dollars(sum(d.value, rows)) },
    {
      id: "gain",
      label: "Unrealized",
      unit: "$",
      type: "num",
      width: 92,
      num: (i) => d.gain[i],
      text: (i) => dollarsSigned(d.gain[i]),
      tone: (i) => tone(d.gain[i]),
      total: (rows) => dollarsSigned(sum(d.gain, rows)),
    },
    {
      id: "gain_pct",
      label: "Of basis",
      unit: "%",
      type: "num",
      scale: 0.01,
      width: 66,
      num: (i) => d.gain_pct[i],
      text: (i) => pctBare(d.gain_pct[i], 1, true),
      tone: (i) => tone(d.gain_pct[i], 3),
      hint: "<-5",
    },
    {
      id: "bar",
      label: "Unrealized",
      type: "num",
      align: "l",
      width: 46,
      text: () => "",
      diverge: true,
      barNote: `Unrealized gain or loss: losses left of the centre line, gains right. Full width is ${money(scale)}, the 95th percentile; a broken bar is beyond it.`,
      bar: (i) => {
        const g = d.gain[i];
        if (g === null || g === undefined || Math.abs(g) < 0.5) return null;
        return { frac: g / scale, tone: g < 0 ? "neg" : "pos", clipped: Math.abs(g) > scale };
      },
    },
    { id: "status", label: "Status", type: "text", width: 190, text: (i) => lotStatus(d, i), tone: () => "soft" },
  ];
}

export default function Lots(): ReactNode {
  const session = useSession();
  const lots = useApi<LotsData>(session.at("lots"));
  const summary = useApi<Summary>(session.at("summary"));
  const grid = useRef<HTMLDivElement | null>(null);

  const [text, setText] = useState("");
  const [term, setTerm] = useState<Term>("all");
  const [losses, setLosses] = useState(false);
  const [groupBy, setGroupBy] = useState<GroupBy>("");
  const [shown, setShown] = useState<Int32Array | null>(null);
  const [active, setActive] = useState<number | null>(null);
  const [open, setOpen] = useState(false);

  const d = lots.data;
  const cols = useMemo(() => (d ? lotColumns(d, groupBy) : []), [d, groupBy]);
  const needle = text.trim().toLowerCase();
  const keep = d
    ? (i: number) =>
        (term === "all" || d.long_term[i] === (term === "long")) &&
        (!losses || (d.gain[i] ?? 0) < -0.005) &&
        (needle === "" || String(d.sid[i]).includes(needle) || sectorName(d, i).toLowerCase().includes(needle))
    : null;

  const cycle = () => setGroupBy((g) => (g === "" ? "sid" : g === "sid" ? "sector" : g === "sector" ? "term" : ""));
  const toHarvest = useCallback(
    (i: number) => {
      if (d) location.href = link("harvest", session, { sid: String(d.sid[i]) });
    },
    [d, session],
  );
  useKeys(
    {
      "/": focusSearch,
      g: cycle,
      l: () => setLosses((v) => !v),
      Escape: () => setOpen(false),
    },
    [],
  );
  const onOpen = useCallback(() => setOpen(true), []);
  const actions = useMemo(() => ({ h: toHarvest }), [toHarvest]);

  const stop = blocked(session);
  let body: ReactNode;
  if (stop) body = stop;
  else if (lots.error) body = <AccountFailed what="The lots could not be read." error={lots.error} session={session} retry={lots.reload} />;
  else if (!d) body = <TableSkeleton label="Loading lots" />;
  else if (d.n === 0)
    body = (
      <Empty title="The account holds no lots on this day.">
        It is all cash. Lots appear after the first purchase; choose a later day, or the run's last day.
      </Empty>
    );
  else
    body = (
      <DataTable
        label={`Open lots of run ${d.run_id} on ${d.day}`}
        n={d.n}
        columns={cols}
        version={d}
        sort={[{ id: "gain", desc: false }]}
        keep={keep}
        keepKey={`${term}|${losses}|${needle}`}
        groupBy={groupBy || null}
        grid={grid}
        onShown={setShown}
        onActive={setActive}
        onOpen={onOpen}
        actions={actions}
        main
        trim={open}
        empty={
          <Empty title="No lots match the filters.">
            {losses && d.totals.at_loss === 0 ? "No lot is at a loss on this day. " : ""}
            Clear the filter box, set the term back to All, or untick Losses only.
          </Empty>
        }
      />
    );

  const usable = !stop && d && d.n > 0;
  return (
    <Frame title="Lots" session={session} shortcuts={SHORTCUTS} uses={["table"]} busy={lots.loading || summary.loading} stale={lots.stale || summary.stale}>
      {stop && session.ready ? null : <Figures items={summary.data ? accountFigures(summary.data) : null} />}
      {stop ? null : <Cautions summary={summary.data} />}
      <div className="wb-filters">
        <Search label="Filter lots" placeholder="Filter by symbol or sector" value={text} onChange={setText} onLeave={() => grid.current?.focus()} />
        <Segmented
          label="Term"
          value={term}
          onChange={setTerm}
          options={[
            { value: "all", label: "All" },
            { value: "short", label: "Short" },
            { value: "long", label: "Long" },
          ]}
        />
        <Check label="Losses only" checked={losses} onChange={setLosses} />
        <Pick
          label="Group by"
          value={groupBy}
          onChange={setGroupBy}
          options={[
            { value: "", label: "None" },
            { value: "sid", label: "Symbol" },
            { value: "sector", label: "Sector" },
            { value: "term", label: "Term" },
          ]}
        />
        <span className="count" role="status">
          {usable ? `${plural(d.n, "lot")} · ${int(d.totals.at_loss)} at a loss · showing ${int(shown?.length ?? d.n)}` : "\u00a0"}
        </span>
      </div>
      <div className={open && usable && active !== null ? "split" : "screen"}>
        <div className="screen">{body}</div>
        {open && usable && active !== null ? <LotPanel d={d} i={active} onClose={() => setOpen(false)} harvest={link("harvest", session, { sid: String(d.sid[active]) })} /> : null}
      </div>
      <p className="hints">
        <span><kbd>/</kbd> filter</span>
        <span><kbd>j</kbd> <kbd>k</kbd> move</span>
        <span><kbd>Enter</kbd> open lot</span>
        <span><kbd>s</kbd> sort column</span>
        <span><kbd>f</kbd> column filters</span>
        <span><kbd>g</kbd> group</span>
        <span><kbd>h</kbd> show in Harvest</span>
        <span><kbd>?</kbd> all shortcuts</span>
      </p>
    </Frame>
  );
}

function LotPanel({ d, i, onClose, harvest }: { d: LotsData; i: number; onClose: () => void; harvest: string }): ReactNode {
  const same: number[] = [];
  for (let k = 0; k < d.n; k++) if (d.sid[k] === d.sid[i]) same.push(k);
  const gain = d.gain[i];
  return (
    <aside className="inspect" aria-label="Lot detail">
      <h2>
        <span>
          Lot {d.lot_id[i]} · {d.sid[i]}
        </span>
        <button type="button" className="btn" onClick={onClose}>
          Close
        </button>
      </h2>
      <dl className="facts">
        <dt>Sector</dt>
        <dd>{sectorName(d, i) || "none in the risk model"}</dd>
        <dt>Acquired</dt>
        <dd>{isoDay(d.acquired[i])}</dd>
        <dt>Holding period from</dt>
        <dd>{isoDay(d.holding_start[i])}</dd>
        <dt>Held</dt>
        <dd>{days(d.age_days[i])}</dd>
        <dt>Term</dt>
        <dd>{d.long_term[i] ? "Long" : `Short, long in ${days(d.days_to_long_term[i])}`}</dd>
        <dt>Shares</dt>
        <dd>{shares(d.shares[i])}</dd>
        <dt>Adjusted basis</dt>
        <dd>{money(d.basis[i])}</dd>
        <dt>Cost per share</dt>
        <dd>{moneyCents(d.cost[i])}</dd>
        <dt>Price</dt>
        <dd>{d.price[i] === null ? "none" : moneyCents(d.price[i]) + (d.stale[i] ? " (earlier close)" : "")}</dd>
        <dt>Value</dt>
        <dd>{money(d.value[i])}</dd>
        <dt>Unrealized</dt>
        <dd className={tone(gain)}>
          {moneySigned(gain)} ({pctSigned(d.gain_pct[i], 1)})
        </dd>
      </dl>
      <h3>Wash sale position</h3>
      <dl className="facts">
        <dt>Disallowed loss in basis</dt>
        <dd>{money(d.wash_adj[i])}</dd>
        <dt>Replacement lot</dt>
        <dd>{d.is_replacement[i] ? "Yes" : "No"}</dd>
        <dt>Loss sale today</dt>
        <dd>{(gain ?? 0) >= 0 ? "No loss to disallow" : d.wash_if_sold[i] ? <>Loss would wash until <span className="nb">{isoDay(d.wash_clear[i])}</span></> : "Loss would be allowed"}</dd>
        <dt>Buying this security</dt>
        <dd>{(d.buy_blocked_until[i] ?? -1) < 0 ? "Free" : <>Wash sale through <span className="nb">{isoDay(d.buy_blocked_until[i])}</span></>}</dd>
      </dl>
      <h3>All lots of {d.sid[i]}</h3>
      <dl className="facts">
        <dt>Lots</dt>
        <dd>{int(same.length)}</dd>
        <dt>Shares</dt>
        <dd>{shares(sum(d.shares, same))}</dd>
        <dt>Value</dt>
        <dd>{money(sum(d.value, same))}</dd>
        <dt>Unrealized</dt>
        <dd className={tone(sum(d.gain, same))}>{moneySigned(sum(d.gain, same))}</dd>
      </dl>
      <div className="actions">
        <a className="btn" style={{ display: "inline-flex", alignItems: "center", textDecoration: "none" }} href={harvest}>
          Show in Harvest
        </a>
      </div>
    </aside>
  );
}
