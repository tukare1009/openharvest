// Rebalance: what the optimizer would trade on this day at these settings,
// with the account before and after side by side. Nothing is booked.

import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent, type ReactNode } from "react";
import { DataTable, type Col } from "../components/DataTable";
import { AccountFailed, Frame, blocked } from "../components/Frame";
import { Field, Segmented } from "../components/controls";
import { Empty, Skeleton, TableSkeleton } from "../components/states";
import { query, useApi, type Rebalance as RebalanceData } from "../lib/api";
import { bp, dollars, dollarsSigned, elapsed, int, money, num, numSigned, pct, pctBare, plural, price, shares, tone } from "../lib/format";
import { useKeys, type Shortcut } from "../lib/keys";
import { useSession } from "../lib/session";
import { pretty } from "./shared";

const SHORTCUTS: Shortcut[] = [
  { keys: "e", does: "Show or hide the settings; showing them puts the cursor in the first field" },
  { keys: "Enter", does: "In a field: propose trades at the settings shown" },
  { keys: "v", does: "Switch between trades and lots sold" },
];

type Key = "risk_aversion" | "tax_weight" | "cash_buffer" | "turnover_cap" | "active_bound" | "max_names" | "max_iterations";
type Draft = Record<Key, string>;

export interface Spec {
  key: Key;
  label: string;
  /** How the setting is named in a sentence. */
  name: string;
  hint?: string;
  /** Shown value = stored value × scale. */
  scale: number;
  whole?: boolean;
  /** A limit the run may not have, and that a proposal may take away. */
  optional?: boolean;
  min: number;
  /** Zero itself is not allowed. */
  positive?: boolean;
}

export const FIELDS: Spec[] = [
  { key: "risk_aversion", label: "Risk aversion", name: "risk aversion", hint: "Higher holds closer to the index.", scale: 1, min: 0, positive: true },
  { key: "tax_weight", label: "Tax weight", name: "tax weight", hint: "0 ignores tax; 1 counts a dollar of tax as a dollar.", scale: 1, min: 0 },
  { key: "cash_buffer", label: "Cash buffer, %", name: "cash buffer", scale: 100, min: 0 },
  { key: "turnover_cap", label: "Turnover cap, %", name: "turnover cap", scale: 100, optional: true, min: 0, positive: true },
  { key: "active_bound", label: "Active bound, % pts", name: "active bound", scale: 100, optional: true, min: 0, positive: true },
  { key: "max_names", label: "Most names held", name: "most names held", scale: 1, whole: true, optional: true, min: 1 },
  { key: "max_iterations", label: "Solver iterations", name: "solver iterations", scale: 1, whole: true, min: 1 },
];

const EMPTY: Draft = { risk_aversion: "", tax_weight: "", cash_buffer: "", turnover_cap: "", active_bound: "", max_names: "", max_iterations: "" };
const NONE = "none";

function show(value: number | null | undefined, spec: Spec): string {
  if (value === null || value === undefined) return spec.optional ? NONE : "";
  return String(Number((value * spec.scale).toPrecision(10)));
}

export interface Parsed {
  /** The stored value; null when the field is blank, says "none" or cannot be used. */
  value: number | null;
  /** The field says "none": the limit is taken away. */
  none: boolean;
  /** Why the field cannot be used. Short: it sits beside the label. */
  error: string | null;
}

/** What a field holds. Blank is the run's own setting; "none" on a limit takes the limit away. */
export function parseField(text: string, spec: Spec): Parsed {
  const t = text.trim().replace(/,/g, "");
  if (t === "") return { value: null, none: false, error: null };
  if (spec.optional && t.toLowerCase() === NONE) return { value: null, none: true, error: null };
  const x = Number(t);
  if (!Number.isFinite(x)) return { value: null, none: false, error: spec.optional ? "number or none" : "not a number" };
  if (spec.whole && !Number.isInteger(x)) return { value: null, none: false, error: "whole number" };
  if (x < spec.min || (spec.positive && x === 0)) return { value: null, none: false, error: spec.positive ? "above 0" : `${spec.min} or more` };
  return { value: x / spec.scale, none: false, error: null };
}

/** What a proposal was asked for: settings that differ from the run's, and limits taken away. */
interface Asked {
  values: Partial<Record<Key, number>>;
  without: Key[];
}
const RUN_OWN: Asked = { values: {}, without: [] };

function sentence(text: string): string {
  const t = text.trim();
  if (!t) return "";
  return t.charAt(0).toUpperCase() + t.slice(1) + (/[.!?]$/.test(t) ? "" : ".");
}

/** The engine's settings by the names the form gives them. */
function named(text: string): string {
  let out = text;
  for (const f of FIELDS) out = out.replaceAll(f.key, f.name);
  return out.replace(/_/g, " ");
}

/** One thing the optimizer loosened, as a sentence without the engine's own names. */
export function relaxedText(entry: string, r: Pick<RebalanceData, "after" | "settings">): string {
  const cap = /^max_names (\d+) not reached/.exec(entry);
  if (cap) return `Most names held (${cap[1]}) could not be met: ${int(r.after.names)} held after trading.`;
  if (entry === "max_names dropped") return `Most names held could not be met and was set aside: ${int(r.after.names)} held after trading.`;
  if (entry === "active_bound dropped") return "The active bound could not be met and was set aside.";
  if (entry === "turnover_cap dropped") return "The turnover cap could not be met and was set aside.";
  if (entry === "solver settings") return "The solver needed looser tolerances to finish.";
  return sentence(named(entry));
}

/** Why the status is what it is, in words. The engine joins several reasons with semicolons. */
export function reasonText(reason: string): string {
  return reason
    .split(/;\s*/)
    .filter(Boolean)
    .map((part) => {
      if (part === "threshold rule beat the solver") return "The threshold rule's trades scored better than the solver's.";
      if (part === "infeasible with no soft constraint left") return "The limits cannot all be met, even with the optional ones set aside.";
      if (part === "solver failed: MaxIterations") return "The solver ran out of iterations before it finished.";
      const failed = /^solver failed: (.*)$/.exec(part);
      if (failed) return `The solver did not finish (${named(failed[1] ?? "")}).`;
      return sentence(named(part));
    })
    .join(" ");
}

const ON_TOP = "They come on top of what the run itself traded that day.";

export function verdict(r: RebalanceData): { head: string; body: string } {
  const n = r.trades.n;
  if (r.status === "ok") {
    return n
      ? { head: `${plural(n, "trade")} proposed`, body: `Every limit held. ${ON_TOP}` }
      : {
          head: "No trades proposed",
          body: "At these settings the account is already where the optimizer would put it: any trade would cost more in tax and fees than the tracking error it removes. Raise risk aversion or lower the tax weight to see trades.",
        };
  }
  if (r.status === "relaxed") {
    const what = r.relaxed.map((e) => relaxedText(e, r)).join(" ") || reasonText(r.reason);
    return { head: `${plural(n, "trade")} proposed, with a limit loosened`, body: `${what} ${ON_TOP}` };
  }
  if (r.status === "fallback") {
    return {
      head: `${plural(n, "trade")} proposed by the threshold rule, not the optimizer`,
      body: `${reasonText(r.reason)} Raising the solver iterations may let the optimizer finish. ${ON_TOP}`,
    };
  }
  return { head: "No trades: the optimizer is holding", body: `${reasonText(r.reason)} The account is left as it is.` };
}

function tradeColumns(r: RebalanceData): Col[] {
  const t = r.trades;
  const at = (v: number[], i: number): number => v[i] ?? 0;
  const sector = (i: number) => (at(t.sector, i) < 0 ? "" : pretty(r.sectors[at(t.sector, i)] ?? ""));
  const net = (i: number) => at(t.bought, i) - at(t.sold, i);
  const realized = (i: number) => at(t.gain_short, i) + at(t.gain_long, i);
  const sold = (i: number) => at(t.sold, i) > 0;
  return [
    { id: "sid", label: "Symbol", type: "text", width: 62, text: (i) => String(t.sid[i]), tone: () => "strong" },
    { id: "shares", label: "Shares", unit: "bought, or sold (−)", type: "num", width: 110, num: net, text: (i) => numSigned(net(i), 3) },
    { id: "price", label: "Price", unit: "$", type: "num", width: 64, num: (i) => at(t.price, i), text: (i) => price(t.price[i]) },
    { id: "value", label: "Value", unit: "$", type: "num", width: 76, num: (i) => at(t.value, i), text: (i) => dollarsSigned(t.value[i]) },
    { id: "realized", label: "Realized gain", unit: "$", type: "num", width: 96, num: (i) => (sold(i) ? realized(i) : null), text: (i) => (sold(i) ? dollarsSigned(realized(i)) : ""), tone: (i) => tone(realized(i)) },
    { id: "tax", label: "Tax", unit: "$", type: "num", width: 62, num: (i) => (sold(i) ? at(t.tax, i) : null), text: (i) => (sold(i) ? dollars(t.tax[i]) : "") },
    { id: "before", label: "Weight", unit: "before, %", type: "num", scale: 0.01, width: 70, num: (i) => at(t.weight_before, i), text: (i) => pctBare(t.weight_before[i], 2) },
    { id: "after", label: "Weight", unit: "after, %", type: "num", scale: 0.01, width: 64, num: (i) => at(t.weight_after, i), text: (i) => pctBare(t.weight_after[i], 2) },
    { id: "target", label: "Weight", unit: "index, %", type: "num", scale: 0.01, width: 64, num: (i) => at(t.target, i), text: (i) => pctBare(t.target[i], 2) },
    { id: "te", label: "TE effect", unit: "bp a year", type: "num", scale: 0.0001, width: 78, num: (i) => at(t.te_effect, i), text: (i) => numSigned(at(t.te_effect, i) * 1e4, 2) },
    { id: "cost", label: "Cost", unit: "$", type: "num", width: 52, num: (i) => at(t.cost, i), text: (i) => dollars(t.cost[i]) },
    { id: "sector", label: "Sector", type: "text", width: 84, text: sector, tone: () => "soft" },
  ];
}

function lotColumns(r: RebalanceData): Col[] {
  const l = r.lots;
  return [
    { id: "lot", label: "Lot", type: "num", width: 76, num: (i) => l.lot_id[i] ?? null, text: (i) => String(l.lot_id[i]), tone: () => "strong" },
    { id: "sid", label: "Symbol", type: "text", width: 76, text: (i) => String(l.sid[i]) },
    { id: "shares", label: "Shares sold", type: "num", width: 100, num: (i) => l.shares[i] ?? null, text: (i) => shares(l.shares[i]) },
    { id: "whole", label: "Part", type: "text", width: 96, text: (i) => (l.whole[i] ? "Whole lot" : "Part of lot") },
    { id: "term", label: "Term", type: "text", width: 64, text: (i) => (l.long_term[i] ? "Long" : "Short") },
    { id: "gain", label: "Realized gain", unit: "$", type: "num", width: 104, num: (i) => l.gain[i] ?? null, text: (i) => dollarsSigned(l.gain[i]), tone: (i) => tone(l.gain[i]) },
    { id: "tax", label: "Tax", unit: "$", type: "num", width: 76, num: (i) => l.tax[i] ?? null, text: (i) => dollars(l.tax[i]) },
  ];
}

export default function Rebalance(): ReactNode {
  const session = useSession();
  const [draft, setDraft] = useState<Draft>(EMPTY);
  const [asked, setAsked] = useState<Asked>(RUN_OWN);
  const [filled, setFilled] = useState(false);
  const [tried, setTried] = useState(false);
  const [rail, setRail] = useState(true);
  const [view, setView] = useState<"trades" | "lots">("trades");
  const form = useRef<HTMLFormElement | null>(null);

  // Settings in the address bar make a proposal linkable; they are read once.
  useEffect(() => {
    const fromUrl: Asked = { values: {}, without: [] };
    for (const f of FIELDS) {
      const v = session.params.get(f.key);
      if (v === null || v === "") continue;
      if (f.optional && v === NONE) fromUrl.without.push(f.key);
      else if (Number.isFinite(Number(v))) fromUrl.values[f.key] = Number(v);
    }
    if (Object.keys(fromUrl.values).length || fromUrl.without.length) setAsked(fromUrl);
    // Read once, when the session has the address: later changes to it are this screen's own.
  }, [session.ready]);

  const base = session.at("rebalance");
  const extra = query({ ...asked.values, without: asked.without.length ? asked.without.join(",") : null });
  const path = base ? base + (base.includes("?") ? extra.replace("?", "&") : extra) : null;
  const proposal = useApi<RebalanceData>(path);
  const r = proposal.data;

  // Each answer says what settings it was worked out at (the run's own where
  // none were given): the form shows those, so it never disagrees with the result.
  useEffect(() => {
    if (!r) return;
    const next = { ...EMPTY };
    for (const f of FIELDS) next[f.key] = show(r.settings[f.key], f);
    setDraft(next);
    setFilled(true);
    setTried(false);
  }, [r]);

  const parsed = FIELDS.map((f) => ({ spec: f, ...parseField(draft[f.key], f) }));
  const invalid = parsed.some((p) => p.error);
  // The form differs from the answer on screen: what it would ask for is not what was answered.
  const changed = r ? parsed.some((p) => !p.error && draft[p.spec.key].trim() !== "" && show(p.value, p.spec) !== show(r.settings[p.spec.key], p.spec)) : false;
  const blanked = r ? parsed.some((p) => draft[p.spec.key].trim() === "" && (asked.values[p.spec.key] !== undefined || asked.without.includes(p.spec.key))) : false;
  const apart = invalid || changed || blanked;

  const address = (next: Asked) =>
    session.set(Object.fromEntries(FIELDS.map((f) => [f.key, next.without.includes(f.key) ? NONE : next.values[f.key] === undefined ? null : String(next.values[f.key])])));

  const propose = (event?: FormEvent) => {
    event?.preventDefault();
    setTried(true);
    if (invalid) {
      const k = parsed.findIndex((p) => p.error);
      form.current?.querySelectorAll("input")[k]?.focus();
      return;
    }
    // A field left as the answer filled it asks for the same thing again; a
    // blank one asks for the run's own setting.
    const next: Asked = { values: {}, without: [] };
    for (const p of parsed) {
      const key = p.spec.key;
      const was = asked.values[key] !== undefined || asked.without.includes(key);
      const same = r ? show(p.value, p.spec) === show(r.settings[key], p.spec) && draft[key].trim() !== "" : false;
      if (draft[key].trim() === "" || (same && !was)) continue;
      if (p.none) next.without.push(key);
      else if (p.value !== null) next.values[key] = p.value;
    }
    setAsked(next);
    address(next);
    if (!apart) proposal.reload();
  };
  const reset = () => {
    setAsked(RUN_OWN);
    address(RUN_OWN);
  };

  useKeys(
    {
      e: () =>
        setRail((open) => {
          if (!open) requestAnimationFrame(() => form.current?.querySelector("input")?.focus());
          return !open;
        }),
      v: () => setView((v) => (v === "trades" ? "lots" : "trades")),
    },
    [],
  );

  const trades = useMemo(() => (r ? tradeColumns(r) : []), [r]);
  const lots = useMemo(() => (r ? lotColumns(r) : []), [r]);
  const noop = useCallback(() => undefined, []);

  const stop = blocked(session);
  const v = r ? verdict(r) : null;
  const custom = Object.keys(asked.values).length > 0 || asked.without.length > 0;

  let out: ReactNode;
  if (stop) out = stop;
  else if (proposal.error) out = <AccountFailed what="The proposal could not be worked out." error={proposal.error} session={session} retry={proposal.reload} />;
  else if (!r || !v)
    out = (
      <>
        <div className="status" role="status" aria-label="Working out a proposal">
          <Skeleton width="38%" height={14} />
          <div style={{ height: 8 }} />
          <Skeleton width="62%" />
        </div>
        <div className="rb-sum">
          <Skeleton width="90%" height={150} />
          <Skeleton width="90%" height={150} />
          <Skeleton width="90%" height={150} />
        </div>
        <div className="tabs" />
        <TableSkeleton label="Loading trades" />
      </>
    );
  else
    out = (
      <div className="screen" aria-busy={proposal.loading}>
        <div className={`status ${r.status}`} role="status">
          <strong>{v.head}</strong>
          <p>{v.body}</p>
        </div>
        <Summary r={r} />
        <div className="tabs">
          <Segmented
            label="Table"
            value={view}
            onChange={setView}
            options={[
              { value: "trades", label: `Trades, ${int(r.trades.n)}` },
              { value: "lots", label: `Lots sold, ${int(r.lots.n)}` },
            ]}
          />
          {apart ? (
            <span className="apart" role="status">
              These trades are not for the settings in the form. Propose again to bring them up to date.
            </span>
          ) : (
            <span className="quiet">{custom ? "At settings that differ from the run's own." : "At the run's own settings."}</span>
          )}
          <SolverDetail r={r} />
        </div>
        {view === "trades" ? (
          <DataTable
            key="trades"
            label="Proposed trades, one row per security"
            n={r.trades.n}
            columns={trades}
            version={r}
            sort={[{ id: "value", desc: false }]}
            onOpen={noop}
            main
            empty={
              <Empty title="No trades at these settings.">
                {r.status === "hold" ? "The optimizer is holding: see the reason above." : "The account is left as it is. Change a setting and propose again."}
              </Empty>
            }
          />
        ) : (
          <DataTable
            key="lots"
            label="Lots the proposal sells"
            n={r.lots.n}
            columns={lots}
            version={r}
            sort={[{ id: "tax", desc: false }]}
            onOpen={noop}
            main
            empty={<Empty title="The proposal sells no lots.">Only purchases, or no trades at all.</Empty>}
          />
        )}
      </div>
    );

  return (
    <Frame title="Rebalance" session={session} shortcuts={SHORTCUTS} uses={["table"]} busy={proposal.loading} stale={proposal.stale} working="Working out a proposal">
      <div className={rail ? "rb" : "rb shut"}>
        {rail ? (
          <form className="rb-form" ref={form} onSubmit={propose} aria-label="Optimizer settings" noValidate>
            <h2>
              Settings
              <button type="button" className="btn link" onClick={() => setRail(false)} aria-label="Hide the settings" title="Hide the settings (e)">
                Hide
              </button>
            </h2>
            {FIELDS.map((f, k) => (
              <Field
                key={f.key}
                label={f.label}
                value={draft[f.key]}
                onChange={(value) => setDraft((d) => ({ ...d, [f.key]: value }))}
                hint={f.hint}
                error={filled && (tried || draft[f.key] !== show(r?.settings[f.key], f)) ? (parsed[k]?.error ?? null) : null}
                inputMode={f.whole ? "numeric" : f.optional ? "text" : "decimal"}
                disabled={!!stop || !filled}
              />
            ))}
            <p className="fine">Blank uses the run's setting. On the three limits, none takes the limit away.</p>
            <div className="actions">
              <button type="submit" className="btn primary" disabled={!!stop || !filled}>
                Propose trades
              </button>
              <button type="button" className="btn" disabled={!!stop || !custom} onClick={reset}>
                Reset
              </button>
            </div>
            {r ? (
              <p className="fine">
                From the run: tax {pct(r.settings.short_term, 1)} short-term, {pct(r.settings.long_term, 1)} long-term; cost {bp(r.settings.cost_rate, 0)} a trade; minimum
                trade {money(r.settings.min_trade)}. Worked out at the day's closes, after the run's own trades that day. Nothing is booked.
              </p>
            ) : null}
          </form>
        ) : (
          <button type="button" className="rb-open" onClick={() => setRail(true)} title="Show the settings (e)">
            Settings
          </button>
        )}
        <div className="rb-out">
          {out}
          <p className="hints">
            <span><kbd>e</kbd> settings</span>
            <span><kbd>Enter</kbd> propose</span>
            <span><kbd>v</kbd> trades or lots</span>
            <span><kbd>j</kbd> <kbd>k</kbd> move</span>
            <span><kbd>s</kbd> sort column</span>
            <span><kbd>?</kbd> all shortcuts</span>
          </p>
        </div>
      </div>
    </Frame>
  );
}

function SolverDetail({ r }: { r: RebalanceData }): ReactNode {
  const o = r.objective;
  const edge = o.hold - o.total;
  return (
    <details className="solver">
      <summary>Solver detail</summary>
      <div className="pop">
      <dl className="facts">
        <dt>Objective improvement</dt>
        <dd>{bp(edge, 1)}</dd>
        <dt>Objective, not trading</dt>
        <dd>{bp(o.hold, 1)}</dd>
        <dt>Objective, trading</dt>
        <dd>{bp(o.total, 1)}</dd>
        <dt>of it risk</dt>
        <dd>{bp(o.risk, 1)}</dd>
        <dt>of it tax</dt>
        <dd>{bp(o.tax, 1)}</dd>
        <dt>of it cost</dt>
        <dd>{bp(o.cost, 1)}</dd>
        <dt>Time</dt>
        <dd>{elapsed(r.solver.seconds)}</dd>
        <dt>Solves</dt>
        <dd>{int(r.solver.solves)}</dd>
        <dt>Iterations</dt>
        <dd>{int(r.solver.iterations)}</dd>
        <dt>Retries</dt>
        <dd>{int(r.solver.retries)}</dd>
      </dl>
      <p className="fine">The objective is per dollar of account value; lower is better.</p>
      </div>
    </details>
  );
}

function Summary({ r }: { r: RebalanceData }): ReactNode {
  const b = r.before;
  const a = r.after;
  return (
    <div className="rb-sum">
      <table className="plain lead">
        <caption>Account before and after</caption>
        <thead>
          <tr>
            <th className="l" scope="col"><span className="sr">Figure</span></th>
            <th scope="col">Before</th>
            <th scope="col">After</th>
            <th scope="col">Change</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th scope="row">Tracking error, bp a year</th>
            <td>{num(b.tracking_error * 1e4, 1)}</td>
            <td>{num(a.tracking_error * 1e4, 1)}</td>
            <td>{numSigned((a.tracking_error - b.tracking_error) * 1e4, 1)}</td>
          </tr>
          <tr>
            <th scope="row">Cash, $</th>
            <td className={tone(Math.min(b.cash, 0))}>{dollars(b.cash)}</td>
            <td className={tone(Math.min(a.cash, 0))}>{dollars(a.cash)}</td>
            <td>{dollarsSigned(a.cash - b.cash)}</td>
          </tr>
          <tr>
            <th scope="row">Account value, $</th>
            <td>{dollars(b.value)}</td>
            <td>{dollars(a.value)}</td>
            <td>{dollarsSigned(a.value - b.value)}</td>
          </tr>
          <tr>
            <th scope="row">Names held</th>
            <td>{int(b.names)}</td>
            <td>{int(a.names)}</td>
            <td>{numSigned(a.names - b.names, 0)}</td>
          </tr>
          <tr>
            <th scope="row">Open lots</th>
            <td>{int(b.lots)}</td>
            <td>{int(a.lots)}</td>
            <td>{numSigned(a.lots - b.lots, 0)}</td>
          </tr>
        </tbody>
      </table>
      <table className="plain">
        <caption>Tax, $</caption>
        <tbody>
          <tr>
            <th scope="row">Tax, short-term</th>
            <td>{dollars(r.tax.short_term)}</td>
          </tr>
          <tr>
            <th scope="row">Tax, long-term</th>
            <td>{dollars(r.tax.long_term)}</td>
          </tr>
          <tr className="total">
            <th scope="row">Tax on the trades</th>
            <td>{dollars(r.tax.total)}</td>
          </tr>
          <tr>
            <th scope="row">Gains realized</th>
            <td>{dollars(r.tax.gains)}</td>
          </tr>
          <tr>
            <th scope="row">Losses realized</th>
            <td>{dollars(r.tax.losses)}</td>
          </tr>
        </tbody>
      </table>
      <table className="plain">
        <caption>Trading, $</caption>
        <tbody>
          <tr>
            <th scope="row">Sold</th>
            <td>{dollars(r.sold)}</td>
          </tr>
          <tr>
            <th scope="row">Bought</th>
            <td>{dollars(r.bought)}</td>
          </tr>
          <tr>
            <th scope="row">Trading cost</th>
            <td>{dollars(r.cost)}</td>
          </tr>
          <tr>
            <th scope="row">Turnover, % of value</th>
            <td>{pctBare(r.turnover, 2)}</td>
          </tr>
        </tbody>
      </table>
    </div>
  );
}
