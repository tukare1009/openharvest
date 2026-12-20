// Runs: every run in the folder, finished or not, with its parameters, its
// result in one line, and its manifest.

import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { DataTable, type Col } from "../components/DataTable";
import { Frame, plainError } from "../components/Frame";
import { Search, Segmented, focusSearch } from "../components/controls";
import { Empty, Failed, Skeleton, TableSkeleton } from "../components/states";
import { useApi, type RunDetail, type RunRow } from "../lib/api";
import { bp, dollars, elapsed, int, money, num, pctBare, pctSigned, plural, stamp } from "../lib/format";
import { useKeys, type Shortcut } from "../lib/keys";
import { useSession } from "../lib/session";

type Show = "all" | "done" | "other";

const SHORTCUTS: Shortcut[] = [
  { keys: "Enter", does: "Open the run's manifest beside the table; Esc closes it" },
  { keys: "o", does: "Open the run's account" },
];

const STATUS: Record<RunRow["status"], string> = {
  done: "Finished",
  failed: "Did not finish",
  running: "Being written",
  corrupt: "Cannot be read",
};

function relative(r: RunRow | undefined): number | null {
  if (!r || r.growth === null || r.growth === undefined || r.index_growth === null || r.index_growth === undefined) return null;
  return (1 + r.growth) / (1 + r.index_growth) - 1;
}

// Thirteen columns, 1,088 px: the table fits beside the sidebar in a 1280 px
// window. What a run has beyond these is in its panel (Enter).
function columns(runs: RunRow[]): Col[] {
  const at = (i: number): Partial<RunRow> => runs[i] ?? {};
  const text = (v: string | null | undefined) => v ?? "";
  return [
    { id: "run", label: "Run", type: "text", width: 124, text: (i) => text(at(i).run_id), tone: () => "strong mono" },
    { id: "status", label: "Status", type: "text", width: 96, text: (i) => STATUS[at(i).status ?? "corrupt"] },
    { id: "strategy", label: "Strategy", type: "text", width: 96, text: (i) => text(at(i).strategy).replace(/_/g, " ") },
    { id: "stocks", label: "Stocks", type: "num", width: 56, num: (i) => at(i).stocks ?? null, text: (i) => (at(i).stocks ? int(at(i).stocks) : "") },
    { id: "last", label: "Last day", type: "text", width: 84, align: "r", text: (i) => text(at(i).last_day) },
    { id: "days", label: "Days", type: "num", width: 52, num: (i) => at(i).days ?? null, text: (i) => (at(i).days ? int(at(i).days) : "") },
    { id: "value", label: "Value", unit: "at the end, $", type: "num", width: 92, num: (i) => at(i).value ?? null, text: (i) => (at(i).value == null ? "" : dollars(at(i).value)) },
    { id: "growth", label: "Growth", unit: "pre-tax, %", type: "num", scale: 0.01, width: 72, num: (i) => at(i).growth ?? null, text: (i) => (at(i).growth == null ? "" : pctBare(at(i).growth, 2, true)) },
    { id: "relative", label: "Relative", unit: "return, %", type: "num", scale: 0.01, width: 80, num: (i) => relative(runs[i]), text: (i) => (relative(runs[i]) === null ? "" : pctBare(relative(runs[i]), 2, true)) },
    { id: "te", label: "Tracking", unit: "error, bp", type: "num", scale: 0.0001, width: 80, num: (i) => at(i).tracking_error_realized ?? null, text: (i) => (at(i).tracking_error_realized == null ? "" : num((at(i).tracking_error_realized as number) * 1e4, 0)) },
    { id: "tax", label: "Tax paid", unit: "$", type: "num", width: 76, num: (i) => at(i).tax_paid ?? null, text: (i) => (at(i).tax_paid == null ? "" : dollars(at(i).tax_paid)) },
    { id: "seconds", label: "Took", type: "num", width: 60, num: (i) => at(i).seconds ?? null, text: (i) => (at(i).seconds == null ? "" : elapsed(at(i).seconds)) },
    { id: "finished", label: "Written", unit: "UTC", type: "text", align: "r", width: 120, text: (i) => (at(i).finished || at(i).failed_at ? stamp(at(i).finished ?? at(i).failed_at) : "") },
  ];
}

export default function Runs(): ReactNode {
  const session = useSession();
  const grid = useRef<HTMLDivElement | null>(null);
  const [text, setText] = useState("");
  const [show, setShow] = useState<Show>("all");
  const [shown, setShown] = useState<Int32Array | null>(null);
  const [active, setActive] = useState<number | null>(null);
  const [detail, setDetail] = useState<string | null>(null);
  // The run whose panel was asked for by its id (the address, a double click).
  // Until the table's cursor reaches its row, the cursor does not lead the panel.
  const wanted = useRef<string | null>(null);
  const open = useCallback((id: string | null) => {
    wanted.current = id;
    setDetail(id);
  }, []);

  const runs = session.runs;
  const cols = useMemo(() => (runs ? columns(runs) : []), [runs]);
  const wantOpen = session.params.get("open") === "1";
  useEffect(() => {
    if (wantOpen && session.runId) open(session.runId);
  }, [wantOpen, session.runId, open]);

  // With the panel open the cursor and the panel are one selection: moving the cursor moves the panel.
  useEffect(() => {
    if (detail === null || active === null || !runs) return;
    const at = runs[active]?.run_id ?? null;
    if (wanted.current !== null) {
      if (at === wanted.current) wanted.current = null;
      return;
    }
    if (at && at !== detail) setDetail(at);
  }, [active, detail, runs]);
  const cursor = useMemo(() => {
    const k = detail && runs ? runs.findIndex((r) => r.run_id === detail) : -1;
    return k < 0 ? null : k;
  }, [detail, runs]);

  const needle = text.trim().toLowerCase();
  const keep = runs
    ? (i: number) =>
        (show === "all" || (runs[i]?.status === "done") === (show === "done")) &&
        (needle === "" || (runs[i]?.run_id ?? "").includes(needle) || (runs[i]?.strategy ?? "").replace(/_/g, " ").includes(needle) || (runs[i]?.note ?? "").toLowerCase().includes(needle))
    : null;

  const openDetail = useCallback((i: number) => open(runs?.[i]?.run_id ?? null), [runs, open]);
  const openAccount = useCallback(
    (i: number) => {
      const id = runs?.[i]?.run_id;
      if (id) location.href = `/account/?run=${id}`;
    },
    [runs],
  );
  const actions = useMemo(() => ({ o: openAccount }), [openAccount]);
  useKeys({ "/": focusSearch, Escape: () => open(null) }, []);

  const noted = runs && active !== null ? runs[active] : undefined;
  const note = noted?.note ? (noted.status === "done" ? `${noted.run_id}: ${plainError(noted.note)}` : `${noted.run_id} did not finish. Enter shows why.`) : "";
  const unfinished = runs ? runs.filter((r) => r.status !== "done").length : 0;
  let body: ReactNode;
  if (session.error) body = <Failed what="The run list could not be read." error={session.error} retry={session.reload} />;
  else if (!runs) body = <TableSkeleton label="Loading runs" />;
  else if (runs.length === 0)
    body = (
      <Empty title="There are no runs in this folder.">
        Make one with <span className="mono">uv run python -m openharvest.backtest</span>, or build the review set with{" "}
        <span className="mono">uv run python -m openharvest.api.fixtures --out &lt;folder&gt;</span>, then reload.
      </Empty>
    );
  else
    body = (
      <DataTable
        label="Runs in the folder"
        n={runs.length}
        columns={cols}
        version={runs}
        sort={[{ id: "finished", desc: true }]}
        keep={keep}
        keepKey={`${show}|${needle}`}
        grid={grid}
        onShown={setShown}
        onActive={setActive}
        onOpen={openDetail}
        actions={actions}
        cursor={cursor}
        main
        trim={detail !== null}
        empty={<Empty title="No runs match the filters.">Clear the filter box or show all runs.</Empty>}
      />
    );

  return (
    <Frame title="Runs" session={session} shortcuts={SHORTCUTS} uses={["table"]} noDay>
      <div className="wb-filters">
        <Search label="Filter runs" placeholder="Filter by run id, strategy or note" value={text} onChange={setText} onLeave={() => grid.current?.focus()} size={32} />
        <Segmented
          label="Status"
          value={show}
          onChange={setShow}
          options={[
            { value: "all", label: "All" },
            { value: "done", label: "Finished" },
            { value: "other", label: "Not finished" },
          ]}
        />
        <span className="count" role="status">
          {runs ? `${plural(runs.length, "run")} · ${int(unfinished)} not finished · showing ${int(shown?.length ?? runs.length)}` : "\u00a0"}
        </span>
      </div>
      <div className={detail ? "split" : "screen"}>
        <div className="screen">{body}</div>
        {detail ? <RunPanel id={detail} onClose={() => open(null)} /> : null}
      </div>
      <p className="hints">
        <span><kbd>/</kbd> filter</span>
        <span><kbd>j</kbd> <kbd>k</kbd> move</span>
        <span><kbd>Enter</kbd> open manifest</span>
        <span><kbd>o</kbd> open account</span>
        <span><kbd>s</kbd> sort column</span>
        <span><kbd>?</kbd> all shortcuts</span>
        {note ? (
          <span className="sel note" title={note}>
            {note}
          </span>
        ) : null}
      </p>
    </Frame>
  );
}

function RunPanel({ id, onClose }: { id: string; onClose: () => void }): ReactNode {
  const [check, setCheck] = useState(false);
  useEffect(() => setCheck(false), [id]);
  const detail = useApi<RunDetail>(`/api/runs/${id}${check ? "?check=true" : ""}`);
  const d = detail.data;
  const run = d?.run;
  // The manifest is the run's own JSON, not part of the API's contract: every part is checked as it is read.
  const m = record(d?.manifest);
  const optimizer = record(m?.optimizer);
  const inputs = record(m?.inputs);
  const rows = numbers(m?.rows);
  const counters = numbers(m?.counters).filter(([, v]) => v);
  const files = d?.files ? Object.entries(d.files) : [];
  return (
    <aside className="inspect" aria-label="Run detail">
      <h2>
        <span className="mono">{id}</span>
        <button type="button" className="btn" onClick={onClose}>
          Close
        </button>
      </h2>
      {detail.error ? (
        <Failed boxed what="The run could not be read." error={detail.error} retry={detail.reload} />
      ) : !d || !run ? (
        <div role="status" aria-label="Loading run" style={{ display: "grid", gap: 10, marginTop: 12 }}>
          {Array.from({ length: 12 }, (_, k) => (
            <Skeleton key={k} width={`${60 + ((k * 11) % 35)}%`} />
          ))}
        </div>
      ) : (
        <>
          <p style={{ marginTop: 8 }}>
            <b style={{ fontWeight: 600 }}>{STATUS[run.status]}.</b>{" "}
            {run.status === "done"
              ? `${int(run.days)} days, ${run.first_day} to ${run.last_day}.`
              : run.status === "failed"
                ? "It stopped with the error below and wrote no results. Fix the cause and run it again."
                : plainError(run.note)}
          </p>
          {d.error ? <pre className="raw">{plainError(d.error)}</pre> : null}
          {run.status === "done" ? (
            <>
              <div className="actions">
                <a className="btn primary" style={{ display: "inline-flex", alignItems: "center", textDecoration: "none" }} href={`/account/?run=${id}`}>
                  Open account
                </a>
                <a className="btn" style={{ display: "inline-flex", alignItems: "center", textDecoration: "none" }} href={`/api/runs/${id}/manifest`}>
                  View manifest JSON
                </a>
              </div>
              <h3>Parameters</h3>
              <dl className="facts">
                <dt>Strategy</dt>
                <dd>{(run.strategy ?? "").replace(/_/g, " ")}</dd>
                {Object.entries(run.strategy_params ?? {}).map(([k, v]) => (
                  <Pair key={k} k={k.replace(/_/g, " ")} v={String(v)} />
                ))}
                <dt>Market</dt>
                <dd>
                  {run.market}
                  {run.seed === null || run.seed === undefined ? "" : `, seed ${run.seed}`}
                  {run.stocks ? `, ${run.stocks} stocks` : ""}
                </dd>
                <dt>Decisions</dt>
                <dd>{run.decide}</dd>
                <dt>Tax convention</dt>
                <dd>{(run.convention ?? "").replace(/_/g, " ")}</dd>
                <dt>Trading cost</dt>
                <dd>{bp(run.cost_rate, 1)}</dd>
              </dl>
              <h3>Result</h3>
              <dl className="facts">
                <dt>Value at the end</dt>
                <dd>{money(run.value)}</dd>
                <dt>Growth, before tax</dt>
                <dd>{pctSigned(run.growth)}</dd>
                <dt>Relative return</dt>
                <dd>{pctSigned(relative(run))}</dd>
                <dt>Tracking error, realized</dt>
                <dd>{run.tracking_error_realized == null ? "too few days" : bp(run.tracking_error_realized, 0) + " a year"}</dd>
                <dt>Losses recognized</dt>
                <dd>{money(run.losses_recognized)}</dd>
                <dt>Gains recognized</dt>
                <dd>{money(run.gains_recognized)}</dd>
                <dt>Tax paid</dt>
                <dd>{money(run.tax_paid)}</dd>
                <dt>Open lots at the end</dt>
                <dd>{int(run.open_lots)}</dd>
                <dt>Trades</dt>
                <dd>{int(run.trades)}</dd>
                <dt>Decisions by status</dt>
                <dd>
                  {Object.entries(run.statuses ?? {})
                    .map(([k, v]) => `${k} ${int(v)}`)
                    .join(", ") || "none"}
                </dd>
                <dt>Warnings counted</dt>
                <dd>{int(run.warnings)}</dd>
              </dl>
              <h3>How it ran</h3>
              <dl className="facts">
                <dt>Code</dt>
                <dd className="mono">
                  {run.git_sha}
                  {run.dirty ? " + uncommitted changes" : ""}
                </dd>
                <dt>Started, UTC</dt>
                <dd>{stamp(run.started)}</dd>
                <dt>Finished, UTC</dt>
                <dd>{stamp(run.finished)}</dd>
                <dt>Took</dt>
                <dd>{elapsed(run.seconds)}</dd>
                {number(m?.peak_rss_mb) ? <Pair k="Peak memory" v={`${num(number(m?.peak_rss_mb), 0)} MB`} /> : null}
                {optimizer ? <Pair k="Optimizer calls" v={int(number(optimizer.calls))} /> : null}
                {optimizer ? <Pair k="Optimizer solves" v={int(number(optimizer.solves))} /> : null}
                {optimizer ? <Pair k="Optimizer time" v={elapsed(number(optimizer.seconds))} /> : null}
                {typeof inputs?.hash === "string" ? <Pair k="Inputs hash" v={inputs.hash.slice(0, 16)} mono /> : null}
              </dl>
              {rows.length ? (
                <>
                  <h3>Rows written</h3>
                  <dl className="facts">
                    {rows.map(([k, v]) => (
                      <Pair key={k} k={k.replace(/_/g, " ")} v={int(v)} />
                    ))}
                  </dl>
                </>
              ) : null}
              {counters.length ? (
                <>
                  <h3>Things the run counted</h3>
                  <dl className="facts">
                    {counters.map(([k, v]) => (
                      <Pair key={k} k={k.replace(/_/g, " ")} v={int(v)} />
                    ))}
                  </dl>
                </>
              ) : null}
              <h3>Files</h3>
              <p className="quiet">
                {check
                  ? detail.loading
                    ? "Checking every file against its recorded hash."
                    : d.verified
                      ? `Does not match: ${d.verified}. The run folder was changed after it was written; run it again.`
                      : `All ${int(files.length)} files match their recorded hashes.`
                  : "SHA-256 as recorded when the run finished."}
              </p>
              <dl className="facts">
                {files.map(([k, v]) => (
                  <Pair key={k} k={k} v={v.slice(0, 16)} mono />
                ))}
              </dl>
              <div className="actions">
                <button type="button" className="btn" disabled={check && detail.loading} onClick={() => (check ? detail.reload() : setCheck(true))}>
                  Check files
                </button>
              </div>
            </>
          ) : null}
        </>
      )}
    </aside>
  );
}

/** A JSON object, or null for anything else. */
function record(x: unknown): Record<string, unknown> | null {
  return typeof x === "object" && x !== null && !Array.isArray(x) ? (x as Record<string, unknown>) : null;
}

function number(x: unknown): number | null {
  return typeof x === "number" && Number.isFinite(x) ? x : null;
}

/** The numeric entries of a JSON object. */
function numbers(x: unknown): [string, number][] {
  const out: [string, number][] = [];
  for (const [k, v] of Object.entries(record(x) ?? {})) if (typeof v === "number" && Number.isFinite(v)) out.push([k, v]);
  return out;
}

function Pair({ k, v, mono }: { k: string; v: string; mono?: boolean }): ReactNode {
  return (
    <>
      <dt>{k}</dt>
      <dd className={mono ? "mono" : undefined}>{v}</dd>
    </>
  );
}
