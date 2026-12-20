// What every screen has: the top bar with the run, the day and the manifest
// link; the shortcut list; the global keys; and the states a screen is in
// before it has a usable run.

import { useEffect, useRef, useState, type CSSProperties, type ReactNode, type RefObject } from "react";
import { get, useApi, type ApiFailure, type Progress, type RunRow, type Summary } from "../lib/api";
import { dateText, epochDay, int, isoDay, moneySigned } from "../lib/format";
import { CHART, GLOBAL, TABLE, setTheme, useKeys, type Shortcut } from "../lib/keys";
import { link, type Session } from "../lib/session";
import { Empty, Failed, Skeleton, TableSkeleton } from "./states";

const SCREENS = ["account", "lots", "harvest", "rebalance", "risk", "runs"];

export interface FrameProps {
  title: string;
  session: Session;
  /** Shortcuts of this screen, listed in the help dialog under its name. */
  shortcuts?: Shortcut[];
  /** Which shared lists the help dialog shows. */
  uses?: ("table" | "chart")[];
  /** Runs has no "as of" day: it lists every run. */
  noDay?: boolean;
  /** A request of the screen is in flight. After 200 ms the top bar says so, with how far a rebuild is. */
  busy?: boolean;
  /** What is on screen answers an earlier question (another day, other settings): all of it is dimmed together. */
  stale?: boolean;
  /** What the wait is for, when it is not a read: "Working out a proposal". */
  working?: string;
  children: ReactNode;
}

/** A run in the picker: what it is first (strategy, size, years), its id last. */
export function describe(run: RunRow): string {
  const parts: string[] = [];
  if (run.status !== "done") parts.push(run.status === "failed" ? "did not finish" : run.status === "corrupt" ? "cannot be read" : run.status);
  if (run.strategy) parts.push(run.strategy.replace(/_/g, " "));
  if (run.stocks) parts.push(`${run.stocks} stocks`);
  if (run.first_day && run.last_day) {
    const [a, b] = [run.first_day.slice(0, 4), run.last_day.slice(0, 4)];
    parts.push(a === b ? a : `${a}\u2013${b}`);
  }
  if (run.seed !== null && run.seed !== undefined && run.seed !== 0) parts.push(`seed ${run.seed}`);
  parts.push(run.run_id);
  return parts.join(" · ");
}

/** An engine's error as a sentence: without the exception's class name in front. */
export function plainError(text: string | null | undefined): string {
  return (text ?? "").replace(/^\s*[A-Za-z_.]*(Error|Exception|Failure)\s*:\s*/, "");
}

/** True below the width the workbench is laid out for. Null until the page has mounted. */
export function useNarrow(): boolean | null {
  const [narrow, setNarrow] = useState<boolean | null>(null);
  useEffect(() => {
    const q = matchMedia("(max-width: 1023.98px)");
    const sync = () => setNarrow(q.matches);
    sync();
    q.addEventListener("change", sync);
    return () => q.removeEventListener("change", sync);
  }, []);
  return narrow;
}

/**
 * What the top bar says while the screen waits: nothing for the first 200 ms,
 * then that it is working, with the days replayed when the server is
 * rebuilding an account.
 */
function useWaiting(busy: boolean, runId: string | null, what: string): string | null {
  const [text, setText] = useState<string | null>(null);
  useEffect(() => {
    if (!busy) {
      setText(null);
      return;
    }
    let live = true;
    let timer = 0;
    const ask = async () => {
      let line = what;
      try {
        const p = await get<Progress>("/api/progress");
        const mine = p.rebuilding.find((r) => r.run_id === runId) ?? null;
        if (mine) line = `Rebuilding the account for ${mine.day}: day ${int(mine.done)} of ${int(mine.total)}`;
      } catch {
        // The request it is waiting for will say what is wrong.
      }
      if (!live) return;
      setText(line);
      timer = window.setTimeout(ask, 250);
    };
    timer = window.setTimeout(ask, 200);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [busy, runId, what]);
  return text;
}

export function marketText(run: RunRow | null): string {
  if (!run || !run.market) return "";
  const seed = run.seed === null || run.seed === undefined ? "" : `, seed ${run.seed}`;
  return `${run.market === "synthetic" ? "synthetic market" : run.market + " market"}${seed}`;
}

/** The source line of a chart or table: the run it came from. */
export function sourceText(run: RunRow | null, what: string): string {
  if (!run) return what;
  return `${what} Run ${run.run_id}, ${marketText(run)}.`;
}

export function Frame({ title, session, shortcuts, uses = [], noDay, busy = false, stale = false, working = "Loading", children }: FrameProps): ReactNode {
  const waiting = useWaiting(busy, session.runId, working);
  const narrow = useNarrow();
  const help = useRef<HTMLDialogElement | null>(null);
  const runPick = useRef<HTMLSelectElement | null>(null);
  const dayPick = useRef<HTMLInputElement | null>(null);
  const { run, runs } = session;

  const toggleHelp = () => {
    const d = help.current;
    if (!d) return;
    if (d.open) d.close();
    else d.showModal();
  };

  const keys: Record<string, () => void> = {
    "?": toggleHelp,
    t: () => setTheme(),
    r: () => runPick.current?.focus(),
    d: () => dayPick.current?.focus(),
  };
  SCREENS.forEach((s, k) => {
    keys[String(k + 1)] = () => {
      location.href = link(s, session);
    };
  });
  useKeys(keys, [session.runId, session.day]);

  useEffect(() => {
    const theme = document.querySelector("[data-theme-toggle]");
    const helpButton = document.querySelector("[data-help]");
    const flip = () => setTheme();
    theme?.addEventListener("click", flip);
    helpButton?.addEventListener("click", toggleHelp);
    // Escape in a field hands the keyboard back to the page.
    const leave = (event: KeyboardEvent) => {
      const el = event.target as HTMLElement;
      if (event.key === "Escape" && (el.tagName === "SELECT" || (el.tagName === "INPUT" && !el.hasAttribute("data-search")))) {
        el.blur();
      }
    };
    document.addEventListener("keydown", leave);
    return () => {
      theme?.removeEventListener("click", flip);
      helpButton?.removeEventListener("click", toggleHelp);
      document.removeEventListener("keydown", leave);
    };
  }, []);

  const asOf = session.asOf;
  return (
    <div className={`screen${stale ? " is-stale" : ""}`}>
      <header className={`wb-top${session.day ? " has-day" : ""}`}>
        <h1>{title}</h1>
        <span className="asof" role={waiting ? "status" : undefined}>
          {waiting ? (
            <span className="waiting">{waiting}</span>
          ) : !session.ready ? (
            <Skeleton width={220} />
          ) : noDay ? (
            runs ? `${runs.length} ${runs.length === 1 ? "run" : "runs"} in the folder` : ""
          ) : run && asOf ? (
            <>
              As of {asOf} close<span className="mkt"> · {marketText(run)}</span>
            </>
          ) : (
            ""
          )}
        </span>
        <div className="run">
          {noDay ? null : (
            // Always laid out, so the bar does not move when a day is chosen.
            <button type="button" className={`btn${session.day ? "" : " ghost"}`} onClick={() => session.set({ day: null })}>
              Go to run end
            </button>
          )}
          <label className="inline">
            <span>Run</span>
            <select
              ref={runPick}
              aria-label="Run"
              value={session.runId ?? ""}
              disabled={!runs || runs.length === 0}
              onChange={(e) => session.set({ run: e.target.value, day: null })}
            >
              {session.runId && runs && !run ? <option value={session.runId}>{session.runId} · not in this folder</option> : null}
              {!runs ? <option value="">Loading runs</option> : null}
              {(runs ?? []).map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  {describe(r)}
                </option>
              ))}
            </select>
          </label>
          {noDay ? null : (
            <label className="inline">
              <span>Day</span>
              <DayField key={asOf ?? ""} input={dayPick} value={asOf ?? ""} disabled={run?.status !== "done"} onCommit={(v) => session.set({ day: v === run?.last_day ? null : v })} />
            </label>
          )}
          <a href={session.runId ? link("runs", session, { open: "1" }) : "/runs/"} className={session.runId ? undefined : "ghost"}>
            Manifest
          </a>
        </div>
      </header>
      {narrow ? null : <div className="wide-only">{children}</div>}
      {narrow ? <Narrow session={session} /> : null}
      <dialog className="help" ref={help} aria-labelledby="help-title">
        <h2 id="help-title">
          Keyboard shortcuts
          <button type="button" className="btn" onClick={() => help.current?.close()}>
            Close
          </button>
        </h2>
        <Keys title="Everywhere" list={GLOBAL} />
        {shortcuts?.length ? <Keys title={title} list={shortcuts} /> : null}
        {uses.includes("table") ? <Keys title="Tables" list={TABLE} /> : null}
        {uses.includes("chart") ? <Keys title="Charts" list={CHART} /> : null}
      </dialog>
    </div>
  );
}

/** The day as text, ISO like every date in the tables. Committed on Enter or on leaving the field. */
function DayField({ value, disabled, onCommit, input }: { value: string; disabled: boolean; onCommit: (day: string) => void; input: RefObject<HTMLInputElement | null> }): ReactNode {
  const [text, setText] = useState(value);
  const bad = text.trim() !== "" && epochDay(text.trim()) === null;
  const commit = () => {
    const v = text.trim();
    if (epochDay(v) === null) setText(value);
    else if (v !== value) onCommit(v);
  };
  return (
    <input
      ref={input}
      type="text"
      inputMode="numeric"
      size={10}
      maxLength={10}
      placeholder="yyyy-mm-dd"
      aria-label="Day"
      title="A trading day of the run, as yyyy-mm-dd"
      value={text}
      disabled={disabled}
      aria-invalid={bad ? true : undefined}
      onChange={(e) => setText(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === "Enter") {
          commit();
          e.currentTarget.blur();
        }
      }}
    />
  );
}

/** Parts of a shortcut that are not keys. */
const WORDS = new Set(["or", "to", "drag", "Shift+drag", "double-click"]);

function Keys({ title, list }: { title: string; list: Shortcut[] }): ReactNode {
  return (
    <section>
      <h3>{title}</h3>
      <dl>
        {list.map((s) => (
          <div key={s.keys}>
            <dt>
              {s.keys.split("  ").map((k, i) => (WORDS.has(k) ? <span key={i}>{k}</span> : <kbd key={i}>{k}</kbd>))}
            </dt>
            <dd>{s.does}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}

/**
 * Below 1024 px the workbench is not laid out: its tables and charts need
 * the width. What is left is one plain line saying so and the account's
 * summary, read-only.
 */
function Narrow({ session }: { session: Session }): ReactNode {
  const summary = useApi<Summary>(session.at("summary"));
  const s = summary.data;
  const run = session.run;
  return (
    <div className="narrow-only">
      <p className="narrow-note">The workbench needs a window at least 1024 px wide.</p>
      {session.error ? (
        <Failed what="The run list could not be read." error={session.error} retry={session.reload} />
      ) : summary.error ? (
        <Failed what="The account could not be read." error={summary.error} retry={summary.reload} />
      ) : !session.ready || (run?.status === "done" && !s) ? (
        <TableSkeleton label="Loading the account" rows={8} />
      ) : !run || run.status !== "done" || !s ? (
        <Empty title="There is no finished run to summarize.">Open the workbench in a wider window to see the runs in this folder.</Empty>
      ) : (
        <>
          <p className="narrow-run">
            {describe(run)}
            <br />
            As of {s.day} close · {marketText(run)}
          </p>
          <dl className="narrow-facts">
            {narrowFacts(s).map(([k, v]) => (
              <div key={k}>
                <dt>{k}</dt>
                <dd>{v}</dd>
              </div>
            ))}
          </dl>
        </>
      )}
    </div>
  );
}

function narrowFacts(s: Summary): [string, string][] {
  const usd = (x: number) => (x < 0 ? "\u2212$" : "$") + int(Math.abs(x));
  const pc = (x: number) => (x < 0 ? "\u2212" : "+") + (Math.abs(x) * 100).toFixed(2) + "%";
  const out: [string, string][] = [
    ["Account value", usd(s.value)],
    ["Cash", usd(s.cash)],
    ["Names held", int(s.names)],
    ["Open lots", `${int(s.lots)}, ${int(s.lots_at_loss)} at a loss`],
    ["Account growth, before tax", pc(s.growth)],
    ["Index growth", pc(s.index_growth)],
    ["Relative return", pc(s.relative)],
    ["Unrealized, short-term", moneySigned(s.unrealized_short)],
    ["Unrealized, long-term", moneySigned(s.unrealized_long)],
    ["Realized to date", usd(s.realized_short + s.realized_long)],
  ];
  if (s.tax_saved !== null && s.tax_saved !== undefined) out.push([`Tax saved through ${s.tax_saved_through}`, usd(s.tax_saved)]);
  if (s.carry_left !== null && s.carry_left !== undefined) out.push(["Loss carried forward", usd(s.carry_left)]);
  return out;
}

/**
 * What to show in place of a screen that needs a finished run and does not
 * have one. Null when the screen can go ahead.
 */
export function blocked(session: Session): ReactNode {
  if (session.error) {
    return <Failed what="The run list could not be read." error={session.error} retry={session.reload} />;
  }
  if (!session.ready) return <TableSkeleton label="Loading runs" />;
  const { run, runs } = session;
  if (runs && runs.length === 0) {
    return (
      <Empty title="There are no runs in this folder.">
        Make one with <span className="mono">uv run python -m openharvest.backtest</span>, or build the review set with{" "}
        <span className="mono">uv run python -m openharvest.api.fixtures --out &lt;folder&gt;</span>, then reload.
      </Empty>
    );
  }
  if (!run) {
    return (
      <Empty
        title={`Run ${session.runId ?? ""} is not in this folder.`}
        action={
          <button type="button" className="btn" onClick={() => session.set({ run: null, day: null })}>
            Show the latest finished run
          </button>
        }
      >
        It may have been moved or deleted, or the API was started on another folder. Choose a run from the list above.
      </Empty>
    );
  }
  if (run.status !== "done") {
    const what =
      run.status === "failed"
        ? `This run did not finish${run.failed_at ? `: it failed on ${dateText(run.failed_at)}` : ""}.`
        : run.status === "running"
          ? "This run is still being written."
          : "This run cannot be read.";
    return (
      <div className="state err" role="alert">
        <strong>{what}</strong>
        <p>{plainError(run.note) || "There is no account to show."}</p>
        <p>
          {run.status === "running"
            ? "Wait for it to finish, then reload."
            : "Its error and whatever it wrote are on the Runs screen. Choose a finished run to see an account."}
        </p>
        <a className="btn" style={{ display: "inline-flex", alignItems: "center", textDecoration: "none" }} href={link("runs", session, { open: "1" })}>
          Open it in Runs
        </a>
      </div>
    );
  }
  return null;
}

/** An account request failed. A day that is not a trading day offers the nearest ones. */
export function AccountFailed({ what, error, session, retry }: { what: string; error: ApiFailure; session: Session; retry: () => void }): ReactNode {
  if (error.code === "not_a_trading_day" || error.code === "day_outside_run") {
    const near = error.action.match(/\d{4}-\d{2}-\d{2}/g) ?? [];
    return (
      <div className="state err" role="alert">
        <strong>{what}</strong>
        <p>{error.message}</p>
        <p>{near.length ? "Choose one of the nearest trading days, or another day above." : error.action}</p>
        <div style={{ display: "flex", gap: 8 }}>
          {near.map((d) => (
            <button key={d} type="button" className="btn" onClick={() => session.set({ day: d })}>
              Go to {isoDay(epochDay(d))}
            </button>
          ))}
          <button type="button" className="btn" onClick={() => session.set({ day: null })}>
            Go to run end
          </button>
        </div>
      </div>
    );
  }
  return <Failed what={what} error={error} retry={retry} />;
}

export interface Figure {
  label: string;
  value: string;
  tone?: string;
  note?: string;
}

/** The strip of headline figures. While loading, the same `n` cells with bars. */
export function Figures({ items, n = 6 }: { items: Figure[] | null; n?: number }): ReactNode {
  const cells = { "--kpis": items ? items.length : n } as CSSProperties;
  if (!items) {
    return (
      <dl className="kpis" aria-busy="true" style={cells}>
        {Array.from({ length: n }, (_, k) => (
          <div key={k}>
            <dt>
              <Skeleton width="60%" />
            </dt>
            <dd>
              <Skeleton width="45%" height={14} />
            </dd>
          </div>
        ))}
      </dl>
    );
  }
  return (
    <dl className="kpis" style={cells}>
      {items.map((f) => (
        <div key={f.label}>
          <dt>{f.label}</dt>
          <dd>
            <span className={f.tone}>{f.value}</span>
            <small title={f.note}>{f.note ?? "\u00a0"}</small>
          </dd>
        </div>
      ))}
    </dl>
  );
}
