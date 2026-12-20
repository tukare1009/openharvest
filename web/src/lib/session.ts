// Which run and which day the workbench is looking at. The address bar is the
// source of truth (?run=…&day=…), so a view can be linked and reloaded; the
// last run is remembered for a bare address.

import { useCallback, useEffect, useMemo, useState } from "react";
import { query, useApi, type RunList, type RunRow } from "./api";

export interface Session {
  /** Null until the run list has answered. */
  runs: RunRow[] | null;
  run: RunRow | null;
  runId: string | null;
  /** ISO day, or null for the run's last day. */
  day: string | null;
  /** The day actually shown. */
  asOf: string | null;
  params: URLSearchParams;
  ready: boolean;
  error: ReturnType<typeof useApi<RunList>>["error"];
  reload: () => void;
  set: (changes: Record<string, string | null>) => void;
  /** Path of a per-run endpoint with the session's day, or null when there is no usable run. */
  at: (endpoint: string, extra?: Record<string, string | number | null | undefined>) => string | null;
}

const KEY = "openharvest.run";

function read(): URLSearchParams {
  return new URLSearchParams(typeof location === "undefined" ? "" : location.search);
}

function remembered(): string | null {
  try {
    return localStorage.getItem(KEY);
  } catch {
    return null;
  }
}

/** Keep the sidebar links on the same run and day. */
function carry(params: URLSearchParams): void {
  const keep = new URLSearchParams();
  for (const k of ["run", "day"]) {
    const v = params.get(k);
    if (v) keep.set(k, v);
  }
  const tail = keep.toString() ? "?" + keep.toString() : "";
  for (const a of document.querySelectorAll<HTMLAnchorElement>("a[data-nav]")) {
    a.href = a.pathname + tail;
  }
}

export function useSession(): Session {
  const list = useApi<RunList>("/api/runs");
  const [params, setParams] = useState<URLSearchParams>(() => new URLSearchParams());
  const [mounted, setMounted] = useState(false);

  useEffect(() => {
    const sync = () => setParams(read());
    sync();
    setMounted(true);
    addEventListener("popstate", sync);
    return () => removeEventListener("popstate", sync);
  }, []);

  const runs = list.data?.runs ?? null;
  const run = useMemo(() => {
    if (!runs || !mounted) return null;
    const asked = params.get("run");
    if (asked) return runs.find((r) => r.run_id === asked) ?? null;
    const prior = remembered();
    return (
      runs.find((r) => r.run_id === prior && r.status === "done") ??
      runs.find((r) => r.status === "done") ??
      runs[0] ??
      null
    );
  }, [runs, params, mounted]);

  const runId = params.get("run") ?? run?.run_id ?? null;
  const day = params.get("day");

  useEffect(() => {
    if (!mounted) return;
    carry(runId ? new URLSearchParams({ run: runId, ...(day ? { day } : {}) }) : params);
    if (run?.status === "done") {
      try {
        localStorage.setItem(KEY, run.run_id);
      } catch {
        // Private mode: the address bar still carries the run.
      }
    }
  }, [mounted, runId, day, run, params]);

  const set = useCallback((changes: Record<string, string | null>) => {
    const next = read();
    for (const [k, v] of Object.entries(changes)) {
      if (v === null || v === "") next.delete(k);
      else next.set(k, v);
    }
    const tail = next.toString();
    const to = location.pathname + (tail ? "?" + tail : "");
    // A change of run or day is a step the Back button undoes; anything else
    // (a setting, an open panel) rewrites the current step.
    const step = ("run" in changes || "day" in changes) && to !== location.pathname + location.search;
    if (step) history.pushState(null, "", to);
    else history.replaceState(null, "", to);
    setParams(next);
  }, []);

  const usable = run?.status === "done";
  const at = useCallback(
    (endpoint: string, extra: Record<string, string | number | null | undefined> = {}) =>
      usable && runId ? `/api/runs/${runId}/${endpoint}${query({ day, ...extra })}` : null,
    [usable, runId, day],
  );

  return {
    runs,
    run,
    runId,
    day,
    asOf: day ?? run?.last_day ?? null,
    params,
    ready: mounted && runs !== null,
    error: list.error,
    reload: list.reload,
    set,
    at,
  };
}

/** Address of another screen on the same run and day. */
export function link(screen: string, s: Session, extra: Record<string, string | null> = {}): string {
  return `/${screen}/${query({ run: s.runId, day: s.day, ...extra })}`;
}
