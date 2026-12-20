// The one place the workbench talks to the API. Types come from the OpenAPI
// schema (npm run types); nothing here restates a payload shape by hand.

import { useCallback, useEffect, useRef, useState } from "react";
import type { components } from "../api/schema";

type S = components["schemas"];
export type RunRow = S["RunRow"];
export type RunList = S["RunList"];
export type RunDetail = S["RunDetail"];
export type Series = S["Series"];
export type Summary = S["Summary"];
export type Lots = S["Lots"];
export type Harvest = S["Harvest"];
export type Rebalance = S["Rebalance"];
export type Drift = S["Drift"];
export type TaxYears = S["TaxYears"];
export type Realizations = S["Realizations"];
export type Trades = S["Trades"];
export type Progress = S["Progress"];

/** A failure the screen can show as it is: what failed and what to do. */
export class ApiFailure extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
    readonly action: string,
  ) {
    super(message);
  }
}

export async function get<T>(path: string, signal?: AbortSignal): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, { signal, headers: { Accept: "application/json" } });
  } catch (cause) {
    if (signal?.aborted) throw cause;
    throw new ApiFailure(
      0,
      "unreachable",
      "The API did not answer.",
      "Start it with: uv run python -m openharvest.api --runs <folder>. Then retry.",
    );
  }
  if (response.ok) return (await response.json()) as T;
  let body: { error?: { code?: string; message?: string; action?: string } } = {};
  try {
    body = await response.json();
  } catch {
    // Not JSON: fall through to the generic message.
  }
  throw new ApiFailure(
    response.status,
    body.error?.code ?? "http_" + response.status,
    body.error?.message ?? `The API answered ${response.status}.`,
    body.error?.action ?? "Retry. If it keeps failing, check the API's log.",
  );
}

export interface Loaded<T> {
  /**
   * The latest answer. Kept while a newer request about the same run is in
   * flight (another day, other settings); dropped at once when the question
   * is about another run, so that two runs are never on screen together.
   */
  data: T | null;
  error: ApiFailure | null;
  /** A request is in flight. With data set, the data shown is the previous answer. */
  loading: boolean;
  /** `data` is the answer to an earlier question and a newer one is in flight. */
  stale: boolean;
  /** Milliseconds the last request took, for the interaction budget. */
  ms: number | null;
  reload: () => void;
}

/** Fetch `path` and keep the answer; null means "nothing to ask yet". */
export function useApi<T>(path: string | null): Loaded<T> {
  const [state, setState] = useState<Omit<Loaded<T>, "reload">>({
    data: null,
    error: null,
    loading: path !== null,
    stale: false,
    ms: null,
  });
  const [tick, setTick] = useState(0);
  const last = useRef<string | null>(null);
  // The path whose answer `state.data` is. While it differs from `path` the
  // data belongs to an earlier question: see `shown` below.
  const answered = useRef<string | null>(null);

  useEffect(() => {
    if (path === null) {
      answered.current = null;
      setState({ data: null, error: null, loading: false, stale: false, ms: null });
      return;
    }
    const control = new AbortController();
    const started = performance.now();
    // The old answer stays, marked stale, only when the new question is the
    // same endpoint of the same run with other parameters.
    const same = last.current !== null && subject(last.current) === subject(path);
    last.current = path;
    if (!same) answered.current = null;
    setState((s) => ({
      data: same ? s.data : null,
      error: null,
      loading: true,
      stale: same && s.data !== null,
      ms: s.ms,
    }));
    get<T>(path, control.signal).then(
      (data) => {
        // An answer that arrives after its question was replaced is dropped.
        if (control.signal.aborted) return;
        answered.current = path;
        setState({ data, error: null, loading: false, stale: false, ms: performance.now() - started });
      },
      (error: unknown) => {
        if (control.signal.aborted) return;
        const failure =
          error instanceof ApiFailure
            ? error
            : new ApiFailure(0, "client", String(error), "Reload the page.");
        answered.current = null;
        setState({ data: null, error: failure, loading: false, stale: false, ms: null });
      },
    );
    return () => control.abort();
  }, [path, tick]);

  const reload = useCallback(() => setTick((t) => t + 1), []);
  // Between a change of `path` and the effect that reacts to it there is one
  // render in which `state` still holds the previous question's answer. For
  // another run that answer must not be drawn even once.
  const shown = keep(state, path, last.current);
  return { ...shown, reload };
}

/** What a request is about: its path without the query. Two runs are two subjects. */
export function subject(path: string): string {
  const q = path.indexOf("?");
  return q < 0 ? path : path.slice(0, q);
}

/** The state to draw for `path` when `state` was built for `held`. */
export function keep<S extends { data: unknown; loading: boolean; stale: boolean; error: unknown }>(
  state: S,
  path: string | null,
  held: string | null,
): S {
  if (path === held) return state;
  if (path === null) return { ...state, data: null, error: null, loading: false, stale: false };
  if (held !== null && subject(held) === subject(path)) {
    return { ...state, error: null, loading: true, stale: state.data !== null };
  }
  return { ...state, data: null, error: null, loading: true, stale: false };
}

/** Query string from the set values only. */
export function query(params: Record<string, string | number | null | undefined>): string {
  const parts: string[] = [];
  for (const [k, v] of Object.entries(params)) {
    if (v === null || v === undefined || v === "") continue;
    parts.push(`${encodeURIComponent(k)}=${encodeURIComponent(String(v))}`);
  }
  return parts.length ? "?" + parts.join("&") : "";
}
