// Daily series for charts. The server reduces a run to about one bucket per
// pixel, keeping each bucket's first, last, lowest and highest row. When the
// reader zooms, the visible range is asked for again at full pixel
// resolution and spliced into the overview, so there is always a line
// everywhere and full detail where the reader is looking.

import { useMemo, useState } from "react";
import { query, useApi, type Series } from "./api";

export interface Frame {
  t: number[];
  columns: Record<string, (number | null)[]>;
}

/** The overview with its rows inside the detail's span replaced by the detail's rows. */
export function splice(overview: Frame, detail: Frame | null): Frame {
  if (!detail || detail.t.length === 0) return overview;
  const lo = detail.t[0] as number;
  const hi = detail.t[detail.t.length - 1] as number;
  let a = 0;
  while (a < overview.t.length && (overview.t[a] as number) < lo) a++;
  let b = a;
  while (b < overview.t.length && (overview.t[b] as number) <= hi) b++;
  const columns: Record<string, (number | null)[]> = {};
  for (const [name, values] of Object.entries(overview.columns)) {
    const inner = detail.columns[name] ?? new Array<number | null>(detail.t.length).fill(null);
    columns[name] = [...values.slice(0, a), ...inner, ...values.slice(b)];
  }
  return { t: [...overview.t.slice(0, a), ...detail.t, ...overview.t.slice(b)], columns };
}

export interface Range {
  start: number;
  end: number;
  px: number;
}

const DAY_MS = 86_400_000;
const iso = (day: number) => new Date(day * DAY_MS).toISOString().slice(0, 10);

export interface SeriesState {
  frame: Frame | null;
  meta: Series | null;
  error: ReturnType<typeof useApi<Series>>["error"];
  loading: boolean;
  /** The frame answers an earlier question about the same run. */
  stale: boolean;
  reload: () => void;
  /** Hand this to a chart's onRange. */
  setRange: (range: Range | null) => void;
}

/** Columns of a run's daily series, refined to the range a chart is zoomed to. */
export function useSeries(runId: string | null, names: string[], end: string | null, px = 1200): SeriesState {
  const [range, setRange] = useState<(Range & { run: string }) | null>(null);
  const cols = names.join(",");
  const overview = useApi<Series>(runId ? `/api/runs/${runId}/series${query({ columns: cols, px, end })}` : null);
  const reduced = overview.data !== null && overview.data.n < overview.data.rows;
  const live = range && range.run === runId && reduced ? range : null;
  const detail = useApi<Series>(
    live && runId
      ? `/api/runs/${runId}/series${query({ columns: cols, px: Math.min(4000, Math.max(200, live.px)), start: iso(live.start), end: end && end < iso(live.end) ? end : iso(live.end) })}`
      : null,
  );
  const frame = useMemo(() => {
    if (!overview.data) return null;
    return splice(overview.data, live && detail.data ? detail.data : null);
  }, [overview.data, detail.data, live]);
  return {
    frame,
    meta: overview.data,
    error: overview.error,
    loading: overview.loading,
    stale: overview.stale,
    reload: overview.reload,
    setRange: (r) => setRange(r && runId ? { ...r, run: runId } : null),
  };
}

/** Lowest and highest value of a column and the days they fell on. */
export function extremes(t: number[], values: (number | null)[]): { min: number; minDay: number; max: number; maxDay: number; last: number; lastDay: number } | null {
  let out: { min: number; minDay: number; max: number; maxDay: number; last: number; lastDay: number } | null = null;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    const day = t[i];
    if (v === null || v === undefined || day === undefined) continue;
    if (!out) out = { min: v, minDay: day, max: v, maxDay: day, last: v, lastDay: day };
    if (v < out.min) {
      out.min = v;
      out.minDay = day;
    }
    if (v > out.max) {
      out.max = v;
      out.maxDay = day;
    }
    out.last = v;
    out.lastDay = day;
  }
  return out;
}
