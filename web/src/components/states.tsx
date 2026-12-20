// The four states every view has besides "loaded": loading, empty, error and
// partial. Loading reserves the layout it will fill; empty says why and what
// to do; an error says what failed and what to do, with a button that does
// it; partial data says what is missing, above the data that is there.

import type { ReactNode } from "react";
import type { ApiFailure } from "../lib/api";

export function Skeleton({ width, height = 10 }: { width: number | string; height?: number }): ReactNode {
  return <span className="skel" style={{ width, height }} />;
}

/** Placeholder rows for a table that is loading: same header and row heights as the table. */
export function TableSkeleton({ rows = 14, label = "Loading" }: { rows?: number; label?: string }): ReactNode {
  return (
    <div className="scroll" role="status" aria-label={label}>
      <div className="skel-rows">
        {Array.from({ length: rows }, (_, k) => (
          <i key={k} />
        ))}
      </div>
    </div>
  );
}

/**
 * Height of a chart figure around a plot of `plot` px when its title,
 * subtitle and source each take one line: title 18, subtitle 20, readout 20,
 * 8 above the plot, and 24 for the source line when there is one.
 */
export function figureHeight(plot: number, readout: boolean, caption = true): number {
  return plot + 46 + (readout ? 20 : 0) + (caption ? 25 : 0);
}

/**
 * The room a chart will take: the chart's own subtitle and source line, set
 * as the chart sets them, so that text which wraps in a narrow column takes
 * the same lines before and after the data arrives.
 */
export function ChartSkeleton({ height, readout = true, sub = "\u00a0", source, titleLines = 1 }: { height: number; readout?: boolean; sub?: string; source?: string; titleLines?: number }): ReactNode {
  return (
    <div role="status" aria-label="Loading chart" className="chart-wait">
      <figure className="chart" style={{ minHeight: figureHeight(height, readout, source !== undefined) }}>
        <div className="title" style={{ minHeight: `${titleLines * 1.3}em` }}>
          <Skeleton width="46%" height={12} />
        </div>
        <p className="sub">{sub}</p>
        {readout ? <p className="read">{"\u00a0"}</p> : null}
        <div className="plot">
          <Skeleton width="100%" height={height} />
        </div>
        {source === undefined ? null : <figcaption>{source}</figcaption>}
      </figure>
    </div>
  );
}

export interface EmptyProps {
  title: string;
  children: ReactNode;
  action?: ReactNode;
  boxed?: boolean;
}

export function Empty({ title, children, action, boxed }: EmptyProps): ReactNode {
  return (
    <div className={`state${boxed ? " boxed" : ""}`}>
      <strong>{title}</strong>
      <p>{children}</p>
      {action}
    </div>
  );
}

export interface FailedProps {
  what: string;
  error: ApiFailure;
  retry?: () => void;
  boxed?: boolean;
}

export function Failed({ what, error, retry, boxed }: FailedProps): ReactNode {
  return (
    <div className={`state err${boxed ? " boxed" : ""}`} role="alert">
      <strong>{what}</strong>
      <p>{error.message}</p>
      <p>{error.action}</p>
      {retry ? (
        <button type="button" className="btn" onClick={retry}>
          Retry
        </button>
      ) : null}
    </div>
  );
}

/** A line above data that is incomplete or needs a caution. */
export function Notice({ warn, children }: { warn?: boolean; children: ReactNode }): ReactNode {
  return (
    <p className={`notice${warn ? " warn" : ""}`} role="status">
      {children}
    </p>
  );
}
