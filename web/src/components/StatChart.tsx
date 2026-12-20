// Statistical chart on Observable Plot, under the same style sheet as the
// time series: finding as the title, what and unit as the subtitle, direct
// labels, a source line. Plot draws SVG whose colours are token references
// (var(--series-1)), so a theme switch needs no redraw. Plot and d3 are
// loaded on demand and are not in the initial script.

import { useEffect, useRef, useState, type ReactNode } from "react";
import { figureHeight } from "./states";

type PlotModule = typeof import("@observablehq/plot");
export type PlotOptions = import("@observablehq/plot").PlotOptions;

export interface StatChartProps {
  title: string;
  /** Heading level of the title: 2 on a screen, 3 under a section heading. */
  level?: 2 | 3;
  sub: string;
  /** The source line. Given once a screen, under its first figure. */
  source?: string;
  height: number;
  /** Build the plot for the measured width. Called again when `data` or the width changes. */
  draw: (plot: PlotModule, width: number) => PlotOptions;
  data: unknown;
  /** One sentence for a reader who cannot see the chart. */
  describe: string;
}

/** Defaults every plot starts from: token colours, the type scale, no frame. */
export function base(width: number, height: number): PlotOptions {
  return {
    width,
    height,
    marginTop: 8,
    marginBottom: 28,
    style: { fontFamily: "var(--sans)", fontSize: "12px", color: "var(--text-2)", background: "transparent", overflow: "visible" },
  };
}

export function StatChart({ title, level, sub, source, height, draw, data, describe }: StatChartProps): ReactNode {
  const Title = level === 3 ? "h3" : "h2";
  const host = useRef<HTMLDivElement | null>(null);
  const [plot, setPlot] = useState<PlotModule | null>(null);
  const [width, setWidth] = useState(0);

  useEffect(() => {
    let gone = false;
    void import("@observablehq/plot").then((m) => {
      if (!gone) setPlot(m);
    });
    return () => {
      gone = true;
    };
  }, []);

  useEffect(() => {
    const el = host.current;
    if (!el) return;
    const observer = new ResizeObserver(() => setWidth(Math.round(el.clientWidth)));
    observer.observe(el);
    setWidth(Math.round(el.clientWidth));
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const el = host.current;
    if (!el || !plot || width < 80) return;
    const node = plot.plot({ ...base(width, height), ...draw(plot, width), ariaLabel: title, ariaDescription: describe });
    // One picture with one description: Plot's per-mark labels on plain groups are not valid ARIA.
    const svg = node instanceof SVGSVGElement ? node : node.querySelector("svg");
    svg?.setAttribute("role", "img");
    for (const g of node.querySelectorAll("g[aria-label]")) g.removeAttribute("aria-label");
    el.replaceChildren(node);
    return () => node.remove();
    // draw is a fresh closure each render; data stands for it.
  }, [plot, width, height, data, title, describe]);

  return (
    <figure className="chart" style={{ minHeight: figureHeight(height, false, source !== undefined) }}>
      <Title className="title">{title}</Title>
      <p className="sub">{sub}</p>
      <div className="plot" ref={host} style={{ height }} />
      {source === undefined ? null : <figcaption>{source}</figcaption>}
    </figure>
  );
}
