// Observable Plot drawn at build time into static SVG. The study pages ship
// no chart code: each figure is drawn twice, for a wide and a narrow column,
// and a media query shows one. Colours are token references
// (var(--series-1)), so the theme switch needs no redraw, as in the
// workbench's StatChart, whose defaults (base) every figure starts from.

import * as Plot from "@observablehq/plot";
import { parseHTML } from "linkedom";
import { base } from "../components/StatChart";

export type Options = Plot.PlotOptions;
export type Draw = (plot: typeof Plot, width: number) => Options;

/** The column widths a figure is drawn for: the article column, and a phone. */
export const WIDE = 680;
export const NARROW = 340;

let counter = 0;

/** One SVG string. `label` and `describe` give it one accessible name and description. */
export function svg(draw: Draw, width: number, height: number, label: string, describe: string): string {
  const { document } = parseHTML("<!doctype html><html><body></body></html>");
  const node = Plot.plot({ ...base(width, height), ...draw(Plot, width), document, ariaLabel: label, ariaDescription: describe } as Options);
  const el = (node.tagName.toLowerCase() === "svg" ? node : node.querySelector("svg")) as unknown as Element;
  el.setAttribute("role", "img");
  // Plot's per-mark labels on plain groups are not valid ARIA; the figure has one description.
  for (const g of el.querySelectorAll("g[aria-label]")) g.removeAttribute("aria-label");
  // Plot names its scoped style class by a random-free counter per document; keep ids unique per page.
  const out = el.outerHTML.replace(/plot-[0-9a-f]{6}/g, () => `plot-s${(counter += 1)}`);
  return stripStyle(out);
}

/** Plot puts a small default style sheet in every SVG; the study's own CSS covers it. */
function stripStyle(s: string): string {
  return s.replace(/<style>[\s\S]*?<\/style>/, "");
}

/** Symmetric domain around zero that holds every value, with a little room. */
export function around(values: (number | null | undefined)[], pad = 0.08): [number, number] {
  const kept = values.filter((v): v is number => v !== null && v !== undefined && Number.isFinite(v));
  const lo = Math.min(0, ...kept);
  const hi = Math.max(0, ...kept);
  const span = hi - lo || 1;
  return [lo - span * pad, hi + span * pad];
}
