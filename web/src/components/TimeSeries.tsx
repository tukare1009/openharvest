// Time-series chart on uPlot, with the chart style sheet from docs/ui.md
// applied once here so no screen can forget part of it:
//
//   a title that states the finding and a subtitle that says what is drawn
//   and in what unit; one value axis with its unit on every tick; series
//   named at their right-hand end in their own colour, no legend box; a grey
//   reference series; horizontal gridlines lighter than the data; no frame;
//   a source line naming the run.
//
// Colours are read from the tokens of the element the chart sits in, so the
// same component draws right in either theme and on the reference page's
// side-by-side panels. uPlot is loaded on demand: it is not in the initial
// script.

import { useEffect, useRef, type ReactNode } from "react";
import type uPlot from "uplot";
import { isoDay } from "../lib/format";
import { figureHeight } from "./states";

export interface Line {
  label: string;
  /** Token name: "--series-1" … "--series-4", or "--neutral-series" for a reference. */
  color: string;
  values: ArrayLike<number | null>;
  /** Drawn as steps: for a level that holds between decisions. */
  step?: boolean;
}

export interface TimeSeriesProps {
  title: string;
  /** Heading level of the title: 2 on a screen, 3 under a section heading. */
  level?: 2 | 3;
  sub: string;
  /** The source line. Given once a screen, under its first figure. */
  source?: string;
  /** Days since 1970-01-01, ascending. */
  t: ArrayLike<number>;
  lines: Line[];
  /** Tick and readout text for a value, unit included. */
  format: (v: number) => string;
  /** Readout text for a value, where it should be finer than a tick. */
  read?: (v: number) => string;
  height?: number;
  /** Changes when the chart shows something else (another run): the view resets. */
  reset: unknown;
  /** Draw a rule at zero. */
  zero?: boolean;
  /** The visible range after a zoom or pan settles; null for the whole series. */
  onRange?: (range: { start: number; end: number; px: number } | null) => void;
}

const DAY = 86_400;
/** Length of the colour stroke before a direct label, CSS px. */
const SWATCH = 10;

function token(el: Element, name: string): string {
  return getComputedStyle(el).getPropertyValue(name).trim();
}

function columns(t: ArrayLike<number>, lines: Line[]): uPlot.AlignedData {
  const x = new Float64Array(t.length);
  for (let i = 0; i < t.length; i++) x[i] = (t[i] as number) * DAY;
  const ys = lines.map((l) => {
    const y = new Array<number | null>(l.values.length);
    for (let i = 0; i < y.length; i++) {
      const v = l.values[i];
      y[i] = v === null || v === undefined || Number.isNaN(v) ? null : v;
    }
    return y;
  });
  return [x, ...ys] as uPlot.AlignedData;
}

export function TimeSeries(props: TimeSeriesProps): ReactNode {
  const { title, sub, source, t, lines, format, reset, zero, onRange } = props;
  const Title = props.level === 3 ? "h3" : "h2";
  const fine = props.read ?? format;
  const height = props.height ?? 240;
  const host = useRef<HTMLDivElement | null>(null);
  const read = useRef<HTMLParagraphElement | null>(null);
  const plot = useRef<uPlot | null>(null);
  const live = useRef({ t, lines, format, fine, onRange, reset });
  const shape = lines.map((l) => `${l.label}|${l.color}|${l.step ? 1 : 0}`).join(",");

  // Latest props for the hooks uPlot calls outside React's render.
  const wasReset = live.current.reset !== reset;
  live.current = { t, lines, format, fine, onRange, reset };

  useEffect(() => {
    const el = host.current;
    if (!el) return;
    let gone = false;
    let u: uPlot | null = null;
    let timer = 0;
    const cleanup: (() => void)[] = [];

    const readout = (idx: number | null | undefined) => {
      const node = read.current;
      if (!node || !u) return;
      const { lines: ls, fine: f } = live.current;
      const data = u.data;
      const xs = data[0];
      let i = idx ?? -1;
      if (i < 0) {
        const max = u.scales.x?.max ?? Infinity;
        i = xs.length - 1;
        while (i > 0 && (xs[i] as number) > max) i--;
      }
      const x = xs[i];
      if (i < 0 || x === undefined) {
        node.textContent = "";
        return;
      }
      const parts = ls.map((l, k) => {
        const v = data[k + 1]?.[i];
        return `${l.label} ${v === null || v === undefined ? "no value" : f(v)}`;
      });
      node.textContent = `${isoDay(Math.round(x / DAY))}  ·  ${parts.join("  ·  ")}`;
    };

    const build = async () => {
      const { default: UPlot } = await import("uplot");
      if (gone) return;
      const text2 = token(el, "--text-2");
      const rule = token(el, "--rule");
      const strong = token(el, "--rule-strong");
      const font = `12px ${token(el, "--sans")}`;
      const bold = `500 12px ${token(el, "--sans")}`;
      // uPlot tracks the device pixel ratio as it changes (zoom, another monitor).
      const px = () => UPlot.pxRatio || devicePixelRatio || 1;

      const probe = document.createElement("canvas").getContext("2d");
      let gutter = 24;
      if (probe) {
        probe.font = bold;
        for (const l of live.current.lines) gutter = Math.max(gutter, probe.measureText(l.label).width + 14 + SWATCH + 5);
      }

      const labels = (p: uPlot) => {
        const ctx = p.ctx;
        const x1 = p.scales.x?.max ?? Infinity;
        const marks: { y: number; label: string; color: string }[] = [];
        live.current.lines.forEach((l, k) => {
          const ys = p.data[k + 1];
          const xs = p.data[0];
          if (!ys) return;
          let i = ys.length - 1;
          while (i >= 0 && ((xs[i] as number) > x1 || ys[i] === null || ys[i] === undefined)) i--;
          if (i < 0) return;
          marks.push({ y: p.valToPos(ys[i] as number, "y", true), label: l.label, color: token(el, l.color) });
        });
        marks.sort((a, b) => a.y - b.y);
        const ratio = px();
        const gap = 14 * ratio;
        // Labels that would overprint are pushed apart: down from the top, then back up from the floor.
        let above: { y: number } | null = null;
        for (const m of marks) {
          if (above && m.y - above.y < gap) m.y = above.y + gap;
          above = m;
        }
        let limit = p.bbox.top + p.bbox.height;
        for (let k = marks.length - 1; k >= 0; k--) {
          const m = marks[k];
          if (!m) continue;
          if (m.y > limit) m.y = limit;
          limit = m.y - gap;
        }
        ctx.save();
        ctx.font = `500 ${12 * ratio}px ${token(el, "--sans")}`;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        // The name in the text colour, which is readable on both grounds; the
        // series colour as a short stroke beside it, as thick as the line.
        const left = p.bbox.left + p.bbox.width + 8 * ratio;
        for (const m of marks) {
          ctx.fillStyle = m.color;
          ctx.fillRect(left, Math.round(m.y - ratio), SWATCH * ratio, 2 * ratio);
          ctx.fillStyle = text2;
          ctx.fillText(m.label, left + (SWATCH + 5) * ratio, m.y);
        }
        if (zero && (p.scales.y?.min ?? 0) < 0 && (p.scales.y?.max ?? 0) > 0) {
          const y = Math.round(p.valToPos(0, "y", true)) + 0.5;
          ctx.strokeStyle = strong;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(p.bbox.left, y);
          ctx.lineTo(p.bbox.left + p.bbox.width, y);
          ctx.stroke();
        }
        ctx.restore();
      };

      const full = () => {
        const xs = u?.data[0];
        return xs && xs.length ? ([xs[0] as number, xs[xs.length - 1] as number] as const) : null;
      };
      const view = (min: number, max: number) => {
        const f = full();
        if (!u || !f) return;
        const width = Math.min(Math.max(max - min, 5 * DAY), f[1] - f[0]);
        let lo = Math.max(f[0], Math.min(min, f[1] - width));
        if (!Number.isFinite(lo)) lo = f[0];
        u.setScale("x", { min: lo, max: lo + width });
      };

      const opts: uPlot.Options = {
        width: Math.max(el.clientWidth, 120),
        height,
        tzDate: (ts) => UPlot.tzDate(new Date(ts * 1e3), "UTC"),
        padding: [8, gutter, 0, 0],
        legend: { show: false },
        cursor: {
          y: false,
          points: { size: 6, width: 1.5 },
          drag: { x: true, y: false, setScale: true },
          bind: {
            mousedown: (p, _target, handler) => (event: MouseEvent) => {
              if (!event.shiftKey) return handler(event);
              const x0 = event.clientX;
              const min0 = p.scales.x?.min as number;
              const max0 = p.scales.x?.max as number;
              const per = (max0 - min0) / p.over.clientWidth;
              const drag = (e: MouseEvent) => view(min0 - (e.clientX - x0) * per, max0 - (e.clientX - x0) * per);
              const drop = () => {
                removeEventListener("mousemove", drag);
                removeEventListener("mouseup", drop);
              };
              addEventListener("mousemove", drag);
              addEventListener("mouseup", drop);
              return null;
            },
          },
        },
        scales: { x: { time: true }, y: { auto: true } },
        axes: [
          { stroke: text2, font, grid: { show: false }, ticks: { show: true, stroke: strong, width: 1, size: 4 }, gap: 4, size: 40 },
          {
            stroke: text2,
            font,
            grid: { stroke: rule, width: 1 },
            ticks: { show: false },
            gap: 6,
            size: (p, values) => {
              if (!values) return 48;
              const ratio = px();
              p.ctx.font = `${12 * ratio}px ${token(el, "--sans")}`;
              let w = 0;
              for (const v of values) w = Math.max(w, p.ctx.measureText(v).width);
              return Math.ceil(w / ratio) + 10;
            },
            values: (_p, ticks) => ticks.map((v) => live.current.format(v)),
          },
        ],
        series: [
          {},
          ...live.current.lines.map((l) => ({
            label: l.label,
            stroke: token(el, l.color),
            width: l.color === "--neutral-series" ? 1.25 : 1.75,
            spanGaps: true,
            points: { show: false },
            paths: l.step ? UPlot.paths.stepped?.({ align: 1 }) : undefined,
          })),
        ],
        hooks: {
          draw: [labels],
          setCursor: [(p) => readout(p.cursor.idx)],
          setScale: [
            (p, key) => {
              if (key !== "x") return;
              readout(null);
              clearTimeout(timer);
              timer = window.setTimeout(() => {
                const f = full();
                const cb = live.current.onRange;
                if (!f || !cb) return;
                const min = p.scales.x?.min as number;
                const max = p.scales.x?.max as number;
                const whole = min <= f[0] && max >= f[1];
                cb(whole ? null : { start: Math.floor(min / DAY), end: Math.ceil(max / DAY), px: Math.round(p.over.clientWidth) });
              }, 160);
            },
          ],
        },
      };

      u = new UPlot(opts, columns(live.current.t, live.current.lines), el);
      plot.current = u;
      readout(null);

      const size = new ResizeObserver(() => {
        if (u && el.clientWidth > 0 && Math.abs(el.clientWidth - u.width) > 1) u.setSize({ width: el.clientWidth, height });
      });
      size.observe(el);
      cleanup.push(() => size.disconnect());

      const wheel = (event: WheelEvent) => {
        if (!u || !event.ctrlKey) return;
        event.preventDefault();
        const min = u.scales.x?.min as number;
        const max = u.scales.x?.max as number;
        const at = u.posToVal(event.clientX - u.over.getBoundingClientRect().left, "x");
        const k = event.deltaY > 0 ? 1.25 : 0.8;
        view(at - (at - min) * k, at + (max - at) * k);
      };
      el.addEventListener("wheel", wheel, { passive: false });
      cleanup.push(() => el.removeEventListener("wheel", wheel));

      const key = (event: KeyboardEvent) => {
        if (!u || event.ctrlKey || event.metaKey || event.altKey) return;
        const min = u.scales.x?.min as number;
        const max = u.scales.x?.max as number;
        const w = max - min;
        const f = full();
        if (event.key === "ArrowLeft") view(min - w * 0.1, max - w * 0.1);
        else if (event.key === "ArrowRight") view(min + w * 0.1, max + w * 0.1);
        else if (event.key === "+" || event.key === "=") view(min + w * 0.125, max - w * 0.125);
        else if (event.key === "-" || event.key === "_") view(min - w * 0.167, max + w * 0.167);
        else if (event.key === "0" && f) u.setScale("x", { min: f[0], max: f[1] });
        else return;
        event.preventDefault();
        event.stopPropagation();
      };
      el.addEventListener("keydown", key);
      cleanup.push(() => el.removeEventListener("keydown", key));
    };

    void build();
    // A theme switch changes every colour: rebuild with the new tokens.
    const themed = new MutationObserver(() => {
      const range = u ? ([u.scales.x?.min, u.scales.x?.max] as const) : null;
      u?.destroy();
      cleanup.splice(0).forEach((f) => f());
      void build().then(() => {
        if (u && range && range[0] != null && range[1] != null) u.setScale("x", { min: range[0], max: range[1] });
      });
    });
    themed.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });

    return () => {
      gone = true;
      clearTimeout(timer);
      themed.disconnect();
      cleanup.forEach((f) => f());
      u?.destroy();
      plot.current = null;
    };
    // The plot is rebuilt only when its shape changes; data goes in below.
  }, [shape, height, zero]);

  useEffect(() => {
    const u = plot.current;
    if (!u) return;
    const min = u.scales.x?.min;
    const max = u.scales.x?.max;
    const data = columns(t, lines);
    if (wasReset || min == null || max == null) {
      u.setData(data);
    } else {
      // Finer data for the same view: keep the range the reader chose.
      u.setData(data, false);
      u.setScale("x", { min, max });
    }
  }, [t, lines]);

  return (
    <figure className="chart" style={{ minHeight: figureHeight(height, true, source !== undefined) }}>
      <Title className="title">{title}</Title>
      <p className="sub">{sub}</p>
      <p className="read" ref={read} aria-hidden="true" />
      <div
        className="plot"
        ref={host}
        style={{ height }}
        tabIndex={0}
        role="group"
        aria-roledescription="chart"
        aria-label={`${title}. ${sub}. Arrow keys pan, plus and minus zoom, zero shows the whole run.`}
      />
      {source === undefined ? null : <figcaption>{source}</figcaption>}
    </figure>
  );
}
