// Pieces more than one screen uses: the account's headline figures, the
// cautions a partial account carries, and column builders.

import type { ReactNode } from "react";
import type { Summary } from "../lib/api";
import { MISSING, dateText, money, moneySigned, pct, pctSigned, plural, tone } from "../lib/format";
import type { Figure } from "../components/Frame";
import { Notice } from "../components/states";

/** A tax convention's name as the screens say it. */
export function conventionText(convention: string): string {
  return convention.replace(/_/g, " ");
}

/** The sixth headline figure: what the realized results have saved in tax, under the run's own convention. */
export function taxSaved(s: Summary): Figure {
  const label = "Tax saved to date";
  if (s.tax_saved === null || s.tax_saved === undefined) {
    return { label, value: MISSING, note: "no tax year has ended yet" };
  }
  // Looking at a day inside a tax year, the saving is that of the years already ended.
  const whole = s.day.slice(0, 4) === String(s.tax_saved_through);
  const carry = s.carry_left ?? 0;
  const note = s.convention === "netted" ? (carry >= 0.5 ? `${money(carry)} loss carried forward` : "no loss carried forward") : `${conventionText(s.convention)}-loss convention`;
  return { label: whole ? label : `Tax saved through ${s.tax_saved_through}`, value: money(s.tax_saved), note };
}

export function accountFigures(s: Summary): Figure[] {
  const realized = s.realized_short + s.realized_long;
  const shortShare = realized !== 0 && Math.sign(s.realized_short) === Math.sign(realized) ? s.realized_short / realized : null;
  return [
    { label: "Account value", value: money(s.value), note: `cash ${money(s.cash)}` },
    { label: "Relative return", value: pctSigned(s.relative), tone: tone(s.relative, 4), note: `growth ratio since ${dateText(s.first_day)}` },
    { label: "Unrealized, short-term", value: moneySigned(s.unrealized_short), tone: tone(s.unrealized_short), note: plural(s.lots_short, "lot") },
    { label: "Unrealized, long-term", value: moneySigned(s.unrealized_long), tone: tone(s.unrealized_long), note: plural(s.lots_long, "lot") },
    {
      label: "Realized to date",
      value: moneySigned(realized),
      tone: tone(realized),
      note: shortShare === null ? `short ${moneySigned(s.realized_short)}, long ${moneySigned(s.realized_long)}` : `${pct(shortShare, 0)} short-term`,
    },
    taxSaved(s),
  ];
}

/** Cautions that belong above any view of the account. Null when there are none. */
export function Cautions({ summary }: { summary: Summary | null }): ReactNode {
  if (!summary) return null;
  const out: ReactNode[] = [];
  if (summary.cash < -0.5) {
    out.push(
      <Notice warn key="cash">
        <b>Cash is negative: {money(summary.cash)}.</b> A withdrawal or a tax payment came due before sales could cover it. The account
        value above already counts the shortfall.
      </Notice>,
    );
  }
  if (summary.unpriced_lots > 0 || summary.stale_lots > 0) {
    out.push(
      <Notice key="price">
        <b>
          {[
            summary.stale_lots > 0 ? `${plural(summary.stale_lots, "lot")} had no price on this day` : "",
            summary.unpriced_lots > 0 ? `${plural(summary.unpriced_lots, "lot")} never had one` : "",
          ]
            .filter(Boolean)
            .join("; ")}
          .
        </b>{" "}
        {summary.stale_lots === 1 ? "It is valued at its last earlier close and cannot be traded today. " : ""}
        {summary.stale_lots > 1 ? "They are valued at their last earlier close and cannot be traded today. " : ""}
        {summary.unpriced_lots > 0 ? "A lot without any price is left out of the value and the unrealized totals." : ""}
      </Notice>,
    );
  }
  return out.length ? <>{out}</> : null;
}

/** Sum of a column over some rows, skipping missing values. */
export function sum(values: ArrayLike<number | null>, rows: ArrayLike<number>): number {
  let s = 0;
  for (let k = 0; k < rows.length; k++) {
    const v = values[rows[k] as number];
    if (v !== null && v !== undefined) s += v;
  }
  return s;
}

/** A row's sector as a label; empty when the risk model gives it none. */
export function sectorName(d: { sector: number[]; sectors: string[] }, i: number): string {
  const k = d.sector[i];
  const name = k === undefined || k < 0 ? undefined : d.sectors[k];
  return name === undefined ? "" : pretty(name);
}

/** A risk-model name as a label: "sector_3" → "Sector 3". */
export function pretty(name: string): string {
  const text = name.replace(/_/g, " ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}
