// Account: where the account stands on a day and how it got there.

import { useMemo, type ReactNode } from "react";
import { AccountFailed, Figures, Frame, blocked, sourceText } from "../components/Frame";
import { TimeSeries } from "../components/TimeSeries";
import { ChartSkeleton, Empty, Failed, Skeleton } from "../components/states";
import { useApi, type Summary, type TaxYears } from "../lib/api";
import { bp, dateText, dollars, int, isoDay, money, moneyShort, pct, pctSigned, span, tone } from "../lib/format";
import { extremes, useSeries } from "../lib/series";
import { useSession } from "../lib/session";
import { Cautions, accountFigures, conventionText } from "./shared";

const LEAD = 230;
const SMALL = 170;
const SUB_RELATIVE = "Relative return: account growth over index growth, less one; percent";
const SUB_GROWTH = "Cumulative time-weighted return, before tax; percent";
const SUB_CASH = "Cash at each close once invested, dollars; below zero is a shortfall";

export default function Account(): ReactNode {
  const session = useSession();
  const usable = session.run?.status === "done";
  const summary = useApi<Summary>(session.at("summary"));
  const years = useApi<TaxYears>(usable ? `/api/runs/${session.runId}/tax-years` : null);
  const series = useSeries(usable ? session.runId : null, ["growth", "relative", "cash", "value"], session.day);

  const s = summary.data;
  const f = series.frame;
  const lines = useMemo(() => {
    if (!f) return null;
    const growth = f.columns.growth ?? [];
    const relative = f.columns.relative ?? [];
    const cashCol = f.columns.cash ?? [];
    const value = f.columns.value ?? [];
    const account = growth.map((g) => (g === null ? null : g - 1));
    const index = growth.map((g, i) => {
      const r = relative[i] ?? null;
      return g === null || r === null ? null : g / (1 + r) - 1;
    });
    // Before the first purchase the whole account is cash: that is funding, not a cash balance,
    // and drawn it would flatten everything after it. The subtitle says so.
    let first = 0;
    while (first < f.t.length - 1 && (cashCol[first] ?? 0) > 0.5 * (value[first] ?? Infinity)) first++;
    const cash = cashCol.map((c, i) => (i < first ? null : c));
    return { account, index, relative, cash };
  }, [f]);

  const stop = blocked(session);
  const source = sourceText(session.run, "Daily closes, before tax.");
  const rel = f && lines ? extremes(f.t, lines.relative) : null;
  const acc = f && lines ? extremes(f.t, lines.account) : null;
  const idx = f && lines ? extremes(f.t, lines.index) : null;
  const cash = f && lines ? extremes(f.t, lines.cash) : null;

  let charts: ReactNode;
  if (series.error) charts = <Failed boxed what="The daily series could not be read." error={series.error} retry={series.reload} />;
  else if (!f || !lines || !rel || !cash || !acc || !idx)
    charts = (
      <>
        <ChartSkeleton height={LEAD} sub={SUB_RELATIVE} source={source} titleLines={2} />
        <div className="cols-2 figs">
          <ChartSkeleton height={SMALL} sub={SUB_GROWTH} />
          <ChartSkeleton height={SMALL} sub={SUB_CASH} />
        </div>
      </>
    );
  else if (f.t.length < 2)
    charts = (
      <Empty boxed title="One day is not a series.">
        The run has a single day up to here, so there is nothing to draw. Choose a later day.
      </Empty>
    );
  else {
    const ahead = rel.last >= 0;
    const start = f.t[0] ?? 0;
    charts = (
      <>
        <TimeSeries
          title={`The account is ${pct(Math.abs(rel.last))} ${ahead ? "ahead of" : "behind"} the index after ${span(rel.lastDay - start)}, before tax; it has ranged from ${pctSigned(rel.min)} to ${pctSigned(rel.max)}`}
          sub={SUB_RELATIVE}
          source={source}
          t={f.t}
          lines={[{ label: "Relative", color: "--series-1", values: lines.relative }]}
          format={(v) => pctSigned(v, 1)}
          read={(v) => pctSigned(v, 2)}
          height={LEAD}
          reset={session.runId}
          zero
          onRange={series.setRange}
        />
        <div className="cols-2 figs">
          <TimeSeries
            title={`Account ${pctSigned(acc.last)}, index ${pctSigned(idx.last)}`}
            sub={SUB_GROWTH}
            t={f.t}
            lines={[
              { label: "Index", color: "--neutral-series", values: lines.index },
              { label: "Account", color: "--series-1", values: lines.account },
            ]}
            format={(v) => pct(v, 0)}
            read={(v) => pctSigned(v, 2)}
            height={SMALL}
            reset={session.runId}
            zero
            onRange={series.setRange}
          />
          <TimeSeries
            title={cash.min < -0.5 ? `Cash fell to ${money(cash.min)} on ${dateText(cash.minDay)}` : `Cash stayed between ${money(cash.min)} and ${money(cash.max)}`}
            sub={SUB_CASH}
            t={f.t}
            lines={[{ label: "Cash", color: "--series-2", values: lines.cash, step: true }]}
            format={moneyShort}
            read={money}
            height={SMALL}
            reset={session.runId}
            zero
            onRange={series.setRange}
          />
        </div>
      </>
    );
  }

  const busy = summary.loading || series.loading || years.loading;
  return (
    <Frame title="Account" session={session} uses={["chart"]} busy={busy} stale={summary.stale || series.stale}>
      {(stop && session.ready) || summary.error ? null : <Figures items={s ? accountFigures(s) : null} />}
      {stop ? (
        stop
      ) : summary.error ? (
        <AccountFailed what="The account could not be rebuilt for this day." error={summary.error} session={session} retry={summary.reload} />
      ) : (
        <div className="scroll">
          <Cautions summary={s} />
          <div className="pad cols-main">
            <div className="stack">{charts}</div>
            <div className="stack">{s ? <Detail s={s} /> : <FactsSkeleton />}</div>
          </div>
          <div className="pad" style={{ paddingTop: 0 }}>
            <section className="sect years">
              <h2>Tax years</h2>
              {years.error ? (
                <Failed boxed what="The tax years could not be read." error={years.error} retry={years.reload} />
              ) : !years.data ? (
                <RowsSkeleton rows={5} />
              ) : (
                <Years y={years.data} asOf={session.asOf} last={session.run?.last_day ?? null} />
              )}
            </section>
          </div>
        </div>
      )}
    </Frame>
  );
}

function RowsSkeleton({ rows }: { rows: number }): ReactNode {
  return (
    <div role="status" aria-label="Loading" style={{ display: "grid", gap: 11, paddingTop: 12, height: rows * 21 + 5, alignContent: "start", overflow: "hidden" }}>
      {Array.from({ length: rows }, (_, k) => (
        <Skeleton key={k} width={`${70 + ((k * 7) % 25)}%`} />
      ))}
    </div>
  );
}

// Rows in each group of the facts list, so the placeholder holds the same room.
const GROUPS = [
  ["Holdings", 5],
  ["Performance, before tax", 7],
  ["Tax", 8],
] as const;

function FactsSkeleton(): ReactNode {
  return (
    <div role="status" aria-label="Loading" className="facts-groups">
      {GROUPS.map(([name, rows]) => (
        <section className="sect" key={name}>
          <h2>{name}</h2>
          <div style={{ display: "grid", gap: 11, paddingTop: 12, height: rows * 21 + 5, alignContent: "start", overflow: "hidden" }}>
            {Array.from({ length: rows }, (_, k) => (
              <Skeleton key={k} width={`${70 + ((k * 7) % 25)}%`} />
            ))}
          </div>
        </section>
      ))}
    </div>
  );
}

function Detail({ s }: { s: Summary }): ReactNode {
  const through = s.tax_saved_through;
  return (
    <div className="facts-groups">
      <section className="sect">
        <h2>Holdings</h2>
        <dl className="facts">
          <dt>Stocks</dt>
          <dd>{money(s.stocks)}</dd>
          <dt>Cash</dt>
          <dd className={s.cash < -0.5 ? "neg" : undefined}>{money(s.cash)}</dd>
          <dt>Names held</dt>
          <dd>{int(s.names)}</dd>
          <dt>Open lots</dt>
          <dd>
            {int(s.lots)}, {int(s.lots_at_loss)} at a loss
          </dd>
          <dt>Contributions less withdrawals</dt>
          <dd>{money(s.flows_in)}</dd>
        </dl>
      </section>
      <section className="sect">
        <h2>Performance, before tax</h2>
        <dl className="facts">
          <dt>Account growth</dt>
          <dd>{pctSigned(s.growth)}</dd>
          <dt>Index growth</dt>
          <dd>{pctSigned(s.index_growth)}</dd>
          <dt>Relative return</dt>
          <dd>{pctSigned(s.relative)}</dd>
          <dt>Tracking error, realized</dt>
          <dd>{s.tracking_error_realized === null ? "too few days" : bp(s.tracking_error_realized, 0) + " a year"}</dd>
          <dt>Tracking error, forecast</dt>
          <dd>{s.tracking_error_forecast === null ? "no decision yet" : bp(s.tracking_error_forecast, 0) + " a year"}</dd>
          <dt>Dividends received</dt>
          <dd>{money(s.dividends)}</dd>
          <dt>Trading costs paid</dt>
          <dd>{money(s.costs)}</dd>
        </dl>
      </section>
      <section className="sect">
        <h2>Tax</h2>
        <dl className="facts">
          <dt>Realized, short-term</dt>
          <dd>{money(s.realized_short)}</dd>
          <dt>Realized, long-term</dt>
          <dd>{money(s.realized_long)}</dd>
          <dt>Losses disallowed as wash sales</dt>
          <dd>{money(s.disallowed)}</dd>
          <dt>Tax paid from the account</dt>
          <dd>{money(s.tax_paid)}</dd>
          <dt>Tax due, not yet paid</dt>
          <dd>{money(s.tax_due)}</dd>
          <dt>{through === null || through === undefined ? "Tax saved" : `Tax saved through ${through}`}</dt>
          <dd>{s.tax_saved === null || s.tax_saved === undefined ? "no tax year ended yet" : money(s.tax_saved)}</dd>
          <dt>Loss carried forward</dt>
          <dd>{s.carry_left === null || s.carry_left === undefined ? "no tax year ended yet" : money(s.carry_left)}</dd>
          <dt>Realized net loss at statutory rates</dt>
          <dd>{money(s.tax_value_of_results)}</dd>
        </dl>
        <p className="fine">
          Tax saved is tax on the dividends alone less the tax this run charged, under its {conventionText(s.convention)} convention. The last line is an upper bound: what
          the realized net loss would be worth if all of it could be used at once.
        </p>
      </section>
    </div>
  );
}

function Years({ y, asOf, last }: { y: TaxYears; asOf: string | null; last: string | null }): ReactNode {
  // The table is the finished run's. Looking at an earlier day, only years that had ended by then are shown.
  const whole = !asOf || asOf === last;
  const cut = Number((asOf ?? "9999").slice(0, 4));
  const rows = y.year.map((_, i) => i).filter((i) => whole || (y.year[i] ?? 0) < cut);
  if (rows.length === 0) {
    return (
      <Empty boxed title="No tax year has closed in this run.">
        {y.n === 0 ? "Tax years appear once the run passes a year end." : `No tax year had ended by ${dateText(asOf)}. Choose a later day, or the run's last day.`}
      </Empty>
    );
  }
  const at = (v: (number | null)[], i: number): number => v[i] ?? 0;
  const total = (v: number[]) => rows.reduce((a, i) => a + at(v, i), 0);
  return (
    <>
      <table className="plain">
        <thead>
          <tr>
            <th className="l" scope="col">Year</th>
            <th scope="col">Short-term<small>net result, $</small></th>
            <th scope="col">Long-term<small>net result, $</small></th>
            <th scope="col">Disallowed<small>wash sales, $</small></th>
            <th scope="col">Dividends<small>$</small></th>
            <th scope="col">Carried in<small>loss, $</small></th>
            <th scope="col">Tax<small>$</small></th>
            <th scope="col">Carried out<small>loss, $</small></th>
            <th scope="col">Settled</th>
            <th className="l" scope="col">Paid from</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((i) => {
            const settled = y.settled[i] ?? null;
            return (
              <tr key={y.year[i]}>
                <th scope="row">{y.year[i]}</th>
                <td className={tone(y.short_term[i])}>{dollars(y.short_term[i])}</td>
                <td className={tone(y.long_term[i])}>{dollars(y.long_term[i])}</td>
                <td>{dollars(y.disallowed[i])}</td>
                <td>{dollars(y.dividends[i])}</td>
                <td>{dollars(y.carry_in[i])}</td>
                <td>{dollars(y.tax[i])}</td>
                <td>{dollars(y.carry_out[i])}</td>
                <td>{settled === null ? "not yet" : isoDay(settled)}</td>
                <td className="l">{settled === null ? "" : y.from_account[i] ? "The account" : "Outside money"}</td>
              </tr>
            );
          })}
          {rows.length > 1 ? (
            <tr className="total">
              <th scope="row">All years</th>
              <td className={tone(total(y.short_term))}>{dollars(total(y.short_term))}</td>
              <td className={tone(total(y.long_term))}>{dollars(total(y.long_term))}</td>
              <td>{dollars(total(y.disallowed))}</td>
              <td>{dollars(total(y.dividends))}</td>
              <td></td>
              <td>{dollars(total(y.tax))}</td>
              <td></td>
              <td></td>
              <td></td>
            </tr>
          ) : null}
        </tbody>
      </table>
      <p className="fine">
        {whole ? "Whole run, to its last day." : `Years that had ended by ${dateText(asOf)}, as the finished run settled them.`} Convention: {conventionText(y.convention)}. Net results are
        gains less losses, so a loss is negative. Tax is what the year was charged; a negative tax is a saving against other income.
      </p>
    </>
  );
}
