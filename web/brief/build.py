"""Build the design brief page from real engine output on the synthetic market.

    uv run python web/brief/build.py

Writes ``web/brief/index.html`` next to ``brief.css``. Every number on the page
comes from the run below; nothing is typed in by hand.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from pathlib import Path

import numpy as np

from openharvest import Ledger
from openharvest.lotbook import apply_trades, export_lots
from openharvest.smoke import ThresholdOptimizer
from openharvest.synthetic import make_market

HERE = Path(__file__).parent
MINUS = "−"
SECTORS = (
    "Technology",
    "Health care",
    "Financials",
    "Industrials",
    "Consumer",
    "Energy",
    "Utilities",
    "Materials",
)


# ---------- number formats ----------


def money(x: float, places: int = 0) -> str:
    return f"{MINUS if x < 0 else ''}${abs(x):,.{places}f}"


def signed_money(x: float) -> str:
    return f"{MINUS if x < 0 else '+'}${abs(x):,.0f}"


def pct(x: float, places: int = 1) -> str:
    return f"{MINUS if x < 0 else '+'}{abs(x) * 100:.{places}f}%"


def short_date(d: date) -> str:
    return f"{d.day} {d:%b %Y}"


# ---------- the run ----------


@dataclass(frozen=True)
class LotRow:
    lot: int
    symbol: str
    sector: str
    acquired: date
    age: int
    to_long: int
    shares: float
    cost: float
    price: float
    value: float
    gain: float
    status: str


@dataclass(frozen=True)
class Run:
    dates: list[date]
    value: list[float]
    index: list[float]
    years: list[int]
    short_loss: list[float]
    long_loss: list[float]
    lots: list[LotRow]
    cash: float
    tax_value: float
    realized_short: float
    realized_long: float
    wash_sales: int
    seed: int
    n_stocks: int


def run(n_stocks: int = 100, n_days: int = 1260, seed: int = 0, step: int = 5) -> Run:
    market = make_market(n_stocks, n_days, seed=seed)
    optimizer = ThresholdOptimizer(0.10)
    ledger = Ledger()
    cash = Fraction(1_000_000)
    dates, value, index = [], [], []
    for day in range(0, n_days, step):
        prices = market.prices[day]
        book = export_lots(ledger, market.symbols, market.dates[day])
        trades = optimizer.propose(
            book=book,
            risk=market.risk(day),
            target=market.weights(day),
            prices=prices,
            cash=float(cash),
        )
        cash += apply_trades(ledger, book, trades, prices, cash=cash)
        after = export_lots(ledger, market.symbols, market.dates[day])
        dates.append(market.dates[day])
        value.append(float(cash) + float(after.position() @ prices))
        index.append(float(market.weights(0) @ (prices / market.prices[0])) * 1_000_000)

    rates = optimizer.rates
    years = sorted({r.sold.year for r in ledger.realizations})
    short = [0.0] * len(years)
    long = [0.0] * len(years)
    for r in ledger.realizations:
        (long if r.long_term else short)[years.index(r.sold.year)] += float(r.recognized)
    tax_value = -(sum(short) * float(rates.short_term) + sum(long) * float(rates.long_term))

    last_day = dates[-1]
    last = market.prices[(len(dates) - 1) * step]
    final = export_lots(ledger, market.symbols, last_day)
    rows = []
    for k in range(final.n_lots):
        i = int(final.stock[k])
        symbol = market.symbols[i]
        shares = float(final.shares[k])
        basis = float(final.basis[k])
        blocked = ledger.buy_blocked_until(symbol, last_day)
        status = ""
        if bool(final.is_replacement[k]):
            status = "Replacement lot"
        elif blocked is not None:
            status = f"Buy blocked to {blocked.day} {blocked:%b}"
        rows.append(
            LotRow(
                lot=int(final.lot_id[k]),
                symbol=symbol,
                sector=SECTORS[int(market.sectors[i]) % len(SECTORS)],
                acquired=last_day.fromordinal(last_day.toordinal() - int(final.age_days[k])),
                age=int(final.age_days[k]),
                to_long=int(final.days_to_long_term[k]),
                shares=shares,
                cost=basis / shares,
                price=float(last[i]),
                value=shares * float(last[i]),
                gain=shares * float(last[i]) - basis,
                status=status,
            )
        )
    return Run(
        dates=dates,
        value=value,
        index=index,
        years=years,
        short_loss=short,
        long_loss=long,
        lots=rows,
        cash=float(cash),
        tax_value=tax_value,
        realized_short=sum(short),
        realized_long=sum(long),
        wash_sales=sum(1 for x in ledger.realizations if x.disallowed > 0),
        seed=seed,
        n_stocks=n_stocks,
    )


# ---------- charts (inline SVG, styled by the page's tokens) ----------


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    span = hi - lo
    raw = span / n
    mag = 10 ** np.floor(np.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10)), key=lambda s: abs(s - raw))
    first = np.ceil(lo / step) * step
    return [float(v) for v in np.arange(first, hi + step * 0.01, step)]


def tracking_chart(r: Run) -> str:
    w, h, left, right, top, bottom = 720, 300, 44, 96, 30, 28
    diff = np.array(r.value) / np.array(r.index) - 1
    x0, x1 = r.dates[0].toordinal(), r.dates[-1].toordinal()
    lo, hi = min(diff.min(), -0.002), max(diff.max(), 0.002)
    pad = (hi - lo) * 0.08
    lo, hi = lo - pad, hi + pad

    def sx(d: date) -> float:
        return left + (d.toordinal() - x0) / (x1 - x0) * (w - left - right)

    def sy(v: float) -> float:
        return top + (hi - v) / (hi - lo) * (h - top - bottom)

    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Line chart of tracking difference">']
    for t in nice_ticks(lo, hi):
        cls = "zero" if abs(t) < 1e-12 else "grid"
        out.append(
            f'<line class="{cls}" x1="{left}" x2="{w - right}" y1="{sy(t):.1f}" y2="{sy(t):.1f}"/>'
        )
        label = "0" if abs(t) < 1e-12 else pct(t)
        out.append(f'<text x="{left - 8}" y="{sy(t) + 4:.1f}" text-anchor="end">{label}</text>')
    for year in range(r.dates[0].year + 1, r.dates[-1].year + 1):
        x = sx(date(year, 1, 1))
        out.append(
            f'<line class="axis" x1="{x:.1f}" x2="{x:.1f}" y1="{h - bottom}" y2="{h - bottom + 5}"/>'
        )
        out.append(f'<text x="{x:.1f}" y="{h - 6}" text-anchor="middle">{year}</text>')
    pts = " ".join(f"{sx(d):.1f},{sy(float(v)):.1f}" for d, v in zip(r.dates, diff, strict=True))
    out.append(f'<polyline class="line s1" points="{pts}"/>')
    end_x, end_y = sx(r.dates[-1]), sy(float(diff[-1]))
    out.append(f'<circle class="f1" cx="{end_x:.1f}" cy="{end_y:.1f}" r="3"/>')
    out.append(
        f'<text class="l1" x="{end_x + 8:.1f}" y="{end_y + 4:.1f}">Account {pct(float(diff[-1]))}</text>'
    )
    out.append(f'<text class="ln" x="{w - right + 8}" y="{sy(0) + 4:.1f}">Index</text>')
    worst = int(np.argmax(np.abs(diff)))
    wx, wy = sx(r.dates[worst]), sy(float(diff[worst]))
    up = diff[worst] > 0
    out.append(
        f'<line class="axis" x1="{wx:.1f}" x2="{wx:.1f}" y1="{wy:.1f}" y2="{wy + (-18 if up else 18):.1f}"/>'
    )
    out.append(
        f'<text class="note" x="{wx:.1f}" y="{wy + (-24 if up else 32):.1f}" text-anchor="middle">'
        f"Widest gap, {pct(float(diff[worst]))} on {short_date(r.dates[worst])}</text>"
    )
    out.append("</svg>")
    return "".join(out)


def loss_chart(r: Run) -> str:
    w, h, left, right, top, bottom = 720, 260, 52, 16, 22, 28
    totals = [-(s + lg) for s, lg in zip(r.short_loss, r.long_loss, strict=True)]
    hi = max(totals) * 1.12
    slot = (w - left - right) / len(r.years)
    bar = min(56.0, slot * 0.42)

    def sy(v: float) -> float:
        return top + (hi - v) / hi * (h - top - bottom)

    out = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Bar chart of losses realized by year">'
    ]
    for t in nice_ticks(0, hi, 4):
        cls = "zero" if t == 0 else "grid"
        out.append(
            f'<line class="{cls}" x1="{left}" x2="{w - right}" y1="{sy(t):.1f}" y2="{sy(t):.1f}"/>'
        )
        out.append(
            f'<text x="{left - 8}" y="{sy(t) + 4:.1f}" text-anchor="end">{t / 1000:,.0f}</text>'
        )
    for i, year in enumerate(r.years):
        x = left + slot * i + (slot - bar) / 2
        s, lg = -r.short_loss[i], -r.long_loss[i]
        out.append(
            f'<rect class="f1" x="{x:.1f}" y="{sy(s):.1f}" width="{bar:.1f}" height="{sy(0) - sy(s):.1f}"/>'
        )
        out.append(
            f'<rect class="f2" x="{x:.1f}" y="{sy(s + lg):.1f}" width="{bar:.1f}" height="{sy(s) - sy(s + lg):.1f}"/>'
        )
        out.append(
            f'<text class="note" x="{x + bar / 2:.1f}" y="{sy(s + lg) - 6:.1f}" text-anchor="middle">'
            f"{(s + lg) / 1000:,.1f}</text>"
        )
        out.append(f'<text x="{x + bar / 2:.1f}" y="{h - 6}" text-anchor="middle">{year}</text>')
        if i == 0:
            lx = x + bar + 8
            out.append(f'<text class="l1" x="{lx:.1f}" y="{sy(s / 2) + 4:.1f}">Short-term</text>')
            if lg > 0:
                out.append(
                    f'<text class="l2" x="{lx:.1f}" y="{sy(s + lg / 2) + 4:.1f}">Long-term</text>'
                )
    if r.long_loss[0] == 0:
        first_long = next(i for i, v in enumerate(r.long_loss) if v < 0)
        x = left + slot * first_long + (slot - bar) / 2 + bar + 8
        y = sy(-r.short_loss[first_long] - r.long_loss[first_long] / 2) + 4
        out.append(f'<text class="l2" x="{x:.1f}" y="{y:.1f}">Long-term</text>')
    out.append("</svg>")
    return "".join(out)


# ---------- page parts ----------


def swatches(theme: str, label: str) -> str:
    names = [
        ("--ground", "Ground"),
        ("--surface", "Surface"),
        ("--sunken", "Sunken"),
        ("--rule", "Rule"),
        ("--rule-strong", "Strong rule"),
        ("--text", "Text"),
        ("--text-2", "Secondary text"),
        ("--text-3", "Tertiary text"),
        ("--accent", "Accent"),
        ("--gain", "Gain"),
        ("--loss", "Loss"),
        ("--series-2", "Second series"),
        ("--series-4", "Fourth series"),
    ]
    rows = "".join(
        f'<div class="sw"><i style="background:var({v})"></i><code>{v}</code><span>{n}</span></div>'
        for v, n in names
    )
    return f'<div class="theme-{theme}"><h4>{label}</h4>{rows}</div>'


def lots_table(r: Run, n: int = 22) -> str:
    rows = sorted(r.lots, key=lambda x: x.gain)[:n]
    scale = max(abs(x.gain) for x in rows)
    body = []
    for k, x in enumerate(rows):
        term = "Long" if x.to_long == 0 else f"Short · {x.to_long} d"
        sign = "neg" if x.gain < 0 else "pos"
        width = abs(x.gain) / scale * 48
        body.append(
            f"<tr{' class=sel' if k == 2 else ''}>"
            f'<td class="l sym">{x.symbol}</td><td class="l st">{x.sector}</td>'
            f"<td>{x.lot}</td><td>{x.acquired:%Y-%m-%d}</td><td>{x.age:,}</td>"
            f'<td class="l">{term}</td>'
            f"<td>{x.shares:,.3f}</td><td>{x.cost:,.2f}</td><td>{x.price:,.2f}</td>"
            f"<td>{x.value:,.0f}</td>"
            f'<td class="{sign}">{signed_money(x.gain).replace("$", "")}</td>'
            f'<td class="{sign}">{pct(x.gain / (x.value - x.gain))}</td>'
            f'<td class="barcell"><span class="bar {sign}" style="width:{width:.0f}px"></span></td>'
            f'<td class="l st">{html.escape(x.status)}</td></tr>'
        )
    return (
        '<table class="lots"><thead><tr>'
        '<th class="l">Symbol</th><th class="l">Sector</th><th>Lot</th><th>Acquired</th>'
        '<th>Held<small>days</small></th><th class="l">Term<small>days to long</small></th>'
        "<th>Shares</th><th>Cost<small>$ per share</small></th><th>Price<small>$</small></th>"
        "<th>Value<small>$</small></th>"
        '<th aria-sort="ascending">Unrealized ▲<small>$</small></th><th>Unrealized<small>%</small></th>'
        '<th></th><th class="l">Status</th></tr></thead><tbody>'
        + "".join(body)
        + "</tbody></table>"
    )


def page(r: Run) -> str:
    diff = np.array(r.value) / np.array(r.index) - 1
    end = float(diff[-1])
    widest = float(np.abs(diff).max())
    total_loss = -(r.realized_short + r.realized_long)
    years = (r.dates[-1] - r.dates[0]).days / 365.25
    unreal = sum(x.gain for x in r.lots)
    unreal_short = sum(x.gain for x in r.lots if x.to_long > 0)
    losers = [x for x in r.lots if x.gain < 0]
    clean = sorted({x.sector for x in r.lots} - {x.sector for x in losers})
    quiet = clean[0] if clean else min({x.symbol for x in r.lots} - {x.symbol for x in losers})
    quiet_n = sum(1 for x in r.lots if quiet in (x.sector, x.symbol))
    stamp = f"Synthetic market, seed {r.seed}, {r.n_stocks} stocks, weekly steps, {short_date(r.dates[0])} to {short_date(r.dates[-1])}"
    study_title = (
        f"After {years:.0f} years the account sat {abs(end) * 100:.1f}% "
        f"{'ahead of' if end > 0 else 'behind'} its index and had realized "
        f"{money(round(total_loss, -3))} of losses"
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>openharvest design brief</title>
<link rel="preload" href="fonts/ibm-plex-sans-latin-400-normal.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="brief.css">
<script>
  const saved = localStorage.getItem("theme");
  const dark = saved ? saved === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.className = dark ? "theme-dark" : "theme-light";
</script>
</head>
<body>
<div class="brief">

<header class="brief-head">
  <div>
    <h1>openharvest design brief</h1>
    <p>Draft for the owner's sign-off, {short_date(date.today())}. Nothing in the front end is built until this is agreed.</p>
  </div>
  <button class="theme" type="button" id="theme">Switch theme</button>
</header>

<section>
  <h2><span>1</span>What you are asked to decide</h2>
  <div class="prose lede">
    <ol>
      <li>Whether the two worked screens below (one study page, one workbench screen) are the right look and density.</li>
      <li>The accent colour and the gain and loss colours (section 7 shows the alternatives).</li>
      <li>Whether the study pages use a serif for running text, as drawn, or the sans throughout.</li>
    </ol>
    <p style="margin-top:12px">Every number on this page is engine output from one run on the synthetic market
    ({stamp[0].lower()}{stamp[1:]}). Synthetic prices show the mechanics only; they say nothing about real markets.</p>
  </div>
</section>

<section>
  <h2><span>2</span>References, and what is taken from each</h2>
  <p class="lede">Written from study of the public sites and documents. No screenshots of other products are kept in the repository.</p>
  <table class="plain">
    <thead><tr><th style="width:24%">Reference</th><th style="width:38%">Taken</th><th>Left behind</th></tr></thead>
    <tbody>
      <tr><td>Financial Times graphics; its Visual Vocabulary</td><td>A chart title that states the finding, a quieter line beneath for what is measured and in what unit, a source line under every figure, annotation on the chart itself.</td><td>The salmon ground and the house serif, which belong to the FT.</td></tr>
      <tr><td>Our World in Data; Datawrapper</td><td>Series labelled at the end of the line in the series colour, so no legend is needed. Plain selects for the assumptions that move a figure.</td><td>Rounded containers and large social sharing controls.</td></tr>
      <tr><td>Bloomberg Terminal; Koyfin</td><td>Row height of about 25 pixels, units in the column header and not in the cell, every screen reachable by key.</td><td>Black ground with saturated amber and neon as the default; abbreviations that need training.</td></tr>
      <tr><td>Stripe Dashboard; Linear</td><td>Thin grey chrome, a single-line filter bar above the table, selection shown by a tint and a rule, no shadows.</td><td>Brand purple, pill-shaped status tags on every row.</td></tr>
      <tr><td>Tufte; IBM Carbon data-visualization guidance</td><td>Gridlines lighter than the data; a small categorical palette checked for colour-blind safety; no chart junk.</td><td>Carbon's component look.</td></tr>
      <tr><td>Research papers from quantitative asset managers</td><td>Serif running text at a 62 to 66 character measure, numbered figures with full captions, a key-figures column in the margin.</td><td>PDF-only delivery.</td></tr>
    </tbody>
  </table>
</section>

<section>
  <h2><span>3</span>Tokens</h2>
  <div class="cols">
    <div>
      <h3>Colour</h3>
      <p class="prose">Near-black on a warm off-white, greys for structure, one accent. The dark theme is drawn separately: lower contrast text, lighter series colours, the same roles.</p>
      <div class="swatches">{swatches("light", "Light")}{swatches("dark", "Dark")}</div>
    </div>
    <div>
      <h3>Type</h3>
      <p class="prose">IBM Plex Sans for interface and figures, IBM Plex Mono for identifiers, IBM Plex Serif for running text on study pages. Self-hosted, Latin subset, nine files, 208 KB in total before further subsetting. Digits are tabular by default.</p>
      <div style="margin-top:12px">
        <div class="specimen"><small>34 / serif 600</small><span style="font:600 2.125rem/1.15 var(--serif)">Losses harvested</span></div>
        <div class="specimen"><small>26 / sans 600</small><span style="font:600 1.625rem/1.2 var(--sans)">Open lots</span></div>
        <div class="specimen"><small>20 / sans 600</small><span style="font:600 1.25rem/1.2 var(--sans)">Tracking difference</span></div>
        <div class="specimen"><small>16 / sans 600</small><span style="font:600 1rem/1.3 var(--sans)">A chart title states the finding</span></div>
        <div class="specimen"><small>17 / serif 400</small><span style="font:400 1.0625rem/1.6 var(--serif)">Running text on study pages, 62 to 66 characters to the line.</span></div>
        <div class="specimen"><small>14 / sans 400</small><span>Interface text and controls.</span></div>
        <div class="specimen"><small>13 / sans 400</small><span style="font-size:var(--t-13)">Secondary text, notes and captions.</span></div>
        <div class="specimen"><small>12 / sans 400</small><span class="num" style="font-size:var(--t-12)">Table cells: 1,204.500 &nbsp; 87.31 &nbsp; {MINUS}4,118 &nbsp; {MINUS}12.4%</span></div>
        <div class="specimen"><small>12 / mono 400</small><span class="mono" style="font-size:var(--t-12)">run 2026-12-19T02:14Z · seed 0</span></div>
      </div>
      <h3>Spacing</h3>
      <div class="spacing">{"".join(f'<div style="width:{s}px;height:{s}px"><span style="transform:translateY({s + 6}px)">{s}</span></div>' for s in (4, 8, 12, 16, 24, 32, 48, 64))}</div>
      <p class="prose" style="margin-top:28px;color:var(--text-2)">Corners are 2 pixels. Structure comes from rules and space. There are no shadows.</p>
    </div>
  </div>
  <h3>Numbers</h3>
  <table class="plain" style="max-width:820px">
    <thead><tr><th>Kind</th><th class="r">Written as</th><th style="padding-left:24px">Rule</th></tr></thead>
    <tbody>
      <tr><td>Money, summary</td><td class="r num">{money(r.value[-1])}</td><td style="padding-left:24px">Whole dollars with separators. Cents only for prices and per-share figures.</td></tr>
      <tr><td>Money, signed</td><td class="r num {"pos" if unreal_short > 0 else "neg"}">{signed_money(unreal_short)}</td><td style="padding-left:24px">A true minus sign (U+2212), a plus on gains where sign is the point. Colour repeats the sign and never replaces it.</td></tr>
      <tr><td>Percentage</td><td class="r num">{pct(end, 2)}</td><td style="padding-left:24px">Same decimals down a column. Percentages and basis points never share a column.</td></tr>
      <tr><td>Shares</td><td class="r num">{r.lots[0].shares:,.3f}</td><td style="padding-left:24px">Three decimals in tables; the exact fraction is in the lot's detail.</td></tr>
      <tr><td>Date</td><td class="r num">{r.dates[-1]:%Y-%m-%d}</td><td style="padding-left:24px">ISO in tables, "{short_date(r.dates[-1])}" in text.</td></tr>
    </tbody>
  </table>
</section>

<section>
  <h2><span>4</span>Chart style sheet</h2>
  <div class="prose lede">
    <ul>
      <li>The title states the finding. The line under it says what is plotted and the unit.</li>
      <li>Series are labelled on the chart in their own colour. A legend appears only when direct labels cannot fit.</li>
      <li>The reference series (index, zero) is grey. Colour is spent on the series the reader came for.</li>
      <li>Gridlines are horizontal, one pixel, lighter than any data. No frame, no dual axes, no 3D.</li>
      <li>One annotation at most, for the point a reader would ask about.</li>
      <li>Every figure names its source run. Time series use uPlot and statistical charts use Observable Plot in the build; the figures here are drawn to the same rules as static SVG.</li>
    </ul>
  </div>
  <div class="cols">
    <figure class="chart">
      <p class="title">The account stayed within {widest * 100:.1f}% of its index throughout</p>
      <p class="sub">Account value relative to the index, before tax, %</p>
      {tracking_chart(r)}
      <figcaption>Source: {stamp}. Stand-in optimizer.</figcaption>
    </figure>
    <figure class="chart">
      <p class="title">Most losses were taken short-term, and fewer were available each year</p>
      <p class="sub">Losses realized by calendar year, $ thousand</p>
      {loss_chart(r)}
      <figcaption>Source: {stamp}. Stand-in optimizer.</figcaption>
    </figure>
  </div>
</section>

<section>
  <h2><span>5</span>Worked screen: study site, one result</h2>
  <p class="lede">Article layout. The figure carries the page; the assumptions that move it sit directly under it; the caveat that matters most sits beside the number it qualifies.</p>
  <div class="frame"><div class="frame-bar">study / results / losses-harvested — 1120 px</div>
  <div class="study">
    <nav class="study-nav" aria-label="Study"><b>openharvest</b><a href="#">Summary</a><a href="#" aria-current="page">Results</a><a href="#">Risk model</a><a href="#">Data</a><a href="#">Methods</a></nav>
    <div class="study-body">
      <article>
        <p class="kicker">Result 2 of 6 · Tax losses</p>
        <h1>{study_title}</h1>
        <p class="standfirst">A rule that sells any lot down 10% and buys back toward index weight booked losses in every year, fewer as the lots aged and gained. The account drifted as far as {widest * 100:.1f}% from its index, which is the drift the optimizer is there to control.</p>
        <figure class="chart">
          <p class="title">Most losses were taken short-term, and fewer were available each year</p>
          <p class="sub">Losses realized by calendar year, $ thousand</p>
          {loss_chart(r)}
          <div class="controls">
            <label>Start date<select><option>{short_date(r.dates[0])}</option></select></label>
            <label>Tax convention<select><option>Top federal rates, losses fully used</option></select></label>
            <label>Cost model<select><option>No trading cost</option></select></label>
            <label>Name cap<select><option>None ({r.n_stocks} names)</option></select></label>
          </div>
          <figcaption>Figure 2. Source: {stamp}. <a href="#">Run manifest</a></figcaption>
        </figure>
        <div class="body">
          <h2>Method in brief</h2>
          <p>Each week the account's lots are compared with the day's prices. A lot whose loss exceeds the threshold is sold unless selling would be a wash sale, and cash is put back toward index weight in stocks that are not blocked. Losses are counted when realized and at the rate that applies to the lot's holding period.</p>
        </div>
      </article>
      <aside>
        <h2>Key figures</h2>
        <dl>
          <dt>Losses realized</dt><dd>{money(total_loss)}</dd>
          <dt>of which short-term</dt><dd>{-r.realized_short / total_loss:.0%}</dd>
          <dt>Tax value at top rates</dt><dd>{money(r.tax_value)}</dd>
          <dt>Final gap to index</dt><dd>{pct(end, 2)}</dd>
          <dt>Wash sales</dt><dd>{r.wash_sales:,}</dd>
        </dl>
        <h2>The caveat that matters</h2>
        <p>This run uses synthetic prices and a stand-in rule. It shows that the accounting holds together. It is not an estimate of what harvesting earns.</p>
      </aside>
    </div>
  </div></div>
</section>

<section>
  <h2><span>6</span>Worked screen: workbench, lots</h2>
  <p class="lede">Dense and keyboard-first. Twenty-two rows fit in 560 pixels. The default sort puts the largest loss first, because that is the question the screen answers.</p>
  <div class="frame"><div class="frame-bar">workbench / lots — 1240 px</div>
  <div class="wb">
    <nav class="wb-side" aria-label="Workbench">
      <b>openharvest</b>
      <a href="#">Account <kbd>1</kbd></a><a href="#" aria-current="page">Lots <kbd>2</kbd></a><a href="#">Harvest <kbd>3</kbd></a><a href="#">Rebalance <kbd>4</kbd></a><a href="#">Risk <kbd>5</kbd></a><a href="#">Runs <kbd>6</kbd></a>
    </nav>
    <div class="wb-main">
      <div class="wb-top"><h1>Lots</h1><span>As of {r.dates[-1]:%Y-%m-%d} close · synthetic market, seed {r.seed}</span></div>
      <dl class="kpis">
        <div><dt>Account value</dt><dd>{money(r.value[-1])}</dd><small>cash {money(r.cash)}</small></div>
        <div><dt>Against index</dt><dd class="{"pos" if end > 0 else "neg"}">{pct(end, 2)}</dd><small>since {short_date(r.dates[0])}</small></div>
        <div><dt>Unrealized, short-term</dt><dd class="{"pos" if unreal_short > 0 else "neg"}">{signed_money(unreal_short)}</dd><small>{sum(1 for x in r.lots if x.to_long > 0):,} lots</small></div>
        <div><dt>Unrealized, long-term</dt><dd class="{"pos" if unreal - unreal_short > 0 else "neg"}">{signed_money(unreal - unreal_short)}</dd><small>{sum(1 for x in r.lots if x.to_long == 0):,} lots</small></div>
        <div><dt>Realized to date</dt><dd class="neg">{signed_money(-total_loss)}</dd><small>{-r.realized_short / total_loss:.0%} short-term</small></div>
        <div><dt>Tax value of losses</dt><dd>{money(r.tax_value)}</dd><small>at top federal rates</small></div>
      </dl>
      <div class="wb-filters">
        <input type="text" placeholder="Filter by symbol or sector" aria-label="Filter lots" size="26">
        <span class="seg" role="group" aria-label="Term"><button aria-pressed="true">All</button><button aria-pressed="false">Short</button><button aria-pressed="false">Long</button></span>
        <label class="check"><input type="checkbox"> Losses only</label>
        <label class="check">Group by <select><option>None</option><option>Symbol</option><option>Sector</option></select></label>
        <span class="count">{len(r.lots):,} lots · {len(losers):,} at a loss · showing 22</span>
      </div>
      {lots_table(r)}
      <div class="hints"><span><kbd>/</kbd> filter</span><span><kbd>j</kbd> <kbd>k</kbd> move</span><span><kbd>Enter</kbd> open lot</span><span><kbd>s</kbd> sort column</span><span><kbd>g</kbd> group</span><span><kbd>h</kbd> send to Harvest</span></div>
    </div>
  </div></div>
</section>

<section>
  <h2><span>7</span>States, and the choices left open</h2>
  <h3>States every view has</h3>
  <div class="states">
    <div class="state"><h4>loading</h4><strong>Lots</strong><div class="skel" style="width:92%"></div><div class="skel" style="width:78%"></div><div class="skel" style="width:85%"></div><p style="margin-top:12px">Layout is reserved, so nothing moves when rows arrive.</p></div>
    <div class="state"><h4>empty</h4><strong>No lots match "{quiet.lower() if clean else quiet}" at a loss.</strong><p>{quiet_n:,} such lots are open and all are at a gain.</p><button type="button">Clear filter</button></div>
    <div class="state err"><h4>error</h4><strong>The price file for {r.dates[-1]:%Y-%m-%d} could not be read.</strong><p>Values shown are as of the previous close. Check that the nightly collection ran, then reload.</p><button type="button">Reload prices</button></div>
  </div>
  <h3>Open choices</h3>
  <div class="choice">
    <div><h4>Accent</h4>
      <div class="demo"><i style="background:#1f4e79"></i>Ink blue (drawn)</div>
      <div class="demo"><i style="background:#0f5c57"></i>Deep teal</div>
      <div class="demo"><i style="background:#7a2e2a"></i>Oxblood</div>
      <p>Used for links, focus, selection and the first series. Ink blue is drawn because it stays clear of both the gain and the loss colour.</p></div>
    <div><h4>Gain and loss</h4>
      <div class="demo"><i style="background:var(--gain)"></i><i style="background:var(--loss)"></i>Bluish green and vermilion (drawn)</div>
      <div class="demo"><i style="background:#1a7f37"></i><i style="background:#c62828"></i>Conventional green and red</div>
      <p>The drawn pair stays distinguishable with red-green colour blindness. Sign and position carry the meaning either way.</p></div>
    <div><h4>Running text on study pages</h4>
      <div class="demo" style="font-family:var(--serif)">Plex Serif (drawn)</div>
      <div class="demo">Plex Sans throughout</div>
      <p>The serif reads as a paper and separates prose from interface. The sans is plainer and saves three font files.</p></div>
  </div>
</section>

</div>
<script>
  document.getElementById("theme").addEventListener("click", () => {{
    const next = document.documentElement.className === "theme-dark" ? "light" : "dark";
    document.documentElement.className = "theme-" + next;
    localStorage.setItem("theme", next);
  }});
</script>
</body>
</html>
"""


def main() -> None:
    out = HERE / "index.html"
    out.write_text(page(run()), encoding="utf-8", newline="\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
