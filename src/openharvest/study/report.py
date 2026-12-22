"""The generated parts of ``docs/study.md`` and the study site's data.

Every number the write-up quotes is written here from ``results/<name>/``,
never typed. Two kinds of marker in the document:

- a block, ``<!-- gen:NAME -->`` ... ``<!-- /gen:NAME -->``: a table or a
  paragraph rendered whole by ``BLOCKS[NAME]``;
- a number in running text, ``<!-- n:RESULT:KEY:FORMAT -->`` value
  ``<!-- /n -->``: ``numbers[KEY]`` of ``results/RESULT/data.json`` in
  ``FORMAT`` (see ``FORMATS``).

``render_doc(check=True)`` renders the document again and lists every marker
whose text differs; ``tests/test_study_m8.py`` fails on any difference
and on any digit in the results sections that is not inside a marker.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

from ..backtest import proc
from ..data.atomic import write_json
from .design import COST, COSTS, DEPOSIT, EQUAL_RATE, LUMP, Preset, base_spec, describe
from .results import read
from .stats import BOOT, LEVEL, NEGLIGIBLE

MINUS = "−"
DASH = "–"


# ---------------------------------------------------------------- formats


def _signed(x: float, dp: int) -> str:
    text = f"{abs(x):,.{dp}f}"
    if float(text.replace(",", "")) == 0:
        return text
    return ("+" if x > 0 else MINUS) + text


def _plain(x: float, dp: int) -> str:
    text = f"{abs(x):,.{dp}f}"
    if float(text.replace(",", "")) == 0:
        return text
    return (MINUS if x < 0 else "") + text


def fmt(x: Any, kind: str) -> str:
    """One number in one of the write-up's formats. A missing value is an en dash."""
    if x is None or (isinstance(x, float) and x != x):
        return DASH
    if kind == "bp":  # signed basis points, one decimal
        return _signed(float(x), 1)
    if kind == "bp0":
        return _signed(float(x), 0)
    if kind == "te":  # unsigned basis points, whole
        return _plain(float(x), 0)
    if kind == "num1":
        return _plain(float(x), 1)
    if kind == "num2":
        return _plain(float(x), 2)
    if kind == "num3":
        return _plain(float(x), 3)
    if kind == "int":
        return _plain(float(x), 0)
    if kind == "pct0":  # a fraction shown as a percentage
        return _plain(100 * float(x), 0) + "%"
    if kind == "pct1":
        return _plain(100 * float(x), 1) + "%"
    if kind == "pctv1":  # already in percent
        return _plain(float(x), 1) + "%"
    if kind == "pctv2":
        return _plain(float(x), 2) + "%"
    raise ValueError(f"unknown format {kind!r}")


FORMATS = ("bp", "bp0", "te", "num1", "num2", "num3", "int", "pct0", "pct1", "pctv1", "pctv2")


def iv(d: dict[str, Any] | None, kind: str = "bp") -> str:
    """``mean (lo to hi)``."""
    d = d or {}
    if d.get("lo") is None:
        return fmt(d.get("mean"), kind)
    return f"{fmt(d.get('mean'), kind)} ({fmt(d['lo'], kind)} to {fmt(d['hi'], kind)})"


def _table(head: list[str], rows: list[list[str]], align: str) -> str:
    out = ["| " + " | ".join(head) + " |"]
    out.append("|" + "|".join("---:" if a == "r" else "---" for a in align) + "|")
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def _find(rows: list[dict[str, Any]], **want: Any) -> dict[str, Any]:
    return next((r for r in rows if all(r.get(k) == v for k, v in want.items())), {})


LABEL = {
    "tax_aware": "tax_aware",
    "threshold": "threshold",
    "index_tracker": "index_tracker",
    "no_harvest": "no_harvest",
    "hold": "keep the legacy portfolio",
}


def _strategy(name: str) -> str:
    if name.startswith("tax_aware_ra"):
        return f"tax_aware, risk aversion {name.removeprefix('tax_aware_ra')}"
    if name.startswith("tax_aware_cap"):
        return f"tax_aware, at most {name.removeprefix('tax_aware_cap')} names"
    if name == "index_tracker":
        return "sell everything (index_tracker)"
    return LABEL.get(name, name)


# ----------------------------------------------------------------- blocks


def _calibration(r: dict[str, dict[str, Any]], p: Preset) -> str:
    t = r["calibration"]["data"]["table"]
    names = [
        ("index_vol", "Index volatility, a year", "pct1"),
        ("index_growth", "Index total return, a year", "pct1"),
        ("stock_vol_median", "Median stock volatility, a year", "pct1"),
        ("pair_corr_mean", "Mean pairwise correlation of daily returns", "num2"),
        ("dispersion_1y", "Cross-sectional sd of one-year returns", "pct1"),
        ("index_kurtosis", "Excess kurtosis of daily index returns", "num2"),
        ("exits_per_year", "Exits a year (mergers, delistings, worthless)", "num1"),
        ("dividends_per_year", "Cash dividends a year, all securities", "int"),
    ]
    rows = []
    for key, label, kind in names:
        b, n = t["base"][key], t["noexit"][key]
        rows.append(
            [
                label,
                fmt(b["mean"], kind),
                f"{fmt(b['min'], kind)} to {fmt(b['max'], kind)}",
                fmt(n["mean"], kind),
            ]
        )
    head = ["Statistic", f"Mean, {len(p.seeds)} markets", "Range", "Mean, no-exit markets"]
    return "Table 2.2. " + _source("calibration") + "\n\n" + _table(head, rows, "lrrr")


def _source(name: str) -> str:
    folder = name.replace("-", "_")
    return f"`python -m openharvest.study {name}`, manifest `results/{folder}/manifest.json`."


def _r1_table(r: dict[str, dict[str, Any]], p: Preset) -> str:
    d = r["tax_alpha"]["data"]["summary"]
    rows = []
    for conv in ("netted", "unlimited"):
        for s, b in (
            ("tax_aware", "no_harvest"),
            ("threshold", "no_harvest"),
            ("index_tracker", "no_harvest"),
            ("tax_aware", "index_tracker"),
        ):
            want = {"strategy": s, "baseline": b, "convention": conv}
            post = _find(d["a_post"], **want)
            rows.append(
                [
                    conv,
                    f"{s} over {b}",
                    iv(post),
                    iv(_find(d["a_pre"], **want)),
                    iv(_find(d["pre_tax"], **want)),
                    iv(_find(d["tax_part"], **want)),
                    f"{post.get('ahead', DASH)} of {post.get('n', DASH)}",
                ]
            )
    head = [
        "Convention",
        "Comparison",
        "After tax, after liquidation",
        "Before liquidation",
        "Pre-tax part",
        "Tax part",
        "Markets ahead",
    ]
    return (
        "Table 3.1. Advantage in bp a year: mean of market means (95% interval). "
        + _source("tax-alpha")
        + "\n\n"
        + _table(head, rows, "llrrrrr")
    )


def _r1_start(r: dict[str, dict[str, Any]], p: Preset) -> str:
    d = r["tax_alpha"]["data"]
    dates = d["start_dates"]
    rows = []
    for k, day in enumerate(dates):
        row = [day]
        for conv in ("netted", "unlimited"):
            row.append(
                iv(
                    _find(
                        d["by_start"],
                        strategy="tax_aware",
                        baseline="no_harvest",
                        convention=conv,
                        start_day=k * p.step,
                    )
                )
            )
        rows.append(row)
    head = ["Start", "netted, after liquidation", "unlimited, after liquidation"]
    return (
        "Table 3.2. tax_aware over no_harvest by start date, bp a year (95% interval over "
        f"{len(p.seeds)} markets). " + _source("tax-alpha") + "\n\n" + _table(head, rows, "lrr")
    )


def _r1_decomp(r: dict[str, dict[str, Any]], p: Preset) -> str:
    d = r["tax_alpha"]["data"]["decomposition"]
    rows = []
    for conv in ("netted", "unlimited"):
        for s in ("tax_aware", "threshold"):
            g = {"strategy": s, "convention": conv}
            rows.append(
                [conv, s]
                + [
                    iv(_find(d[v], **g))
                    for v in (
                        "pre_tax",
                        "rate_arbitrage",
                        "deferral",
                        "a_post",
                        "final_tax",
                        "a_pre",
                    )
                ]
            )
    head = [
        "Convention",
        "Strategy",
        "Pre-tax",
        "Rate arbitrage",
        "Deferral net of final tax",
        "After liquidation",
        "Final tax",
        "Before liquidation",
    ]
    return (
        "Table 3.3. The advantage over no_harvest in parts, start day 0, bp a year (95% interval). "
        "The first three add to the fourth; the fourth and the fifth add to the sixth. "
        + _source("tax-alpha")
        + "\n\n"
        + _table(head, rows, "llrrrrrr")
    )


def _r1_split(r: dict[str, dict[str, Any]], p: Preset) -> str:
    d = r["tax_alpha"]["data"]
    parts = ("total", "cost", "cash", "held", "compounding")
    rows = []
    for s in ("tax_aware", "threshold", "index_tracker", "no_harvest"):
        one = d["split_index"]
        rows.append(
            [f"{s} less the index"]
            + [iv(_find(one[v], strategy=s)) for v in parts]
            + [DASH, fmt(_find(one["cash_share"], strategy=s).get("mean"), "num1")]
        )
    for s in ("tax_aware", "threshold", "index_tracker"):
        two = d["split_versus"]
        rows.append(
            [f"{s} over no_harvest"]
            + [iv(_find(two[v], strategy=s)) for v in (*parts, "adjusted")]
            + [DASH]
        )
    head = [
        "Comparison",
        "Pre-tax part",
        "Trading cost",
        "Cash held",
        "What was held",
        "Compounding",
        "After tax, less what was held",
        "Average cash, bp of value",
    ]
    return (
        "Table 3.4. Post hoc: what the pre-tax part is made of, netted, all start dates, bp a year "
        "(95% interval over markets). The four parts add to the first column. "
        + _source("tax-alpha")
        + "\n\n"
        + _table(head, rows, "lrrrrrrr")
    )


def _r2_table(r: dict[str, dict[str, Any]], p: Preset) -> str:
    d = r["decay"]["data"]
    years = sorted({c["year"] for c in d["curves"]})
    rows = []
    for s in ("tax_aware", "threshold"):
        for dep in ("none", "quarterly", "lump"):
            row = [
                s,
                {"none": "none", "quarterly": "25,000 a quarter", "lump": "1,000,000 once"}[dep],
            ]
            for y in years:
                c = _find(d["curves"], strategy=s, deposit=dep, year=y)
                row.append(fmt(c.get("mean"), "pct1"))
            row.append(iv(_find(d["halves"], strategy=s, deposit=dep), "num2"))
            rows.append(row)
    head = ["Strategy", "Deposits", *[f"Year {y}" for y in years], "Second half over first"]
    return (
        "Table 3.5. Losses recognized on sales in each year of the run, as a share of the "
        f"account's value at the start of that year, mean over {len(p.seeds)} markets; "
        "the last column is the pre-registered ratio with its 95% interval. "
        + _source("decay")
        + "\n\n"
        + _table(head, rows, "ll" + "r" * (len(years) + 1))
    )


def _r3_table(r: dict[str, dict[str, Any]], p: Preset) -> str:
    d = r["name_cap"]["data"]
    rows = []
    for c in d["caps"]:
        g = {"cap": c}
        rows.append(
            [
                fmt(c, "int") + (" (no cap)" if c == p.n_index else ""),
                iv(_find(d["rows"]["te"], **g), "te"),
                iv(_find(d["rows"]["forecast"], **g), "te"),
                iv(_find(d["rows"]["te_ratio"], **g), "num2"),
                iv(_find(d["rows"]["a_post"], **g)),
                iv(_find(d["rows"]["a_pre"], **g)),
            ]
        )
    head = [
        "Most names",
        "Realized tracking error, bp",
        "Forecast (rms), bp",
        "Against no cap",
        "After tax over no_harvest, after liquidation",
        "Before liquidation",
    ]
    return (
        "Table 3.6. tax_aware with a cap on names held, start day 0, netted, 95% intervals. "
        + _source("name-cap")
        + "\n\n"
        + _table(head, rows, "lrrrrr")
    )


def _r3_split(r: dict[str, dict[str, Any]], p: Preset) -> str:
    d = r["name_cap"]["data"]
    rows = [
        [fmt(c, "int") + (" (no cap)" if c == p.n_index else "")]
        + [iv(_find(d["rows"]["cash_share"], cap=c), "te")]
        + [iv(_find(d["rows"][v], cap=c)) for v in ("total", "cost", "cash", "held", "compounding")]
        for c in d["caps"]
    ]
    head = [
        "Most names",
        "Average cash, bp of value",
        "Pre-tax, less the index",
        "Trading cost",
        "Cash held",
        "What was held",
        "Compounding",
    ]
    return (
        "Table 3.6b. Post hoc: what a capped account loses to the index before tax, start day 0, "
        "netted, bp a year (95% intervals). "
        + _source("name-cap")
        + "\n\n"
        + _table(head, rows, "lrrrrrr")
    )


def _r4_table(r: dict[str, dict[str, Any]], p: Preset) -> str:
    d = r["onboarding"]["data"]
    rows = []
    for pt in d["points"].get(COST, []):
        rows.append(
            [
                _strategy(pt["strategy"]),
                iv(pt["tax1"], "num2"),
                iv(pt["te1"], "te"),
                iv(pt["tax3"], "num2"),
                iv(pt["te3"], "te"),
            ]
        )
    head = [
        "After the handover",
        "Tax, first year, % of value",
        "Tracking error, first year, bp",
        "Tax, all years, % of value",
        "Tracking error, all years, bp",
    ]
    return (
        f"Table 3.7. Moving a {p.legacy_names}-stock legacy portfolio in "
        "(95% intervals over markets). "
        "Tax is each sale's gain at its own term's rate, losses offset. "
        + _source("onboarding")
        + "\n\n"
        + _table(head, rows, "lrrrr")
    )


def _r4_gain(r: dict[str, dict[str, Any]], p: Preset) -> str:
    d = r["onboarding"]["data"]["by_gain"]
    n = r["onboarding"]["numbers"]
    high = {x["strategy"]: x for x in d["gain"]}
    rest = {x["strategy"]: x for x in d["rest"]}
    rows = []
    for name in r["onboarding"]["data"]["order"]:
        row = [_strategy(name)]
        for group in (high, rest):
            x = group.get(name, {})
            row += [iv(x.get("tax1"), "num2"), iv(x.get("te1"), "te")]
        rows.append(row)
    floor = fmt(n["H4.gain_floor"], "int")
    head = [
        "After the handover",
        f"Tax, gain over {floor}% ({_count(n['H4.gain.markets'], 'market')})",
        "Tracking error, bp",
        f"Tax, the other {_count(n['H4.rest.markets'], 'market')}",
        "Tracking error, bp",
    ]
    return (
        "Table 3.7b. Post hoc: the first year of table 3.7, by the legacy portfolio's gain "
        "at the handover; tax in % of value (95% intervals over markets). "
        + _source("onboarding")
        + "\n\n"
        + _table(head, rows, "lrrrr")
    )


MODEL_LABEL = {
    "truth": "Generator's covariance",
    "fundamental": "Fundamental",
    "pca": "Principal components",
    "ledoit_wolf": "Ledoit-Wolf",
}


def _r5_table(r: dict[str, dict[str, Any]], p: Preset) -> str:
    d = r["risk_accuracy"]["data"]
    rows = []
    for m in ("truth", "fundamental", "pca", "ledoit_wolf"):
        rows.append(
            [
                MODEL_LABEL[m],
                iv(_find(d["bias"], model=m), "num2"),
                iv(_find(d["excess"], model=m), "num3") if m != "truth" else DASH,
                iv(_find(d["ratio"], model=m), "num2"),
                fmt(_find(d["inside"], model=m).get("mean"), "pct0"),
            ]
        )
    lo, hi = d["band"]
    head = [
        "Model",
        "Bias statistic",
        "Less the control",
        "Realized over forecast, pooled",
        f"Portfolios inside {fmt(lo, 'num2')} to {fmt(hi, 'num2')}",
    ]
    return (
        "Table 3.8. Forecasts of tracking error for the portfolios of results 1, 3 and 4, scored "
        f"over the next {p.eval_ahead} trading days (1 is right; 95% intervals over markets). "
        + _source("risk-accuracy")
        + "\n\n"
        + _table(head, rows, "lrrrr")
    )


def _r5_loop(r: dict[str, dict[str, Any]], p: Preset) -> str:
    d = r["risk_accuracy"]["data"]["loop"]
    rows = []
    for m in ("truth", "fundamental", "pca", "ledoit_wolf"):
        rows.append(
            [
                MODEL_LABEL[m],
                iv(_find(d["te"], risk=m), "te"),
                iv(_find(d["ratio"], risk=m), "num2"),
                fmt(_find(d["per_call"], risk=m).get("mean"), "num3"),
            ]
        )
    head = [
        "Model in the optimizer",
        "Realized tracking error, bp",
        "Realized over forecast",
        "Seconds a decision",
    ]
    return (
        f"Table 3.9. tax_aware trading on each model, {_count(len(p.risk_seeds), 'market')}, "
        f"{p.risk_days} days "
        "each. " + _source("risk-accuracy") + "\n\n" + _table(head, rows, "lrrr")
    )


def _r6_costs(r: dict[str, dict[str, Any]], p: Preset) -> str:
    d = r["sensitivity"]["data"]
    rows = []
    for s in ("tax_aware", "threshold", "index_tracker"):
        row = [s]
        for c in (COSTS[0], COST, COSTS[1]):
            row.append(iv(_find(d["costs"]["a_post"], strategy=s, cost=c)))
        for c in (COSTS[0], COSTS[1]):
            row.append(iv(_find(d["cost_shift"], strategy=s, cost=c)))
        rows.append(row)
    head = ["Over no_harvest", "No cost", "5 bp", "20 bp", "Change at no cost", "Change at 20 bp"]
    return (
        "Table 4.1. After tax, after liquidation, start day 0, netted, bp a year (95% intervals; "
        "changes paired by market). "
        + _source("sensitivity")
        + "\n\n"
        + _table(head, rows, "lrrrrr")
    )


def _r6_other(r: dict[str, dict[str, Any]], p: Preset) -> str:
    d = r["sensitivity"]["data"]
    n = r["sensitivity"]["numbers"]
    ob = r["onboarding"]["data"]["points"]
    rows = []
    for c in (COSTS[0], COST, COSTS[1]):
        rows.append(
            [
                f"Result 2: second half over first, {_cost(c)}",
                iv(
                    {
                        "mean": n.get(f"H6.decay{c}.mean"),
                        "lo": n.get(f"H6.decay{c}.lo"),
                        "hi": n.get(f"H6.decay{c}.hi"),
                    },
                    "num2",
                ),
            ]
        )
    cap = d["cap_name"]
    for c in (COST, COSTS[1]):
        rows.append(
            [
                f"Result 3: tracking error at most {p.cap_cost} names, {_cost(c)}, bp",
                iv(_find(d["cap"]["te"], strategy=cap, cost=c), "te"),
            ]
        )
        rows.append(
            [
                f"Result 3: after tax at most {p.cap_cost} names, {_cost(c)}",
                iv(_find(d["cap"]["a_post"], strategy=cap, cost=c)),
            ]
        )
    for c in (COST, COSTS[1]):
        mid = f"tax_aware_ra{r['onboarding']['numbers']['H4.aversion']:g}"
        for name in (mid, "index_tracker"):
            pt = _find(ob.get(c, []), strategy=name)
            if pt:
                rows.append(
                    [
                        f"Result 4: {_strategy(name)}, {_cost(c)}: "
                        "first-year tax, % / tracking error, bp",
                        f"{iv(pt['tax1'], 'num2')} / {iv(pt['te1'], 'te')}",
                    ]
                )
    ex = d["exits"]
    rows.append(
        [
            "Result 1 on markets with no delistings or worthless exits, start day 0",
            iv(_find(ex["a_post"], strategy="tax_aware")),
        ]
    )
    rows.append(["The same seeds with them", iv(_find(ex["a_base"], strategy="tax_aware"))])
    rows.append(
        ["Difference by seed (not a true pairing)", iv(_find(ex["diff"], strategy="tax_aware"))]
    )
    return (
        "Table 4.2. The other results at other costs, and the exits placeholder (95% intervals). "
        + _source("sensitivity")
        + "\n\n"
        + _table(["What", "Value"], rows, "lr")
    )


# The pre-registered headline numbers in basis points, for the bootstrap rule of section 2.5.
IN_BP = (
    ("H1", "tax_alpha", "H1"),
    ("H1-pre", "tax_alpha", "H1_pre"),
    ("H1-unl", "tax_alpha", "H1_unl"),
    ("H1-thr", "tax_alpha", "H1_thr"),
    ("H1-trk", "tax_alpha", "H1_trk"),
    ("H3, tracking error", "name_cap", "H3.te"),
    ("H3, after tax", "name_cap", "H3.a_post"),
    ("H6-cost, no cost", "sensitivity", f"H6.shift{COSTS[0]}.tax_aware"),
    ("H6-cost, 20 bp", "sensitivity", f"H6.shift{COSTS[1]}.tax_aware"),
    ("H6-exit", "sensitivity", "H6.exits.diff"),
)
BOOT_GAP = 1.0


def _boot(r: dict[str, dict[str, Any]], p: Preset) -> str:
    rows, same = [], []
    for label, result, key in IN_BP:
        n = r[result]["numbers"]
        ends = [n.get(f"{key}.{k}") for k in ("lo", "hi", "boot_lo", "boot_hi")]
        if any(e is None for e in ends):
            continue
        lo, hi, blo, bhi = (float(e) for e in ends if e is not None)
        if max(abs(lo - blo), abs(hi - bhi)) <= BOOT_GAP:
            same.append(label)
            continue
        rows.append(
            [
                label,
                fmt(n.get(f"{key}.mean"), "bp"),
                f"{fmt(lo, 'bp')} to {fmt(hi, 'bp')}",
                f"{fmt(blo, 'bp')} to {fmt(bhi, 'bp')}",
            ]
        )
    text = (
        "Table 3.10. The headline numbers in bp a year whose bootstrap interval has an end more "
        f"than {fmt(BOOT_GAP, 'int')} bp from the t-interval's, as section 2.5 asks. Within it: "
        + ("; ".join(same) or "none")
        + "."
    )
    return text + "\n\n" + _table(["Id", "Mean", "t-interval", "Bootstrap"], rows, "lrrr")


def _evidence(r: dict[str, dict[str, Any]], p: Preset) -> str:
    """Runs missing from the figures and any caveat on the runs' data, in words."""
    man = r["_manifests"]
    missing = max((m["missing_runs"] for m in man.values()), default=0)
    caveats = sorted({c for m in man.values() for c in m["evidence_caveats"]})
    out = (
        f"**Incomplete: {_count(missing, 'run')} of the design were missing when the figures "
        "were built.**"
        if missing
        else "Every run of the design was finished when the figures were built."
    )
    if caveats:
        return out + " **Evidence caveat.** " + " ".join(caveats)
    return out + " No run carries an evidence caveat about its data beyond being synthetic."


def _count(n: int, noun: str) -> str:
    return f"{n:,} {noun}" + ("" if n == 1 else "s")


def _cost(c: str) -> str:
    return {"0": "no cost", COST: "5 bp", COSTS[1]: "20 bp"}.get(c, c)


def _runs(r: dict[str, dict[str, Any]], p: Preset) -> str:
    m = r["_manifests"]
    rows = []
    for name, man in m.items():
        rows.append(
            [
                f"`{name}`",
                fmt(man["run_count"], "int"),
                ", ".join(c[:7] for c in man["run_code"]) or DASH,
                fmt(man["runs_from_dirty_tree"], "int"),
                fmt(man["missing_runs"], "int"),
            ]
        )
    return _table(
        [
            "Figure",
            "Runs read",
            "Code of the runs",
            "From an uncommitted tree",
            "Design runs missing",
        ],
        rows,
        "lrlrr",
    )


BLOCKS: dict[str, Callable[[dict[str, dict[str, Any]], Preset], str]] = {
    "calibration": _calibration,
    "r1-table": _r1_table,
    "r1-start": _r1_start,
    "r1-decomp": _r1_decomp,
    "r1-split": _r1_split,
    "r2-table": _r2_table,
    "r3-table": _r3_table,
    "r3-split": _r3_split,
    "r4-table": _r4_table,
    "r4-gain": _r4_gain,
    "r5-table": _r5_table,
    "r5-loop": _r5_loop,
    "r6-costs": _r6_costs,
    "r6-other": _r6_other,
    "boot": _boot,
    "evidence": _evidence,
    "runs": _runs,
}

NAMES = (
    "calibration",
    "tax_alpha",
    "decay",
    "name_cap",
    "onboarding",
    "risk_accuracy",
    "sensitivity",
)


def load_all(folder: Path, p: Preset) -> dict[str, dict[str, Any]]:
    """Every figure's data, and the manifests under ``_manifests``.

    Refused (``results.Mismatch``) if a figure was built for another preset
    or a file in it has changed since.
    """
    out: dict[str, dict[str, Any]] = {}
    manifests: dict[str, Any] = {}
    for name in NAMES:
        out[name], manifests[name] = read(folder, name, p)
    out["_manifests"] = manifests
    return out


BLOCK = re.compile(r"(<!-- gen:([a-z0-9-]+) -->\n)(.*?)(\n<!-- /gen:\2 -->)", re.S)
INLINE = re.compile(
    r"(<!-- n:([a-z_]+):([A-Za-z0-9_.\-]+):([a-z0-9]+) -->)(.*?)(<!-- /n -->)", re.S
)


def render(text: str, r: dict[str, dict[str, Any]], p: Preset) -> tuple[str, list[str]]:
    """The document with every marker filled in, and the markers whose text changed."""
    drift: list[str] = []

    def block(m: re.Match[str]) -> str:
        name = m.group(2)
        if name not in BLOCKS:
            raise KeyError(f"no generator for block {name!r}")
        new = BLOCKS[name](r, p)
        if new != m.group(3):
            drift.append(f"block {name}")
        return m.group(1) + new + m.group(4)

    def inline(m: re.Match[str]) -> str:
        result, key, kind = m.group(2), m.group(3), m.group(4)
        numbers = r[result]["numbers"]
        if key not in numbers:
            raise KeyError(f"{result} has no number {key!r}")
        new = fmt(numbers[key], kind)
        if new != m.group(5):
            drift.append(f"{result}:{key} reads {m.group(5)!r}, the outputs give {new!r}")
        return m.group(1) + new + m.group(6)

    return INLINE.sub(inline, BLOCK.sub(block, text)), drift


TRACED = re.compile(r"<!-- traced -->(.*?)<!-- /traced -->", re.S)
# Digits that are names, not findings: section and table numbers, result and
# headline labels, strategy and parameter names written in code.
LABELS = re.compile(
    r"`[^`]*`"
    r"|^#+ .*$"
    r"|\b(?:[Tt]ables?|Figures?|[Rr]esults?|[Ss]ections?|Questions?)\s+\d+(?:\.\d+)?[ab]?"
    r"(?:(?:,| and| to|–)\s*\d+(?:\.\d+)?[ab]?)*"
    r"|\b(?:H\d[A-Za-z_-]*|5a|5b|[1-6]\.\d)\b",
    re.M,
)
MARKED = re.compile(
    r"<!-- n:[^>]*-->.*?<!-- /n -->|<!-- gen:([a-z0-9-]+) -->.*?<!-- /gen:\1 -->", re.S
)


def untraced(text: str) -> list[str]:
    """Lines inside ``<!-- traced -->`` regions that hold a digit not written by a marker."""
    out: list[str] = []
    for region in TRACED.findall(text):
        bare = LABELS.sub("", MARKED.sub("", region))
        for line in bare.splitlines():
            if re.search(r"\d", line):
                out.append(line.strip())
    return out


def markers(text: str) -> tuple[list[str], list[tuple[str, str, str]]]:
    """The block names and the (result, key, format) of every inline number in ``text``."""
    blocks = [m.group(2) for m in BLOCK.finditer(text)]
    inline = [(m.group(2), m.group(3), m.group(4)) for m in INLINE.finditer(text)]
    return blocks, inline


def render_doc(folder: Path, p: Preset, doc: Path, *, check: bool = False) -> list[str]:
    r = load_all(folder, p)
    text = doc.read_text(encoding="utf-8")
    new, drift = render(text, r, p)
    if not check and new != text:
        doc.write_text(new, encoding="utf-8", newline="\n")
    return drift


# ---------------------------------------------------------------- the site


def export_site(folder: Path, p: Preset, out: Path) -> Path:
    """``out/site.json`` and ``out/manifests/<name>.json`` for the static pages."""
    r = load_all(folder, p)
    manifests = r.pop("_manifests")
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifests").mkdir(exist_ok=True)
    caveats: set[str] = set()
    for name, man in manifests.items():
        caveats.update(man.get("evidence_caveats", []))
        write_json(out / "manifests" / f"{name}.json", man)
    site = {
        "built": datetime.now(UTC).isoformat(),
        "code": proc.code_version(),
        "preset": p.name,
        "design": describe(p),
        "market": base_spec(p).to_json()["market"]["kind"],
        # The amounts and costs the grids use, so no page types one.
        "amounts": {
            "initial_cash": float(Fraction(str(base_spec(p).to_json()["run"]["initial_cash"]))),
            "deposit": float(DEPOSIT),
            "lump": float(LUMP),
            "cost": float(COST),
            "costs": [float(c) for c in COSTS],
            "equal_rate": float(EQUAL_RATE),
            "min_trade": float(Fraction(str(base_spec(p).to_json()["run"]["min_trade"]))),
            "wash_days": int(base_spec(p).to_json()["run"]["wash_window_days"]),
        },
        "readings": {"level": LEVEL, "negligible_bp": NEGLIGIBLE, "boot": BOOT},
        # The tax rules every run shares: rates, and the yearly cap on losses against income.
        "tax": {
            k: float(Fraction(str(v)))
            for k, v in base_spec(p).tax.to_json().items()
            if k in ("short_term", "long_term", "ordinary", "dividend", "loss_cap")
        },
        "evidence_caveats": sorted(caveats),
        "missing_runs": max((m["missing_runs"] for m in manifests.values()), default=0),
        "results": {
            name: {
                "title": v["title"],
                "data": v["data"],
                "numbers": v["numbers"],
                "manifest": {
                    k: manifests[name][k]
                    for k in (
                        "command",
                        "run_count",
                        "run_code",
                        "runs_from_dirty_tree",
                        "evidence_caveats",
                        "missing_runs",
                        "built",
                    )
                },
                "code": manifests[name]["code"],
            }
            for name, v in r.items()
        },
    }
    # The command a reader types: the default folder for the preset is data/study/<preset>.
    for name, entry in site["results"].items():
        cli = name.replace("_", "-")
        entry["manifest"]["command"] = f"python -m openharvest.study {cli} --preset {p.name}"
    write_json(out / "site.json", site)
    return out / "site.json"
