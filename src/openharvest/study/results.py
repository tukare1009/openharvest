"""The figure and table builders: one per result, plus the market calibration.

Each builder reads only runs the :class:`~openharvest.study.catalog.Catalog`
hands it and returns a :class:`Result`: the figure's data, named numbers
(what the write-up and the site quote), tables, and the run ids it used.
:func:`write` puts them in ``results/<name>/`` with a manifest naming every
run id and the code version. Definitions are those of ``docs/study.md``
section 2.5; where code and text could disagree, the text was written first.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ..backtest import proc
from ..backtest.market import align_risk
from ..backtest.synth import SynthSpec, make
from ..data.atomic import write_json
from .catalog import Catalog
from .design import COST, COSTS, Preset, describe
from .fitted import MODELS, Models
from .stats import bias_band, fragility, interval, perfect_bias

BP = 1e4
YEAR = 252
RATE_SHORT = 0.408
RATE_LONG = 0.238


@dataclass
class Result:
    name: str
    title: str
    data: dict[str, Any]
    numbers: dict[str, float | int | str | None]
    run_ids: list[str]
    tables: dict[str, pl.DataFrame] = field(default_factory=dict)


# ------------------------------------------------------------------ helpers


def _per_initial(frame: pl.DataFrame, col: str) -> pl.Expr:
    return (pl.col(col) / pl.col("initial_cash")).log()


def pairs(cat: Catalog, s: pl.DataFrame, b: pl.DataFrame, keys: tuple[str, ...]) -> pl.DataFrame:
    """Strategy runs ``s`` against baseline runs ``b`` matched on ``keys``.

    Adds the four figures of section 2.5 in bp a year: ``a_post``, ``a_pre``,
    ``pre_tax`` and ``tax_part``.
    """
    cols = [
        "run_id",
        *keys,
        "strategy",
        "years",
        "growth",
        "value_after_tax_due",
        "liquidation_value",
        "initial_cash",
        "carry_left",
        "carry_left_after_liquidation",
        "tracking_error_realized",
    ]
    joined = s.select(cols).join(b.select(cols), on=list(keys), suffix="_b", how="inner")
    if len(joined) != len(s):
        raise ValueError(f"{len(s) - len(joined)} runs have no baseline on {keys}")
    return joined.with_columns(
        a_post=BP
        * ((pl.col("liquidation_value") / pl.col("liquidation_value_b")).log())
        / pl.col("years"),
        a_pre=BP
        * ((pl.col("value_after_tax_due") / pl.col("value_after_tax_due_b")).log())
        / pl.col("years"),
        pre_tax=BP * ((pl.col("growth") / pl.col("growth_b")).log()) / pl.col("years"),
        carry_share=pl.col("carry_left") / pl.col("initial_cash"),
        carry_after_share=pl.col("carry_left_after_liquidation") / pl.col("initial_cash"),
    ).with_columns(tax_part=pl.col("a_post") - pl.col("pre_tax"))


def by_market(frame: pl.DataFrame, value: str, groups: tuple[str, ...] = ()) -> pl.DataFrame:
    """The mean of ``value`` within each market (over start dates), per group."""
    return frame.group_by([*groups, "seed"]).agg(pl.col(value).mean()).sort([*groups, "seed"])


def across(frame: pl.DataFrame, value: str, groups: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    """Market means of ``value`` and their interval, one row per group."""
    per = by_market(frame, value, groups)
    out: list[dict[str, Any]] = []
    if groups:
        keys = per.select(list(groups)).unique(maintain_order=True).sort(list(groups)).rows()
    else:
        keys = [()]
    for key in keys:
        part = per
        for g, k in zip(groups, key, strict=True):
            part = part.filter(pl.col(g) == k)
        iv = interval(part[value].to_numpy())
        out.append(
            {
                **dict(zip(groups, key, strict=True)),
                **iv,
                "markets": part["seed"].to_list(),
                "values": part[value].to_list(),
            }
        )
    return out


def _flat(prefix: str, iv: dict[str, Any], out: dict[str, Any]) -> None:
    for key in ("mean", "lo", "hi", "sd", "n", "ahead", "boot_lo", "boot_hi"):
        out[f"{prefix}.{key}"] = iv.get(key)


def _ids(*frames: pl.DataFrame) -> list[str]:
    out: set[str] = set()
    for f in frames:
        for c in f.columns:
            if c == "run_id" or c.startswith("run_id_"):
                out.update(str(x) for x in f[c].to_list())
    return sorted(out)


def _calendar_index(cat: Catalog) -> dict[date, int]:
    return {d: i for i, d in enumerate(cat.preset.days)}


def split(daily: pl.DataFrame) -> dict[str, float]:
    """A run's pre-tax return less the index's, in parts, bp a year. Post hoc.

    ``cost``: trading cost over the account's value, day by day. ``cash``: the
    index return the cash did not earn (the day before's cash share times the
    day's index return). ``held``: what the stocks held returned against the
    index, day by day, with cost and cash put back; where every stock has the
    same expected return its expected value is zero. ``compounding``: what the
    difference in variance does to growth, the step from the sum of daily
    returns to the log. The four add to ``total``, the log growth of the
    pre-tax return less the index's, exactly. The first day is left out, as
    it is of the return: its buying cost is not in the pre-tax series.
    ``cash_share`` is the average cash, bp of the account.
    """
    value, cash, cost, ret, index = (
        daily[c].to_numpy().astype(np.float64)
        for c in ("value", "cash", "cost", "ret", "index_ret")
    )
    scale = BP * YEAR / (len(value) - 1)
    share = cash[:-1] / value[:-1]
    total = scale * float(np.log1p(ret[1:]).sum() - np.log1p(index[1:]).sum())
    active = scale * float((ret[1:] - index[1:]).sum())
    paid = -scale * float((cost[1:] / value[1:]).sum())
    idle = -scale * float((share * index[1:]).sum())
    return {
        "total": total,
        "cost": paid,
        "cash": idle,
        "held": active - paid - idle,
        "compounding": total - active,
        "cash_share": BP * float(np.mean(share)),
    }


SPLIT = ("total", "cost", "cash", "held", "compounding")


def splits(cat: Catalog, runs: pl.DataFrame, labels: tuple[str, ...]) -> pl.DataFrame:
    """:func:`split` of every run in ``runs``, with its ``labels``."""
    rows = [
        {**row, **split(cat.table(row["run_id"], "daily"))}
        for row in runs.select(["run_id", *labels]).iter_rows(named=True)
    ]
    return pl.DataFrame(rows)


def less(s: pl.DataFrame, b: pl.DataFrame, keys: tuple[str, ...]) -> pl.DataFrame:
    """The parts of ``s`` less those of the baseline ``b`` on the same ``keys``."""
    joined = s.join(b.select([*keys, *SPLIT]), on=list(keys), suffix="_b", how="inner")
    if len(joined) != len(s):
        raise ValueError(f"{len(s) - len(joined)} runs have no baseline on {keys}")
    return joined.with_columns([pl.col(c) - pl.col(f"{c}_b") for c in SPLIT])


def without_held(parts: pl.DataFrame, pairs: pl.DataFrame) -> pl.DataFrame:
    """``adjusted``: each pair's ``a_post`` less what its stocks happened to return (``held``)."""
    keys = ["seed", "start_day", "strategy"]
    out = parts.join(pairs.select([*keys, "a_post"]), on=keys, how="inner")
    if len(out) != len(parts):
        raise ValueError(f"{len(parts) - len(out)} runs have no pair")
    return out.with_columns(adjusted=pl.col("a_post") - pl.col("held"))


def decompose(base: pl.DataFrame, equal: pl.DataFrame, keys: tuple[str, ...]) -> pl.DataFrame:
    """The tax part split by rates: pairs at the base rates against pairs at equal rates."""
    return (
        base.select([*keys, "run_id", "run_id_b", "a_post", "a_pre", "pre_tax", "tax_part"])
        .join(
            equal.select(
                [
                    *keys,
                    pl.col("run_id").alias("run_id_eq"),
                    pl.col("run_id_b").alias("run_id_eqb"),
                    pl.col("tax_part").alias("deferral"),
                ]
            ),
            on=list(keys),
        )
        .with_columns(
            rate_arbitrage=pl.col("tax_part") - pl.col("deferral"),
            final_tax=pl.col("a_pre") - pl.col("a_post"),
        )
    )


# ------------------------------------------------------- result 1: tax alpha


def tax_alpha(cat: Catalog) -> Result:
    core = cat.core()
    base = core.filter(pl.col("strategy") == "no_harvest")
    keys = ("seed", "start_day", "convention")
    rows = []
    for name in ("tax_aware", "threshold", "index_tracker"):
        rows.append(
            pairs(cat, core.filter(pl.col("strategy") == name), base, keys).with_columns(
                baseline=pl.lit("no_harvest")
            )
        )
    tracker = core.filter(pl.col("strategy") == "index_tracker")
    rows.append(
        pairs(cat, core.filter(pl.col("strategy") == "tax_aware"), tracker, keys).with_columns(
            baseline=pl.lit("index_tracker")
        )
    )
    pr = pl.concat(rows, how="vertical_relaxed")
    groups = ("strategy", "baseline", "convention")
    summary = {v: across(pr, v, groups) for v in ("a_post", "a_pre", "pre_tax", "tax_part")}
    netted = pr.filter(pl.col("convention") == "netted")
    carry = across(netted, "carry_share", groups)
    carry_after = across(netted, "carry_after_share", groups)
    starts = across(pr, "a_post", (*groups, "start_day"))
    starts_pre = across(pr, "a_pre", (*groups, "start_day"))

    # Path dependence: the index's return over the first year of each run.
    first_year = []
    for row in base.select(["run_id", "seed", "start_day", "convention"]).iter_rows(named=True):
        level = cat.table(row["run_id"], "daily")["index_level"].to_numpy()
        k = min(YEAR, len(level) - 1)
        first_year.append({**row, "index_first_year": float(level[k] / level[0] - 1.0)})
    fy = pl.DataFrame(first_year).drop("run_id")
    path = pr.filter((pl.col("strategy") == "tax_aware") & (pl.col("baseline") == "no_harvest"))
    path = path.join(fy, on=list(keys)).select([*keys, "a_post", "a_pre", "index_first_year"])
    corr = {}
    for conv in ("netted", "unlimited"):
        part = path.filter(pl.col("convention") == conv)
        if len(part) > 2:
            corr[conv] = float(np.corrcoef(part["index_first_year"], part["a_post"])[0, 1])

    # Decomposition, start day 0: base rates against short-term at the long-term rate.
    equal = cat.core(short_rate="0.238", start_day=0)
    eq_base = equal.filter(pl.col("strategy") == "no_harvest")
    decomp_rows = []
    for name in ("tax_aware", "threshold"):
        b = pr.filter(
            (pl.col("strategy") == name)
            & (pl.col("baseline") == "no_harvest")
            & (pl.col("start_day") == 0)
        )
        e = pairs(cat, equal.filter(pl.col("strategy") == name), eq_base, keys)
        decomp_rows.append(decompose(b, e, keys).with_columns(strategy=pl.lit(name)))
    decomp = pl.concat(decomp_rows)
    parts = ("pre_tax", "rate_arbitrage", "deferral", "a_post", "final_tax", "a_pre")
    decomposition = {v: across(decomp, v, ("strategy", "convention")) for v in parts}

    # Post hoc: where the pre-tax part comes from. Every stock has the same
    # expected return here, so what a strategy holds earns nothing on average:
    # that part is chance, and ``adjusted`` is the advantage without it.
    # The core grid only: the capped runs share its settings but are result 3's.
    plain = core.filter(
        (pl.col("convention") == "netted")
        & pl.col("strategy").is_in(["tax_aware", "threshold", "index_tracker", "no_harvest"])
    )
    parts_of = splits(cat, plain, ("seed", "start_day", "strategy"))
    alone = {v: across(parts_of, v, ("strategy",)) for v in (*SPLIT, "cash_share")}
    never = parts_of.filter(pl.col("strategy") == "no_harvest")
    against = without_held(
        less(parts_of.filter(pl.col("strategy") != "no_harvest"), never, ("seed", "start_day")),
        netted.filter(pl.col("baseline") == "no_harvest"),
    )
    versus = {v: across(against, v, ("strategy",)) for v in (*SPLIT, "adjusted")}
    errors = across(
        plain.with_columns(te=BP * pl.col("tracking_error_realized")),
        "te",
        ("strategy",),
    )

    numbers: dict[str, Any] = {}

    def pick(table: list[dict[str, Any]], **want: Any) -> dict[str, Any]:
        for r in table:
            if all(r.get(k) == v for k, v in want.items()):
                return r
        return {}

    ta = {"strategy": "tax_aware", "baseline": "no_harvest"}
    _flat("H1", pick(summary["a_post"], **ta, convention="netted"), numbers)
    _flat("H1_pre", pick(summary["a_pre"], **ta, convention="netted"), numbers)
    _flat("H1_unl", pick(summary["a_post"], **ta, convention="unlimited"), numbers)
    _flat("H1_unl_pre", pick(summary["a_pre"], **ta, convention="unlimited"), numbers)
    _flat(
        "H1_thr",
        pick(summary["a_post"], strategy="threshold", baseline="no_harvest", convention="netted"),
        numbers,
    )
    _flat(
        "H1_trk",
        pick(
            summary["a_post"], strategy="tax_aware", baseline="index_tracker", convention="netted"
        ),
        numbers,
    )
    _flat("H1_pretax", pick(summary["pre_tax"], **ta, convention="netted"), numbers)
    _flat("H1_taxpart", pick(summary["tax_part"], **ta, convention="netted"), numbers)
    _flat("H1_carry", pick(carry, **ta, convention="netted"), numbers)
    _flat("H1_carry_after", pick(carry_after, **ta, convention="netted"), numbers)
    frail = fragility(pick(summary["a_post"], **ta, convention="netted").get("values", []))
    numbers["H1.p"], numbers["H1.drops"] = frail["p"], frail["drops"]
    for conv in ("netted", "unlimited"):
        numbers[f"path_corr.{conv}"] = corr.get(conv)
        for v in parts:
            _flat(
                f"decomp.{conv}.{v}",
                pick(decomposition[v], strategy="tax_aware", convention=conv),
                numbers,
            )
    for prefix, tables in (("index", alone), ("versus", versus)):
        for v, table in tables.items():
            for r in table:
                _flat(f"{prefix}.{r['strategy']}.{v}", r, numbers)
    for r in errors:
        _flat(f"te.{r['strategy']}", r, numbers)
    numbers["markets"] = len(cat.preset.seeds)
    numbers["starts"] = cat.preset.starts
    numbers["pairs"] = len(pr)
    data = {
        "summary": summary,
        "carry": carry,
        "carry_after": carry_after,
        "by_start": starts,
        "by_start_pre": starts_pre,
        "path": path.to_dicts(),
        "decomposition": decomposition,
        "split_index": alone,
        "split_versus": versus,
        "tracking_error": errors,
        "start_dates": [
            cat.preset.days[k].isoformat()
            for k in range(0, cat.preset.starts * cat.preset.step, cat.preset.step)
        ],
    }
    used = _ids(pr, decomp.select(["run_id", "run_id_b", "run_id_eq", "run_id_eqb"]), parts_of)
    return Result(
        "tax_alpha",
        "Tax alpha by start date",
        data,
        numbers,
        used,
        {"pairs": pr, "decomposition": decomp, "split": parts_of, "split_versus": against},
    )


# ----------------------------------------------------------- result 2: decay


def _yearly_losses(cat: Catalog, run_id: str, start_day: int) -> list[dict[str, Any]]:
    index = _calendar_index(cat)
    real = cat.table(run_id, "realization").filter(pl.col("kind") == "sale")
    daily = cat.table(run_id, "daily")
    days = [index[d] - start_day for d in daily["date"].to_list()]
    value = daily["value"].to_numpy()
    years = (len(days) - 1) // YEAR + (1 if (len(days) - 1) % YEAR else 0)
    rec = (real["proceeds"] - real["basis"] + real["disallowed"]).to_numpy()
    sold = np.array([index[d] - start_day for d in real["sold"].to_list()], dtype=np.int64)
    out = []
    for y in range(max(years, 1)):
        lo, hi = y * YEAR, (y + 1) * YEAR
        mask = (sold >= lo) & (sold < hi)
        losses = float(-rec[mask & (rec < 0)].sum())
        gains = float(rec[mask & (rec > 0)].sum())
        v0 = float(value[min(lo, len(value) - 1)])
        out.append(
            {
                "year": y + 1,
                "losses": losses,
                "gains": gains,
                "value": v0,
                "loss_share": losses / v0 if v0 > 0 else None,
            }
        )
    return out


def _ratio_halves(rows: list[dict[str, Any]]) -> float | None:
    shares = [r["loss_share"] for r in rows]
    n = len(shares)
    if n < 2:
        return None
    first, second = sum(shares[: n // 2]), sum(shares[n // 2 :])
    return second / first if first > 0 else None


def paired(frame: pl.DataFrame, value: str, by: str, a: str, b: str) -> pl.DataFrame:
    """``value`` where ``by`` is ``a`` less where it is ``b``, on the same market, as ``diff``."""
    left = frame.filter(pl.col(by) == a).select(["seed", value])
    right = frame.filter(pl.col(by) == b).select(["seed", pl.col(value).alias("other")])
    return left.join(right, on="seed").with_columns(diff=pl.col(value) - pl.col("other"))


def decay(cat: Catalog, *, cost: str = COST) -> Result:
    p = cat.preset
    runs = cat.core(
        cost=cost,
        start_day=0,
        convention="netted",
        deposit=["none", "quarterly", "lump"],
        strategy=["tax_aware", "threshold", "no_harvest"],
    )
    yearly = []
    for row in runs.select(["run_id", "seed", "strategy", "deposit"]).iter_rows(named=True):
        for y in _yearly_losses(cat, row["run_id"], 0):
            yearly.append({**row, **y})
    yt = pl.DataFrame(yearly)
    curves = across(yt, "loss_share", ("strategy", "deposit", "year"))
    per_run = []
    lump_year = p.lump_day // YEAR + 1
    for (run_id, seed, strategy, deposit), part in yt.group_by(
        ["run_id", "seed", "strategy", "deposit"], maintain_order=True
    ):
        rows = part.sort("year").to_dicts()
        lump = None
        if lump_year - 2 >= 0 and lump_year - 1 < len(rows):
            before, after = rows[lump_year - 2]["loss_share"], rows[lump_year - 1]["loss_share"]
            lump = after / before if before else None
        per_run.append(
            {
                "run_id": run_id,
                "seed": seed,
                "strategy": strategy,
                "deposit": deposit,
                "halves": _ratio_halves(rows),
                "lump_ratio": lump,
            }
        )
    pr = pl.DataFrame(per_run, infer_schema_length=None)
    halves = across(pr.filter(pl.col("halves").is_not_null()), "halves", ("strategy", "deposit"))
    mine = pr.filter((pl.col("strategy") == "tax_aware") & pl.col("halves").is_not_null())
    # Post hoc: the deposits run on the same markets, so they are compared by market.
    dep_diff = across(paired(mine, "halves", "deposit", "quarterly", "none"), "diff")
    lumps = across(
        pr.filter(pl.col("lump_ratio").is_not_null() & (pl.col("deposit") == "lump")),
        "lump_ratio",
        ("strategy",),
    )
    numbers: dict[str, Any] = {}

    def pick(table: list[dict[str, Any]], **want: Any) -> dict[str, Any]:
        return next((r for r in table if all(r.get(k) == v for k, v in want.items())), {})

    _flat("H2", pick(halves, strategy="tax_aware", deposit="none"), numbers)
    _flat("H2_dep", pick(halves, strategy="tax_aware", deposit="quarterly"), numbers)
    _flat("H2_dep_diff", dep_diff[0], numbers)
    _flat("H2_thr", pick(halves, strategy="threshold", deposit="none"), numbers)
    _flat("H2_lump", pick(lumps, strategy="tax_aware"), numbers)
    first = pick(curves, strategy="tax_aware", deposit="none", year=1)
    last = pick(curves, strategy="tax_aware", deposit="none", year=max(yt["year"].to_list()))
    _flat("H2_year1", first, numbers)
    _flat("H2_last", last, numbers)
    numbers["years"] = int(yt["year"].max())  # type: ignore[arg-type]
    numbers["lump_year"] = lump_year
    data = {
        "curves": curves,
        "halves": halves,
        "deposit_diff": dep_diff,
        "lump": lumps,
        "lump_year": lump_year,
        "cost": cost,
    }
    return Result(
        "decay", "Decay and restart", data, numbers, _ids(runs), {"yearly": yt, "per_run": pr}
    )


# -------------------------------------------------------- result 3: name cap


def name_cap(cat: Catalog, *, cost: str = COST) -> Result:
    p = cat.preset
    caps = [f"tax_aware_cap{c}" for c in p.caps]
    runs = cat.core(cost=cost, start_day=0, convention="netted", strategy=[*caps, "tax_aware"])
    base = cat.core(cost=cost, start_day=0, convention="netted", strategy="no_harvest")
    runs = runs.with_columns(
        cap=pl.when(pl.col("strategy") == "tax_aware")
        .then(pl.lit(p.n_index))
        .otherwise(pl.col("strategy").str.replace("tax_aware_cap", "").cast(pl.Int64, strict=False))
    )
    pr = pairs(cat, runs, base, ("seed",)).join(runs.select(["run_id", "cap"]), on="run_id")
    pr = pr.with_columns(
        te=BP * pl.col("tracking_error_realized"),
    ).join(runs.select(["run_id", "forecast_te_rms", "names", "turnover_annual"]), on="run_id")
    pr = pr.with_columns(forecast=BP * pl.col("forecast_te_rms"))
    uncapped = pr.filter(pl.col("cap") == p.n_index).select(["seed", pl.col("te").alias("te_full")])
    pr = pr.join(uncapped, on="seed").with_columns(te_ratio=pl.col("te") / pl.col("te_full"))
    # Post hoc: what the capped account's pre-tax shortfall against the index is made of.
    pr = pr.join(splits(cat, runs, ()), on="run_id")
    rows = {
        v: across(pr, v, ("cap",))
        for v in (
            "te",
            "forecast",
            "a_post",
            "a_pre",
            "te_ratio",
            "names",
            "turnover_annual",
            "cash_share",
            *SPLIT,
        )
    }
    numbers: dict[str, Any] = {}
    for c in [*p.caps, p.n_index]:
        for v in ("te", "a_post", "a_pre", "te_ratio", "cash_share", *SPLIT):
            match = next((r for r in rows[v] if r["cap"] == c), {})
            _flat(f"cap{c}.{v}", match, numbers)
    key = 60 if 60 in p.caps else p.caps[len(p.caps) // 2]
    numbers["H3_cap"] = key
    for v in ("te", "a_post", "te_ratio", "cash_share", *SPLIT):
        _flat(f"H3.{v}", next((r for r in rows[v] if r["cap"] == key), {}), numbers)
    _flat("H3.te_full", next((r for r in rows["te"] if r["cap"] == p.n_index), {}), numbers)
    data = {"rows": rows, "caps": [*p.caps, p.n_index], "cost": cost}
    return Result(
        "name_cap",
        "Tracking error against the name cap",
        data,
        numbers,
        _ids(pr.select(["run_id", "run_id_b"])),
        {"pairs": pr},
    )


# ------------------------------------------------------ result 4: onboarding


GAIN = 15.0  # percent of value: the embedded gain that puts a market in the post hoc "gain" group


def _window(daily: pl.DataFrame, h: int, n: int) -> float | None:
    diff = (daily["ret"] - daily["index_ret"]).to_numpy()[h + 1 : h + 1 + n]
    if len(diff) < 2:
        return None
    return float(np.std(diff) * math.sqrt(YEAR))


def _realized_tax(real: pl.DataFrame, lo: date, hi: date | None) -> float:
    rows = real.filter(pl.col("sold") >= lo)
    if hi is not None:
        rows = rows.filter(pl.col("sold") < hi)
    rec = (rows["proceeds"] - rows["basis"] + rows["disallowed"]).to_numpy()
    long = rows["long_term"].to_numpy()
    return float((rec * np.where(long, RATE_LONG, RATE_SHORT)).sum())


def gain_group() -> pl.Expr:
    """``group``: "gain" where the embedded ``gain`` is over :data:`GAIN` percent, else "rest"."""
    over = pl.col("gain") > GAIN
    return pl.when(over).then(pl.lit("gain")).otherwise(pl.lit("rest")).alias("group")


def onboarding(cat: Catalog) -> Result:
    p = cat.preset
    runs = cat.select(kind="onboard")
    rows = []
    for r in runs.iter_rows(named=True):
        m = cat.manifests[r["run_id"]]
        daily = cat.table(r["run_id"], "daily")
        dates = daily["date"].to_list()
        h_day = date.fromisoformat(m["handover"])
        h = dates.index(h_day)
        real = cat.table(r["run_id"], "realization")
        one = dates[h + YEAR] if h + YEAR < len(dates) else None
        at = m.get("at_handover", {})
        value = float(daily["value"][h])
        rows.append(
            {
                "run_id": r["run_id"],
                "seed": r["seed"],
                "strategy": r["strategy"],
                "cost": r["cost"],
                "te1": BP * (_window(daily, h, YEAR) or float("nan")),
                "te3": BP * (_window(daily, h, len(dates)) or float("nan")),
                "tax1": 100 * _realized_tax(real, h_day, one) / value,
                "tax3": 100 * _realized_tax(real, h_day, None) / value,
                "embedded": 100
                * at.get("unrealized", float("nan"))
                / at.get("value", float("nan")),
                "te_before": BP * at.get("forecast_te", float("nan")),
                "value": value,
            }
        )
    frame = pl.DataFrame(rows)
    liq = frame.filter(pl.col("strategy") == "index_tracker").select(
        ["seed", "cost", pl.col("tax1").alias("tax1_liq"), pl.col("tax3").alias("tax3_liq")]
    )
    frame = frame.join(liq, on=["seed", "cost"], how="left").with_columns(
        tax1_share=pl.col("tax1") / pl.col("tax1_liq"),
        tax3_share=pl.col("tax3") / pl.col("tax3_liq"),
    )
    order = [f"tax_aware_ra{a:g}" for a in p.aversions] + ["index_tracker", "hold"]
    points: dict[str, list[dict[str, Any]]] = {}
    for cost in sorted(set(frame["cost"].to_list())):
        part = frame.filter(pl.col("cost") == cost)
        out = []
        for name in order:
            sub = part.filter(pl.col("strategy") == name)
            if not len(sub):
                continue
            row: dict[str, Any] = {"strategy": name}
            for v in (
                "te1",
                "tax1",
                "te3",
                "tax3",
                "tax1_share",
                "tax3_share",
                "embedded",
                "te_before",
            ):
                row[v] = interval(sub.sort("seed")[v].to_numpy())
            out.append(row)
        points[cost] = out
    # Post hoc: the markets whose legacy portfolio had a real gain in it, and the rest.
    held = frame.filter((pl.col("strategy") == "hold") & (pl.col("cost") == COST)).select(
        ["seed", pl.col("embedded").alias("gain")]
    )
    grouped = frame.filter(pl.col("cost") == COST).join(held, on="seed").with_columns(gain_group())
    by_gain: dict[str, list[dict[str, Any]]] = {}
    for label in ("gain", "rest"):
        by_gain[label] = [
            {
                "strategy": name,
                **{v: interval(sub[v].to_numpy()) for v in ("tax1", "te1")},
            }
            for name in order
            if len(sub := grouped.filter((pl.col("group") == label) & (pl.col("strategy") == name)))
        ]
    numbers: dict[str, Any] = {}
    numbers["H4.gain_floor"] = GAIN
    for label in ("gain", "rest"):
        numbers[f"H4.{label}.markets"] = grouped.filter(pl.col("group") == label)["seed"].n_unique()
    numbers["H4.embedded.min"] = held["gain"].min()
    numbers["H4.embedded.max"] = held["gain"].max()
    base = {r["strategy"]: r for r in points.get(COST, [])}
    aversion = 100 if 100 in p.aversions else p.aversions[len(p.aversions) // 2]
    key = f"tax_aware_ra{aversion:g}"
    for name, label in ((key, "mid"), ("index_tracker", "liq"), ("hold", "hold")):
        for v in ("te1", "tax1", "tax1_share", "te3", "tax3"):
            _flat(f"H4.{label}.{v}", base.get(name, {}).get(v, {}), numbers)
    _flat("H4.embedded", base.get("hold", {}).get("embedded", {}), numbers)
    _flat("H4.te_before", base.get("hold", {}).get("te_before", {}), numbers)
    numbers["H4.aversion"] = aversion
    # The least and the most risk aversion, for the slope of the frontier.
    for label, a in (("low", min(p.aversions)), ("high", max(p.aversions))):
        numbers[f"H4.{label}.aversion"] = a
        for v in ("te1", "tax1"):
            _flat(f"H4.{label}.{v}", base.get(f"tax_aware_ra{a:g}", {}).get(v, {}), numbers)
    data = {
        "points": points,
        "by_gain": by_gain,
        "order": order,
        "aversions": list(p.aversions),
        "hold_days": p.hold_days,
        "after_days": p.after_days,
        "legacy_names": p.legacy_names,
    }
    return Result(
        "onboarding", "The onboarding frontier", data, numbers, _ids(frame), {"runs": frame}
    )


# ------------------------------------------------ result 5: risk-model accuracy


def _forecast_var(risk: Any, a: np.ndarray) -> float:
    xa = risk.exposures.T @ a
    return float(xa @ risk.factor_cov @ xa + (risk.specific_var * a * a).sum())


def realized_sd(returns: np.ndarray, active: np.ndarray, t: int, ahead: int) -> float:
    """The daily active return's standard deviation over the ``ahead`` days after ``t``.

    docs/study.md 2.5: the weights known at the close of day ``t`` are held
    fixed, so the first return is day ``t + 1``'s.
    """
    return float(np.std(returns[t + 1 : t + 1 + ahead] @ active))


def _score_market(
    seed: int, synth_json: dict[str, Any], jobs: list[dict[str, Any]], ahead: int
) -> list[dict[str, Any]]:
    """Every portfolio of one market under every model. Runs in a worker."""
    made = make(SynthSpec.from_json(synth_json))
    models = Models.build(made)
    panel = made.panel
    symbols = tuple(panel.symbols)
    col = {int(s): j for j, s in enumerate(symbols)}
    day = {d: t for t, d in enumerate(panel.dates)}
    close = np.asarray(panel.close)
    tr = np.nan_to_num(np.asarray(panel.total_return), nan=0.0)
    weights = np.asarray(made.index.all_weights)
    cache: dict[tuple[str, int], tuple[Any, int]] = {}
    out = []
    for job in jobs:
        lots = (
            pl.read_parquet(job["lots"])
            .group_by(["date", "sid"])
            .agg(pl.col("shares").sum())
            .sort(["date", "sid"])
        )
        daily = pl.read_parquet(job["daily"]).select(["date", "value"])
        value_on = dict(zip(daily["date"].to_list(), daily["value"].to_list(), strict=True))
        last = day[daily["date"][-1]]
        for (d,), part in lots.group_by(["date"], maintain_order=True):
            t = day[d]
            if t + ahead > last or t < 1:
                continue
            h = np.zeros(len(symbols))
            idx = np.array([col[int(s)] for s in part["sid"].to_list()], dtype=np.int64)
            px = np.nan_to_num(close[t, idx], nan=0.0)
            h[idx] = part["shares"].to_numpy() * px / value_on[d]
            a = h - np.nan_to_num(weights[t], nan=0.0)
            realized = realized_sd(tr, a, t, ahead)
            for name in MODELS:
                key = (name, t)
                if key not in cache:
                    try:
                        cache[key] = align_risk(models.risk_at(name, t), symbols)
                    except LookupError:
                        cache[key] = (None, 0)
                risk, uncovered = cache[key]
                if risk is None:
                    continue
                f = math.sqrt(max(_forecast_var(risk, a), 0.0) / YEAR)
                out.append(
                    {
                        "seed": seed,
                        "run_id": job["run_id"],
                        "family": job["family"],
                        "date": d,
                        "model": name,
                        "forecast": f * math.sqrt(YEAR) * BP,
                        "realized": realized * math.sqrt(YEAR) * BP,
                        "bias": realized / f if f > 0 else None,
                        "uncovered": uncovered,
                    }
                )
    return out


def risk_accuracy(cat: Catalog, *, workers: int = 4, log: Callable[[str], None] = print) -> Result:
    p = cat.preset
    sel = pl.concat(
        [
            cat.core(
                convention="netted",
                strategy=["tax_aware", "threshold", "no_harvest", "index_tracker"],
            ).with_columns(family=pl.col("strategy")),
            cat.core(
                convention="netted", start_day=0, strategy=[f"tax_aware_cap{c}" for c in p.caps]
            ).with_columns(family=pl.lit("capped")),
            cat.select(kind="onboard", cost=COST).with_columns(family=pl.lit("onboarding")),
        ],
        how="vertical_relaxed",
    )
    jobs: dict[int, list[dict[str, Any]]] = {}
    for r in sel.iter_rows(named=True):
        path = cat.path(r["run_id"])
        jobs.setdefault(r["seed"], []).append(
            {
                "run_id": r["run_id"],
                "family": r["family"],
                "lots": str(path / "lot_snapshot.parquet"),
                "daily": str(path / "daily.parquet"),
            }
        )
    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    args = [(s, p.synth(s).to_json(), jobs[s], p.eval_ahead) for s in sorted(jobs)]
    if workers <= 0:
        for a in args:
            rows += _score_market(*a)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            for part in pool.map(_score_market, *zip(*args, strict=True)):
                rows += part
                log(f"risk accuracy: {len(rows)} forecasts scored")
    # In a set order, so that the figure's seeded sample is the same on every build.
    scored = pl.DataFrame(rows, infer_schema_length=None).sort(["seed", "run_id", "date", "model"])
    lo_band, hi_band = bias_band(p.eval_ahead)
    scored = scored.with_columns(inside=(pl.col("bias") >= lo_band) & (pl.col("bias") <= hi_band))
    bias = across(scored, "bias", ("model",))
    inside = across(scored.with_columns(pl.col("inside").cast(pl.Float64)), "inside", ("model",))
    pooled = (
        scored.group_by(["model", "seed"])
        .agg(ratio=((pl.col("realized") ** 2).sum() / (pl.col("forecast") ** 2).sum()).sqrt())
        .sort(["model", "seed"])
    )
    ratio = across(pooled, "ratio", ("model",))
    # Post hoc: each model less the control on the same market. The control is
    # right by construction, so this and not the distance from one is the error.
    means = by_market(scored, "bias", ("model",))
    fitted = [m for m in MODELS if m != "truth"]
    excess = [
        {"model": m, **across(paired(means, "bias", "model", m, "truth"), "diff")[0]}
        for m in fitted
    ]
    excess_ratio = [
        {"model": m, **across(paired(pooled, "ratio", "model", m, "truth"), "diff")[0]}
        for m in fitted
    ]
    by_family = across(scored, "bias", ("model", "family"))

    # 5b: the optimizer with each model in the loop.
    rk = cat.select(kind="risk").with_columns(
        te=BP * pl.col("tracking_error_realized"),
        forecast=BP * pl.col("forecast_te_rms"),
        ratio=pl.col("tracking_error_realized") / pl.col("forecast_te_rms"),
    )
    per_call = []
    for r in rk.iter_rows(named=True):
        opt = cat.manifests[r["run_id"]].get("optimizer") or {}
        per_call.append(
            {
                "run_id": r["run_id"],
                "per_call": opt.get("seconds", 0.0) / max(opt.get("calls", 1), 1),
            }
        )
    rk = rk.join(pl.DataFrame(per_call), on="run_id")
    loop = {v: across(rk, v, ("risk",)) for v in ("te", "forecast", "ratio", "per_call")}

    # The backtests' own forecasts (the generator's covariance).
    own = cat.core(convention="netted").with_columns(
        ratio=pl.col("tracking_error_realized") / pl.col("forecast_te_rms")
    )
    own_ratio = across(own, "ratio", ("strategy",))
    numbers: dict[str, Any] = {}
    for name in MODELS:
        _flat(f"H5.{name}.bias", next((r for r in bias if r["model"] == name), {}), numbers)
        _flat(f"H5.{name}.inside", next((r for r in inside if r["model"] == name), {}), numbers)
        _flat(f"H5.{name}.ratio", next((r for r in ratio if r["model"] == name), {}), numbers)
        _flat(f"H5.{name}.excess", next((r for r in excess if r["model"] == name), {}), numbers)
        _flat(
            f"H5.{name}.excess_ratio",
            next((r for r in excess_ratio if r["model"] == name), {}),
            numbers,
        )
        for v in ("te", "ratio", "per_call"):
            _flat(f"loop.{name}.{v}", next((r for r in loop[v] if r["risk"] == name), {}), numbers)
    numbers["band_lo"], numbers["band_hi"] = lo_band, hi_band
    numbers["perfect"] = perfect_bias(p.eval_ahead)
    numbers["portfolios"] = int(scored.filter(pl.col("model") == "truth").height)
    numbers["eval_ahead"] = p.eval_ahead
    numbers["seconds"] = round(time.perf_counter() - started, 1)
    data = {
        "bias": bias,
        "inside": inside,
        "ratio": ratio,
        "excess": excess,
        "excess_ratio": excess_ratio,
        "by_family": by_family,
        "loop": loop,
        "own": own_ratio,
        "band": [lo_band, hi_band],
        "scatter": _scatter(scored),
    }
    used = sorted(
        set(sel["run_id"].to_list()) | set(rk["run_id"].to_list()) | set(own["run_id"].to_list())
    )
    return Result(
        "risk_accuracy", "Risk-model accuracy", data, numbers, used, {"scored": scored, "loop": rk}
    )


def _scatter(scored: pl.DataFrame, per_model: int = 600) -> list[dict[str, Any]]:
    """A fixed, seeded sample of portfolios for the figure (all of them are in the table)."""
    out: list[dict[str, Any]] = []
    for name in MODELS:
        part = scored.filter(pl.col("model") == name)
        if len(part) > per_model:
            part = part.sample(per_model, seed=0)
        out += part.select(["model", "family", "forecast", "realized"]).to_dicts()
    return out


# -------------------------------------------------------- result 6: sensitivity


def cost_shift(costs: pl.DataFrame) -> pl.DataFrame:
    """Each pair's ``a_post`` less the same pair's at the base cost, as ``shift``."""
    base = costs.filter(pl.col("cost") == COST).select(
        ["seed", "strategy", pl.col("a_post").alias("a_base")]
    )
    return costs.join(base, on=["seed", "strategy"]).with_columns(
        shift=pl.col("a_post") - pl.col("a_base")
    )


def sensitivity(cat: Catalog) -> Result:
    keys = ("seed",)
    out: dict[str, Any] = {}
    numbers: dict[str, Any] = {}
    used: list[pl.DataFrame] = []
    # Costs: the headline on start day 0 at each cost.
    cost_rows = []
    for cost in (COSTS[0], COST, COSTS[1]):
        runs = cat.core(cost=cost, start_day=0, convention="netted")
        base = runs.filter(pl.col("strategy") == "no_harvest")
        for name in ("tax_aware", "threshold", "index_tracker"):
            pr = pairs(cat, runs.filter(pl.col("strategy") == name), base, keys)
            cost_rows.append(pr.with_columns(cost=pl.lit(cost)))
    costs = pl.concat(cost_rows)
    used.append(costs)
    out["costs"] = {
        v: across(costs, v, ("strategy", "cost"))
        for v in ("a_post", "a_pre", "pre_tax", "tax_part")
    }
    shift = cost_shift(costs)
    out["cost_shift"] = across(shift.filter(pl.col("cost") != COST), "shift", ("strategy", "cost"))
    for r in out["costs"]["a_post"]:
        _flat(f"H6.cost{r['cost']}.{r['strategy']}", r, numbers)
    for r in out["cost_shift"]:
        _flat(f"H6.shift{r['cost']}.{r['strategy']}", r, numbers)
    # Exits: markets of the same recipe with no delistings and no worthless exits.
    plain = cat.core(exits=False, start_day=0, convention="netted")
    pb = plain.filter(pl.col("strategy") == "no_harvest")
    ex_rows = [
        pairs(cat, plain.filter(pl.col("strategy") == n), pb, keys)
        for n in ("tax_aware", "threshold")
    ]
    ex = pl.concat(ex_rows).with_columns(exits=pl.lit(False))
    used.append(ex)
    base_ex = costs.filter(pl.col("cost") == COST).select(
        ["seed", "strategy", pl.col("a_post").alias("a_base")]
    )
    ex = ex.join(base_ex, on=["seed", "strategy"]).with_columns(
        diff=pl.col("a_post") - pl.col("a_base")
    )
    out["exits"] = {v: across(ex, v, ("strategy",)) for v in ("a_post", "a_base", "diff")}
    for v in ("a_post", "a_base", "diff"):
        _flat(
            f"H6.exits.{v}",
            next((r for r in out["exits"][v] if r["strategy"] == "tax_aware"), {}),
            numbers,
        )
    # Decay and the name cap at the other costs.
    dec = {c: decay(cat, cost=c) for c in (COSTS[0], COST, COSTS[1])}
    out["decay"] = {
        c: {"H2": {k.split(".", 1)[1]: v for k, v in r.numbers.items() if k.startswith("H2.")}}
        for c, r in dec.items()
    }
    for c, r in dec.items():
        numbers[f"H6.decay{c}.mean"] = r.numbers.get("H2.mean")
        numbers[f"H6.decay{c}.lo"] = r.numbers.get("H2.lo")
        numbers[f"H6.decay{c}.hi"] = r.numbers.get("H2.hi")
    p = cat.preset
    capped = f"tax_aware_cap{p.cap_cost}"
    cap_rows = []
    for cost in (COST, COSTS[1]):
        runs = cat.core(
            cost=cost,
            start_day=0,
            convention="netted",
            strategy=[capped, "tax_aware", "no_harvest"],
        )
        base = runs.filter(pl.col("strategy") == "no_harvest")
        pr = pairs(cat, runs.filter(pl.col("strategy") != "no_harvest"), base, keys)
        cap_rows.append(
            pr.with_columns(cost=pl.lit(cost), te=BP * pl.col("tracking_error_realized"))
        )
    caps = pl.concat(cap_rows)
    used.append(caps)
    out["cap"] = {v: across(caps, v, ("strategy", "cost")) for v in ("te", "a_post")}
    for v in ("te", "a_post"):
        for r in out["cap"][v]:
            _flat(f"H6.cap.{r['strategy']}.{r['cost']}.{v}", r, numbers)
    out["cap_name"] = capped
    numbers["H6.cap_cap"] = p.cap_cost
    used_ids = _ids(*[u.select([c for c in u.columns if c.startswith("run_id")]) for u in used])
    for r in dec.values():
        used_ids = sorted(set(used_ids) | set(r.run_ids))
    return Result(
        "sensitivity",
        "Sensitivity to costs and exits",
        out,
        numbers,
        used_ids,
        {"costs": costs, "exits": ex, "cap": caps},
    )


# ------------------------------------------------------------- calibration


def _market_stats(seed: int, synth_json: dict[str, Any]) -> dict[str, Any]:
    spec = SynthSpec.from_json(synth_json)
    made = make(spec)
    panel = made.panel
    tr = np.asarray(panel.total_return, dtype=np.float64)
    level = np.asarray(made.index.level)
    idx_ret = level[1:] / level[:-1] - 1.0
    w = np.asarray(made.index.all_weights)
    members = np.flatnonzero((np.nan_to_num(w) > 0).any(axis=0))
    r = tr[1:, members]
    vol = np.nanstd(r, axis=0) * math.sqrt(YEAR)
    rng = np.random.default_rng(seed)
    sample = rng.choice(r.shape[1], size=min(120, r.shape[1]), replace=False)
    sub = r[:, sample]
    ok = np.isfinite(sub).all(axis=1)
    corr = np.asarray(np.corrcoef(sub[ok].T), dtype=np.float64)
    off = corr[~np.eye(len(sample), dtype=bool)]
    annual = []
    for y in range(len(level) // YEAR):
        block = tr[y * YEAR + 1 : (y + 1) * YEAR + 1, members]
        full = np.isfinite(block).all(axis=0)
        if full.sum() > 10:
            annual.append(float(np.std(np.prod(1.0 + block[:, full], axis=0) - 1.0)))
    x = idx_ret - idx_ret.mean()
    kurt = float((x**4).mean() / (x**2).mean() ** 2 - 3.0)
    acts = panel.action_table
    years = len(level) / YEAR
    kinds = acts.group_by("kind").len().to_dicts() if len(acts) else []
    count = {k["kind"]: int(k["len"]) for k in kinds}
    exits = sum(count.get(k, 0) for k in ("merger_cash", "merger_stock", "delisting", "worthless"))
    return {
        "seed": seed,
        "exits_on": spec.delistings > 0,
        "index_vol": float(np.std(idx_ret) * math.sqrt(YEAR)),
        "index_growth": float((level[-1] / level[0]) ** (1 / years) - 1.0),
        "stock_vol_median": float(np.nanmedian(vol)),
        "pair_corr_mean": float(np.nanmean(off)),
        "dispersion_1y": float(np.mean(annual)) if annual else None,
        "index_kurtosis": kurt,
        "exits_per_year": exits / years,
        "dividends_per_year": count.get("cash_dividend", 0) / years,
        "securities": len(panel.symbols),
    }


def calibration(cat: Catalog, *, workers: int = 4) -> Result:
    p = cat.preset
    args = [(s, p.synth(s).to_json()) for s in p.seeds]
    args += [(s, p.synth(s, delistings=0.0, worthless=0.0).to_json()) for s in p.seeds]
    if workers <= 0:
        rows = [_market_stats(*a) for a in args]
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            rows = list(pool.map(_market_stats, *zip(*args, strict=True)))
    frame = pl.DataFrame(rows, infer_schema_length=None)
    stats = (
        "index_vol",
        "index_growth",
        "stock_vol_median",
        "pair_corr_mean",
        "dispersion_1y",
        "index_kurtosis",
        "exits_per_year",
        "dividends_per_year",
    )
    table: dict[str, dict[str, dict[str, float]]] = {}
    numbers: dict[str, Any] = {}
    for flag, label in ((True, "base"), (False, "noexit")):
        part = frame.filter(pl.col("exits_on") == flag)
        table[label] = {}
        for s in stats:
            v = part[s].drop_nulls().to_numpy()
            table[label][s] = {
                "mean": float(v.mean()),
                "min": float(v.min()),
                "max": float(v.max()),
            }
            for k in ("mean", "min", "max"):
                numbers[f"cal.{label}.{s}.{k}"] = table[label][s][k]
    return Result(
        "calibration",
        "Market calibration",
        {"table": table, "markets": rows},
        numbers,
        [],
        {"markets": frame},
    )


# ------------------------------------------------------------------ writing

BUILDERS: dict[str, Callable[..., Result]] = {
    "calibration": calibration,
    "tax-alpha": tax_alpha,
    "decay": decay,
    "name-cap": name_cap,
    "onboarding": onboarding,
    "risk-accuracy": risk_accuracy,
    "sensitivity": sensitivity,
}


def _plain(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (date, datetime)):
        return x.isoformat()
    if isinstance(x, (np.floating, float)):
        f = float(x)
        return f if math.isfinite(f) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


def _content(result: Result) -> dict[str, Any]:
    out: dict[str, Any] = _plain(
        {
            "name": result.name,
            "title": result.title,
            "data": result.data,
            "numbers": result.numbers,
        }
    )
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Mismatch(RuntimeError):
    """A figure's files are not the ones its builder wrote, or are another preset's."""


def write(result: Result, cat: Catalog, folder: Path, command: str) -> dict[str, Any]:
    """``results/<name>/``: data.json, one parquet per table, manifest.json."""
    out = folder / "results" / result.name
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "data.json", _content(result))
    for name, frame in result.tables.items():
        frame.write_parquet(out / f"{name}.parquet")
    runs = (
        cat.runs.filter(pl.col("run_id").is_in(result.run_ids))
        if result.run_ids
        else cat.runs.head(0)
    )
    manifest = {
        "name": result.name,
        "title": result.title,
        "command": command,
        "built": datetime.now(UTC).isoformat(),
        "code": proc.code_version(),
        "design": _plain(describe(cat.preset)),
        "runs": result.run_ids,
        "run_count": len(result.run_ids),
        "run_code": sorted(set(runs["git_sha"].to_list())) if len(runs) else [],
        "runs_from_dirty_tree": int(runs["dirty"].sum()) if len(runs) else 0,
        "evidence_caveats": cat.caveats(result.run_ids),
        "missing_runs": len(cat.missing),
        "tables": sorted(result.tables),
        "files": {
            f: _sha256(out / f)
            for f in ("data.json", *(f"{t}.parquet" for t in sorted(result.tables)))
        },
    }
    write_json(out / "manifest.json", _plain(manifest))
    return manifest


def _result(name: str, cat: Catalog, workers: int) -> Result:
    fn = BUILDERS[name]
    return fn(cat, workers=workers) if name in ("risk-accuracy", "calibration") else fn(cat)


def build(
    name: str,
    folder: Path,
    preset: Preset,
    *,
    allow_partial: bool = False,
    workers: int = 4,
    command: str = "",
) -> dict[str, Any]:
    cat = Catalog.load(folder, preset, allow_partial=allow_partial)
    result = _result(name, cat, workers)
    return write(result, cat, folder, command or f"python -m openharvest.study {name}")


def read(folder: Path, name: str, preset: Preset) -> tuple[dict[str, Any], dict[str, Any]]:
    """A figure's data and manifest, refused unless they are ``preset``'s and unchanged."""
    where = folder / "results" / name
    manifest: dict[str, Any] = json.loads((where / "manifest.json").read_text(encoding="utf-8"))
    built_for = manifest.get("design", {}).get("preset")
    if built_for != _plain(asdict(preset)):
        given = (built_for or {}).get("name", "unknown")
        raise Mismatch(
            f"{where} was built for preset {given!r}, not for {preset.name!r} as it is now; "
            f"build it again or pass the preset it was built for"
        )
    files = manifest.get("files", {})
    if "data.json" not in files:
        raise Mismatch(f"{where}: its manifest records no hash of data.json; build it again")
    for file, digest in files.items():
        path = where / file
        if not path.exists() or _sha256(path) != digest:
            raise Mismatch(f"{path} is not the file its builder wrote; build the figure again")
    data: dict[str, Any] = json.loads((where / "data.json").read_text(encoding="utf-8"))
    return data, manifest


UNTIMED = ("numbers.seconds",)  # how long a build took: not a result


def differences(a: Any, b: Any, at: str = "", rel: float = 1e-9) -> list[str]:
    """Where two figure contents differ; floats within ``rel`` of each other are equal."""
    if at in UNTIMED:
        return []
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{at}.{k}".lstrip(".") + " is on one side only" for k in sorted(set(a) ^ set(b))]
        for k in a:
            if k in b:
                out += differences(a[k], b[k], f"{at}.{k}".lstrip("."), rel)
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{at} has {len(a)} entries against {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b, strict=True))
                for d in differences(x, y, f"{at}[{i}]", rel)]  # fmt: skip
    numeric = (int, float)
    if isinstance(a, numeric) and isinstance(b, numeric):
        return [] if math.isclose(a, b, rel_tol=rel, abs_tol=1e-9) else [f"{at}: {a} against {b}"]
    return [] if a == b else [f"{at}: {a!r} against {b!r}"]


def verify_results(folder: Path, preset: Preset, *, workers: int = 4) -> list[str]:
    """Build every figure again from the runs, in memory; list what ``results/`` has wrong."""
    cat = Catalog.load(folder, preset)
    wrong: list[str] = []
    for name in BUILDERS:
        result = _result(name, cat, workers)
        try:
            data, manifest = read(folder, result.name, preset)
        except (Mismatch, FileNotFoundError) as err:
            wrong.append(str(err))
            continue
        # Through JSON, as the stored one went.
        again = json.loads(json.dumps(_content(result)))
        wrong += [
            f"{result.name}: stored against rebuilt, {d}" for d in differences(data, again)[:5]
        ]
        if manifest["runs"] != result.run_ids:
            wrong.append(f"{result.name}: its manifest lists other runs than the figure reads")
    return wrong
