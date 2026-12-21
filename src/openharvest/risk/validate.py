"""The validation harness: one command, one report.

    uv run python -m openharvest.risk validate            # everything
    uv run python -m openharvest.risk validate --quick    # small sizes, a minute

It writes ``<data root>/risk/reports/validation.json`` and ``validation.md``
and, with ``--docs``, replaces the marked results section of
``docs/risk-model.md``. Seeds and sizes are fixed, so a rerun gives the same
numbers.

Synthetic parts say whether the estimators find what was put into a market
whose truth is known. They say nothing about real markets. The real part is a
pipeline check on whatever prices are stored; while the price panel is small
its accuracy numbers are not findings and are not reported as such.
"""

from __future__ import annotations

import platform
import shutil
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import polars as pl

from ..data import shares as share_data
from ..data.atomic import write_json, write_text
from ..data.backfill import current_prices_dir
from ..data.paths import REPO_ROOT, Layout
from ..interfaces import FactorRisk
from ..synthetic import make_market
from . import pipeline
from .baselines import PCAModel, PCAParams, ShrinkageModel, ShrinkageParams
from .evaluate import FAMILIES, FAMILY_NOTES, PanelModel, Truth, walk_forward
from .fundamental import FundamentalParams, fit
from .panel import Panel, from_market
from .portfolios import subset
from .realdata import SHARE_BASIS, Inputs, build_panel, load_inputs, share_panel
from .simulate import SimMarket, SimSpec, simulate
from .stats import TRADING_DAYS, Bools, Ints, screen_returns
from .store import TABLES, RiskStore, StateMismatch, model_dir

BEGIN, END = "<!-- validation:begin -->", "<!-- validation:end -->"
MODELS = ("fundamental", "pca", "ledoit_wolf")
REAL_START = date(2009, 1, 2)


@dataclass(frozen=True)
class Case:
    name: str
    what: str
    panel: Panel
    truth: Truth
    listed: Callable[[int], Bools] | None
    sim: SimMarket | None


def _repo_case(n: int, t: int, seed: int) -> Case:
    market = make_market(n, t, seed=seed)

    def truth(day: int, idx: Ints) -> FactorRisk:
        return subset(market.risk(day), idx)

    return Case(
        "repo_market",
        "`synthetic.make_market`: market betas, sector factors, stock noise; no style factors",
        from_market(market, market.sectors, market.shares, market.n_sectors),
        truth,
        None,
        None,
    )


def _sim_case(name: str, what: str, spec: SimSpec) -> Case:
    sim = simulate(spec)
    return Case(name, what, sim.panel, sim.truth, lambda t: sim.alive[t], sim)


def cases(quick: bool) -> list[Case]:
    n, t = (150, 900) if quick else (500, 2016)
    base = SimSpec(n_stocks=n, n_days=t)
    out = [
        _repo_case(n, t, 11),
        _sim_case("styled", "style factors that carry risk, constant volatility",
                  replace(base, seed=12)),
    ]  # fmt: skip
    if quick:
        return out
    return [
        *out,
        _sim_case("regimes", "as styled, with market-wide volatility that drifts (log-vol spread "
                  "0.35, half-life 60 days)", replace(base, seed=13, regime_vol=0.35)),
        _sim_case("serial", "as styled, with factor returns serially correlated (0.15 a day)",
                  replace(base, seed=14, factor_ar=0.15)),
        _sim_case("churn", "as styled, with 30% of stocks listing late, 20% delisting, 1% of "
                  "prices missing and 20% of stocks without descriptors in their first year",
                  replace(base, seed=15, entry_frac=0.3, exit_frac=0.2, missing_ret=0.01,
                          missing_raw=0.2)),
    ]  # fmt: skip


def _models(panel: Panel, params: FundamentalParams, quick: bool) -> list[PanelModel]:
    fund, _ = fit(panel, params, name="fundamental")
    pca = PCAParams(window=252 if quick else 504)
    return [fund, PCAModel(panel, pca), ShrinkageModel(panel, ShrinkageParams())]


def accuracy(case: Case, quick: bool, params: FundamentalParams) -> dict[str, object]:
    start = 300 if quick else 504
    wf = walk_forward(
        case.panel,
        _models(case.panel, params, quick),
        start=start,
        truth=case.truth,
        listed=case.listed,
        n_held=30 if quick else 50,
        seed=1,
    )
    return {
        "case": case.name,
        "what": case.what,
        "stocks": case.panel.n_stocks,
        "days": case.panel.n_days,
        "periods": wf.periods,
        "mean_covered": float(np.mean(wf.stocks)),
        "lost_stock_days": wf.lost_returns,
        "scores": {m: {f: s.as_dict() for f, s in fams.items()} for m, fams in wf.scores().items()},
    }


ABLATIONS: dict[str, dict[str, object]] = {
    "default": {},
    "no leverage scaling": {"leverage_scaling": False},
    "no noise subtraction": {"noise_subtraction": False},
    "neither noise step": {"leverage_scaling": False, "noise_subtraction": False},
    "no regime adjustment": {"vra_half_life": 0},
    "no specific shrinkage": {"spec_shrink_q": 0.0},
    "no Newey-West": {"nw_lags_vol": 0, "nw_lags_corr": 0},
}


def ablations(case: Case, quick: bool) -> dict[str, object]:
    """The fundamental model with one option off at a time, on one case."""
    models: list[PanelModel] = []
    for label, change in ABLATIONS.items():
        fitted, _ = fit(case.panel, replace(FundamentalParams(), **change), name=label)  # type: ignore[arg-type]
        models.append(fitted)
    wf = walk_forward(
        case.panel,
        models,
        start=300 if quick else 504,
        truth=case.truth,
        listed=case.listed,
        n_held=30 if quick else 50,
        seed=1,
    )
    return {
        "case": case.name,
        "scores": {m: {f: s.as_dict() for f, s in fams.items()} for m, fams in wf.scores().items()},
    }


def recovery(case: Case) -> dict[str, object]:
    """How well estimated factor returns and volatilities match the truth."""
    sim = case.sim
    assert sim is not None and sim.exposures is not None
    fitted, _ = fit(case.panel, FundamentalParams())
    j = sim.spec.n_sectors
    est, true = fitted.factor_ret, sim.factor_ret
    ok = np.isfinite(est[:, 0])
    ok[: FundamentalParams().burn_in] = False
    # The model's sector returns are relative to the cap-weighted sector mean
    # and its market return includes that mean; put the truth in those terms.
    cap = np.where(np.isfinite(case.panel.cap), case.panel.cap, 0.0)
    onehot = np.zeros((case.panel.n_stocks, j))
    onehot[np.arange(case.panel.n_stocks), case.panel.sector] = 1.0
    sec_cap = cap @ onehot
    w = np.vstack([np.zeros((1, j)), sec_cap[:-1] / np.maximum(sec_cap[:-1].sum(1), 1)[:, None]])
    mean = (w * true[:, 1 : 1 + j]).sum(axis=1)
    pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {"market": (est[:, 0], true[:, 0] + mean)}
    for i in range(j):
        pairs[f"sector_{i}"] = (est[:, 1 + i], true[:, 1 + i] - mean)
    for name in ("size", "beta", "value", "quality"):
        pairs[name] = (
            est[:, fitted.factors.index(name)],
            true[:, sim.factors.index(name)],
        )
    rows: dict[str, dict[str, float]] = {}
    for name, (a, b) in pairs.items():
        a, b = a[ok], b[ok]
        rows[name] = {
            "correlation": float(np.corrcoef(a, b)[0, 1]),
            "rmse_over_true_vol": float(np.sqrt(np.mean((a - b) ** 2)) / b.std()),
        }
    sector = [rows.pop(f"sector_{i}") for i in range(j)]
    rows["sectors (mean)"] = {k: float(np.mean([s[k] for s in sector])) for k in sector[0]}
    # Forecast factor volatility over the truth, averaged over forecast days.
    days = np.flatnonzero(np.isfinite(fitted.factor_cov[:, 0, 0]))[::21]
    days = days[days + 1 < case.panel.n_days]
    ratio: dict[str, float] = {}
    for name in ("size", "value", "quality"):
        k_est, k_true = fitted.factors.index(name), sim.factors.index(name)
        model_vol = np.sqrt(fitted.factor_cov[days, k_est, k_est])
        true_vol = np.sqrt(sim.factor_cov[k_true, k_true]) * sim.regime[days + 1]
        ratio[name] = float(np.mean(model_vol / true_vol))
    return {"case": case.name, "factor_returns": rows, "factor_vol_ratio": ratio}


def size_grid(quick: bool) -> list[dict[str, object]]:
    """Forecast against true volatility as the numbers of stocks and days vary."""
    sizes = [(100, 756), (300, 756)] if quick else [
        (n, t) for n in (100, 500, 1500) for t in (756, 1512, 2520)
    ]  # fmt: skip
    out: list[dict[str, object]] = []
    for n, t in sizes:
        sim = simulate(SimSpec(n_stocks=n, n_days=t, seed=100 + n + t))
        models = _models(sim.panel, FundamentalParams(), quick=t < 1000)
        wf = walk_forward(
            sim.panel,
            models,
            start=max(300, (2 * t) // 3),
            truth=sim.truth,
            step=42,
            n_held=min(50, n // 3),
            n_random=4,
            n_trackers=2,
            min_stocks=40,
            seed=2,
        )
        for model, fams in wf.scores().items():
            out.append(
                {
                    "stocks": n,
                    "days": t,
                    "model": model,
                    **{f"{fam}_ratio": fams[fam].vol_ratio for fam in FAMILIES},
                    **{f"{fam}_rmse": fams[fam].vol_rmse for fam in FAMILIES},
                }
            )
    return out


# --- the real panel -----------------------------------------------------------------


def _validate_tables(folder: Path) -> dict[str, int]:
    """Read every stored file back through its contract. Returns rows per table."""
    rows: dict[str, int] = {}
    for name, table in TABLES.items():
        total = 0
        for path in sorted((folder / name).glob("year=*/month=*.parquet")):
            total += len(table.validate(pl.read_parquet(path)))
        rows[name] = total
    return rows


def cap_outliers(panel: Panel) -> dict[str, object]:
    """Stock-days whose cap is far from the stock's own usual level.

    The measure is the reviewer's: ``q = log(cap / total-return index)`` moves
    only when the share count does (and with dividends), so a stock-day whose
    ``q`` is far from the stock's median ``q`` has a count unlike the rest of
    its history. That is an error when the count is wrong and a fact when the
    company really re-organised; the stocks are listed so each can be read.
    The index uses returns as stored, bad prints included, as the first
    measurement did.
    """
    lr = np.where(np.isfinite(panel.ret), np.log1p(np.maximum(panel.ret, -0.999999)), 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        q = np.log(panel.cap) - np.cumsum(lr, axis=0)
    fin = np.isfinite(q)
    med = np.array(
        [np.median(q[fin[:, n], n]) if fin[:, n].any() else np.nan for n in range(q.shape[1])]
    )
    off = np.abs(q - med[None, :])
    out: dict[str, object] = {"stock_days": int(fin.sum())}
    for factor in (1.8, 5.0, 100.0):
        m = fin & (off > np.log(factor))
        out[f"over_x{factor:g}"] = int(m.sum())
    m = fin & (off > np.log(5.0))
    out["stocks_over_x5"] = [
        {
            "sid": int(panel.sids[n]),
            "days": int(m[:, n].sum()),
            "first": panel.dates[int(np.flatnonzero(m[:, n])[0])].isoformat(),
            "last": panel.dates[int(np.flatnonzero(m[:, n])[-1])].isoformat(),
            "largest": float(np.exp(off[m[:, n], n].max())),
        }
        for n in np.flatnonzero(m.any(axis=0)).tolist()
    ]
    return out


def _history_by_year(diag: pl.DataFrame) -> list[dict[str, object]]:
    rows = (
        diag.with_columns(pl.col("date").dt.year().alias("year"))
        .group_by("year")
        .agg(
            pl.len().alias("days"),
            pl.col("market_vol").min().alias("vol_min"),
            pl.col("market_vol").median().alias("vol_median"),
            pl.col("market_vol").max().alias("vol_max"),
            pl.col("covered").sum(),
            pl.col("with_forecast").sum(),
            pl.col("no_cap").sum(),
            pl.col("carried_shares").sum(),
            pl.col("regression_names").mean().alias("regression_names"),
            pl.col("returns_held").sum(),
            pl.col("returns_clipped").sum(),
        )
        .sort("year")
    )
    return rows.to_dicts()


def _mismatches(panel: Panel, scratch: Path) -> dict[str, str]:
    """The three ways an update used to go wrong without a word, on the real panel.

    Each fits to five days before the end and then updates with an input that
    does not continue that fit. The result recorded is what ``update_store``
    did: the message of the :class:`StateMismatch` it raised, or that it
    raised nothing.
    """
    cut = panel.n_days - 6
    tail = max(cut - 320, 0)
    out: dict[str, str] = {}

    def attempt(label: str, fitted: Panel, update: Panel) -> None:
        pipeline.fit_to_store(fitted, scratch, tables=False)
        try:
            pipeline.update_store(update, scratch)
            out[label] = "NOT DETECTED: the update ran"
        except StateMismatch as error:
            out[label] = f"StateMismatch: {error}"

    whole = np.flatnonzero(panel.listed[tail : cut + 1].all(axis=0))
    drop = whole[:: max(len(whole) // 5, 1)][:5]
    keep = np.setdiff1d(np.arange(panel.n_stocks), drop)
    attempt(
        "five securities appear with full history",
        panel.columns(keep).rows(0, cut + 1),
        panel.rows(tail, panel.n_days),
    )
    revised = panel.ret.copy()
    revised[cut - 20] = revised[cut - 20] * 0.5
    attempt(
        "returns of one past day revised",
        panel.rows(0, cut + 1),
        panel.with_arrays(ret=revised).rows(tail, panel.n_days),
    )
    attempt(
        "panel starts after the state's last day",
        panel.rows(0, cut + 1),
        panel.rows(cut + 3, panel.n_days),
    )
    return out


def share_reader_check(inputs: Inputs, panel: Panel, days: int = 40) -> dict[str, object]:
    """The panel's share counts against ``data.shares.counts_on``, the reader of
    record, on ``days`` days spread over the panel plus its first and last.

    Every security of the panel is compared on each day: ``value_shares``,
    ``company_shares``, the basis and the period end of the count.
    """
    splits = share_data.split_rows(inputs.actions)
    began = time.perf_counter()
    built = share_panel(inputs.share_count, splits, panel.dates, panel.sids)
    seconds = time.perf_counter() - began
    picks = sorted({int(i) for i in np.linspace(0, panel.n_days - 1, days + 2)})
    differing = cells = 0
    began = time.perf_counter()
    for i in picks:
        got = share_data.counts_on(inputs.share_count, panel.dates[i], splits)
        ids = got["sid"].to_numpy().astype(np.int64)
        at = np.searchsorted(panel.sids, ids)
        ok = (at < panel.n_stocks) & (panel.sids[np.minimum(at, panel.n_stocks - 1)] == ids)
        at = at[ok]
        want = {
            "value": np.full(panel.n_stocks, np.nan),
            "company": np.full(panel.n_stocks, np.nan),
            "counted": np.full(panel.n_stocks, np.nan),
        }
        basis = np.zeros(panel.n_stocks, dtype=np.int8)
        for name, column in (("value", "value_shares"), ("company", "company_shares")):
            x = got[column].fill_null(np.nan).to_numpy()[ok]
            want[name][at] = np.where(x > 0, x, np.nan)
        want["counted"][at] = [d.toordinal() for d in got.filter(pl.Series(ok))["period_end"]]
        basis[at] = [SHARE_BASIS.index(b) for b in got.filter(pl.Series(ok))["basis"]]
        same = basis == built.basis[i]
        for name, have in (
            ("value", built.value[i]),
            ("company", built.company[i]),
            ("counted", built.counted[i]),
        ):
            same &= np.isclose(have, want[name], rtol=1e-12, atol=0.0, equal_nan=True)
        differing += int((~same).sum())
        cells += panel.n_stocks
    return {
        "days_compared": len(picks),
        "security_days_compared": cells,
        "differing": differing,
        "panel_seconds": seconds,
        "reader_seconds_per_day": (time.perf_counter() - began) / max(len(picks), 1),
        "evaluation_points": built.points,
    }


def backtest_return_check(layout: Layout, panel: Panel) -> dict[str, object]:
    """The panel's returns against the backtester's, stock-day by stock-day.

    The two read the same price and action rows through different code
    (``realdata.build_panel`` and ``backtest.market.resolve``), and a risk
    forecast is only about the account if they agree on what a holder earned.
    Every return the panel formed is compared. The one stated difference: a
    day the data layer flagged ``suspect_distribution`` is zero in the
    backtester (it neutralises the day) and held out here.
    """
    from ..backtest import real  # the backtester reads risk stores: import late

    ids = real.with_acquirers(layout, [int(s) for s in panel.sids])
    market, _ = real.load_market(layout, sids=ids, start=panel.dates[0], end=panel.dates[-1])
    row = {d: i for i, d in enumerate(market.dates)}
    col = {s: i for i, s in enumerate(market.symbols)}
    rows = np.array([row.get(d, -1) for d in panel.dates])
    cols = np.array([col[str(int(s))] for s in panel.sids])
    theirs = np.full(panel.ret.shape, np.nan)
    theirs[rows >= 0] = market.total_return[np.ix_(rows[rows >= 0], cols)]
    formed = np.isfinite(panel.ret)
    apart = formed & ~(np.abs(panel.ret - theirs) <= 1e-9)
    flagged = panel.flagged if panel.flagged is not None else np.zeros_like(formed)
    listed = [
        {
            "date": panel.dates[t].isoformat(),
            "sid": int(panel.sids[j]),
            "panel": float(panel.ret[t, j]),
            "backtester": float(theirs[t, j]),
            "flagged": bool(flagged[t, j]),
        }
        for t, j in np.argwhere(apart)[:50]
    ]
    return {
        "stock_days_compared": int(formed.sum()),
        "differing": int(apart.sum()),
        "differing_flagged_by_data_layer": int((apart & flagged).sum()),
        "differing_unexplained": int((apart & ~flagged).sum()),
        "rows": listed,
    }


def real_check(layout: Layout) -> dict[str, object]:
    """Run the whole pipeline on the stored tables and check what it wrote.

    Writes only under ``<data root>/risk/``. Reads everything else.
    """
    if current_prices_dir(layout) is None:
        return {"ran": False, "why": "no price tables under the data root"}
    out: dict[str, object] = {
        "ran": True,
        "start": REAL_START.isoformat(),
        "made": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    began = time.perf_counter()
    fitted = pipeline.real_fit(layout, start=REAL_START)
    out["fit_seconds"] = time.perf_counter() - began
    out["fit"] = fitted
    folder = model_dir(layout.root, pipeline.FUNDAMENTAL)
    out["tables"] = {pipeline.FUNDAMENTAL: _validate_tables(folder)}

    inputs = load_inputs(layout, REAL_START)
    panel, _ = build_panel(inputs)
    out["share_reader"] = share_reader_check(inputs, panel)
    out["backtest_returns"] = backtest_return_check(layout, panel)
    store = RiskStore(folder)
    diag = store.side("diagnostics")
    out["history_by_year"] = _history_by_year(diag)
    ready = diag.drop_nulls("market_vol")
    out["coverage"] = {
        "forecast_days": len(ready),
        "covered_stock_days": int(ready["covered"].sum()),
        "with_forecast": int(ready["with_forecast"].sum()),
        "no_cap": int(ready["no_cap"].sum()),
        "carried_shares": int(ready["carried_shares"].sum()),
        "returns_held": int(diag["returns_held"].sum()),
        "returns_clipped": int(diag["returns_clipped"].sum()),
        "returns": int(np.isfinite(panel.ret).sum()),
    }
    out["cap_outliers"] = cap_outliers(panel)
    p = FundamentalParams()
    raw = np.isfinite(panel.ret)
    _, _, held, _ = screen_returns(
        panel.ret, panel.explained, panel.flagged, hold=p.hold_return, clip_mads=p.clip_mads,
        clip_floor=p.clip_floor,
    )  # fmt: skip
    out["returns_before_screen"] = {
        "over_50pct": int((raw & (np.abs(panel.ret) > 0.5)).sum()),
        "over_100pct": int((raw & (panel.ret > 1.0)).sum()),
        "largest": float(np.nanmax(panel.ret)),
        "largest_kept": float(np.nanmax(np.where(held, np.nan, panel.ret))),
    }

    days = [t for t in pipeline.rebalance_days(panel.dates, "week") if t >= 504]
    baselines: dict[str, object] = {}
    for model in (PCAModel(panel, PCAParams(n_factors=5)), ShrinkageModel(panel)):
        b_folder = model_dir(layout.root, model.name)
        began = time.perf_counter()
        summary = pipeline.baseline_to_store(model, b_folder, days)
        summary["seconds"] = time.perf_counter() - began
        summary["fallback_stocks"] = model.fallbacks
        summary["schedule"] = "last trading day of each week"
        baselines[model.name] = summary
        tables = out["tables"]
        assert isinstance(tables, dict)
        tables[model.name] = _validate_tables(b_folder)
    out["baselines"] = baselines

    # The loader returns what the fit holds, and a forecast exists at the end.
    stored = store.dates()
    out["forecast_days"] = len(stored)
    if stored:
        risk = store.load(stored[-1])
        out["last_forecast"] = {
            "date": stored[-1].isoformat(),
            "stocks": risk.n_stocks,
            "factors": len(risk.factors),
            "fallback": len(store.fallback_kind(stored[-1])),
        }

    # Point in time on the real tables: a panel built from only what existed
    # at an earlier day equals the full panel up to that day, cell for cell.
    # Raw descriptors are stored as float32, so they are compared to 1e-5.
    differing = 0
    cuts = [panel.dates[i] for i in (panel.n_days // 3, (2 * panel.n_days) // 3, -6)]
    for day in cuts:
        early = pipeline.real_panel(layout, REAL_START, day)
        rows = len(early.dates)
        cols = np.searchsorted(panel.sids, early.sids)
        pairs: list[tuple[np.ndarray, np.ndarray, float]] = [
            (panel.ret, early.ret, 1e-12),
            (panel.cap, early.cap, 1e-12),
        ]
        if panel.size_cap is not None and early.size_cap is not None:
            pairs.append((panel.size_cap, early.size_cap, 1e-12))
        pairs += [(panel.raw[k], early.raw[k], 1e-5) for k in panel.raw]
        for whole, part, tol in pairs:
            same = np.isclose(whole[:rows][:, cols], part, rtol=tol, atol=0.0, equal_nan=True)
            differing += int((~same).sum())
    out["point_in_time"] = {"cuts": [d.isoformat() for d in cuts], "cells_differing": differing}

    # Incremental equals full on the real tables: fit to five days before the
    # end in a scratch folder, update, and compare the last days' tables.
    scratch = layout.root / "risk" / "_incremental_check"
    cut = panel.dates[-6]
    pipeline.real_fit(layout, start=REAL_START, end=cut, folder=scratch, reports=False)
    began = time.perf_counter()
    update = pipeline.real_update(layout, folder=scratch, reports=False)
    out["update_seconds"] = time.perf_counter() - began
    out["update_split"] = update.get("seconds")
    worst = 0.0
    for name in TABLES:
        value = "variance" if name == "specific_risk" else "value"
        key = [c for c in TABLES[name].key]
        month = sorted((folder / name).glob("year=*/month=*.parquet"))[-1]
        a = pl.read_parquet(month).filter(pl.col("date") > cut)
        b = pl.read_parquet(scratch / name / month.parent.name / month.name).filter(
            pl.col("date") > cut
        )
        both = a.join(b, on=key, how="full", suffix="_b")
        if both[value].null_count() or both[f"{value}_b"].null_count():
            worst = float("inf")
            continue
        scale = np.maximum(np.abs(both[value].to_numpy()), 1e-12)
        worst = max(
            worst,
            float((np.abs(both[value].to_numpy() - both[f"{value}_b"].to_numpy()) / scale).max()),
        )
    out["incremental"] = {
        "days_added": update.get("days_added"),
        "history_days_checked": update.get("history_days_checked"),
        "worst_relative_difference": worst,
    }
    out["mismatches"] = _mismatches(panel, scratch)
    shutil.rmtree(scratch)
    return out


# --- report -------------------------------------------------------------------------


def run(*, quick: bool, layout: Layout | None, real: bool) -> dict[str, object]:
    began = time.perf_counter()
    all_cases = cases(quick)
    report: dict[str, object] = {
        "made": datetime.now(UTC).isoformat(timespec="seconds"),
        "quick": quick,
        "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "numpy": np.__version__,
        "polars": pl.__version__,
        "params": asdict(FundamentalParams()),
        "trading_days": TRADING_DAYS,
        "accuracy": [accuracy(c, quick, FundamentalParams()) for c in all_cases],
        "ablations": [ablations(c, quick) for c in all_cases if c.name != "churn"],
        "recovery": [recovery(c) for c in all_cases if c.sim is not None],
        "size_grid": size_grid(quick),
    }
    if real and layout is not None:
        report["real"] = real_check(layout)
    report["seconds"] = time.perf_counter() - began
    return report


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _f(x: object, digits: int = 2) -> str:
    return "n/a" if not isinstance(x, int | float) or not np.isfinite(x) else f"{x:.{digits}f}"


def render(report: dict[str, object]) -> str:
    """The report as markdown. Also the text that goes into ``docs/risk-model.md``."""
    out: list[str] = []
    acc = report["accuracy"]
    assert isinstance(acc, list)
    size = "small sizes (`--quick`): not the reference run" if report["quick"] else "full sizes"
    out.append(
        f"Run of {str(report['made'])[:10]}, {size}, {report['machine']}, numpy "
        f"{report['numpy']}, polars {report['polars']}, {_f(report['seconds'], 0)} s. "
        "Synthetic markets only: these numbers show whether the estimators find a known "
        "truth, not how they do on real stocks."
    )
    out.append("\n**Portfolio families.** " + " ".join(
        f"`{k}`: {v}." for k, v in FAMILY_NOTES.items()))  # fmt: skip
    out.append(
        "\n**Columns.** *bias*: root mean square of daily returns over forecast daily "
        "volatility, out of sample; 1 is exact, above 1 means risk was understated; the "
        "bound is the 95% half-width under normal returns. *rolling out*: share of rolling "
        "12-period windows whose bias is outside its own 95% bounds (5% expected). *bias "
        "(period)*: the same from whole 21-day returns. *Q-like*: mean of v/f - ln(v/f) - 1 "
        "per period (lower is better). *forecast/true*: mean forecast volatility over the "
        "true one, and the root mean square of its error."
    )
    for a in acc:
        out.append(
            f"\n#### {a['case']}: {a['what']}\n\n{a['stocks']} stocks, {a['days']} days, "
            f"{a['periods']} holding periods of 21 days, {_f(a['mean_covered'], 0)} stocks "
            f"covered on average, {a['lost_stock_days']} stock-days lost to delisting inside a "
            "period.\n"
        )
        rows = []
        for model in MODELS:
            for fam in FAMILIES:
                s = a["scores"][model][fam]
                rows.append([
                    model, fam, f"{_f(s['bias'], 3)} ± {_f(s['bound'], 3)}",
                    _f(s["rolling_outside"]), _f(s["bias_horizon"], 3), _f(s["qlike"], 3),
                    _f(s["vol_ratio"], 3), _f(s["vol_rmse"], 3),
                ])  # fmt: skip
        out.append(_table(
            ["model", "portfolios", "bias", "rolling out", "bias (period)", "Q-like",
             "forecast/true", "rms error"], rows))  # fmt: skip

    out.append(
        "\n#### How many bias statistics are inside their own bound\n\nEach row above has a "
        "bias statistic and a 95% bound. By chance about one row in twenty should fall "
        "outside. Counted over the families of each case (five rows per model and case):\n"
    )
    rows = []
    for a in acc:
        line = [str(a["case"])]
        for model in MODELS:
            outside = [
                fam
                for fam in FAMILIES
                if abs(a["scores"][model][fam]["bias"] - 1.0) > a["scores"][model][fam]["bound"]
            ]
            line.append(
                f"{len(outside)} of {len(FAMILIES)}"
                + (f" ({', '.join(outside)})" if outside else "")
            )
        rows.append(line)
    total = ["all cases"]
    for model in MODELS:
        n_out = sum(
            abs(a["scores"][model][fam]["bias"] - 1.0) > a["scores"][model][fam]["bound"]
            for a in acc
            for fam in FAMILIES
        )
        total.append(f"{n_out} of {len(acc) * len(FAMILIES)}")
    rows.append(total)
    out.append(_table(["case", *(f"{m}: outside" for m in MODELS)], rows))

    abl = report["ablations"]
    assert isinstance(abl, list)
    out.append(
        "\n#### What each option of the fundamental model is worth\n\nOne option off at a "
        "time. Forecast over true volatility (1 is exact) and Q-like loss, for the two "
        "optimized families and the cap-weighted portfolio.\n"
    )
    rows = []
    for a in abl:
        for label in ABLATIONS:
            s = a["scores"][label]
            rows.append([
                a["case"], label,
                *(_f(s[f]["vol_ratio"], 3) for f in ("cap_weighted", "min_variance",
                                                      "active_tracker")),
                *(_f(s[f]["qlike"], 3) for f in ("cap_weighted", "min_variance",
                                                  "active_tracker")),
                _f(s["cap_weighted"]["bias_horizon"], 3),
            ])  # fmt: skip
    out.append(_table(
        ["case", "variant", "cap f/t", "min-var f/t", "tracker f/t", "cap Q", "min-var Q",
         "tracker Q", "cap bias (period)"], rows))  # fmt: skip

    rec = report["recovery"]
    assert isinstance(rec, list)
    out.append(
        "\n#### Factor returns and volatilities recovered\n\nCorrelation of estimated with "
        "true daily factor returns, their error as a share of the true factor's daily "
        "volatility, and forecast over true factor volatility. Beta is estimated from "
        "returns, so its exposures carry error; the others are observed.\n"
    )
    rows = []
    for r in rec:
        for name, v in r["factor_returns"].items():
            rows.append([
                r["case"], name, _f(v["correlation"], 3), _f(v["rmse_over_true_vol"], 3),
                _f(r["factor_vol_ratio"].get(name), 3),
            ])  # fmt: skip
    out.append(_table(["case", "factor", "correlation", "error / vol", "vol forecast/true"], rows))

    grid = report["size_grid"]
    assert isinstance(grid, list)
    out.append(
        "\n#### As the numbers of stocks and days vary\n\nStyled market. Mean forecast over "
        "true volatility on forecast days in the last third of each history.\n"
    )
    rows = [
        [str(g["stocks"]), str(g["days"]), str(g["model"]),
         *(_f(g[f"{fam}_ratio"], 3) for fam in FAMILIES)]
        for g in grid
    ]  # fmt: skip
    out.append(_table(["stocks", "days", "model", *FAMILIES], rows))

    real = report.get("real")
    if isinstance(real, dict) and real.get("ran"):
        out.append(_render_real(real))
    elif isinstance(real, dict):
        out.append(f"\n#### Real panel\n\nNot run: {real.get('why')}.")
    return "\n".join(out) + "\n"


def _render_real(real: dict[str, object]) -> str:
    fitted = real["fit"]
    tables = real["tables"]
    assert isinstance(fitted, dict) and isinstance(tables, dict)
    panel = fitted["panel"]
    inc = real["incremental"]
    pit = real["point_in_time"]
    cov = real["coverage"]
    vol = fitted.get("check", {})
    bounds = vol.get("bounds") or {}
    caps = real["cap_outliers"]
    before = real["returns_before_screen"]
    mism = real["mismatches"]
    base = real["baselines"]
    assert isinstance(pit, dict) and isinstance(cov, dict) and isinstance(vol, dict)
    assert isinstance(caps, dict) and isinstance(before, dict) and isinstance(mism, dict)
    assert isinstance(base, dict)
    last = real.get("last_forecast", {})
    assert isinstance(panel, dict) and isinstance(inc, dict) and isinstance(last, dict)
    reader = real["share_reader"]
    both = real.get("backtest_returns", {})
    assert isinstance(both, dict)
    basis = panel["priced_stock_days_by_share_basis"]
    assert isinstance(reader, dict) and isinstance(basis, dict)
    counts = fitted["counts"]
    fall = cov["no_cap"] + cov["carried_shares"]  # the second is 0 since 2026-12-20
    out = [
        "\n#### Real panel: a pipeline check, not a result\n",
        f"Run of {str(real.get('made', 'an earlier day'))[:10]} (the real tables can be "
        "checked again without the synthetic runs above). "
        f"The stored price tables hold {panel['securities']} common stocks over "
        f"{panel['days']} trading days from {real['start']}. That is far too few for a "
        f"model with {last.get('factors', 'n/a')} factors, so nothing here is a finding about "
        "accuracy, and the part of the M4 gate that asks for real-data accuracy is not met. "
        "What this shows: the commands run end to end on the real tables, everything written "
        "passes its contract, bad inputs are screened and counted, and the forecast history "
        "is plausible on every day.",
        "",
        _table(
            ["check", "result"],
            [
                ["full fit, tables and state written", f"{_f(real['fit_seconds'], 1)} s"],
                [
                    "forecast volatility of the cap-weighted covered portfolio, every stored day",
                    f"{vol.get('days')} days: minimum {_f(vol.get('min'), 3)}, median "
                    f"{_f(vol.get('median'), 3)}, maximum {_f(vol.get('max'), 3)} on "
                    f"{vol.get('max_day')}; largest one-day change x"
                    f"{_f(vol.get('largest_one_day_change'), 2)} on "
                    f"{vol.get('largest_change_day')}. The fit fails if any day is outside "
                    f"{_f(bounds.get('low'), 2)} to {_f(bounds.get('high'), 2)} or moves by "
                    f"more than x{_f(bounds.get('jump'), 2)} in a day",
                ],
                [
                    "returns before the screen",
                    f"{before['over_50pct']} beyond 50% in either direction, "
                    f"{before['over_100pct']} above +100%, largest {before['largest']:+.0%}",
                ],
                [
                    "every return the panel formed against the backtester's reading of the "
                    "same rows (`backtest.market`)",
                    f"{both.get('stock_days_compared', 0):,} stock-days compared, "
                    f"{both.get('differing', 'n/a')} differ: "
                    f"{both.get('differing_flagged_by_data_layer', 'n/a')} on days the data "
                    "layer flagged (zero in the backtester, held out here), "
                    f"{both.get('differing_unexplained', 'n/a')} otherwise",
                ],
                [
                    "returns held out (no corporate action explains them, or flagged by the "
                    "data layer) and clipped",
                    f"{cov['returns_held']} held, {cov['returns_clipped']:,} clipped, of "
                    f"{cov['returns']:,}; {panel['returns_flagged_by_data_layer']} of the held "
                    f"were flagged by the data layer; largest return kept "
                    f"{before['largest_kept']:+.0%} (before clipping)",
                ],
                [
                    "covered stock-days on forecast days, and how many have a forecast",
                    f"{cov['covered_stock_days']:,} priced, {cov['with_forecast']:,} with a "
                    f"forecast",
                ],
                [
                    "of those, covered by a fallback rule",
                    f"{fall:,} ({fall / max(cov['covered_stock_days'], 1):.1%}): "
                    f"{cov['no_cap']:,} with no market cap (a count older than 550 days is "
                    "not carried: the data layer drops it)",
                ],
                [
                    "share counts: the panel against `data.shares.counts_on`",
                    f"{reader['security_days_compared']:,} security-days on "
                    f"{reader['days_compared']} days compared, {reader['differing']} differ; "
                    f"the whole panel in {_f(reader['panel_seconds'], 2)} s against "
                    f"{_f(reader['reader_seconds_per_day'] * panel['days'], 0)} s for one call "
                    "a day",
                ],
                [
                    "priced stock-days by the basis of the count in force",
                    f"{basis['class']:,} on the security's own class, {basis['company']:,} on a "
                    f"company count, {basis['ads']:,} depositary (no market value), "
                    f"{basis['none']:,} with no count in date",
                ],
                [
                    "market values refused as on the wrong scale (among the day's 50 largest "
                    "and trading under 0.005% of it a day)",
                    f"{panel['caps_refused']} stock-days of "
                    f"{len(panel['securities_refused'])} securities",
                ],
                [
                    "returns not formed: to or from a `suspect_price` close; from a close "
                    "under 0.10 USD",
                    f"{panel['returns_not_formed_suspect_price']} and "
                    f"{panel['returns_not_formed_low_close']:,}",
                ],
                [
                    "distributions the vendor states twice (price factor and cash), counted once",
                    str(panel["distributions_stated_twice"]),
                ],
                [
                    "stock-days with a cap more than 1.8, 5 and 100 times from the stock's own "
                    "median level",
                    f"{caps['over_x1.8']:,}, {caps['over_x5']:,} and {caps['over_x100']:,} of "
                    f"{caps['stock_days']:,}",
                ],
                [
                    "one-day update path (five days added to a fit cut short)",
                    f"{_f(real['update_seconds'], 1)} s including building its panel; "
                    f"{inc['history_days_checked']} earlier days compared with the state; worst "
                    f"relative difference from the full fit {inc['worst_relative_difference']:.1e}",
                ],
                *[[f"update refused: {k}", str(v)] for k, v in mism.items()],
                [
                    "panel rebuilt from only what existed on " + ", ".join(pit["cuts"]),
                    f"{pit['cells_differing']} cells differ from the full panel up to that day",
                ],
                ["days with a stored forecast", str(real["forecast_days"])],
                [
                    "last forecast",
                    f"{last.get('date')}: {last.get('stocks')} stocks, {last.get('fallback')} of "
                    "them by a fallback rule",
                ],
                *[
                    [f"rows validated, `{m}`", ", ".join(f"{t} {n:,}" for t, n in rows.items())]
                    for m, rows in tables.items()
                ],
                *[
                    [
                        f"`{m}` stored on {b['schedule']}",
                        f"{b['days']} days, {b['skipped']} skipped, {b['floored_variances']} "
                        f"variances floored, {b['fallback_stocks']} short-history fallbacks",
                    ]
                    for m, b in base.items()
                ],
                ["days not estimated (too few stocks)", str(counts["days_not_estimated"])],
                [
                    "forecast days whose long-run factor covariance needed repair before any "
                    "noise was taken out",
                    f"{counts['covariance_repairs']} of {vol.get('days')}",
                ],
            ],
        ),  # fmt: skip
        "\nThrough time: the forecast volatility of the cap-weighted covered portfolio "
        "(annualized), stock-days covered, the share covered by a fallback rule, the average "
        "number of stocks with weight in the day's regression, and returns held out and "
        "clipped.\n",
    ]
    hist = real["history_by_year"]
    assert isinstance(hist, list)
    out.append(_table(
        ["year", "days", "vol min", "vol median", "vol max", "covered stock-days", "no cap",
         "carried count", "regression names", "held", "clipped"],
        [[str(h["year"]), str(h["days"]), _f(h["vol_min"], 3), _f(h["vol_median"], 3),
          _f(h["vol_max"], 3), f"{h['covered']:,}",
          f"{h['no_cap'] / max(h['covered'], 1):.1%}",
          f"{h['carried_shares'] / max(h['covered'], 1):.1%}", _f(h["regression_names"], 0),
          str(h["returns_held"]), str(h["returns_clipped"])] for h in hist]))  # fmt: skip
    out.append(
        "\nStocks with a cap more than five times from their own median level on some day "
        '(each is discussed under "Share counts"):\n'
    )
    stocks = caps["stocks_over_x5"]
    assert isinstance(stocks, list)
    out.append(_table(
        ["sid", "stock-days", "from", "to", "largest factor"],
        [[str(c["sid"]), str(c["days"]), c["first"], c["last"], f"{c['largest']:,.1f}"]
         for c in stocks]))  # fmt: skip
    out.append(
        "\nCoverage by year: stocks with a market cap, and the share of their stock-days on "
        "which each raw descriptor is missing (then filled as described under "
        '"Standardizing and missing values").\n'
    )
    cov_y = fitted["coverage_by_year"]
    assert isinstance(cov_y, list)
    names = [k for k in cov_y[0] if k.startswith("missing_")]
    out.append(_table(
        ["year", "stocks", *(n.removeprefix("missing_") for n in names)],
        [[str(c["year"]), str(c["securities_with_cap"]), *(_f(c[n]) for n in names)]
         for c in cov_y]))  # fmt: skip
    return "\n".join(out)


def _clean(value: object) -> object:
    """Non-finite numbers as null, so the file is strict JSON."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_report(report: dict[str, object], layout: Layout, *, docs: bool) -> list[Path]:
    folder = layout.root / "risk" / "reports"
    text = render(report)
    stem = "validation_quick" if report["quick"] else "validation"
    write_json(folder / f"{stem}.json", _clean(report))
    write_text(folder / f"{stem}.md", "# Risk model validation\n\n" + text)
    written = [folder / f"{stem}.json", folder / f"{stem}.md"]
    if docs:
        path = REPO_ROOT / "docs" / "risk-model.md"
        doc = path.read_text(encoding="utf-8")
        if BEGIN not in doc or END not in doc:
            raise RuntimeError(f"{path} has no validation markers to write between")
        head, rest = doc.split(BEGIN, 1)
        tail = rest.split(END, 1)[1]
        path.write_text(f"{head}{BEGIN}\n{text}{END}{tail}", encoding="utf-8", newline="\n")
        written.append(path)
    return written
