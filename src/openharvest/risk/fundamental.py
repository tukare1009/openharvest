"""The fundamental factor model: exposures, daily regressions, covariance, specific risk.

Everything is a recursion over days with a small carried state, so a full
history fit and a one-day update are the same code: :func:`run` takes the
state at the end of one day and the panel rows that follow it. Within a block
of days the cross-sectional work (standardizing, regressions) is batched; only
the cheap exponential recursions step day by day. Nothing loops over stocks.

Timing. Row ``t`` of the outputs is dated ``dates[t]`` and uses data up to that
close only:

- exposures ``X_t`` from caps, returns and raw descriptors up to ``t``;
- the factor return ``f_t`` from regressing the day-``t`` return on ``X_{t-1}``;
- the covariance and specific-variance forecasts from ``f`` and residuals up
  to ``t``.

The method is described in ``docs/risk-model.md`` with its sources.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import date

import numpy as np
from numpy.typing import NDArray

from ..interfaces import FactorRisk
from .panel import Panel
from .stats import (
    TRADING_DAYS,
    Bools,
    Floats,
    Ints,
    constrained_wls,
    decay,
    group_shrink,
    impute_by_sector,
    newey_west,
    psd_floor,
    residualize,
    row_median,
    screen_returns,
    standardize,
    subtract_psd,
)

STATE_VERSION = 3  # 3: the company-value ring (size_ring)
PRICE_STYLES = ("size", "beta", "momentum", "resvol")
# Styles a stock without a market cap can still be scored on, from its prices.
FROM_PRICES = ("beta", "momentum", "resvol")
VAR_FLOOR = 0.1  # no direction keeps less than this share of its uncorrected variance
# Chunk.fallback codes: how a covered stock-day departs from the normal rules.
NORMAL, CARRIED_SHARES, NO_CAP = 0, 1, 2
FALLBACK_NAMES = {CARRIED_SHARES: "carried_shares", NO_CAP: "no_cap"}


class HistoryMismatch(RuntimeError):
    """The panel does not continue the history a saved state was built from."""


@dataclass(frozen=True)
class FundamentalParams:
    """Settings of the fundamental model. Half-lives and windows are trading days."""

    # Return screen, applied before anything is estimated (stats.screen_returns).
    hold_return: float = 1.0  # beyond +100% / -50% with no corporate action: left out
    clip_mads: float = 10.0  # robust standard deviations from the day's median
    clip_floor: float = 0.10  # the clip is never tighter than this
    # Estimation universe: who gets weight in the regressions. Everything
    # covered still gets exposures and a forecast.
    est_min_price: float = 1.0  # needs the panel to carry prices
    est_min_cap_rel: float = 0.02  # market cap as a share of the day's median cap
    beta_half_life: int = 63
    beta_min_obs: int = 63
    momentum_window: int = 252
    momentum_skip: int = 21
    momentum_min_obs: int = 126
    winsor_clip: float = 3.0
    min_sector_names: int = 3
    # A style known for fewer than this share of the day's stocks is switched
    # off for the day: mostly filled-in values would only repeat the sectors.
    min_style_coverage: float = 0.5
    vol_half_life: int = 84
    corr_half_life: int = 252
    nw_lags_vol: int = 2
    nw_lags_corr: int = 2
    spec_half_life: int = 84
    spec_min_obs: int = 60  # below this a stock's own history gets no weight
    spec_full_obs: int = 180  # from this many residuals on, only its own history counts
    spec_shrink_q: float = 0.1  # 0 turns the size-group shrinkage off
    # The structural specific volatility stays within this multiple of the
    # 5th to 95th percentile range of the volatilities it was fitted to.
    struct_bound: float = 2.0
    vra_half_life: int = 42  # 0 turns the volatility-regime adjustment off
    # "Estimation noise" in docs/risk-model.md, in its two parts.
    leverage_scaling: bool = True  # residuals divided by sqrt(1 - leverage)
    noise_subtraction: bool = True  # sampling noise taken out of the factor covariance
    burn_in: int = 126  # estimated days before the first forecast is issued
    chunk: int = 64  # days per batch; changes memory and speed, never results

    def __post_init__(self) -> None:
        if self.momentum_skip >= self.momentum_window:
            raise ValueError("momentum_skip must be shorter than momentum_window")
        if self.spec_full_obs <= self.spec_min_obs:
            raise ValueError("spec_full_obs must exceed spec_min_obs")
        if min(self.nw_lags_vol, self.nw_lags_corr) < 0 or self.chunk < 1:
            raise ValueError("lags must not be negative and chunk must be positive")
        if self.hold_return <= 0 or self.clip_mads <= 0 or self.struct_bound < 1:
            raise ValueError("hold_return and clip_mads must be positive, struct_bound >= 1")

    def fingerprint(self) -> str:
        """Everything that changes results, as text. ``chunk`` does not."""
        d = asdict(self)
        d.pop("chunk")
        return json.dumps(d, sort_keys=True)


@dataclass
class State:
    """What one day hands to the next: a few arrays per stock and per factor,
    and the trailing year of returns and caps the next day depends on."""

    params: FundamentalParams
    sids: Ints
    sector: Ints
    sector_names: tuple[str, ...]
    raw_names: tuple[str, ...]
    n_days: int = 0
    last_date: date | None = None
    arrays: dict[str, Floats] = field(default_factory=dict)

    @property
    def styles(self) -> tuple[str, ...]:
        return (*PRICE_STYLES, *self.raw_names)

    @property
    def factors(self) -> tuple[str, ...]:
        return ("market", *self.sector_names, *self.styles)

    @property
    def n_estimated(self) -> int:
        return int(self.arrays["n_f"][0])


_PER_STOCK = (
    "bw",
    "bm",
    "br",
    "bmm",
    "bmr",
    "brr",
    "bn",
    "sp_s",
    "sp_w",
    "sp_n",
    "prev_est",
    "first_day",
)
_PER_STOCK_NAN = ("prev_cap", "prev_svar")
_STOCK_AXIS_1 = ("ring", "cap_ring", "size_ring")


def new_state(panel: Panel, params: FundamentalParams) -> State:
    """An empty state for the stocks and descriptors of ``panel``."""
    n = panel.n_stocks
    state = State(
        params=params,
        sids=panel.sids.copy(),
        sector=panel.sector.copy(),
        sector_names=panel.sector_names,
        raw_names=tuple(panel.raw),
    )
    k = len(state.factors)
    lv, lc = params.nw_lags_vol, params.nw_lags_corr
    a = state.arrays
    for name in _PER_STOCK:
        a[name] = np.zeros(n)
    for name in _PER_STOCK_NAN:
        a[name] = np.full(n, np.nan)
    a["ring"] = np.full((params.momentum_window, n), np.nan)  # log returns, held ones out
    a["cap_ring"] = np.full((params.momentum_window, n), np.nan)
    a["size_ring"] = np.full((params.momentum_window, n), np.nan)  # the company value used
    a["day_ring"] = np.zeros(params.momentum_window)  # date ordinals; 0 is "no day"
    a["prev_x"] = np.zeros((n, k))
    a["fv_s"] = np.zeros((lv + 1, k, k))
    a["fv_w"] = np.zeros((lv + 1, k, k))
    a["fc_s"] = np.zeros((lc + 1, k, k))
    a["fc_w"] = np.zeros((lc + 1, k, k))
    a["f_cnt"] = np.zeros(k)
    a["nv_s"] = np.zeros((k, k))
    a["nc_s"] = np.zeros((k, k))
    a["f_tail"] = np.full((max(lv, lc, 1), k), np.nan)
    a["n_f"] = np.zeros(1)
    a["vra_f"] = np.zeros(2)
    a["vra_s"] = np.zeros(2)
    a["prev_fvar"] = np.full(k, np.nan)
    return state


def expected_shapes(state: State) -> dict[str, tuple[int, ...]]:
    """The arrays a state of this size and these parameters must hold."""
    n, k, p = len(state.sids), len(state.factors), state.params
    lv, lc, w = p.nw_lags_vol, p.nw_lags_corr, p.momentum_window
    out: dict[str, tuple[int, ...]] = {name: (n,) for name in (*_PER_STOCK, *_PER_STOCK_NAN)}
    out.update(
        ring=(w, n),
        cap_ring=(w, n),
        size_ring=(w, n),
        day_ring=(w,),
        prev_x=(n, k),
        fv_s=(lv + 1, k, k),
        fv_w=(lv + 1, k, k),
        fc_s=(lc + 1, k, k),
        fc_w=(lc + 1, k, k),
        f_cnt=(k,),
        nv_s=(k, k),
        nc_s=(k, k),
        f_tail=(max(lv, lc, 1), k),
        n_f=(1,),
        vra_f=(2,),
        vra_s=(2,),
        prev_fvar=(k,),
    )
    return out


def extend_state(state: State, sids: Ints, sector: Ints) -> State:
    """The same state on a wider stock axis: ``sids`` must contain every stock
    the state knows, in any order. New stocks start with no history.

    Whether a new stock really has no history is not checked here (the state
    cannot know): :func:`check_history` does it against the panel.
    """
    pos = {int(s): i for i, s in enumerate(sids.tolist())}
    missing = [int(s) for s in state.sids.tolist() if int(s) not in pos]
    if missing:
        raise ValueError(f"the new stock axis drops securities the state holds: {missing[:5]}")
    where = np.array([pos[int(s)] for s in state.sids.tolist()], dtype=np.int64)
    n = len(sids)
    moved = np.asarray(sector, dtype=np.int64)[where] != state.sector
    if moved.any():
        raise HistoryMismatch(
            f"sector changed for {int(moved.sum())} securities since the state was saved "
            f"(first: {int(state.sids[moved][0])})"
        )
    if n == len(state.sids) and (where == np.arange(n)).all():
        return state
    out = State(
        params=state.params,
        sids=np.asarray(sids, dtype=np.int64).copy(),
        sector=np.asarray(sector, dtype=np.int64).copy(),
        sector_names=state.sector_names,
        raw_names=state.raw_names,
        n_days=state.n_days,
        last_date=state.last_date,
    )
    nan_fill = {*_STOCK_AXIS_1, *_PER_STOCK_NAN}
    for name, old in state.arrays.items():
        if name in _STOCK_AXIS_1:
            axis = 1
        elif name == "prev_x" or name in _PER_STOCK or name in _PER_STOCK_NAN:
            axis = 0
        else:
            out.arrays[name] = old.copy()
            continue
        shape = list(old.shape)
        shape[axis] = n
        new = np.full(shape, np.nan if name in nan_fill else 0.0)
        if axis == 0:
            new[where] = old
        else:
            new[:, where] = old
        out.arrays[name] = new
    return out


def _held_log_returns(panel: Panel, p: FundamentalParams) -> tuple[Floats, Floats, Bools, Bools]:
    """Screened returns, log returns with held ones removed, and the two masks."""
    screened, kept, held, clipped = screen_returns(
        panel.ret,
        panel.explained,
        panel.flagged,
        hold=p.hold_return,
        clip_mads=p.clip_mads,
        clip_floor=p.clip_floor,
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        logret = np.where(kept > -1.0, np.log1p(np.where(kept > -1.0, kept, 0.0)), np.nan)
    return screened, logret, held, clipped


def check_history(state: State, panel: Panel, *, rtol: float = 1e-8) -> int:
    """Check that ``panel`` continues the history ``state`` was built from.

    ``panel`` must be on the state's stock axis and must contain the state's
    last day. Over the days they share (up to the trailing window the state
    keeps) the calendar, the returns, the caps and the company values (what
    ``size`` and the value ratios were computed from) must agree; otherwise the
    state would carry on from numbers that no longer exist. A security the
    state has never seen data for must have none on or before the state's
    last day. Raises :class:`HistoryMismatch` naming the cause. Returns the
    number of shared days checked.
    """
    last = state.last_date
    if last is None:
        return 0
    a = state.arrays
    ords = np.array([d.toordinal() for d in panel.dates], dtype=np.int64)
    old = ords <= last.toordinal()
    if not old.any() or ords[old][-1] != last.toordinal():
        raise HistoryMismatch(
            f"calendar gap: the panel does not contain the state's last day {last}, so "
            "trading days between it and the panel's first day cannot be ruled out"
        )
    ring_days = a["day_ring"].astype(np.int64)
    known = ring_days[ring_days > 0]
    lo = max(int(known[0]), int(ords[0]))
    mine = known[known >= lo]
    theirs = ords[old & (ords >= lo)]
    if len(mine) != len(theirs) or (mine != theirs).any():
        odd = sorted(set(mine.tolist()) ^ set(theirs.tolist()))
        raise HistoryMismatch(
            f"calendar differs from the one the state was fitted on: {len(odd)} trading days "
            f"on one side only (first: {date.fromordinal(odd[0])})"
        )
    rows_panel = np.flatnonzero(old & (ords >= lo))
    rows_ring = np.flatnonzero(ring_days >= lo)
    part = panel.rows(int(rows_panel[0]), int(rows_panel[-1]) + 1)
    seen = part.listed | np.isfinite(part.ret)
    fresh = (a["first_day"] == 0) & seen.any(axis=0)
    if fresh.any():
        ni = int(np.flatnonzero(fresh)[0])
        ti = int(seen[:, ni].argmax())
        raise HistoryMismatch(
            f"new history: {int(fresh.sum())} securities the state has no data for have data "
            f"on or before {last} (first: security {int(state.sids[ni])} from {part.dates[ti]})"
        )
    _, logret, _, _ = _held_log_returns(part, state.params)
    for what, mine_a, theirs_a in (
        ("returns", a["ring"][rows_ring], logret),
        ("market caps", a["cap_ring"][rows_ring], part.cap),
        (
            "company values",
            a["size_ring"][rows_ring],
            part.cap if part.size_cap is None else part.size_cap,
        ),
    ):
        # The first row of a panel has no return of its own.
        skip = 1 if what == "returns" and rows_panel[0] == 0 else 0
        same = np.isclose(mine_a[skip:], theirs_a[skip:], rtol=rtol, atol=0.0, equal_nan=True)
        if not same.all():
            ti, ni = (int(v) for v in np.argwhere(~same)[0])
            raise HistoryMismatch(
                f"history revised: {int((~same).sum())} {what} on or before {last} differ from "
                f"the ones the state was fitted on (first: security {int(state.sids[ni])} on "
                f"{part.dates[ti + skip]})"
            )
    return len(rows_panel)


@dataclass(frozen=True)
class Chunk:
    """Outputs for a block of consecutive days."""

    dates: list[date]
    exposures: Floats  # (days, stocks, factors); zero rows for stocks not covered
    member: Bools  # (days, stocks): the stock is covered (has exposures) on the day
    factor_ret: Floats  # (days, factors); NaN on a day with no regression
    factor_cov: Floats  # (days, factors, factors), annualized; NaN before burn-in
    specific_var: Floats  # (days, stocks), annualized; NaN where there is no forecast
    residual: Floats  # (days, stocks): the day's specific return; NaN if there is none
    imputed: Floats  # (days, styles): share of stocks with a cap whose exposure was filled
    fallback: NDArray[np.uint8]  # (days, stocks): NORMAL or the fallback rule applied
    weighted: Bools  # (days, stocks): the stock had weight in the day's regression
    held: Bools  # (days, stocks): the day's return was held out for review
    clipped: Bools  # (days, stocks): the day's return was clipped
    market_vol: Floats  # (days,): forecast volatility of the cap-weighted covered portfolio
    counts: dict[str, int]

    def rows(self, start: int, stop: int) -> Chunk:
        """Days ``start`` to ``stop`` of the block, sharing memory. Counts stay with the whole."""
        return Chunk(
            dates=self.dates[start:stop],
            exposures=self.exposures[start:stop],
            member=self.member[start:stop],
            factor_ret=self.factor_ret[start:stop],
            factor_cov=self.factor_cov[start:stop],
            specific_var=self.specific_var[start:stop],
            residual=self.residual[start:stop],
            imputed=self.imputed[start:stop],
            fallback=self.fallback[start:stop],
            weighted=self.weighted[start:stop],
            held=self.held[start:stop],
            clipped=self.clipped[start:stop],
            market_vol=self.market_vol[start:stop],
            counts={},
        )


def _descriptors(state: State, panel: Panel, screened: Floats, logret: Floats) -> dict[str, Floats]:
    """Raw price-based descriptors for the block, advancing their recursions.

    Momentum sums log returns as they were (held ones removed); beta and
    residual volatility use the screened (clipped) returns.
    """
    p, a = state.params, state.arrays
    cap = panel.cap
    t_n, n = screened.shape
    window = p.momentum_window
    lr = np.concatenate([a["ring"], logret], axis=0)
    fin = np.isfinite(lr)
    cs = np.concatenate([np.zeros((1, n)), np.cumsum(np.where(fin, lr, 0.0), axis=0)])
    cn = np.concatenate([np.zeros((1, n)), np.cumsum(fin, axis=0, dtype=np.float64)])
    row = window + np.arange(t_n)
    # The window's last ``momentum_skip`` days are left out: with the defaults
    # the sum runs over 231 daily returns, days t-251 to t-21.
    hi, lo = row - p.momentum_skip + 1, row - window + 1
    momentum = cs[hi] - cs[lo]
    momentum[(cn[hi] - cn[lo]) < p.momentum_min_obs] = np.nan
    a["ring"] = lr[-window:].copy()
    a["cap_ring"] = np.concatenate([a["cap_ring"], cap], axis=0)[-window:].copy()
    company = cap if panel.size_cap is None else panel.size_cap
    a["size_ring"] = np.concatenate([a["size_ring"], company], axis=0)[-window:].copy()
    days = np.array([d.toordinal() for d in panel.dates], dtype=np.float64)
    a["day_ring"] = np.concatenate([a["day_ring"], days])[-window:].copy()

    lam = decay(p.beta_half_life)
    beta = np.full((t_n, n), np.nan)
    resvol = np.full((t_n, n), np.nan)
    cap_prev = a["prev_cap"]
    bw, bm, br, bmm, bmr, brr, bn = (a[x] for x in ("bw", "bm", "br", "bmm", "bmr", "brr", "bn"))
    for t in range(t_n):
        r = screened[t]
        v = np.isfinite(r)
        # The market's return is weighted by yesterday's caps, so nothing of
        # today's price is in the weights.
        wv = np.where(v & np.isfinite(cap_prev) & (cap_prev > 0), cap_prev, 0.0)
        total = float(wv.sum())
        if total > 0:
            rv = np.where(v, r, 0.0)
            m = float(wv @ rv) / total
            for acc in (bw, bm, br, bmm, bmr, brr):
                acc *= lam
            bw += v
            bm += v * m
            br += rv
            bmm += v * (m * m)
            bmr += rv * m
            brr += rv * rv
            bn += v
        with np.errstate(invalid="ignore", divide="ignore"):
            mbar, rbar = bm / bw, br / bw
            var_m = bmm / bw - mbar * mbar
            b = (bmr / bw - mbar * rbar) / var_m
            rv2 = brr / bw - rbar * rbar - b * b * var_m
        ok = (bn >= p.beta_min_obs) & (var_m > 0) & np.isfinite(b)
        beta[t] = np.where(ok, b, np.nan)
        resvol[t] = np.where(ok, np.sqrt(np.maximum(rv2, 0.0)), np.nan)
        cap_prev = cap[t]
    # Size is the company's: a small class of a large company is a large company.
    whole = cap if panel.size_cap is None else panel.size_cap
    with np.errstate(invalid="ignore", divide="ignore"):
        sized = (cap > 0) & (whole > 0)
        size = np.where(sized, np.log(np.where(sized, whole, 1.0)), np.nan)
    return {"size": size, "beta": beta, "momentum": momentum, "resvol": resvol}


@dataclass(frozen=True)
class _Exposed:
    x: Floats
    listed: Bools
    has_cap: Bools
    imputed: Floats
    fallback: NDArray[np.uint8]
    est: Bools


def _exposures(state: State, panel: Panel, screened: Floats, logret: Floats) -> _Exposed:
    """The exposure block (days, stocks, factors) and who is in it, on what terms.

    A covered stock with a market cap is scored as usual. One without (a price
    but no usable share count) gets the market, its sector, the price-based
    styles scored on the scale the others set, and zero for size and for every
    fundamental style.
    """
    p = state.params
    cap = panel.cap
    t_n, n = cap.shape
    j = len(state.sector_names)
    onehot = np.zeros((n, j))
    onehot[np.arange(n), state.sector] = 1.0
    listed = panel.listed
    has_cap = np.isfinite(cap) & (cap > 0)
    no_cap = listed & ~has_cap
    raw = _descriptors(state, panel, screened, logret)
    z: dict[str, Floats] = {}
    for name in PRICE_STYLES:
        cover = listed if name in FROM_PRICES else None
        z[name] = standardize(raw[name], cap, clip=p.winsor_clip, cover=cover)
    for name in state.raw_names:
        z[name] = standardize(
            np.asarray(panel.raw[name], dtype=np.float64), cap, clip=p.winsor_clip
        )
    # Residual volatility is taken net of beta and size, which it largely repeats.
    z["resvol"] = standardize(
        residualize(z["resvol"], (z["beta"], z["size"]), cap, cover=listed),
        cap,
        clip=p.winsor_clip,
        cover=listed,
    )
    k = 1 + j + len(state.styles)
    x = np.zeros((t_n, n, k))
    x[:, :, 0] = listed
    live = (listed.astype(np.float64) @ onehot) >= p.min_sector_names  # (days, sectors)
    x[:, :, 1 : 1 + j] = onehot[None, :, :] * live[:, None, :] * listed[:, :, None]
    imputed = np.zeros((t_n, len(state.styles)))
    count = np.maximum(has_cap.sum(axis=1), 1)
    for s, name in enumerate(state.styles):
        filled, missing = impute_by_sector(z[name], cap, onehot, cover=listed)
        imputed[:, s] = missing.sum(axis=1) / count
        on = imputed[:, s] <= 1.0 - p.min_style_coverage
        col = np.where(listed & on[:, None], filled, 0.0)
        if name not in FROM_PRICES:
            col[no_cap] = 0.0
        x[:, :, 1 + j + s] = col

    fallback = np.zeros((t_n, n), dtype=np.uint8)
    if panel.cap_flag is not None:
        fallback = np.where(has_cap, panel.cap_flag, 0).astype(np.uint8)
    fallback[no_cap] = NO_CAP

    est = has_cap.copy()
    if p.est_min_cap_rel > 0:
        with np.errstate(invalid="ignore"):
            med = row_median(np.where(has_cap, cap, np.nan), has_cap.sum(axis=1))
            est &= cap >= p.est_min_cap_rel * med[:, None]
    if panel.price is not None and p.est_min_price > 0:
        with np.errstate(invalid="ignore"):
            est &= panel.price >= p.est_min_price
    return _Exposed(x, listed, has_cap, imputed, fallback, est)


def _factor_cov(
    state: State, f: Floats, good: Bools, live: Bools, noise: Floats
) -> tuple[Floats, Floats, Floats, Floats, Bools]:
    """Daily factor variances (days, k) and correlations (days, k, k), no annualizing.

    A day counts toward a pair of factors only if both were live on it, so a
    factor that is switched off for a while (a sector with too few names, a
    style before its descriptor exists) is not averaged with zeros.

    Returns the forecast variances (Newey-West, net of the regression's
    sampling noise), the plain one-day variances with the noise in (what a
    single day's estimated factor return is expected to show: yesterday's
    forecast is judged against today's outcome on that footing), the
    correlations, how many live days each factor has had (days, k), and which
    days' long-run covariance was not positive semi-definite before any noise
    was taken out and had to be repaired (the Bartlett weights guarantee it
    for a full sample; per-pair weights and a short history do not).
    """
    p, a = state.params, state.arrays
    t_n, k = f.shape
    lam_v, lam_c = decay(p.vol_half_life), decay(p.corr_half_life)
    lv, lc = p.nw_lags_vol, p.nw_lags_corr
    fv_s, fv_w, fc_s, fc_w, tail = a["fv_s"], a["fv_w"], a["fc_s"], a["fc_w"], a["f_tail"]
    nv_s, nc_s, f_cnt = a["nv_s"], a["nc_s"], a["f_cnt"]
    correct = 1.0 if p.noise_subtraction else 0.0
    var = np.full((t_n, k), np.nan)
    daily = np.full((t_n, k), np.nan)
    long_run = np.full((t_n, k, k), np.nan)
    noise_c = np.zeros((t_n, k, k))
    count = np.zeros((t_n, k))
    diag = np.arange(k)

    def ratio(s: Floats, w: Floats) -> Floats:
        out: Floats = np.where(w > 0, s / np.where(w > 0, w, 1.0), 0.0)
        return out

    for t in range(t_n):
        if good[t]:
            on = live[t].astype(np.float64)
            ft = np.where(live[t], f[t], 0.0)
            both = np.outer(on, on)
            fv_s *= lam_v
            fv_w *= lam_v
            fc_s *= lam_c
            fc_w *= lam_c
            nv_s *= lam_v
            nc_s *= lam_c
            nv_s += noise[t]
            nc_s += noise[t]
            fv_s[0] += np.outer(ft, ft)
            fv_w[0] += both
            fc_s[0] += np.outer(ft, ft)
            fc_w[0] += both
            for lag in range(1, max(lv, lc) + 1):
                past = tail[lag - 1]
                was = np.isfinite(past)
                if not was.any():
                    break
                cross = np.outer(ft, np.where(was, past, 0.0))
                pair = np.outer(on, was.astype(np.float64))
                if lag <= lv:
                    fv_s[lag] += cross
                    fv_w[lag] += pair
                if lag <= lc:
                    fc_s[lag] += cross
                    fc_w[lag] += pair
            tail[1:] = tail[:-1]
            tail[0] = np.where(live[t], f[t], np.nan)
            f_cnt += on
            a["n_f"][0] += 1.0
        count[t] = f_cnt
        if a["n_f"][0] <= 0:
            continue
        w0 = fv_w[0][diag, diag]
        c0 = ratio(fv_s[0][diag, diag], w0)
        v = newey_west(fv_s, fv_w)[diag, diag]
        daily[t] = c0
        var[t] = np.maximum(v - correct * ratio(nv_s[diag, diag], w0), VAR_FLOOR * c0)
        long_run[t] = newey_west(fc_s, fc_w)
        noise_c[t] = ratio(nc_s, fc_w[0])
    have = np.isfinite(long_run[:, 0, 0])
    corr = np.full((t_n, k, k), np.nan)
    repaired = np.zeros(t_n, dtype=bool)
    if have.any():
        clean, bad = psd_floor(long_run[have])
        repaired[have] = bad
        if p.noise_subtraction:
            clean = subtract_psd(clean, noise_c[have], floor=VAR_FLOOR)
        d = np.sqrt(np.maximum(clean[:, diag, diag], 0.0))
        inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
        rho = clean * inv[:, :, None] * inv[:, None, :]
        rho[:, diag, diag] = (d > 0).astype(np.float64)
        corr[have] = 0.5 * (rho + rho.transpose(0, 2, 1))
    return var, daily, corr, count, repaired


def _specific_ts(state: State, u: Floats, good: Bools) -> tuple[Floats, Floats]:
    """Each stock's own daily residual variance and how many residuals are behind it.

    ``u`` is the residual already corrected for leverage."""
    p, a = state.params, state.arrays
    t_n, n = u.shape
    lam = decay(p.spec_half_life)
    sp_s, sp_w, sp_n = a["sp_s"], a["sp_w"], a["sp_n"]
    var = np.full((t_n, n), np.nan)
    nobs = np.zeros((t_n, n))
    for t in range(t_n):
        if good[t]:
            ut = u[t]
            v = np.isfinite(ut)
            uz = np.where(v, ut, 0.0)
            sp_s *= lam
            sp_w *= lam
            sp_s += uz * uz
            sp_w += v
            sp_n += v
        with np.errstate(invalid="ignore", divide="ignore"):
            var[t] = sp_s / sp_w
        nobs[t] = sp_n
    return var, nobs


def blend_weight(nobs: Floats, p: FundamentalParams) -> Floats:
    """Weight on a stock's own volatility: 0 up to ``spec_min_obs`` residuals,
    rising in a straight line to 1 at ``spec_full_obs``."""
    out: Floats = np.clip((nobs - p.spec_min_obs) / (p.spec_full_obs - p.spec_min_obs), 0.0, 1.0)
    return out


def _specific_blend(
    state: State, x: Floats, cap: Floats, member: Bools, var_ts: Floats, nobs: Floats
) -> tuple[Floats, int]:
    """Blend each stock's own volatility with a structural one for short histories.

    The structural volatility is fitted each day across stocks with a market
    cap and a full history: log volatility regressed on the exposures. It is
    kept within ``struct_bound`` times the 5th to 95th percentile range of
    the volatilities it was fitted to. A stock's own estimate gets weight
    :func:`blend_weight`. Size-group shrinkage applies to stocks with a cap.
    Returns daily variances and the number of days on which too few stocks
    had a full history, so the cross-sectional mean stood in.
    """
    p = state.params
    t_n, n, k = x.shape
    has_cap = np.isfinite(cap) & (cap > 0)
    g = blend_weight(nobs, p)
    has_ts = np.isfinite(var_ts) & (var_ts > 0)
    g = np.where(has_ts, g, 0.0)
    full = member & has_cap & (g >= 1.0)
    sig_ts = np.sqrt(np.where(has_ts, var_ts, 0.0))
    w = np.where(full, np.sqrt(np.where(full, cap, 1.0)), 0.0)
    y = np.where(full, np.log(np.where(full, sig_ts, 1.0)), 0.0)
    xw = x * w[:, :, None]
    a = xw.transpose(0, 2, 1) @ x
    b = (xw.transpose(0, 2, 1) @ y[:, :, None])[:, :, 0]
    # The market column is the sum of the sector columns; a small ridge picks
    # the smallest coefficients among the equivalent fits.
    ridge = 1e-6 * (np.trace(a, axis1=1, axis2=2) / k + 1e-300)
    coef = np.linalg.solve(a + ridge[:, None, None] * np.eye(k), b[:, :, None])
    n_full = full.sum(axis=1)
    ordered = np.sort(np.where(full, sig_ts, np.nan), axis=1)
    top = np.maximum(n_full - 1, 0)
    lo = np.take_along_axis(ordered, (top * 0.05).astype(np.int64)[:, None], axis=1)
    hi = np.take_along_axis(ordered, np.ceil(top * 0.95).astype(np.int64)[:, None], axis=1)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        sig_str = np.exp(np.clip((x @ coef)[:, :, 0], -50.0, 50.0))
        scale = (w * sig_ts).sum(axis=1) / (w * sig_str).sum(axis=1)
        sig_str = np.clip(sig_str * scale[:, None], lo / p.struct_bound, hi * p.struct_bound)
        # Too few full histories for a regression: use the cap-weighted mean
        # of the stocks that have any history. Counted, and reported.
        some = member & has_cap & (g > 0)
        ws = np.where(some, cap, 0.0)
        mean = np.sqrt((ws * np.where(some, var_ts, 0.0)).sum(axis=1) / ws.sum(axis=1))
    thin = n_full < k + 5
    sig_str[thin] = mean[thin, None]
    sig = g * sig_ts + np.where(g < 1.0, (1.0 - g) * sig_str, 0.0)
    sig[~member] = np.nan
    sig[~np.isfinite(sig)] = np.nan
    sig = group_shrink(sig, cap, q=p.spec_shrink_q)
    return sig * sig, int((thin & np.isfinite(mean)).sum())


def _vra(acc: Floats, b2: Floats, half_life: int) -> Floats:
    """Exponentially weighted mean of squared standardized outcomes, per day."""
    out = np.ones(len(b2))
    if half_life <= 0:
        return out
    lam = decay(half_life)
    for t, value in enumerate(b2):
        if np.isfinite(value):
            acc[0] = lam * acc[0] + value
            acc[1] = lam * acc[1] + 1.0
        if acc[1] > 0:
            out[t] = acc[0] / acc[1]
    return out


def _process(state: State, panel: Panel) -> Chunk:
    p, a = state.params, state.arrays
    cap = panel.cap
    t_n, n = cap.shape
    j = len(state.sector_names)
    cap_before = a["prev_cap"].copy()
    est_before = a["prev_est"] > 0
    screened, logret, held, clipped = _held_log_returns(panel, p)
    e = _exposures(state, panel, screened, logret)
    x, member = e.x, e.listed

    seen = member | np.isfinite(panel.ret)
    first = a["first_day"]
    new = (first == 0) & seen.any(axis=0)
    if new.any():
        ords = np.array([d.toordinal() for d in panel.dates], dtype=np.float64)
        first[new] = ords[seen[:, new].argmax(axis=0)]

    x_prev = np.concatenate([a["prev_x"][None], x[:-1]], axis=0)
    cap_prev = np.concatenate([cap_before[None], cap[:-1]], axis=0)
    est_prev = np.concatenate([est_before[None], e.est[:-1]], axis=0)
    # Every covered stock with a return is explained by the day's factor
    # returns; only the estimation universe has a say in what they are.
    exposed = np.isfinite(screened) & (x_prev[:, :, 0] > 0)
    weighted = exposed & est_prev & np.isfinite(cap_prev) & (cap_prev > 0)
    capv = np.where(weighted, cap_prev, 0.0)
    total = np.maximum(capv.sum(axis=1), 1e-300)
    w = np.sqrt(capv)
    w = w / np.maximum(w.sum(axis=1), 1e-300)[:, None]
    c = np.zeros((t_n, x.shape[2]))
    c[:, 1 : 1 + j] = np.einsum("tn,tnj->tj", capv, x_prev[:, :, 1 : 1 + j]) / total[:, None]
    reg = constrained_wls(x_prev, np.where(exposed, screened, 0.0), w, c, exposed=exposed)
    f, good = reg.factor_ret, reg.estimated
    weighted = weighted & good[:, None]
    # A residual is smaller than the stock's specific return by the share of
    # it the regression absorbed (its leverage); scale it back. A stock whose
    # return is fitted exactly carries no information and is left out.
    u = reg.residual
    if p.leverage_scaling:
        with np.errstate(invalid="ignore", divide="ignore"):
            u = np.where(reg.leverage < 1.0 - 1e-9, u / np.sqrt(1.0 - reg.leverage), np.nan)

    cnt_before = a["f_cnt"].copy()
    var_f, daily_f, corr, f_days, repaired = _factor_cov(state, f, good, reg.live, reg.noise)
    var_ts, nobs = _specific_ts(state, u, good)
    svar, thin_days = _specific_blend(state, x, cap, member, var_ts, nobs)

    # Volatility-regime adjustment: how large were the day's outcomes against
    # what was expected of one day, the day before, across factors and across
    # stocks. Factor returns are judged against the plain one-day variance,
    # not the Newey-West one: a single day's square does not contain the
    # serial terms, and judging it against them would scale them back out.
    fvar_prev = np.concatenate([a["prev_fvar"][None], daily_f[:-1]], axis=0)
    svar_prev = np.concatenate([a["prev_svar"][None], svar[:-1]], axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        # A factor is judged once its own variance rests on a burn-in of live days.
        days_prev = np.concatenate([cnt_before[None], f_days[:-1]], axis=0)
        okf = reg.live & (fvar_prev > 0) & (days_prev >= p.burn_in)
        bf = np.where(okf, f * f / np.where(okf, fvar_prev, 1.0), 0.0).sum(axis=1) / okf.sum(axis=1)
        oks = np.isfinite(svar_prev) & (svar_prev > 0) & np.isfinite(u)
        oks &= np.isfinite(cap_prev) & (cap_prev > 0)
        ws = np.where(oks, cap_prev, 0.0)
        bs = (ws * np.where(oks, u * u / np.where(oks, svar_prev, 1.0), 0.0)).sum(axis=1) / ws.sum(
            axis=1
        )
    # Outcomes are only judged against forecasts that were fit to issue: one
    # made inside the burn-in rests on a handful of days and would poison the
    # running average for months.
    done = state.n_estimated - np.cumsum(good[::-1])[::-1] + good  # estimated days up to t
    judged = (done - good) >= p.burn_in
    lam_f = _vra(a["vra_f"], np.where(judged, bf, np.nan), p.vra_half_life)
    lam_s = _vra(a["vra_s"], np.where(judged, bs, np.nan), p.vra_half_life)

    sd = np.sqrt(np.where(np.isfinite(var_f), var_f, 0.0))
    cov = corr * sd[:, :, None] * sd[:, None, :] * (TRADING_DAYS * lam_f)[:, None, None]
    cov = 0.5 * (cov + cov.transpose(0, 2, 1))  # exactly symmetric, as the contract checks
    spec = svar * (TRADING_DAYS * lam_s)[:, None]
    ready = done >= p.burn_in
    cov[~ready] = np.nan
    spec[~ready] = np.nan

    # Forecast volatility of the cap-weighted portfolio of covered stocks with
    # a cap: one number a day to watch the whole history by.
    inside = e.has_cap & np.isfinite(spec)
    wm = np.where(inside, cap, 0.0)
    wm = wm / np.maximum(wm.sum(axis=1), 1e-300)[:, None]
    b = np.einsum("tn,tnk->tk", wm, x)
    mv = np.einsum("tk,tkl,tl->t", b, np.where(np.isfinite(cov), cov, 0.0), b)
    mv = mv + (wm * wm * np.where(inside, spec, 0.0)).sum(axis=1)
    market_vol = np.where(ready & inside.any(axis=1), np.sqrt(np.maximum(mv, 0.0)), np.nan)

    a["prev_x"] = x[-1].copy()
    a["prev_cap"] = cap[-1].copy()
    a["prev_est"] = e.est[-1].astype(np.float64)
    a["prev_fvar"] = daily_f[-1].copy()
    a["prev_svar"] = svar[-1].copy()
    state.n_days += t_n
    state.last_date = panel.dates[-1]
    return Chunk(
        dates=list(panel.dates),
        exposures=x,
        member=member,
        factor_ret=f,
        factor_cov=cov,
        specific_var=spec,
        residual=reg.residual,
        imputed=e.imputed,
        fallback=np.where(member, e.fallback, 0).astype(np.uint8),
        weighted=weighted,
        held=held,
        clipped=clipped & exposed,
        market_vol=market_vol,
        counts={
            "days": t_n,
            "days_not_estimated": int((~good).sum()),
            "singular_regressions": reg.singular,
            # On forecast days only: inside the burn-in there are fewer days
            # than factors and the matrix cannot be full rank.
            "covariance_repairs": int((repaired & ready).sum()),
            "structural_fallback_days": thin_days,
            "returns_held": int(held.sum()),
            "returns_clipped": int((clipped & exposed).sum()),
            "fallback_stock_days": int((member & (e.fallback > 0)).sum()),
            "covered_stock_days": int(member.sum()),
            "covered_without_forecast": int((member & ~np.isfinite(spec))[ready].sum()),
        },
    )


Sink = Callable[[Chunk], None]


def run(state: State, panel: Panel, sink: Sink) -> State:
    """Advance ``state`` through ``panel`` and hand each block of outputs to ``sink``.

    ``panel`` must start after ``state.last_date`` and be on the state's stock
    axis (see :func:`extend_state`). Whether it starts on the *next* trading
    day, and whether history before it is still what the state was built
    from, cannot be seen from here: :func:`check_history` checks both against
    a panel that overlaps the state. The state is updated in place and
    returned.
    """
    if not np.array_equal(panel.sids, state.sids) or not np.array_equal(panel.sector, state.sector):
        raise ValueError("the panel is not on the state's stock axis")
    if tuple(panel.raw) != state.raw_names or panel.sector_names != state.sector_names:
        raise ValueError("the panel's descriptors or sectors differ from the state's")
    if panel.n_days and state.last_date is not None and panel.dates[0] <= state.last_date:
        raise ValueError(
            f"the panel starts {panel.dates[0]}, not after the state's {state.last_date}"
        )
    step = state.params.chunk
    for start in range(0, panel.n_days, step):
        sink(_process(state, panel.rows(start, min(start + step, panel.n_days))))
    return state


@dataclass
class Fit:
    """A fitted history held in memory. For tests, validation and small panels;
    at full size write through :mod:`openharvest.risk.store` instead."""

    name: str
    sids: Ints
    factors: tuple[str, ...]
    styles: tuple[str, ...]
    dates: list[date] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    _cat: dict[str, np.ndarray] = field(default_factory=dict)

    def add(self, chunk: Chunk) -> None:
        self.chunks.append(chunk)
        self.dates.extend(chunk.dates)
        self._cat.clear()

    def _get(self, name: str) -> np.ndarray:
        if name not in self._cat:
            self._cat[name] = np.concatenate([getattr(c, name) for c in self.chunks], axis=0)
        return self._cat[name]

    @property
    def exposures(self) -> Floats:
        return self._get("exposures")

    @property
    def member(self) -> Bools:
        return self._get("member")

    @property
    def factor_ret(self) -> Floats:
        return self._get("factor_ret")

    @property
    def factor_cov(self) -> Floats:
        return self._get("factor_cov")

    @property
    def specific_var(self) -> Floats:
        return self._get("specific_var")

    @property
    def residual(self) -> Floats:
        return self._get("residual")

    @property
    def imputed(self) -> Floats:
        return self._get("imputed")

    @property
    def fallback(self) -> NDArray[np.uint8]:
        return self._get("fallback")

    @property
    def weighted(self) -> Bools:
        return self._get("weighted")

    @property
    def held(self) -> Bools:
        return self._get("held")

    @property
    def clipped(self) -> Bools:
        return self._get("clipped")

    @property
    def market_vol(self) -> Floats:
        return self._get("market_vol")

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for c in self.chunks:
            for key, value in c.counts.items():
                out[key] = out.get(key, 0) + value
        return out

    def covered(self, t: int) -> Bools:
        """Which stocks have a full forecast at the close of day index ``t``."""
        out: Bools = self.member[t] & np.isfinite(self.specific_var[t])
        return out & bool(np.isfinite(self.factor_cov[t, 0, 0]))

    def risk_at(self, t: int, idx: Ints | None = None) -> FactorRisk:
        """The forecast made at the close of day index ``t`` for columns ``idx``
        (every covered stock when ``idx`` is None)."""
        if not np.isfinite(self.factor_cov[t, 0, 0]):
            raise LookupError(f"no forecast on {self.dates[t]}: still inside the burn-in")
        cols = np.flatnonzero(self.covered(t)) if idx is None else np.asarray(idx, dtype=np.int64)
        ok = self.covered(t)[cols]
        if not ok.all():
            gone = self.sids[cols[~ok]].tolist()
            raise LookupError(f"no forecast on {self.dates[t]} for securities {gone[:8]}")
        return FactorRisk(
            as_of=self.dates[t],
            symbols=tuple(str(s) for s in self.sids[cols].tolist()),
            factors=self.factors,
            exposures=np.ascontiguousarray(self.exposures[t][cols]),
            factor_cov=np.ascontiguousarray(self.factor_cov[t]),
            specific_var=np.ascontiguousarray(self.specific_var[t][cols]),
        )


def fit(
    panel: Panel, params: FundamentalParams | None = None, *, name: str = "fundamental"
) -> tuple[Fit, State]:
    """Fit the whole panel in memory. Returns the history and the final state."""
    state = new_state(panel, params or FundamentalParams())
    out = Fit(name=name, sids=panel.sids, factors=state.factors, styles=state.styles)
    run(state, panel, out.add)
    return out, state
