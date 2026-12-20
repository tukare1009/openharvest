"""What the workbench asks of an account: lots, harvest candidates, a rebalance, drift.

Every function reads an :class:`~openharvest.api.state.Account` and returns
plain values and arrays in the shape of the response models in ``models.py``.
Nothing here changes the ledger. Money is USD, weights are fractions of the
account's value, tracking error is an annualized fraction, dates in arrays are
days since 1970-01-01.
"""

from __future__ import annotations

from dataclasses import fields
from datetime import date
from typing import Any

import numpy as np
import polars as pl

from ..interfaces import Bools, Floats, Ints
from ..optimize import OptimizerConfig, TaxAwareOptimizer
from .errors import ApiError, bad_request
from .state import EPOCH, Account, epoch_day

# Why a lot at a loss cannot be harvested today, as bits of ``blocks``.
RECENT_PURCHASE = 1  # shares of the same security bought inside the wash window
GROUP_PURCHASE = 2  # shares of a substantially identical security bought inside it
DUST = 4  # the security's harvestable lots are worth less than the smallest trade
NO_PRICE = 8  # no close today
HALTED = 16  # may not be traded today (a flagged distribution)
BLOCKS = {
    "recent_purchase": RECENT_PURCHASE,
    "group_purchase": GROUP_PURCHASE,
    "dust": DUST,
    "no_price": NO_PRICE,
    "halted": HALTED,
}
# Rebalance settings a request may change, with the range each must be in.
REBALANCE_PARAMS: dict[str, tuple[float, float]] = {
    "risk_aversion": (0.0, 1e6),
    "tax_weight": (0.0, 1e3),
    "cash_buffer": (0.0, 0.5),
    "turnover_cap": (0.0, 2.0),
    "active_bound": (1e-6, 1.0),
    "max_names": (1, 100_000),
    "max_iterations": (1, 1000),
}


def sectors(account: Account) -> tuple[list[str], Ints]:
    """Sector names, and each stock's position in them (-1 where the model gives none).

    A sector is a risk factor named ``sector_*`` on which the stock's exposure
    is the largest positive one.
    """
    names = [f for f in account.risk.factors if f.startswith("sector_")]
    if not names:
        return [], np.full(len(account.symbols), -1, dtype=np.int64)
    cols = [account.risk.factors.index(f) for f in names]
    x = account.risk.exposures[:, cols]
    best = x.argmax(axis=1)
    out: Ints = np.where(x.max(axis=1) > 0, best, -1).astype(np.int64)
    return names, out


def _rates(account: Account) -> Floats:
    tax = account.spec.tax
    out: Floats = np.where(account.book.long_term, float(tax.long_term), float(tax.short_term))
    return out


def _wash(account: Account) -> tuple[Floats, Floats, Ints]:
    """Per lot: shares that would wash a loss sale today, in the same security and in
    others of its group, and the epoch day after which none would (-1 if none do).

    Replacement shares are open shares bought inside the window that could
    replace the lot, leaving out shares of the lot's own purchase, as the
    ledger and the optimizer count them. The ledger's own count
    (``LotBook.recent_purchases``) is the authority for the total.
    """
    book = account.book
    stock, n_lots = book.stock, book.n_lots
    window = book.wash_window_days
    recent = (
        (book.age_days <= window) & (book.age_days >= 0) & book.wash_eligible & ~book.is_replacement
    )
    same = np.zeros(n_lots)
    own = np.zeros(n_lots)
    clear = np.full(n_lots, -1, dtype=np.int64)
    if not recent.any():
        return same, np.zeros(n_lots), clear
    per_stock = np.bincount(stock[recent], weights=book.shares[recent], minlength=len(book.symbols))
    key = np.stack((stock[recent], book.origin[recent]), axis=1)
    _, inverse = np.unique(key, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    own[recent] = np.bincount(inverse, weights=book.shares[recent])[inverse]
    same = per_stock[stock] - own
    others = np.maximum(book.recent_purchases[stock] - own, 0.0)
    group = np.maximum(others - same, 0.0)
    # The latest purchase in each group, and the latest from another purchase.
    lot_group = book.group[stock]
    newest: dict[int, tuple[int, int, int]] = {}  # group -> (acquired, origin, runner-up)
    for j in np.flatnonzero(recent):
        g, a, o = int(lot_group[j]), int(account.acquired[j]), int(book.origin[j])
        top = newest.get(g)
        if top is None:
            newest[g] = (a, o, -1)
        elif o == top[1]:
            newest[g] = (max(a, top[0]), o, top[2])
        elif a > top[0]:
            newest[g] = (a, o, top[0])
        else:
            newest[g] = (top[0], top[1], max(a, top[2]))
    for j in np.flatnonzero(others > 1e-9):
        top = newest.get(int(lot_group[j]))
        if top is None:
            continue
        last = top[2] if int(book.origin[j]) == top[1] else top[0]
        if last >= 0:
            clear[j] = last + window + 1
    return np.where(others > 1e-9, same, 0.0), np.where(others > 1e-9, group, 0.0), clear


def _lot_values(account: Account) -> tuple[Floats, Floats, Bools]:
    """Per lot: the mark, the value at it, and whether there is a mark at all."""
    mark = account.mark[account.book.stock]
    known = np.isfinite(mark)
    value = account.book.shares * np.where(known, mark, 0.0)
    return mark, value, known


def lots(account: Account) -> dict[str, Any]:
    """Every open lot with basis, term, gain, days to long-term and wash-sale status."""
    book = account.book
    names, sector = sectors(account)
    mark, value, known = _lot_values(account)
    gain = np.where(known, value - book.basis, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        pct = np.where(known & (book.basis > 0), gain / book.basis, np.nan)
        cost = np.where(book.shares > 0, book.basis / book.shares, np.nan)
    same, group, clear = _wash(account)
    # A wash sale is a sale at a loss: a lot at a gain carries no such note.
    # The loss is after the run's trading cost, as the harvest list counts it.
    kappa = float(account.spec.run.cost_rate)
    at_loss = known & (value * (1.0 - kappa) - book.basis < 0)
    washable = ((same + group) > 1e-9) & at_loss
    short = ~book.long_term
    return {
        "run_id": account.run_id,
        "day": account.on.isoformat(),
        "n": book.n_lots,
        "sectors": names,
        "wash_window_days": book.wash_window_days,
        "lot_id": book.lot_id,
        "sid": account.sid[book.stock],
        "sector": sector[book.stock],
        "acquired": account.acquired,
        "holding_start": account.holding_start,
        "age_days": book.age_days,
        "long_term": book.long_term,
        "days_to_long_term": book.days_to_long_term,
        "shares": book.shares,
        "basis": book.basis,
        "cost": cost,
        "price": mark,
        "stale": account.stale[book.stock],
        "value": np.where(known, value, np.nan),
        "gain": gain,
        "gain_pct": pct,
        "wash_adj": account.wash_adj,
        "is_replacement": book.is_replacement,
        "wash_if_sold": washable,
        "wash_clear": np.where(washable, clear, -1),
        "buy_blocked_until": account.blocked_until[book.stock],
        "totals": {
            "lots": book.n_lots,
            "names": int((account.position > 0).sum()),
            "at_loss": int((gain < 0).sum()),
            "unpriced": int((~known).sum()),
            "stale": int(account.stale[book.stock].sum()),
            "value": float(value.sum()),
            "basis": float(book.basis.sum()),
            "unrealized_short": float(np.nansum(np.where(short, gain, 0.0))),
            "unrealized_long": float(np.nansum(np.where(book.long_term, gain, 0.0))),
            "lots_short": int(short.sum()),
            "lots_long": int(book.long_term.sum()),
        },
    }


def harvest(account: Account) -> dict[str, Any]:
    """Lots at a loss, ranked by the tax their loss is worth, with what blocks each.

    The loss is after the run's trading cost, as a sale would book it, and its
    tax value is the loss at the lot's rate (short- or long-term) with losses
    taken as usable at once: an upper bound under the ``netted`` convention.
    """
    book = account.book
    names, sector = sectors(account)
    kappa = float(account.spec.run.cost_rate)
    mark, value, known = _lot_values(account)
    gain = value * (1.0 - kappa) - book.basis
    is_loss = known & (gain < 0)
    same, group, clear = _wash(account)
    stock = book.stock
    blocks = np.zeros(book.n_lots, dtype=np.int64)
    blocks[same > 1e-9] |= RECENT_PURCHASE
    blocks[group > 1e-9] |= GROUP_PURCHASE
    blocks[account.stale[stock]] |= NO_PRICE
    blocks[account.halted[stock]] |= HALTED
    sellable = is_loss & (blocks == 0)
    per_stock = np.bincount(stock[sellable], weights=value[sellable], minlength=len(book.symbols))
    dust = sellable & (per_stock[stock] < float(account.spec.run.min_trade))
    blocks[dust] |= DUST
    rate = _rates(account)
    tax_value = -gain * rate
    pick = np.flatnonzero(is_loss)
    order = pick[np.lexsort((book.lot_id[pick], -tax_value[pick]))]
    free = blocks[order] == 0
    by_block = {
        name: {
            "lots": int(((blocks[order] & bit) != 0).sum()),
            "loss": float(-gain[order][(blocks[order] & bit) != 0].sum()) + 0.0,
        }
        for name, bit in BLOCKS.items()
    }
    clears = clear[order][(clear[order] >= 0) & ~free]
    return {
        "run_id": account.run_id,
        "day": account.on.isoformat(),
        "n": len(order),
        "sectors": names,
        "rates": {
            "short_term": float(account.spec.tax.short_term),
            "long_term": float(account.spec.tax.long_term),
        },
        "cost_rate": kappa,
        "min_trade": float(account.spec.run.min_trade),
        "wash_window_days": book.wash_window_days,
        "lot_id": book.lot_id[order],
        "sid": account.sid[stock[order]],
        "sector": sector[stock[order]],
        "acquired": account.acquired[order],
        "long_term": book.long_term[order],
        "days_to_long_term": book.days_to_long_term[order],
        "shares": book.shares[order],
        "basis": book.basis[order],
        "price": mark[order],
        "value": value[order],
        "loss": -gain[order],
        "loss_pct": np.where(book.basis[order] > 0, -gain[order] / book.basis[order], np.nan),
        "tax_value": tax_value[order],
        "blocks": blocks[order],
        "washing_shares": (same + group)[order],
        "clear": clear[order],
        "totals": {
            "lots": len(order),
            "available": int(free.sum()),
            "blocked": int((~free).sum()),
            "loss_available": float(-gain[order][free].sum()) + 0.0,
            "tax_value_available": float(tax_value[order][free].sum()),
            "loss_blocked": float(-gain[order][~free].sum()) + 0.0,
            "tax_value_blocked": float(tax_value[order][~free].sum()),
            "first_clear": (
                date.fromordinal(int(clears.min()) + EPOCH).isoformat() if len(clears) else None
            ),
            "by_block": by_block,
        },
    }


# Limits a request may switch off altogether, whatever the run set.
REBALANCE_OPTIONAL = ("turnover_cap", "active_bound", "max_names")


def rebalance_config(
    account: Account, changes: dict[str, float | None], without: tuple[str, ...] = ()
) -> OptimizerConfig:
    """The optimizer settings for a proposal: the run's own, with the request's changes.

    Tax rates, the trading cost and the smallest trade are always the run's,
    so that what is proposed is what the run would book.
    """
    spec = account.spec
    params: dict[str, Any] = dict(spec.strategy.params) if spec.strategy.name == "tax_aware" else {}
    known = {f.name for f in fields(OptimizerConfig)}
    for name in without:
        if name not in REBALANCE_OPTIONAL:
            raise bad_request(
                f"{name} is not a limit that can be switched off.",
                f"Use any of: {', '.join(REBALANCE_OPTIONAL)}.",
            )
        if changes.get(name) is not None:
            raise bad_request(
                f"{name} is both given a value and switched off.", "Do one or the other."
            )
        params[name] = None
    for name, value in changes.items():
        if value is None:
            continue
        if name not in REBALANCE_PARAMS:
            raise bad_request(
                f"{name} is not a setting a proposal can change.",
                f"Use one of: {', '.join(sorted(REBALANCE_PARAMS))}.",
            )
        low, high = REBALANCE_PARAMS[name]
        if not (np.isfinite(value) and low <= value <= high):
            raise bad_request(
                f"{name} must be between {low:g} and {high:g}; got {value!r}.",
                "Change the value and propose again.",
            )
        params[name] = int(value) if name in ("max_names", "max_iterations") else float(value)
    params = {k: v for k, v in params.items() if k in known}
    try:
        return OptimizerConfig(
            **{
                **params,
                "rates": spec.tax.rates,
                "cost_rate": float(spec.run.cost_rate),
                "min_trade": float(spec.run.min_trade),
            }
        )
    except (TypeError, ValueError) as err:
        raise bad_request(f"The settings are not usable: {err}.", "Change them.") from err


def _covariance_times(account: Account, h: Floats) -> Floats:
    """The covariance matrix times ``h``, in factor form."""
    risk = account.risk
    out: Floats = (
        risk.exposures @ (risk.factor_cov @ (risk.exposures.T @ h)) + risk.specific_var * h
    )
    return out


def rebalance(
    account: Account, changes: dict[str, float | None], without: tuple[str, ...] = ()
) -> dict[str, Any]:
    """Ask the tax-aware optimizer for trades at today's closes; before and after together."""
    if not account.target.any():
        raise ApiError(
            409,
            "no_target",
            f"No index member has a usable price on {account.on}, so there is nothing to aim at.",
            "Choose another day.",
        )
    cfg = rebalance_config(account, changes, without)
    book, risk = account.book, account.risk
    optimizer = TaxAwareOptimizer(cfg)
    trades = optimizer.propose(
        book=book, risk=risk, target=account.target, prices=account.prices, cash=account.cash
    )
    report = optimizer.last
    names, sector = sectors(account)
    kappa = cfg.cost_rate
    stock = book.stock
    n = len(account.symbols)
    price = np.nan_to_num(account.prices)
    mark = np.nan_to_num(account.mark)
    value = account.value

    sold_value_lot = trades.sells * price[stock]
    part = np.zeros(book.n_lots)
    np.divide(book.basis * trades.sells, book.shares, out=part, where=book.shares > 0)
    gain_lot = sold_value_lot * (1.0 - kappa) - part
    rate = _rates(account)
    tax_lot = rate * gain_lot
    sold = np.bincount(stock, weights=trades.sells, minlength=n)
    sold_value = np.bincount(stock, weights=sold_value_lot, minlength=n)
    bought_value = trades.buys * price
    traded = float(sold_value.sum() + bought_value.sum())
    cost = kappa * traded
    gain_short = np.bincount(stock, weights=np.where(book.long_term, 0.0, gain_lot), minlength=n)
    gain_long = np.bincount(stock, weights=np.where(book.long_term, gain_lot, 0.0), minlength=n)
    tax = np.bincount(stock, weights=tax_lot, minlength=n)
    lots_sold = np.bincount(stock[trades.sells > 0], minlength=n)

    pos = account.position
    pos_after = pos - sold + trades.buys
    cash_after = account.cash + float(sold_value.sum()) - float(bought_value.sum()) - cost
    value_after = value - cost
    scale = value_after if value_after > 0 else 1.0
    w0 = pos * mark / (value if value > 0 else 1.0)
    w1 = pos_after * mark / scale
    te_before = risk.tracking_error(w0, account.target) if value > 0 else 0.0
    # Each name's share of the change in the forecast. With active weights h0
    # before and h1 after, the variance changes by (h1 - h0)' C (h1 + h0): a
    # sum over names of the change in weight times that name's covariance
    # with the mean position. Divided by the sum of the two tracking errors
    # it is the change in tracking error, and the names' shares sum to it.
    h0, h1 = w0 - account.target, w1 - account.target
    sigma = float(np.sqrt(max(risk.variance(h0), 0.0)) + np.sqrt(max(risk.variance(h1), 0.0)))
    effect = (h1 - h0) * _covariance_times(account, h0 + h1) / (sigma if sigma > 0 else 1.0)

    rows = np.flatnonzero((sold > 0) | (trades.buys > 0))
    rows = rows[np.argsort(-(sold_value + bought_value)[rows], kind="stable")]
    picked = np.flatnonzero(trades.sells > 0)
    whole = trades.sells[picked] >= book.shares[picked] * (1.0 - 1e-6)
    gains = float(gain_lot[gain_lot > 0].sum())
    losses = float(-gain_lot[gain_lot < 0].sum()) + 0.0
    return {
        "run_id": account.run_id,
        "day": account.on.isoformat(),
        "status": trades.status.value,
        "reason": trades.reason,
        "relaxed": list(report.relaxed),
        "settings": {
            "risk_aversion": cfg.risk_aversion,
            "tax_weight": cfg.tax_weight,
            "cash_buffer": cfg.cash_buffer,
            "turnover_cap": cfg.turnover_cap,
            "active_bound": cfg.active_bound,
            "max_names": cfg.max_names,
            "max_iterations": cfg.max_iterations,
            "cost_rate": cfg.cost_rate,
            "min_trade": cfg.min_trade,
            "short_term": float(cfg.rates.short_term),
            "long_term": float(cfg.rates.long_term),
        },
        "before": {
            "tracking_error": te_before,
            "cash": account.cash,
            "value": value,
            "names": int((pos > 0).sum()),
            "lots": book.n_lots,
        },
        "after": {
            # With nothing traded the forecast is the one before, to the last digit.
            "tracking_error": float(trades.predicted_te) if traded > 0 else te_before,
            "cash": cash_after,
            "value": value_after,
            "names": int((pos_after > 1e-12).sum()),
            "lots": book.n_lots - int(whole.sum()) + int((trades.buys > 0).sum()),
        },
        "tax": {
            "total": float(trades.predicted_tax),
            "short_term": float(tax_lot[~book.long_term].sum()),
            "long_term": float(tax_lot[book.long_term].sum()),
            "gains": gains,
            "losses": losses,
        },
        "cost": cost,
        "sold": float(sold_value.sum()),
        "bought": float(bought_value.sum()),
        "turnover": traded / value if value > 0 else 0.0,
        "objective": {
            "risk": report.risk_term,
            "tax": report.tax_term,
            "cost": report.cost_term,
            "total": report.objective,
            "hold": report.hold_objective,
        },
        "solver": {
            "seconds": report.seconds,
            "solves": report.solves,
            "retries": report.retries,
            "iterations": report.iterations,
        },
        "sectors": names,
        "trades": {
            "n": len(rows),
            "sid": account.sid[rows],
            "sector": sector[rows],
            "price": price[rows],
            "bought": trades.buys[rows],
            "sold": sold[rows],
            "value": (bought_value - sold_value)[rows],
            "lots_sold": lots_sold[rows],
            "gain_short": gain_short[rows],
            "gain_long": gain_long[rows],
            "tax": tax[rows],
            "cost": (kappa * (sold_value + bought_value))[rows],
            "weight_before": w0[rows],
            "weight_after": w1[rows],
            "target": account.target[rows],
            "te_effect": effect[rows],
        },
        "lots": {
            "n": len(picked),
            "lot_id": book.lot_id[picked],
            "sid": account.sid[stock[picked]],
            "shares": trades.sells[picked],
            "whole": whole,
            "long_term": book.long_term[picked],
            "gain": gain_lot[picked],
            "tax": tax_lot[picked],
        },
    }


def drift(account: Account) -> dict[str, Any]:
    """Where the account differs from its index, and what that does to tracking variance.

    Active weight is the account's weight less the index's; cash is an active
    weight with no risk. A factor's contribution is its active exposure times
    the covariance of that exposure with the whole active position; a name's
    is its active weight times its covariance with the whole. Contributions
    are shares of the forecast tracking variance and sum to one: the factors
    and the stock-specific part over factors, the names over names.
    """
    risk = account.risk
    names, sector = sectors(account)
    w = account.weights
    h = w - account.target
    exposure = risk.exposures.T @ h
    by_factor = exposure * (risk.factor_cov @ exposure)
    specific = h * h * risk.specific_var
    variance = float(by_factor.sum() + specific.sum())
    scale = variance if variance > 0 else 1.0
    by_name = h * _covariance_times(account, h)
    factor_vol = np.sqrt(np.maximum(np.diag(risk.factor_cov), 0.0))
    k = len(names)
    sector_weight = np.bincount(sector[sector >= 0], weights=w[sector >= 0], minlength=k)
    sector_target = np.bincount(
        sector[sector >= 0], weights=account.target[sector >= 0], minlength=k
    )
    order = np.argsort(-np.abs(by_name), kind="stable")
    order = order[(np.abs(h[order]) > 1e-12) | (w[order] > 0)]
    return {
        "run_id": account.run_id,
        "day": account.on.isoformat(),
        "risk_as_of": risk.as_of.isoformat(),
        "tracking_error": float(np.sqrt(max(variance, 0.0))),
        "tracking_variance": variance,
        "active_share": float(0.5 * (np.abs(h).sum() + abs(account.cash / account.value)))
        if account.value > 0
        else 0.0,
        "cash_weight": account.cash / account.value if account.value > 0 else 0.0,
        "names_held": int((account.position > 0).sum()),
        "names_in_index": int((account.target > 0).sum()),
        "factor_share": float(by_factor.sum() / scale),
        "specific_share": float(specific.sum() / scale),
        "factors": {
            "name": list(risk.factors),
            "exposure": w @ risk.exposures,
            "target": account.target @ risk.exposures,
            "active": exposure,
            "volatility": factor_vol,
            "share": by_factor / scale,
        },
        "sectors": {
            "name": names,
            "weight": sector_weight,
            "target": sector_target,
            "active": sector_weight - sector_target,
        },
        "names": {
            "n": len(order),
            "sid": account.sid[order],
            "sector": sector[order],
            "weight": w[order],
            "target": account.target[order],
            "active": h[order],
            "share": by_name[order] / scale,
            "specific_share": specific[order] / scale,
        },
        "sector_names": names,
    }


def summary(account: Account, tables: dict[str, pl.DataFrame]) -> dict[str, Any]:
    """The account's headline figures on a day, each from the run's tables or the book."""
    on = account.on
    daily = tables["daily"].filter(pl.col("date") <= on)
    first = daily["date"][0]
    ret = daily["ret"].to_numpy()
    index_ret = daily["index_ret"].to_numpy()
    growth = float(np.prod(1.0 + ret))
    index_growth = float(np.prod(1.0 + index_ret))
    te = daily["forecast_te"].drop_nulls()
    diff = (ret - index_ret)[1:]
    real = tables["realization"].filter(pl.col("sold") <= on)
    recognized = real["proceeds"] - real["basis"] + real["disallowed"]
    long = real["long_term"]
    short_result = float(recognized.filter(~long).sum())
    long_result = float(recognized.filter(long).sum())
    tax = account.spec.tax
    held = lots(account)["totals"]
    last_day = on == tables["daily"]["date"][-1]
    # Tax years whose rows are final as of ``on``: every year on the run's
    # last day (its last row is the run's closing position), else the years
    # that had ended.
    years = tables["tax_year"].filter(
        pl.col("year") <= on.year if last_day else pl.col("year") < on.year
    )
    dividend_tax = float(years["dividends"].sum()) * float(tax.dividend)
    if last_day:
        carry = float(years["carry_left"].sum())
    elif len(years):
        carry = float(years["carry_out_short"][-1] + years["carry_out_long"][-1])
    else:
        carry = None
    row = daily.row(len(daily) - 1, named=True)
    return {
        "run_id": account.run_id,
        "day": on.isoformat(),
        "first_day": first.isoformat(),
        "days": len(daily),
        "value": account.value,
        "cash": account.cash,
        "stocks": account.value - account.cash,
        "names": held["names"],
        "lots": held["lots"],
        "flows_in": float(daily["flow"].sum()),
        "growth": growth - 1.0,
        "index_growth": index_growth - 1.0,
        "relative": growth / index_growth - 1.0,
        "tracking_error_realized": float(np.std(diff) * np.sqrt(252.0)) if len(diff) > 1 else None,
        "tracking_error_forecast": float(te[-1]) if len(te) else None,
        "realized_short": short_result,
        "realized_long": long_result,
        "disallowed": float(real["disallowed"].sum()),
        "unrealized_short": held["unrealized_short"],
        "unrealized_long": held["unrealized_long"],
        "lots_short": held["lots_short"],
        "lots_long": held["lots_long"],
        "lots_at_loss": held["at_loss"],
        "dividends": float(daily["dividends"].sum()),
        "costs": float(daily["cost"].sum()),
        "tax_paid": float(daily["tax_paid"].sum()),
        "tax_due": float(row["tax_due"]),
        # What the realized losses are worth at the run's rates if every loss
        # can be used at once: an upper bound under the netted convention.
        "tax_value_of_results": -(
            short_result * float(tax.short_term) + long_result * float(tax.long_term)
        ),
        # Tax on the dividends alone less the tax the run charged: what the
        # realized results saved under the run's own convention, over the
        # tax years that are final.
        "tax_saved": dividend_tax - float(years["tax"].sum()) if len(years) else None,
        "tax_saved_through": int(years["year"][-1]) if len(years) else None,
        "carry_left": carry,
        "convention": tax.convention,
        "unpriced_lots": held["unpriced"],
        "stale_lots": held["stale"],
        "rebuilt": account.how,
        "rebuild_seconds": account.seconds,
    }


def epoch_days(series: pl.Series) -> Ints:
    """A date column as days since 1970-01-01."""
    out: Ints = series.cast(pl.Int32).to_numpy().astype(np.int64)
    return out


__all__ = [
    "BLOCKS",
    "REBALANCE_PARAMS",
    "drift",
    "epoch_day",
    "epoch_days",
    "harvest",
    "lots",
    "rebalance",
    "summary",
]
