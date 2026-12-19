"""The synthetic pipeline of ``smoke.run`` with any optimizer in the loop.

It is the end-to-end evidence for the optimizer, not the backtester (that is
M6): the same market, the same weekly loop, the same per-step checks on share
and cash conservation, plus a count of what the optimizer did.

    uv run python -m openharvest.optimize.simulate
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from ..interfaces import Optimizer, SolveStatus
from ..ledger import Ledger
from ..lotbook import apply_trades, export_lots
from ..smoke import ThresholdOptimizer
from ..synthetic import make_market
from ..tax import TaxRates
from .config import OptimizerConfig
from .optimizer import TaxAwareOptimizer


@dataclass(frozen=True)
class SimResult:
    ledger: Ledger
    cash: Fraction
    value: float
    index_value: float
    steps: int
    predicted_tax: float  # USD, summed over steps
    booked_tax: float  # USD, from the ledger's realizations at the same rates
    losses: float  # USD of recognized losses, positive
    gains: float  # USD of recognized gains
    disallowed: float  # USD of losses disallowed as wash sales
    mean_te: float  # mean forecast tracking error after each step's trades
    turnover: float  # value traded over the run, in multiples of the mean value
    open_lots: int
    statuses: dict[str, int] = field(default_factory=dict)
    seconds: list[float] = field(default_factory=list)  # per call to ``propose``


def run(
    optimizer: Optimizer,
    n_stocks: int = 100,
    n_days: int = 756,
    *,
    seed: int = 0,
    step: int = 5,
    start_cash: int = 1_000_000,
    cost_rate: float = 0.0,
    rates: TaxRates | None = None,
    check_tax_each_step: bool = True,
) -> SimResult:
    """Run ``optimizer`` weekly on the synthetic market, checking every step.

    Raises ``AssertionError`` when shares or cash are not conserved, when cash
    goes negative, or when a step's predicted tax differs from what the ledger
    booked for that step.

    The ledger hands out its realizations as a copy of the whole list, so the
    per-step tax check costs time that grows with the square of the run. Turn
    it off for long runs; the totals in the result still compare.
    """
    rates = rates or TaxRates()
    market = make_market(n_stocks, n_days, seed=seed)
    ledger = Ledger()
    cash = Fraction(start_cash)
    expected: np.ndarray | None = None
    predicted = 0.0
    te: list[float] = []
    seconds: list[float] = []
    statuses: dict[str, int] = {}
    traded = 0.0
    values: list[float] = []
    steps = 0
    for day in range(0, n_days, step):
        prices = market.prices[day]
        on = market.dates[day]
        book = export_lots(ledger, market.symbols, on)
        held = book.position()
        if expected is not None and not np.allclose(held, expected, rtol=1e-9, atol=2e-6):
            raise AssertionError(f"shares are not conserved before {on}")
        started = time.perf_counter()
        trades = optimizer.propose(
            book=book,
            risk=market.risk(day),
            target=market.weights(day),
            prices=prices,
            cash=float(cash),
        )
        seconds.append(time.perf_counter() - started)
        seen = ledger.n_realizations
        change = apply_trades(ledger, book, trades, prices, cash=cash, cost_rate=cost_rate)
        cash += change
        sold = np.bincount(book.stock, weights=trades.sells, minlength=n_stocks)
        expected = held + trades.buys - sold
        gross = float((sold + trades.buys) @ prices)
        listed = float((sold - trades.buys) @ prices) - cost_rate * gross
        if abs(float(change) - listed) > 2e-6 * float(prices.sum()) + 1e-9 * abs(listed):
            raise AssertionError(f"cash is not conserved on {on}")
        if cash < 0:
            raise AssertionError(f"cash went negative on {on}")
        if check_tax_each_step:
            booked_now = float(
                sum(
                    r.recognized * (rates.long_term if r.long_term else rates.short_term)
                    for r in ledger.realizations_since(seen)
                )
            )
            if abs(booked_now - trades.predicted_tax) > 1e-6 + 1e-9 * abs(booked_now):
                raise AssertionError(
                    f"predicted tax {trades.predicted_tax} is not"
                    f" the booked tax {booked_now} on {on}"
                )
        predicted += trades.predicted_tax
        te.append(trades.predicted_te)
        statuses[trades.status.value] = statuses.get(trades.status.value, 0) + 1
        traded += gross
        values.append(float(held @ prices) + float(cash))
        steps += 1

    reals = ledger.realizations
    booked = float(
        sum(r.recognized * (rates.long_term if r.long_term else rates.short_term) for r in reals)
    )
    last = market.prices[-1]
    final = export_lots(ledger, market.symbols, market.dates[-1])
    stock_value = float(final.position() @ last)
    return SimResult(
        ledger=ledger,
        cash=cash,
        value=float(cash) + stock_value,
        index_value=float(market.weights(0) @ (last / market.prices[0])) * start_cash,
        steps=steps,
        predicted_tax=predicted,
        booked_tax=booked,
        losses=float(-sum(r.recognized for r in reals if r.recognized < 0)),
        gains=float(sum(r.recognized for r in reals if r.recognized > 0)),
        disallowed=float(sum(r.disallowed for r in reals)),
        mean_te=float(np.mean(te)),
        turnover=traded / float(np.mean(values)),
        open_lots=final.n_lots,
        statuses=statuses,
        seconds=seconds,
    )


def compare(
    n_stocks: int = 100,
    n_days: int = 756,
    *,
    seed: int = 0,
    config: OptimizerConfig | None = None,
) -> list[tuple[str, SimResult]]:
    """The stand-in and the optimizer on the same market."""
    return [
        ("threshold stand-in", run(ThresholdOptimizer(), n_stocks, n_days, seed=seed)),
        (
            "tax-aware optimizer",
            run(TaxAwareOptimizer(config or OptimizerConfig()), n_stocks, n_days, seed=seed),
        ),
    ]


def main() -> None:
    for name, out in compare():
        med = float(np.median(out.seconds)) * 1e3
        print(
            f"{name:<20} losses ${out.losses:>10,.0f}  gains ${out.gains:>9,.0f}"
            f"  disallowed ${out.disallowed:,.0f}  mean TE {out.mean_te:.2%}"
            f"  turnover {out.turnover:.2f}x  lots {out.open_lots}"
            f"  median {med:.1f} ms  {out.statuses}"
        )
        if out.statuses.get(SolveStatus.HOLD.value, 0):
            print("  some steps ended in HOLD")
    print("Synthetic prices: these numbers show the mechanics only.")


if __name__ == "__main__":
    main()
