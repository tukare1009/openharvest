"""The whole pipeline on the synthetic market, with a stand-in optimizer.

This is the end-to-end run kept alive in CI. Every seam in
``interfaces.py`` is exercised: market data and the true risk model come from
``synthetic``, lots from the ledger, trades from a threshold rule that stands
in for the real optimizer, and the trades go back into the ledger. Checks that
must hold in any backtest are asserted at every step.

    uv run python -m openharvest.smoke
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .interfaces import FactorRisk, Floats, LotBook, TradeList
from .ledger import Ledger
from .lotbook import apply_trades, export_lots
from .synthetic import make_market
from .tax import TaxRates


@dataclass(frozen=True)
class ThresholdOptimizer:
    """Sell lots down more than ``threshold``; spend cash toward index weights.

    A loss is not sold when recent purchases would make it a wash sale, and a
    stock is not bought when that would disallow a recent loss or when it was
    just sold. So nothing it does is ever disallowed.
    """

    threshold: float = 0.10
    rates: TaxRates = TaxRates()

    def propose(
        self,
        *,
        book: LotBook,
        risk: FactorRisk,
        target: Floats,
        prices: Floats,
        cash: float,
    ) -> TradeList:
        if risk.symbols != book.symbols or target.shape != prices.shape:
            raise ValueError("risk, target and prices must be aligned to the lot book")
        gain = book.unrealized(prices)
        clean = book.recent_purchases[book.stock] == 0
        sell = (gain < -self.threshold * book.basis) & clean
        sells = np.where(sell, book.shares, 0.0)
        rate = np.where(book.long_term, float(self.rates.long_term), float(self.rates.short_term))
        tax = float((gain * rate)[sell].sum())

        n = len(book.symbols)
        sold = np.zeros(n, dtype=np.bool_)
        sold[book.stock[sell]] = True
        after = book.position() - np.bincount(book.stock, weights=sells, minlength=n)
        budget = cash + float((sells * prices[book.stock]).sum())
        value = float(after @ prices) + budget
        want = np.where(
            book.buy_blocked | sold, 0.0, np.maximum(target * value - after * prices, 0)
        )
        spend = want * min(1.0, budget * (1 - 1e-9) / want.sum()) if want.sum() > 0 else want
        buys = spend / prices

        held = (after + buys) * prices
        te = risk.tracking_error(held / value, target)
        return TradeList(on=book.on, buys=buys, sells=sells, predicted_tax=tax, predicted_te=te)


@dataclass(frozen=True)
class SmokeResult:
    ledger: Ledger
    cash: Fraction
    value: float
    index_value: float
    steps: int
    events: int
    predicted_tax: float
    booked_tax: float
    mean_te: float
    dividends: Fraction
    capital_returned: Fraction


def run(
    n_stocks: int = 100,
    n_days: int = 756,
    *,
    seed: int = 0,
    step: int = 5,
    start_cash: int = 1_000_000,
    threshold: float = 0.10,
    payout_every: int = 13,
    payout_rate: float = 0.005,
) -> SmokeResult:
    market = make_market(n_stocks, n_days, seed=seed)
    optimizer = ThresholdOptimizer(threshold)
    ledger = Ledger()
    cash = Fraction(start_cash)
    paid_in = Fraction(0)
    # Each step is checked against the trade list alone, in floats: the shares
    # the ledger holds afterwards and the cash it moved must be what the list
    # says, to within the millionth of a share that buys are rounded down by.
    expected: np.ndarray | None = None
    predicted = 0.0
    te: list[float] = []
    steps = 0
    dividends = Fraction(0)
    returned = Fraction(0)
    for day in range(0, n_days, step):
        prices = market.prices[day]
        on = market.dates[day]
        # Distributions take effect before the day's trades. Every thirteenth
        # step each held stock pays ``payout_rate`` of its price; every tenth
        # stock pays it as a return of capital, the rest as a dividend.
        if steps and steps % payout_every == 0:
            for i, symbol in enumerate(market.symbols):
                shares = ledger.position(symbol)
                if not shares:
                    continue
                per_share = Fraction(repr(round(float(prices[i]) * payout_rate, 4)))
                if i % 10 == 0:
                    before = ledger.basis(symbol)
                    gains = ledger.return_of_capital(symbol, on, per_share)
                    paid = shares * per_share
                    if before - ledger.basis(symbol) + sum(g.recognized for g in gains) != paid:
                        raise AssertionError(f"a return of capital on {on} is not accounted for")
                    returned += paid
                else:
                    dividends += ledger.dividend(symbol, on, per_share).amount
            if ledger.income_received != dividends:
                raise AssertionError(f"dividend income does not add up on {on}")
        cash += dividends + returned - paid_in
        paid_in = dividends + returned
        book = export_lots(ledger, market.symbols, on)
        held = book.position()
        if expected is not None and not np.allclose(held, expected, rtol=1e-9, atol=2e-6):
            raise AssertionError(f"shares are not conserved before {market.dates[day]}")
        trades = optimizer.propose(
            book=book,
            risk=market.risk(day),
            target=market.weights(day),
            prices=prices,
            cash=float(cash),
        )
        change = apply_trades(ledger, book, trades, prices, cash=cash)
        cash += change
        sold = np.bincount(book.stock, weights=trades.sells, minlength=n_stocks)
        expected = held + trades.buys - sold
        listed = float((sold - trades.buys) @ prices)
        if abs(float(change) - listed) > 2e-6 * float(prices.sum()) + 1e-9 * abs(listed):
            raise AssertionError(f"cash is not conserved on {market.dates[day]}")
        if cash < 0:
            raise AssertionError(f"cash went negative on {market.dates[day]}")
        predicted += trades.predicted_tax
        te.append(trades.predicted_te)
        steps += 1

    reals = ledger.realizations
    rates = optimizer.rates
    booked = float(
        sum(r.recognized * (rates.long_term if r.long_term else rates.short_term) for r in reals)
    )
    last = market.prices[-1]
    final = export_lots(ledger, market.symbols, market.dates[-1])
    stock_value = float(final.position() @ last)
    index_value = float(market.weights(0) @ (last / market.prices[0])) * start_cash
    return SmokeResult(
        ledger=ledger,
        cash=cash,
        value=float(cash) + stock_value,
        index_value=index_value,
        steps=steps,
        events=len(reals) + final.n_lots,
        predicted_tax=predicted,
        booked_tax=booked,
        mean_te=float(np.mean(te)),
        dividends=dividends,
        capital_returned=returned,
    )


def main() -> None:
    out = run()
    print(f"steps {out.steps}, lots and sales booked {out.events}")
    print(f"value ${out.value:,.0f} against index ${out.index_value:,.0f}")
    print(f"tax predicted ${out.predicted_tax:,.2f}, booked ${out.booked_tax:,.2f}")
    print(
        f"dividends ${float(out.dividends):,.2f},"
        f" capital returned ${float(out.capital_returned):,.2f}"
    )
    print(f"mean forecast tracking error {out.mean_te:.2%}")
    print("Synthetic prices: these numbers show the mechanics only.")


if __name__ == "__main__":
    main()
