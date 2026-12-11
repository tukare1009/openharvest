"""A deliberately simple loss harvester on the synthetic market.

Buy a cap-weighted basket, then once a week sell every lot that is down more
than a threshold and buy the stock back 31 days later. There is no optimizer
and no risk model here: the point is to exercise the ledger end to end and to
show its API. The rule is crude on purpose (it sits in cash while it waits).

    uv run python examples/naive_harvest.py
"""

from __future__ import annotations

from datetime import timedelta
from fractions import Fraction

from openharvest import Ledger, TaxRates, summarize, tax_netted, tax_unlimited
from openharvest.synthetic import make_market


def run(n_stocks: int = 100, n_days: int = 756, seed: int = 0, threshold: float = 0.10) -> dict:
    market = make_market(n_stocks, n_days, seed=seed)
    ledger = Ledger()
    cash = Fraction(1_000_000)

    def price(day: int, i: int) -> Fraction:
        return Fraction(repr(float(market.prices[day, i])))

    for i, w in enumerate(market.weights(0)):
        dollars = cash * Fraction(repr(round(float(w), 8)))
        ledger.buy(market.symbols[i], market.dates[0], dollars / price(0, i), price(0, i))
    cash -= ledger.cost_paid

    rebuy: dict[int, tuple] = {}  # stock -> (date to buy back, dollars)
    for day in range(5, n_days, 5):
        today = market.dates[day]
        for i, symbol in enumerate(market.symbols):
            p = price(day, i)
            if i in rebuy and today >= rebuy[i][0]:
                dollars = rebuy.pop(i)[1]
                ledger.buy(symbol, today, dollars / p, p)
                cash -= dollars
            if ledger.recent_purchases(symbol, today) > 0:
                continue  # selling a loss now would be a wash sale
            losers = [
                (lot.id, lot.qty)
                for lot in ledger.lots(symbol)
                if lot.gain_at(p) < -Fraction(repr(threshold)) * lot.basis
            ]
            if not losers:
                continue
            qty = sum(q for _, q in losers)
            ledger.sell(symbol, today, qty, p, picks=losers)
            cash += qty * p
            held = rebuy.get(i, (None, Fraction(0)))[1]
            rebuy[i] = (today + timedelta(days=31), held + qty * p)

    last = n_days - 1
    value = cash + sum(ledger.position(s) * price(last, i) for i, s in enumerate(market.symbols))
    rates = TaxRates()
    by_year = {}
    carry_short = carry_long = Fraction(0)
    for year in sorted({d.year for d in market.dates}):
        s = summarize(ledger.realizations, year)
        netted = tax_netted(
            s.short_term, s.long_term, rates, carry_short=carry_short, carry_long=carry_long
        )
        carry_short, carry_long = netted.carry_short, netted.carry_long
        by_year[year] = {
            "short_term": s.short_term,
            "long_term": s.long_term,
            "disallowed": s.disallowed,
            "tax_unlimited": tax_unlimited(s.short_term, s.long_term, rates),
            "tax_netted": netted.tax,
        }
    hold = float(market.weights(0) @ (market.prices[last] / market.prices[0])) * 1_000_000
    return {
        "ledger": ledger,
        "final_value": value,
        "buy_and_hold": hold,
        "cash": cash,
        "by_year": by_year,
    }


def main() -> None:
    out = run()
    print("Started with $1,000,000, before any tax effect:")
    print(f"  buy and hold the index  ${out['buy_and_hold']:>12,.0f}")
    print(f"  naive harvester         ${float(out['final_value']):>12,.0f}")
    print(
        f"{'year':<6}{'short-term':>14}{'long-term':>14}{'disallowed':>12}"
        f"{'tax, unlimited':>16}{'tax, netted':>14}"
    )
    for year, row in out["by_year"].items():
        print(
            f"{year:<6}{float(row['short_term']):>14,.0f}{float(row['long_term']):>14,.0f}"
            f"{float(row['disallowed']):>12,.0f}{float(row['tax_unlimited']):>16,.0f}"
            f"{float(row['tax_netted']):>14,.0f}"
        )
    print("Synthetic prices: these numbers show the mechanics only.")


if __name__ == "__main__":
    main()
