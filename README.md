# openharvest

An open, reproducible study of tax-aware direct indexing, and the engine to
run it: a tax-lot ledger with the wash-sale rule, a point-in-time equity risk
model built from public filings, a lot-level optimizer and a backtester.

**Status: working, on synthetic markets only.** The ledger, data pipeline, risk
model, optimizer, backtester, analyst workbench and a first study are built and
tested; see [docs/plan.md](docs/plan.md). The [study](docs/study.md) ran 2,140
backtests on simulated markets: it shows how the method behaves, not what
harvesting earns. There are no results on real prices yet. That run waits for
a complete price history, and the risk model's accuracy on real data is not
yet measured.

**Not tax or investment advice.** This is a research model of US federal rules
with stated simplifications ([docs/tax-rules.md](docs/tax-rules.md)).

## Try it

```bash
uv sync
uv run pytest
uv run python examples/naive_harvest.py
```

```python
from datetime import date
from openharvest import Ledger, Method, summarize

ledger = Ledger()
ledger.buy("ACME", date(2024, 1, 2), 100, 10)
ledger.sell("ACME", date(2024, 3, 1), 100, 7.5, method=Method.HIFO)  # $250 loss
ledger.buy("ACME", date(2024, 3, 15), 100, 8)  # within 30 days

summarize(ledger.realizations).disallowed  # Fraction(250, 1): a wash sale
ledger.basis("ACME")  # Fraction(1050, 1): loss moved into basis
```

## Docs

- [Design](docs/design.md): architecture, prior art, validation, planned results
- [Data](docs/data.md): sources, licensing, survivorship, the forward collector
- [Study](docs/study.md): tax-loss harvesting on synthetic markets, design and results
- [Plan](docs/plan.md): phases and what is done
- [Tax rules](docs/tax-rules.md): what the ledger models and how it is tested
- [Interface](docs/ui.md): the workbench, its design rules and budgets; to run it, see
  [Running the workbench](docs/ui.md#running-the-workbench)

## License

MIT. The repo contains no market data; see [docs/data.md](docs/data.md).
