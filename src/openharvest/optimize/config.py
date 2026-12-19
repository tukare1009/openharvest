"""Parameters of the optimizer and the record it keeps of each solve."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..interfaces import SolveStatus
from ..tax import TaxRates


@dataclass(frozen=True)
class OptimizerConfig:
    """What the optimizer trades off and what it must respect.

    The objective, per dollar of portfolio value, is::

        risk_aversion * (annualized active variance)
        + tax_weight * (tax on the gains and losses realized)
        + trading cost

    Weights are fractions of portfolio value (stocks plus cash). Defaults and
    the reasons for them are in ``docs/optimizer.md``.
    """

    rates: TaxRates = TaxRates()
    # Dollars of tax (as a fraction of the portfolio) that one unit of
    # annualized active variance is worth. Zero ignores risk.
    risk_aversion: float = 100.0
    # Multiplies the tax term. Zero ignores taxes; a large value refuses gains.
    tax_weight: float = 1.0
    # Proportional trading cost, a fraction of traded value on both buys and
    # sells. It must be the ``cost_rate`` the trades are booked with, or the
    # predicted tax will not match the booked tax.
    cost_rate: float = 0.0
    # Cash is not spent below this fraction of the portfolio. It never forces a
    # sale: when cash is already below it, cash only has to stay where it is.
    cash_buffer: float = 0.001
    # Value sold plus value bought, as a fraction of the portfolio. None: no cap.
    turnover_cap: float | None = None
    # Largest absolute active weight per stock after the trades. None: no bound.
    active_bound: float | None = None
    # Largest number of stocks held after the trades. None: no cap.
    max_names: int | None = None
    # Trades in a stock worth less than this many dollars are dropped.
    min_trade: float = 1.0
    # A lot is a loss when it is down at all; the fallback rule sells lots down
    # more than this fraction of their basis.
    fallback_threshold: float = 0.10
    # Largest number of stocks left entirely in one call to get down to
    # ``max_names``. A book far above the cap approaches it over several calls
    # instead of being sold down in one. None: no limit.
    max_name_exits: int | None = 10
    # Re-solves allowed to move stocks that did not use their side (harvest
    # or buy) to the other one. Each is free of risk: it can only help.
    max_polish: int = 2
    # Solves allowed to try moving a stock that did use its side to the other
    # one. A move is kept only if the objective falls. Two is where the cost
    # stays within three solves of the search without them; four finds a few
    # more exact answers for two more solves (docs/optimizer.md, "Sides").
    side_trials: int = 2
    # Rounds in which names are removed to meet ``max_names``.
    name_rounds: int = 3
    # Exchanges of a kept name for a dropped one tried after the cap is met.
    name_swaps: int = 8
    # Clarabel's tolerances (feasibility and both gaps) and limits.
    tolerance: float = 1e-8
    max_iterations: int = 100
    time_limit: float = 20.0

    def __post_init__(self) -> None:
        if self.risk_aversion < 0 or self.tax_weight < 0:
            raise ValueError("risk_aversion and tax_weight must not be negative")
        if not 0 <= self.cost_rate < 1:
            raise ValueError("cost_rate must be in [0, 1)")
        if not 0 <= self.cash_buffer < 1:
            raise ValueError("cash_buffer must be in [0, 1)")
        if self.turnover_cap is not None and self.turnover_cap < 0:
            raise ValueError("turnover_cap must not be negative")
        if self.active_bound is not None and self.active_bound <= 0:
            raise ValueError("active_bound must be positive")
        if self.max_names is not None and self.max_names < 1:
            raise ValueError("max_names must be at least one")
        if self.min_trade < 0 or self.fallback_threshold < 0:
            raise ValueError("min_trade and fallback_threshold must not be negative")
        if self.max_name_exits is not None and self.max_name_exits < 1:
            raise ValueError("max_name_exits must be at least one")
        if self.max_polish < 0 or self.side_trials < 0 or self.name_rounds < 1:
            raise ValueError(
                "max_polish and side_trials must not be negative and name_rounds at least one"
            )


@dataclass(frozen=True)
class Limits:
    """The soft constraints in force for one solve. The ladder loosens these."""

    turnover_cap: float | None
    active_bound: float | None
    max_names: int | None


@dataclass
class SolveReport:
    """What happened in one call to ``propose``.

    ``objective`` and its three parts are per dollar of portfolio value and
    are those of the trades returned, after rounding. ``hold_objective`` is
    the same figure for not trading.
    """

    status: SolveStatus = SolveStatus.OK
    reason: str = ""  # empty when the status is OK
    relaxed: tuple[str, ...] = ()  # what was loosened, in order
    objective: float = 0.0
    risk_term: float = 0.0
    tax_term: float = 0.0
    cost_term: float = 0.0
    hold_objective: float = 0.0
    solves: int = 0  # conic solves, including retries and polish
    iterations: int = 0  # interior-point iterations over all solves
    retries: int = 0  # solves repeated with more robust settings
    variables: int = 0  # in the largest solve
    lots: int = 0
    names_held: int = 0  # after the trades
    seconds: float = 0.0  # the whole call
    solver_seconds: float = 0.0  # inside Clarabel
    build_seconds: float = 0.0  # assembling the matrices


@dataclass
class Counters:
    """Totals over the life of an optimizer, for a run manifest."""

    calls: int = 0
    by_status: dict[str, int] = field(default_factory=dict)
    by_reason: dict[str, int] = field(default_factory=dict)
    solves: int = 0
    retries: int = 0
    seconds: float = 0.0

    def add(self, report: SolveReport) -> None:
        self.calls += 1
        self.by_status[report.status.value] = self.by_status.get(report.status.value, 0) + 1
        if report.reason:
            self.by_reason[report.reason] = self.by_reason.get(report.reason, 0) + 1
        self.solves += report.solves
        self.retries += report.retries
        self.seconds += report.seconds
