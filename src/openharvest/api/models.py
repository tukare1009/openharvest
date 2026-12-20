"""Response models. The OpenAPI schema, and the TypeScript types, come from these.

Tables and series are columnar: one array per column, all of one length, so
a 40,000-row table is a few arrays of numbers and not 40,000 objects. Units,
unless a field says otherwise: money in USD; weights, returns and rates as
fractions (0.01 is 1%); tracking error as an annualized fraction; a date
inside an array as days since 1970-01-01 (``EpochDay``); a date on its own as
an ISO string. ``null`` in a numeric column means "no value" (no price, not a
decision day), never zero.

Large payloads are serialized straight from arrays and are not passed through
these models on the way out; ``tests/test_api_contract.py`` validates real
responses against them, with unknown fields forbidden, so the two cannot drift.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

EpochDay = int
Status = Literal["ok", "relaxed", "fallback", "hold"]
RunStatus = Literal["done", "failed", "running", "corrupt"]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ErrorBody(Model):
    code: str = Field(description="Stable machine name of the failure.")
    message: str = Field(description="What failed.")
    action: str = Field(description="What to do about it.")


class ErrorResponse(Model):
    error: ErrorBody


class Health(Model):
    status: Literal["ok"]
    version: str
    runs_folder: str
    runs: int
    accounts_in_memory: int


class Rebuilding(Model):
    run_id: str
    day: str
    done: int = Field(description="Days replayed so far.")
    total: int = Field(description="Days this rebuild replays.")


class Progress(Model):
    rebuilding: list[Rebuilding]


class RunRow(Model):
    """One run as the list shows it. Figures are null for a run that did not finish."""

    run_id: str
    status: RunStatus
    study: str | None = None
    note: str | None = Field(None, description="Why the run is not finished, in words.")
    failed_at: str | None = None
    strategy: str | None = None
    strategy_params: dict[str, Any] | None = None
    market: str | None = Field(None, description="synthetic, store or real.")
    seed: int | None = None
    stocks: int | None = Field(None, description="Index size of a synthetic market.")
    convention: str | None = None
    decide: str | None = None
    cost_rate: float | None = None
    first_day: str | None = None
    last_day: str | None = None
    days: int | None = None
    started: str | None = None
    finished: str | None = None
    seconds: float | None = None
    git_sha: str | None = None
    dirty: bool | None = None
    value: float | None = None
    growth: float | None = None
    index_growth: float | None = None
    tracking_error_realized: float | None = None
    losses_recognized: float | None = None
    gains_recognized: float | None = None
    tax_paid: float | None = None
    open_lots: int | None = None
    trades: int | None = None
    warnings: int | None = None
    fallbacks: int | None = None
    statuses: dict[str, int] | None = None


class RunList(Model):
    runs_folder: str
    runs: list[RunRow]
    studies: list[str]


class RunDetail(Model):
    """A run with everything its manifest says, or what is known of a failure."""

    run: RunRow
    manifest: dict[str, Any] | None = Field(
        None, description="The run's manifest.json, as written by the backtester."
    )
    error: str | None = Field(None, description="For a failed run: the error it stopped with.")
    files: dict[str, str] | None = Field(None, description="File name to SHA-256, when finished.")
    verified: str | None = Field(
        None, description="Null if every file matches its hash, else which one does not."
    )


class Series(Model):
    """Daily columns reduced to the pixels asked for.

    ``t`` is the day of each kept row. Rows are kept so that each bucket of
    days keeps its first and last row and each column's minimum and maximum.
    """

    run_id: str
    rows: int = Field(description="Rows in the range before reduction.")
    n: int = Field(description="Rows returned.")
    px: int
    first_day: str
    last_day: str
    t: list[EpochDay]
    columns: dict[str, list[float | None]]


class Summary(Model):
    run_id: str
    day: str
    first_day: str
    days: int
    value: float
    cash: float = Field(description="Negative when a withdrawal or tax was not covered.")
    stocks: float
    names: int
    lots: int
    flows_in: float
    growth: float = Field(description="Time-weighted pre-tax return since the first day.")
    index_growth: float
    relative: float = Field(description="Account growth over index growth, less one.")
    tracking_error_realized: float | None
    tracking_error_forecast: float | None = Field(description="At the latest decision.")
    realized_short: float = Field(description="Net recognized short-term result to date.")
    realized_long: float
    disallowed: float
    unrealized_short: float
    unrealized_long: float
    lots_short: int
    lots_long: int
    lots_at_loss: int
    dividends: float
    costs: float
    tax_paid: float
    tax_due: float
    tax_value_of_results: float = Field(
        description="Tax the net realized losses offset at the run's rates if usable at once."
    )
    tax_saved: float | None = Field(
        description="Tax on dividends alone less tax charged, under the run's convention, over "
        "the tax years counted (see tax_saved_through). Null before the first year end."
    )
    tax_saved_through: int | None = Field(
        description="The last tax year counted: every year on the run's last day, else the "
        "latest year that had ended."
    )
    carry_left: float | None = Field(
        description="Loss carried forward out of the last tax year counted."
    )
    convention: str
    unpriced_lots: int
    stale_lots: int = Field(description="Lots carried at an earlier close: no price today.")
    rebuilt: Literal["replayed", "cache"]
    rebuild_seconds: float


class LotTotals(Model):
    lots: int
    names: int
    at_loss: int
    unpriced: int
    stale: int
    value: float
    basis: float
    unrealized_short: float
    unrealized_long: float
    lots_short: int
    lots_long: int


class Lots(Model):
    run_id: str
    day: str
    n: int
    sectors: list[str] = Field(description="Sector names; ``sector`` indexes into this.")
    wash_window_days: int
    lot_id: list[int]
    sid: list[int]
    sector: list[int] = Field(description="-1 where the risk model gives no sector.")
    acquired: list[EpochDay]
    holding_start: list[EpochDay] = Field(description="Earlier than acquired after a wash sale.")
    age_days: list[int]
    long_term: list[bool]
    days_to_long_term: list[int]
    shares: list[float]
    basis: list[float] = Field(description="Adjusted basis of the open shares.")
    cost: list[float | None] = Field(description="Basis per share.")
    price: list[float | None] = Field(description="The mark: last usable close.")
    stale: list[bool] = Field(description="The mark is from an earlier day.")
    value: list[float | None]
    gain: list[float | None]
    gain_pct: list[float | None] = Field(description="Gain over basis, a fraction.")
    wash_adj: list[float] = Field(description="Disallowed loss carried in the basis.")
    is_replacement: list[bool]
    wash_if_sold: list[bool] = Field(
        description="The lot is at a loss after cost and selling it today would be a wash sale."
    )
    wash_clear: list[EpochDay] = Field(description="First day it would not be; -1 if free.")
    buy_blocked_until: list[EpochDay] = Field(
        description="Last day a purchase of the security is a wash sale; -1 if free."
    )
    totals: LotTotals


class BlockTotal(Model):
    lots: int
    loss: float


class HarvestTotals(Model):
    lots: int
    available: int
    blocked: int
    loss_available: float
    tax_value_available: float
    loss_blocked: float
    tax_value_blocked: float
    first_clear: str | None = Field(description="Earliest day a wash-blocked lot frees up.")
    by_block: dict[str, BlockTotal]


class Rates(Model):
    short_term: float
    long_term: float


class Harvest(Model):
    """Lots at a loss, largest tax value first.

    ``blocks`` is a bit set: 1 recent purchase of the same security, 2 recent
    purchase of a substantially identical one, 4 dust (under the smallest
    trade), 8 no price today, 16 not tradable today. Zero means available.
    """

    run_id: str
    day: str
    n: int
    sectors: list[str]
    rates: Rates
    cost_rate: float
    min_trade: float
    wash_window_days: int
    lot_id: list[int]
    sid: list[int]
    sector: list[int]
    acquired: list[EpochDay]
    long_term: list[bool]
    days_to_long_term: list[int]
    shares: list[float]
    basis: list[float]
    price: list[float | None]
    value: list[float]
    loss: list[float] = Field(description="Positive: basis less proceeds after cost.")
    loss_pct: list[float | None]
    tax_value: list[float] = Field(description="Loss at the lot's rate.")
    blocks: list[int]
    washing_shares: list[float] = Field(description="Replacement shares inside the window.")
    clear: list[EpochDay] = Field(description="First day free of the wash window; -1 if free.")
    totals: HarvestTotals


class Side(Model):
    tracking_error: float
    cash: float
    value: float
    names: int
    lots: int


class RebalanceTax(Model):
    total: float = Field(description="Predicted tax; negative when net losses are realized.")
    short_term: float
    long_term: float
    gains: float
    losses: float


class Objective(Model):
    """Per dollar of account value. ``hold`` is the same figure for not trading."""

    risk: float
    tax: float
    cost: float
    total: float
    hold: float


class Solver(Model):
    seconds: float
    solves: int
    retries: int
    iterations: int


class RebalanceSettings(Model):
    risk_aversion: float
    tax_weight: float
    cash_buffer: float
    turnover_cap: float | None
    active_bound: float | None
    max_names: int | None
    max_iterations: int
    cost_rate: float
    min_trade: float
    short_term: float
    long_term: float


class TradeRows(Model):
    """One row per security traded, largest trade first."""

    n: int
    sid: list[int]
    sector: list[int]
    price: list[float]
    bought: list[float] = Field(description="Shares.")
    sold: list[float] = Field(description="Shares.")
    value: list[float] = Field(description="Bought less sold, USD.")
    lots_sold: list[int]
    gain_short: list[float]
    gain_long: list[float]
    tax: list[float]
    cost: list[float]
    weight_before: list[float]
    weight_after: list[float]
    target: list[float]
    te_effect: list[float] = Field(
        description="This trade's share of the change in forecast tracking error. The shares "
        "of all trades sum to the change, but for what trading cost does to the weight of "
        "every name not traded: under a hundredth of a basis point."
    )


class LotSales(Model):
    n: int
    lot_id: list[int]
    sid: list[int]
    shares: list[float]
    whole: list[bool]
    long_term: list[bool]
    gain: list[float]
    tax: list[float]


class Rebalance(Model):
    run_id: str
    day: str
    status: Status
    reason: str = Field(description="Why the status is not ok; empty when it is.")
    relaxed: list[str] = Field(description="What the optimizer loosened, in order.")
    settings: RebalanceSettings
    before: Side
    after: Side
    tax: RebalanceTax
    cost: float
    sold: float
    bought: float
    turnover: float = Field(description="Value traded over account value.")
    objective: Objective
    solver: Solver
    sectors: list[str]
    trades: TradeRows
    lots: LotSales


class FactorRows(Model):
    name: list[str]
    exposure: list[float]
    target: list[float]
    active: list[float]
    volatility: list[float] = Field(description="Annualized, of the factor itself.")
    share: list[float] = Field(description="Share of tracking variance.")


class SectorRows(Model):
    name: list[str]
    weight: list[float]
    target: list[float]
    active: list[float]


class NameRows(Model):
    n: int
    sid: list[int]
    sector: list[int]
    weight: list[float]
    target: list[float]
    active: list[float]
    share: list[float] = Field(description="Share of tracking variance; can be negative.")
    specific_share: list[float]


class Drift(Model):
    run_id: str
    day: str
    risk_as_of: str
    tracking_error: float
    tracking_variance: float
    active_share: float
    cash_weight: float
    names_held: int
    names_in_index: int
    factor_share: float
    specific_share: float
    factors: FactorRows
    sectors: SectorRows
    names: NameRows
    sector_names: list[str]


class Realizations(Model):
    run_id: str
    rows: int = Field(description="Rows that match, before the limit.")
    n: int
    realization_id: list[int]
    sid: list[int]
    lot_id: list[int]
    kind: list[str]
    sold: list[EpochDay]
    acquired: list[EpochDay]
    shares: list[float]
    proceeds: list[float]
    basis: list[float]
    gain: list[float] = Field(description="Recognized: proceeds less basis plus disallowed.")
    long_term: list[bool]
    disallowed: list[float]
    final: list[bool]


class Trades(Model):
    run_id: str
    rows: int
    n: int
    trade_id: list[int]
    date: list[EpochDay]
    sid: list[int]
    lot_id: list[int | None]
    shares: list[float] = Field(description="Positive for a buy, negative for a sale.")
    price: list[float]
    cost: list[float]


class TaxYears(Model):
    run_id: str
    convention: str
    n: int
    year: list[int]
    short_term: list[float]
    long_term: list[float]
    disallowed: list[float]
    dividends: list[float]
    carry_in: list[float]
    tax: list[float] = Field(description="Negative: a saving.")
    carry_out: list[float]
    settled: list[EpochDay | None]
    from_account: list[bool]


class StudyRuns(Model):
    study: str
    collected: bool = Field(description="False until ``study collect`` has written its tables.")
    n: int
    columns: dict[str, list[Any]]
