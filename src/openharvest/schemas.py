"""Data contracts: every table that crosses a module boundary.

A table is validated when it is written and when another module reads it.
``docs/contracts.md`` is generated from this file:

    uv run python -m openharvest.schemas > docs/contracts.md

Conventions used by every table:

- ``sid`` is the security id assigned by the security master. Tickers and
  names are attributes with date ranges, never keys.
- Dates are calendar dates in New York. Timestamps are UTC.
- Prices are raw (unadjusted) US dollars per share. Adjusted series are
  derived from prices and corporate actions, never stored as truth.
- Returns are simple returns. Weights are fractions that sum to one.
- Variances are annualized with 252 trading days.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl


class ContractError(ValueError):
    """A table does not meet its contract."""


@dataclass(frozen=True)
class Column:
    name: str
    dtype: pl.DataType
    doc: str
    nullable: bool = False
    allowed: tuple[str, ...] | None = None


@dataclass(frozen=True)
class Table:
    name: str
    doc: str
    columns: tuple[Column, ...]
    key: tuple[str, ...]
    sort: tuple[str, ...] = ()

    @property
    def order(self) -> tuple[str, ...]:
        return self.sort or self.key

    def schema(self) -> dict[str, pl.DataType]:
        return {c.name: c.dtype for c in self.columns}

    def empty(self) -> pl.DataFrame:
        return pl.DataFrame(schema=self.schema())

    def conform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Select, cast and sort ``df`` into contract form, then validate it."""
        missing = [c.name for c in self.columns if c.name not in df.columns]
        if missing:
            raise ContractError(f"{self.name}: missing columns {missing}")
        out = df.select([pl.col(c.name).cast(c.dtype, strict=True) for c in self.columns])
        return self.validate(out.sort(self.order, nulls_last=True))

    def validate(self, df: pl.DataFrame) -> pl.DataFrame:
        """Return ``df`` unchanged if it meets the contract, else raise."""
        want = self.schema()
        got = dict(df.schema)
        if list(got) != list(want):
            raise ContractError(f"{self.name}: columns {list(got)}, expected {list(want)}")
        wrong = {n: (got[n], t) for n, t in want.items() if got[n] != t}
        if wrong:
            raise ContractError(f"{self.name}: wrong types {wrong}")
        if df.is_empty():
            return df
        for c in self.columns:
            s = df.get_column(c.name)
            if not c.nullable and s.null_count():
                raise ContractError(f"{self.name}.{c.name}: {s.null_count()} nulls")
            if c.dtype.is_float() and not s.drop_nulls().is_finite().all():
                raise ContractError(f"{self.name}.{c.name}: non-finite values")
            if c.allowed is not None:
                bad = s.drop_nulls().unique().filter(~s.drop_nulls().unique().is_in(c.allowed))
                if len(bad):
                    raise ContractError(f"{self.name}.{c.name}: values {bad.to_list()[:5]}")
        keys = df.select(self.key)
        if keys.is_duplicated().any():
            raise ContractError(f"{self.name}: duplicate key {self.key}")
        order = list(self.order)
        if not df.select(order).equals(df.select(order).sort(order, nulls_last=True)):
            raise ContractError(f"{self.name}: not sorted by {self.order}")
        return df


SID = pl.Int32()
DATE = pl.Date()
F64 = pl.Float64()
STR = pl.String()
I64 = pl.Int64()
I32 = pl.Int32()
BOOL = pl.Boolean()
UTC = pl.Datetime("us", "UTC")

SECURITY_TYPES = ("common", "adr", "etf", "preferred", "unit", "warrant", "other")
DELIST_REASONS = ("acquired", "bankrupt", "liquidated", "voluntary", "other")
ACTION_KINDS = (
    "split",
    "cash_dividend",
    "stock_dividend",
    "return_of_capital",
    "merger_cash",
    "merger_stock",
    "spin_off",
    "ticker_change",
    "delisting",
)
RUN_STATUS = ("running", "done", "failed")

SECURITY = Table(
    "security",
    "One row per security. A company with two share classes has two rows.",
    (
        Column("sid", SID, "Security id. Never reused."),
        Column("cik", I64, "SEC company id of the issuer."),
        Column("share_class", STR, "Share class label; null when there is one.", nullable=True),
        Column("name", STR, "Issuer name as last reported."),
        Column("security_type", STR, "Kind of security.", allowed=SECURITY_TYPES),
        Column("sic", I32, "SEC industry code.", nullable=True),
        Column("exchange", STR, "Last primary listing exchange.", nullable=True),
        Column("listed", DATE, "First trading day known.", nullable=True),
        Column("delisted", DATE, "Last trading day; null while listed.", nullable=True),
        Column(
            "delist_reason", STR, "Why it stopped trading.", nullable=True, allowed=DELIST_REASONS
        ),
    ),
    key=("sid",),
)

TICKER_HISTORY = Table(
    "ticker_history",
    "Which security a ticker meant on each date. Ranges for one ticker never overlap.",
    (
        Column("ticker", STR, "Ticker symbol, upper case."),
        Column("start", DATE, "First day the ticker meant this security."),
        Column("end", DATE, "Last day, inclusive; null while current.", nullable=True),
        Column("sid", SID, "Security id."),
    ),
    key=("ticker", "start"),
)

PRICE_DAILY = Table(
    "price_daily",
    "Raw daily prices. One row per security, day and source.",
    (
        Column("sid", SID, "Security id."),
        Column("date", DATE, "Trading day."),
        Column("source", STR, "Where the row came from."),
        Column("open", F64, "USD per share, unadjusted.", nullable=True),
        Column("high", F64, "USD per share, unadjusted.", nullable=True),
        Column("low", F64, "USD per share, unadjusted.", nullable=True),
        Column("close", F64, "USD per share, unadjusted."),
        Column("volume", F64, "Shares traded.", nullable=True),
    ),
    key=("sid", "date", "source"),
)

CORPORATE_ACTION = Table(
    "corporate_action",
    "Splits, distributions, mergers, spin-offs, ticker changes and delistings.",
    (
        Column("action_id", I64, "Id of the action."),
        Column("sid", SID, "Security the action applies to."),
        Column("ex_date", DATE, "First day the price reflects the action."),
        Column("kind", STR, "Type of action.", allowed=ACTION_KINDS),
        Column("ratio", F64, "New shares per old share, where it applies.", nullable=True),
        Column("cash", F64, "USD per old share, where it applies.", nullable=True),
        Column("other_sid", SID, "Security received, for mergers and spin-offs.", nullable=True),
        Column("source", STR, "Where the row came from."),
    ),
    key=("action_id",),
    sort=("sid", "ex_date", "action_id"),
)

FUNDAMENTAL_PIT = Table(
    "fundamental_pit",
    "Reported facts, each dated by when it became public. A restatement is a "
    "later row, never an overwrite.",
    (
        Column("sid", SID, "Security id."),
        Column("concept", STR, "Reporting concept, e.g. Revenues."),
        Column("period_end", DATE, "End of the fiscal period the value describes."),
        Column("fiscal_period", STR, "FY, Q1, Q2, Q3 or Q4."),
        Column("available", DATE, "First day the value was public."),
        Column("value", F64, "Reported value."),
        Column("unit", STR, "Unit as reported, e.g. USD, shares."),
        Column("accession", STR, "Filing the value came from."),
    ),
    key=("sid", "concept", "period_end", "fiscal_period", "available"),
)

INDEX_MEMBERSHIP = Table(
    "index_membership",
    "Members and weights of a self-built index at each rebuild.",
    (
        Column("index", STR, "Index name."),
        Column("effective", DATE, "First day the membership applies."),
        Column("sid", SID, "Security id."),
        Column("weight", F64, "Fraction of the index; sums to one per rebuild."),
        Column("shares", F64, "Shares outstanding used for the weight."),
    ),
    key=("index", "effective", "sid"),
)

EXPOSURE = Table(
    "exposure",
    "Factor exposures by security and date.",
    (
        Column("model", STR, "Risk model name."),
        Column("date", DATE, "Date the exposure is known and applies."),
        Column("sid", SID, "Security id."),
        Column("factor", STR, "Factor name."),
        Column("value", F64, "Exposure; style factors are standardized."),
    ),
    key=("model", "date", "sid", "factor"),
)

FACTOR_RETURN = Table(
    "factor_return",
    "Estimated factor returns.",
    (
        Column("model", STR, "Risk model name."),
        Column("date", DATE, "Last day of the return period."),
        Column("factor", STR, "Factor name."),
        Column("value", F64, "Simple return over the period."),
    ),
    key=("model", "date", "factor"),
)

FACTOR_COV = Table(
    "factor_cov",
    "Factor covariance forecasts, both triangles stored.",
    (
        Column("model", STR, "Risk model name."),
        Column("date", DATE, "Date the forecast was made."),
        Column("factor_i", STR, "Factor name."),
        Column("factor_j", STR, "Factor name."),
        Column("value", F64, "Annualized covariance."),
    ),
    key=("model", "date", "factor_i", "factor_j"),
)

SPECIFIC_RISK = Table(
    "specific_risk",
    "Specific (stock-only) variance forecasts.",
    (
        Column("model", STR, "Risk model name."),
        Column("date", DATE, "Date the forecast was made."),
        Column("sid", SID, "Security id."),
        Column("variance", F64, "Annualized variance."),
    ),
    key=("model", "date", "sid"),
)

RUN = Table(
    "run",
    "One row per pipeline or backtest run: the manifest.",
    (
        Column("run_id", STR, "Id of the run."),
        Column("kind", STR, "What ran, e.g. backtest."),
        Column("started", UTC, "Start time."),
        Column("finished", UTC, "End time; null while running.", nullable=True),
        Column("status", STR, "State of the run.", allowed=RUN_STATUS),
        Column("git_sha", STR, "Code version."),
        Column("params", STR, "Parameters as JSON."),
        Column("inputs_hash", STR, "Hash of every input file."),
        Column("warnings", I32, "Warnings logged."),
        Column("fallbacks", I32, "Times a fallback path was taken."),
    ),
    key=("run_id",),
)

TRADE = Table(
    "trade",
    "Trades a run made. A buy has no lot; a sale names the lot it sold from.",
    (
        Column("run_id", STR, "Id of the run."),
        Column("date", DATE, "Trade date."),
        Column("sid", SID, "Security id."),
        Column("lot_id", I64, "Lot sold from; null for a buy.", nullable=True),
        Column("shares", F64, "Positive for a buy, negative for a sale."),
        Column("price", F64, "USD per share."),
        Column("cost", F64, "Trading cost in USD."),
    ),
    key=("run_id", "date", "sid", "lot_id"),
)

LOT_SNAPSHOT = Table(
    "lot_snapshot",
    "Open tax lots of a run at the close of a day.",
    (
        Column("run_id", STR, "Id of the run."),
        Column("date", DATE, "Snapshot day."),
        Column("lot_id", I64, "Lot id."),
        Column("sid", SID, "Security id."),
        Column("shares", F64, "Open shares."),
        Column("basis", F64, "Adjusted basis of the open shares, USD."),
        Column("acquired", DATE, "Purchase date."),
        Column("holding_start", DATE, "Date the holding period counts from."),
        Column("wash_adj", F64, "Wash-sale loss included in the basis, USD."),
    ),
    key=("run_id", "date", "lot_id"),
)

REALIZATION = Table(
    "realization",
    "Realized sales of a run, one row per lot and sale.",
    (
        Column("run_id", STR, "Id of the run."),
        Column("realization_id", I64, "Id of the sale piece."),
        Column("sid", SID, "Security id."),
        Column("lot_id", I64, "Lot sold from."),
        Column("sold", DATE, "Sale date."),
        Column("shares", F64, "Shares sold."),
        Column("proceeds", F64, "USD received, net of fees."),
        Column("basis", F64, "Adjusted basis of the shares sold, USD."),
        Column("acquired", DATE, "Purchase date."),
        Column("holding_start", DATE, "Date the holding period counts from."),
        Column("long_term", BOOL, "Held more than one year."),
        Column("disallowed", F64, "Loss disallowed as a wash sale, USD."),
    ),
    key=("run_id", "realization_id"),
)

TABLES: tuple[Table, ...] = (
    SECURITY,
    TICKER_HISTORY,
    PRICE_DAILY,
    CORPORATE_ACTION,
    FUNDAMENTAL_PIT,
    INDEX_MEMBERSHIP,
    EXPOSURE,
    FACTOR_RETURN,
    FACTOR_COV,
    SPECIFIC_RISK,
    RUN,
    TRADE,
    LOT_SNAPSHOT,
    REALIZATION,
)


def check_ticker_ranges(df: pl.DataFrame) -> pl.DataFrame:
    """Validate ``ticker_history`` and that no ticker means two securities at once."""
    TICKER_HISTORY.validate(df)
    nxt = df.with_columns(pl.col("start").shift(-1).over("ticker").alias("_next"))
    bad = nxt.filter(
        pl.col("_next").is_not_null()
        & (pl.col("end").is_null() | (pl.col("end") >= pl.col("_next")))
    )
    if len(bad):
        raise ContractError(f"ticker_history: overlapping ranges for {bad['ticker'].to_list()[:5]}")
    return df


def _type_name(dtype: pl.DataType) -> str:
    names = {SID: "int32", I64: "int64", F64: "float64", STR: "string", DATE: "date", BOOL: "bool"}
    return names.get(dtype, "timestamp (UTC)")


def to_markdown() -> str:
    lines = [
        "# Data contracts",
        "",
        "Generated from `src/openharvest/schemas.py`. Do not edit by hand; run",
        "`uv run python -m openharvest.schemas > docs/contracts.md`.",
        "",
        "Every table that crosses a module boundary is listed here and checked in",
        "code when it is written and when it is read.",
        "",
        "## Conventions",
        "",
        "- `sid` is the security id assigned by the security master. Tickers and",
        "  names are attributes with date ranges, never keys.",
        "- Dates are calendar dates in New York. Timestamps are UTC.",
        "- Prices are raw (unadjusted) US dollars per share. Adjusted series are",
        "  derived from prices and corporate actions, never stored as truth.",
        "- Returns are simple returns. Weights are fractions that sum to one.",
        "- Variances are annualized with 252 trading days.",
        "- Rows are sorted by the key unless a sort order is given.",
        "- The ledger identifies a security by the string form of its `sid`.",
        "",
    ]
    for t in TABLES:
        lines += [f"## {t.name}", "", t.doc, ""]
        lines.append(f"Key: {', '.join(f'`{k}`' for k in t.key)}.")
        if t.sort:
            lines.append(f"Sorted by: {', '.join(f'`{k}`' for k in t.sort)}.")
        lines += ["", "| Column | Type | Null | Meaning |", "|---|---|---|---|"]
        for c in t.columns:
            doc = c.doc
            if c.allowed:
                doc += " One of: " + ", ".join(f"`{a}`" for a in c.allowed) + "."
            null = "yes" if c.nullable else "no"
            lines.append(f"| `{c.name}` | {_type_name(c.dtype)} | {null} | {doc} |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8", newline="\n")  # type: ignore[union-attr]
    sys.stdout.write(to_markdown())
