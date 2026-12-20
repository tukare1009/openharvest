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
- A row dated ``t`` holds only what was public by the close of ``t``.
- Key and sort columns are never null.
- A corporate action takes effect on its ex-date before that day's trades.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import polars as pl


class ContractError(ValueError):
    """A table does not meet its contract."""


@dataclass(frozen=True)
class Column:
    """One column. ``min`` is a lower bound; ``positive`` makes it exclusive."""

    name: str
    dtype: pl.DataType
    doc: str
    nullable: bool = False
    allowed: tuple[str, ...] | None = None
    min: float | None = None
    positive: bool = False


@dataclass(frozen=True)
class Rule:
    """Something every row must satisfy. A null result counts as satisfied."""

    doc: str
    holds: pl.Expr


@dataclass(frozen=True)
class FrameRule:
    """Something the table as a whole must satisfy. ``broken`` returns bad rows."""

    doc: str
    broken: Callable[[pl.DataFrame], pl.DataFrame]


@dataclass(frozen=True)
class Table:
    name: str
    doc: str
    columns: tuple[Column, ...]
    key: tuple[str, ...]
    sort: tuple[str, ...] = ()
    rules: tuple[Rule, ...] = ()
    frame_rules: tuple[FrameRule, ...] = ()

    @property
    def order(self) -> tuple[str, ...]:
        return self.sort or self.key

    def schema(self) -> dict[str, pl.DataType]:
        return {c.name: c.dtype for c in self.columns}

    def empty(self) -> pl.DataFrame:
        return pl.DataFrame(schema=self.schema())

    def conform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Select, cast and sort ``df`` into contract form, then validate it.

        Only casts that lose nothing are allowed: a float that is not a whole
        number will not become an integer, and a timestamp with no time zone
        will not be assumed to be UTC.
        """
        missing = [c.name for c in self.columns if c.name not in df.columns]
        if missing:
            raise ContractError(f"{self.name}: missing columns {missing}")
        exprs: list[pl.Expr | pl.Series] = []
        for c in self.columns:
            src = df.schema[c.name]
            if src == c.dtype:
                exprs.append(pl.col(c.name))
                continue
            if isinstance(c.dtype, pl.Datetime) and not (
                isinstance(src, pl.Datetime) and src.time_zone is not None
            ):
                raise ContractError(f"{self.name}.{c.name}: needs a time zone, got {src}")
            try:
                cast = df.get_column(c.name).cast(c.dtype, strict=True)
            except pl.exceptions.PolarsError as err:
                raise ContractError(f"{self.name}.{c.name}: cannot cast {src}: {err}") from err
            if src.is_numeric() and not cast.cast(src).eq_missing(df.get_column(c.name)).all():
                raise ContractError(f"{self.name}.{c.name}: casting {src} would change values")
            exprs.append(cast.alias(c.name))
        return self.validate(df.select(exprs).sort(self.order))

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
            if c.dtype.is_float() and not s.is_finite().all():
                raise ContractError(f"{self.name}.{c.name}: non-finite values")
            if c.allowed is not None:
                seen = s.drop_nulls().unique()
                bad = seen.filter(~seen.is_in(c.allowed))
                if len(bad):
                    raise ContractError(f"{self.name}.{c.name}: values {bad.to_list()[:5]}")
            if c.min is not None:
                low = s.min()
                if low is not None and (low < c.min or (c.positive and low == c.min)):  # type: ignore[operator]
                    raise ContractError(f"{self.name}.{c.name}: value {low!r} below its bound")
        for rule in self.rules:
            if not df.select(rule.holds.fill_null(True).all()).item():
                raise ContractError(f"{self.name}: broken rule: {rule.doc}")
        self._check_order(df)
        for frame_rule in self.frame_rules:
            bad_rows = frame_rule.broken(df)
            if len(bad_rows):
                raise ContractError(
                    f"{self.name}: broken rule: {frame_rule.doc} ({bad_rows.head(3).rows()})"
                )
        return df

    def _check_order(self, df: pl.DataFrame) -> None:
        """Sorted and unique in one pass: each row's sort tuple exceeds the last."""
        order = self.order
        rising = pl.lit(False)
        tied = pl.lit(True)
        for name in order:
            prev = pl.col(name).shift(1)
            rising = rising | (tied & (pl.col(name) > prev))
            tied = tied & (pl.col(name) == prev)
        flags = df.select(rising.slice(1).all().alias("rising"), tied.slice(1).any().alias("tied"))
        if not flags["rising"].item():
            what = "duplicate key" if flags["tied"].item() else "not sorted by"
            raise ContractError(f"{self.name}: {what} {order}")
        if not set(self.key) >= set(order) and df.select(self.key).is_duplicated().any():
            raise ContractError(f"{self.name}: duplicate key {self.key}")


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
    "worthless",
)
# The same values as ``openharvest.lots.Kind``; a test keeps them in step.
REALIZATION_KINDS = (
    "sale",
    "merger_cash",
    "cash_in_lieu",
    "delisting",
    "worthless",
    "return_of_capital",
    "merger_boot",
)
RUN_STATUS = ("running", "done", "failed")
SOLVE_STATUS = ("ok", "relaxed", "fallback", "hold")

C = pl.col


def _ticker_overlaps(df: pl.DataFrame) -> pl.DataFrame:
    nxt = df.with_columns(C("start").shift(-1).over("ticker").alias("next_start"))
    return nxt.filter(
        C("next_start").is_not_null() & (C("end").is_null() | (C("end") >= C("next_start")))
    ).select("ticker", "start")


def _weights_off(df: pl.DataFrame) -> pl.DataFrame:
    total = df.group_by("index", "effective").agg(C("weight").sum().alias("total"))
    return total.filter((C("total") - 1).abs() > 1e-9)


def _cov_asymmetric(df: pl.DataFrame) -> pl.DataFrame:
    mirror = df.select(
        "model", "date", C("factor_j").alias("factor_i"), C("factor_i").alias("factor_j"), "value"
    )
    joined = df.join(mirror, on=["model", "date", "factor_i", "factor_j"], how="left", suffix="_m")
    scale = pl.max_horizontal(C("value").abs(), C("value_m").abs(), pl.lit(1e-300))
    return joined.filter(
        C("value_m").is_null() | ((C("value") - C("value_m")).abs() > 1e-12 * scale)
    ).select("model", "date", "factor_i", "factor_j")


SECURITY = Table(
    "security",
    "One row per security. A company with two share classes has two rows.",
    (
        Column("sid", SID, "Security id. Never reused.", min=0),
        Column("cik", I64, "SEC company id of the issuer.", min=0),
        Column("share_class", STR, "Share class label; null when there is one.", nullable=True),
        Column("name", STR, "Issuer name as last reported."),
        Column("security_type", STR, "Kind of security.", allowed=SECURITY_TYPES),
        Column("sic", I32, "SEC industry code.", nullable=True, min=0),
        Column("exchange", STR, "Last primary listing exchange.", nullable=True),
        Column("listed", DATE, "First trading day known.", nullable=True),
        Column("delisted", DATE, "Last trading day; null while listed.", nullable=True),
        Column(
            "delist_reason", STR, "Why it stopped trading.", nullable=True, allowed=DELIST_REASONS
        ),
    ),
    key=("sid",),
    rules=(
        Rule("delisted is not before listed", C("delisted") >= C("listed")),
        Rule(
            "delist_reason is given only with a delisting date",
            C("delist_reason").is_null() | C("delisted").is_not_null(),
        ),
    ),
)

TICKER_LINKS = ("snapshot", "confirmed", "provisional")

TICKER_HISTORY = Table(
    "ticker_history",
    "Which security a ticker meant on each date.",
    (
        Column("ticker", STR, "Ticker symbol, upper case."),
        Column("start", DATE, "First day the ticker meant this security."),
        Column("end", DATE, "Last day, inclusive; null while current.", nullable=True),
        Column("sid", SID, "Security id.", min=0),
        Column(
            "link",
            STR,
            "How the row is known. snapshot: the ticker was seen on the SEC's map on "
            "those days. confirmed: a price vendor's symbol history whose owner is "
            "checked; the label is the vendor's last symbol for the security and may "
            "not be the ticker used on the day. provisional: ticker evidence and "
            "dates fit, the owner's name not yet compared.",
            allowed=TICKER_LINKS,
        ),
    ),
    key=("ticker", "start"),
    rules=(
        Rule("end is not before start", C("end") >= C("start")),
        Rule("ticker is upper case", C("ticker") == C("ticker").str.to_uppercase()),
    ),
    frame_rules=(FrameRule("a ticker never means two securities on one day", _ticker_overlaps),),
)

PRICE_DAILY = Table(
    "price_daily",
    "Raw daily prices. One row per security, day and source.",
    (
        Column("sid", SID, "Security id.", min=0),
        Column("date", DATE, "Trading day."),
        Column(
            "source",
            STR,
            "Where the row came from. A source ending in `suspect_price` marks a close "
            "the data layer could not stand behind (a print far from its neighbours "
            "that no action explains): a reader must not form a return from it or "
            "trade at it.",
        ),
        Column("open", F64, "USD per share, unadjusted.", nullable=True, min=0, positive=True),
        Column("high", F64, "USD per share, unadjusted.", nullable=True, min=0, positive=True),
        Column("low", F64, "USD per share, unadjusted.", nullable=True, min=0, positive=True),
        Column("close", F64, "USD per share, unadjusted.", min=0, positive=True),
        Column("volume", F64, "Shares traded.", nullable=True, min=0),
    ),
    key=("sid", "date", "source"),
    rules=(
        Rule("high is not below low", C("high") >= C("low")),
        Rule("close is not above high", C("close") <= C("high")),
        Rule("close is not below low", C("close") >= C("low")),
    ),
)

CORPORATE_ACTION = Table(
    "corporate_action",
    "Splits, distributions, mergers, spin-offs, ticker changes and delistings.",
    (
        Column("action_id", I64, "Id of the action.", min=0),
        Column("sid", SID, "Security the action applies to.", min=0),
        Column("ex_date", DATE, "First day the price reflects the action."),
        Column("pay_date", DATE, "Day cash or shares arrive, when known.", nullable=True),
        Column("kind", STR, "Type of action.", allowed=ACTION_KINDS),
        Column(
            "ratio",
            F64,
            "Shares held after the action per share held before, for a split or stock "
            "dividend (2.0 for two-for-one, 1.05 for a 5% stock dividend); shares of "
            "`other_sid` received per share held, for a stock merger or spin-off.",
            nullable=True,
            min=0,
            positive=True,
        ),
        Column("cash", F64, "USD per old share, where it applies.", nullable=True, min=0),
        Column(
            "other_sid", SID, "Security received, for mergers and spin-offs.", nullable=True, min=0
        ),
        Column(
            "basis_fraction",
            F64,
            "Share of the old basis that moves to `other_sid` in a spin-off.",
            nullable=True,
            min=0,
        ),
        Column(
            "other_price",
            F64,
            "USD value of one share of `other_sid` on the ex-date, for a merger paid "
            "partly in cash or with cash in lieu; taken from prices when null.",
            nullable=True,
            min=0,
            positive=True,
        ),
        Column(
            "source",
            STR,
            "Where the row came from. A source ending in `suspect_distribution` marks "
            "a cash amount that is not known to be an ordinary dividend and must not be "
            "paid as one. Rows taken from filings name the form (`sec:8-K`); their "
            "evidence is in `action_provenance`. A `split` row whose source ends in "
            "`adjustment_factor` is the vendor's price-adjustment factor for a spin-off "
            "or distribution in kind: applying it as a split carries a holder's value "
            "through, but no share was issued and share counts are not restated for it.",
        ),
    ),
    key=("action_id",),
    sort=("sid", "ex_date", "action_id"),
    rules=(
        Rule("basis_fraction is at most one", C("basis_fraction") <= 1),
        Rule(
            "pay_date is not before ex_date minus 60 days",
            C("pay_date") >= C("ex_date") - pl.duration(days=60),
        ),
        Rule(
            "a split or stock dividend has a ratio",
            ~C("kind").is_in(["split", "stock_dividend"]) | C("ratio").is_not_null(),
        ),
        Rule(
            "a cash distribution, cash merger or delisting has a cash amount",
            ~C("kind").is_in(["cash_dividend", "return_of_capital", "merger_cash", "delisting"])
            | C("cash").is_not_null(),
        ),
        Rule(
            "a stock merger or spin-off names the security received and a ratio",
            ~C("kind").is_in(["merger_stock", "spin_off"])
            | (C("other_sid").is_not_null() & C("ratio").is_not_null()),
        ),
    ),
)

FUNDAMENTAL_PIT = Table(
    "fundamental_pit",
    "Reported facts, each dated by when it became public. A restatement is a "
    "later row, never an overwrite. The period is the fact's own: a quarterly "
    "report gives a three-month and a year-to-date value as two rows.",
    (
        Column("sid", SID, "Security id.", min=0),
        Column("concept", STR, "Reporting concept, e.g. Revenues."),
        Column("period_start", DATE, "First day of the period; equal to period_end for a balance."),
        Column("period_end", DATE, "Last day of the period the value describes."),
        Column("accepted", UTC, "When the SEC accepted the filing."),
        Column("accession", STR, "Filing the value came from."),
        Column(
            "available",
            DATE,
            "First trading day on which the value was public before the close: the "
            "acceptance day in New York, or the next trading day if accepted after 16:00.",
        ),
        Column("value", F64, "Reported value."),
        Column("unit", STR, "Unit as reported, e.g. USD, shares."),
        Column("form", STR, "Form type of the filing, e.g. 10-K, 10-Q."),
        Column(
            "accepted_estimated",
            BOOL,
            "True when the acceptance time was missing and the end of the filing "
            "day was used instead.",
        ),
    ),
    key=("sid", "concept", "period_start", "period_end", "accepted", "accession"),
    rules=(
        Rule("period_start is not after period_end", C("period_start") <= C("period_end")),
        Rule("a value is not public before its period ends", C("available") > C("period_end")),
        Rule(
            "available is not before the acceptance day",
            C("available") >= C("accepted").dt.convert_time_zone("America/New_York").dt.date(),
        ),
    ),
)

SHARE_FLAGS = ("accepted", "unit_corrected", "held", "rejected")
SHARE_ROLES = ("economic", "no_economic_interest", "ads_ordinary")

SHARE_COUNT = Table(
    "share_count",
    "Shares outstanding per security and share class, as filed, each with the "
    "flag the plausibility rules gave it. The flag of an earlier row can be "
    "settled by a later filing; `flag` is what was known when the row became "
    "public and `final_flag` what it became on `final_from`, so a reader as of "
    "any day gets the flag of that day. Company-level rows (`all`) and class "
    "rows are both kept; which stands on a day is decided by the reader. Read "
    "through `data.shares.counts_on`, `as_of` or `shares_outstanding`, never "
    "row by row.",
    (
        Column("sid", SID, "Security the count belongs to, or is valued with.", min=0),
        Column(
            "class_id",
            STR,
            "Share class: `all` for a company-level count, `plain` for plain common "
            "stock of an issuer with several classes, else the class label (`A`, `B`).",
        ),
        Column(
            "listed",
            BOOL,
            "True when the class is this security. False for a class with no "
            "security of its own, carried on the issuer's first listed security and "
            "valued at its price, one for one.",
        ),
        Column(
            "role",
            STR,
            "`economic` for shares with a claim on the company; "
            "`no_economic_interest` for a class that carries votes only (left out "
            "of company value); `ads_ordinary` for ordinary shares of a security "
            "quoted as depositary shares (not a market value at the quoted price).",
            allowed=SHARE_ROLES,
        ),
        Column("period_end", DATE, "Day the count describes."),
        Column("accepted", UTC, "When the SEC accepted the filing."),
        Column("accession", STR, "Filing the count came from."),
        Column("available", DATE, "First trading day the count was public before the close."),
        Column("value", F64, "Count as filed.", min=0, positive=True),
        Column(
            "shares",
            F64,
            "Count after any unit correction, on the share basis of `basis_date`.",
            min=0,
            positive=True,
        ),
        Column(
            "basis_date",
            DATE,
            "Splits with an ex-date after this day are not in `shares`; a reader "
            "restates for them.",
        ),
        Column("source", STR, "`companyfacts`, `fsds` or `cover`."),
        Column("flag", STR, "Decision when the row became public.", allowed=SHARE_FLAGS),
        Column(
            "factor",
            F64,
            "`shares` over `value`, for a unit correction.",
            nullable=True,
            min=0,
            positive=True,
        ),
        Column(
            "final_flag",
            STR,
            "Decision after a later filing settled the row; null if none has.",
            nullable=True,
            allowed=SHARE_FLAGS,
        ),
        Column("final_from", DATE, "First day `final_flag` applies.", nullable=True),
        Column("reason", STR, "The rule that decided `flag`."),
    ),
    key=("sid", "class_id", "available", "accepted", "accession"),
    rules=(
        Rule("a count is not public before its period ends", C("available") > C("period_end")),
        Rule("basis_date is not after available", C("basis_date") <= C("available")),
        Rule(
            "final_flag and final_from are set together",
            C("final_flag").is_null() == C("final_from").is_null(),
        ),
        Rule("a row is not settled before it is public", C("final_from") >= C("available")),
        Rule(
            "a unit correction, and only one, has a factor",
            (C("flag") == "unit_corrected") == C("factor").is_not_null(),
        ),
    ),
)

ACTION_PROVENANCE = Table(
    "action_provenance",
    "Evidence for corporate-action rows that do not come from the price vendor, "
    "and for vendor rows a filing was used to resolve.",
    (
        Column("action_id", I64, "Id of the `corporate_action` row.", min=0),
        Column("form", STR, "Form type of the filing relied on, e.g. 8-K.", nullable=True),
        Column("accession", STR, "Accession number of that filing.", nullable=True),
        Column("url", STR, "Where the evidence can be read.", nullable=True),
        Column("note", STR, "What the evidence says, in a sentence."),
        Column("verified", BOOL, "False while the row is still to verify against the filing."),
    ),
    key=("action_id",),
)

INDEX_MEMBERSHIP = Table(
    "index_membership",
    "Members and weights of a self-built index at each rebuild.",
    (
        Column("index", STR, "Index name."),
        Column("effective", DATE, "First day the membership applies."),
        Column("sid", SID, "Security id.", min=0),
        Column("weight", F64, "Fraction of the index.", min=0, positive=True),
        Column("shares", F64, "Shares outstanding used for the weight.", min=0, positive=True),
    ),
    key=("index", "effective", "sid"),
    frame_rules=(FrameRule("weights sum to one at each rebuild", _weights_off),),
)

EXPOSURE = Table(
    "exposure",
    "Factor exposures by security and date. This long form is for storage and "
    "exchange; computation uses arrays.",
    (
        Column("model", STR, "Risk model name."),
        Column("date", DATE, "Day whose close the exposure is known at."),
        Column("sid", SID, "Security id.", min=0),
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
        Column("horizon_days", I32, "Trading days in the return period.", min=0, positive=True),
        Column("value", F64, "Simple return over the period."),
    ),
    key=("model", "date", "factor"),
)

FACTOR_COV = Table(
    "factor_cov",
    "Factor covariance forecasts, both triangles stored.",
    (
        Column("model", STR, "Risk model name."),
        Column("date", DATE, "Day whose close the forecast was made at."),
        Column("factor_i", STR, "Factor name."),
        Column("factor_j", STR, "Factor name."),
        Column("value", F64, "Annualized covariance."),
    ),
    key=("model", "date", "factor_i", "factor_j"),
    rules=(
        Rule("a variance is not negative", (C("factor_i") != C("factor_j")) | (C("value") >= 0)),
    ),
    frame_rules=(FrameRule("both triangles are present and equal", _cov_asymmetric),),
)

SPECIFIC_RISK = Table(
    "specific_risk",
    "Specific (stock-only) variance forecasts.",
    (
        Column("model", STR, "Risk model name."),
        Column("date", DATE, "Day whose close the forecast was made at."),
        Column("sid", SID, "Security id.", min=0),
        Column("variance", F64, "Annualized variance.", min=0),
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
        Column(
            "warnings",
            I32,
            "Events that did not stop the run but that a reader should know of: for a "
            "backtest, every counted data gap and rule applied in place of a missing "
            "fact. The run's manifest has each counter.",
            min=0,
        ),
        Column(
            "fallbacks",
            I32,
            "Times a fallback path was taken: for a backtest, decisions whose trade "
            "list did not come from the intended method solving the intended problem "
            "(status other than `ok`).",
            min=0,
        ),
    ),
    key=("run_id",),
    rules=(
        Rule("finished is not before started", C("finished") >= C("started")),
        Rule(
            "a run is running exactly while it has no end time",
            (C("status") == "running") == C("finished").is_null(),
        ),
    ),
)

TRADE = Table(
    "trade",
    "Trades a run made. A buy has no lot; a sale names the lot it sold from.",
    (
        Column("run_id", STR, "Id of the run."),
        Column("trade_id", I64, "Id of the trade within the run, in booking order.", min=0),
        Column("date", DATE, "Trade date."),
        Column("sid", SID, "Security id.", min=0),
        Column("lot_id", I64, "Lot sold from; null for a buy.", nullable=True, min=0),
        Column("shares", F64, "Positive for a buy, negative for a sale."),
        Column("price", F64, "USD per share.", min=0, positive=True),
        Column("cost", F64, "Trading cost in USD.", min=0),
    ),
    key=("run_id", "trade_id"),
    rules=(
        Rule("shares are not zero", C("shares") != 0),
        Rule("a buy has no lot and a sale has one", (C("shares") > 0) == C("lot_id").is_null()),
    ),
)

LOT_SNAPSHOT = Table(
    "lot_snapshot",
    "Open tax lots of a run at the close of a day, for reporting. Amounts are "
    "rounded to floats; a run is resumed from its own exact checkpoint, not from here.",
    (
        Column("run_id", STR, "Id of the run."),
        Column("date", DATE, "Snapshot day."),
        Column("lot_id", I64, "Lot id.", min=0),
        Column("sid", SID, "Security id.", min=0),
        Column("origin", I64, "Id of the purchase the lot came from.", min=0),
        Column("shares", F64, "Open shares.", min=0, positive=True),
        Column("basis", F64, "Adjusted basis of the open shares, USD.", min=0),
        Column("acquired", DATE, "Purchase date."),
        Column("holding_start", DATE, "Date the holding period counts from."),
        Column("wash_adj", F64, "Wash-sale loss included in the basis, USD.", min=0),
        Column("is_replacement", BOOL, "The lot has already replaced shares sold at a loss."),
        Column(
            "wash_eligible",
            BOOL,
            "The shares were bought, so they can act as wash-sale replacement shares.",
        ),
    ),
    key=("run_id", "date", "lot_id"),
    rules=(
        Rule("acquired is not after the snapshot", C("acquired") <= C("date")),
        Rule("holding_start is not after acquired", C("holding_start") <= C("acquired")),
    ),
)

REALIZATION = Table(
    "realization",
    "Realized sales of a run, one row per lot and sale. A loss can still be "
    "disallowed for 30 days after the sale; `final` says whether that window "
    "had closed when the row was written.",
    (
        Column("run_id", STR, "Id of the run."),
        Column("realization_id", I64, "Id of the sale piece.", min=0),
        Column("sid", SID, "Security id.", min=0),
        Column("lot_id", I64, "Lot sold from.", min=0),
        Column("origin", I64, "Id of the purchase the lot came from.", min=0),
        Column("kind", STR, "What produced the row.", allowed=REALIZATION_KINDS),
        Column("sold", DATE, "Sale date."),
        Column(
            "shares",
            F64,
            "Shares sold. For `return_of_capital` and `merger_boot` the shares stay "
            "open and this is the number the cash was paid on.",
            min=0,
            positive=True,
        ),
        Column("proceeds", F64, "USD received, net of fees.", min=0),
        Column("basis", F64, "Adjusted basis of the shares sold, USD.", min=0),
        Column("acquired", DATE, "Purchase date."),
        Column("holding_start", DATE, "Date the holding period counts from."),
        Column(
            "long_term",
            BOOL,
            "Held more than one year. Use this flag as stored: a worthless security "
            "is judged at its year end, not on `sold`.",
        ),
        Column("wash_shares", F64, "Shares whose loss was disallowed.", min=0),
        Column("disallowed", F64, "Loss disallowed as a wash sale, USD.", min=0),
        Column("final", BOOL, "The wash-sale window had closed when this row was written."),
    ),
    key=("run_id", "realization_id"),
    rules=(
        Rule("acquired is not after sold", C("acquired") <= C("sold")),
        Rule("wash_shares is at most shares", C("wash_shares") <= C("shares")),
        Rule(
            "only a loss can be disallowed, and no more than the loss",
            C("disallowed") <= pl.max_horizontal(C("basis") - C("proceeds"), pl.lit(0.0)) + 1e-9,
        ),
    ),
)

DIVIDEND_INCOME = Table(
    "dividend_income",
    "Cash dividends a run received. Whether a dividend is qualified is not decided here.",
    (
        Column("run_id", STR, "Id of the run."),
        Column("income_id", I64, "Id of the payment within the run.", min=0),
        Column("sid", SID, "Security id.", min=0),
        Column("date", DATE, "Ex-dividend date."),
        Column("shares", F64, "Shares the dividend was paid on.", min=0, positive=True),
        Column("amount", F64, "USD received.", min=0),
    ),
    key=("run_id", "income_id"),
)

DAILY = Table(
    "daily",
    "One row per trading day of a backtest, at the close, after that day's trades.",
    (
        Column("run_id", STR, "Id of the run."),
        Column("date", DATE, "Trading day."),
        Column("value", F64, "Account value: stocks at the mark plus cash, USD."),
        Column("cash", F64, "Cash, USD. Negative when a withdrawal or tax was not covered."),
        Column("flow", F64, "Scheduled cash paid in (negative: withdrawn) that day, USD."),
        Column("tax_paid", F64, "Tax settled from the account that day, USD; negative: a saving."),
        Column(
            "tax_due",
            F64,
            "Tax on results realized so far and not yet settled, USD, at the run's "
            "rates and convention; negative for a saving.",
        ),
        Column("dividends", F64, "Cash dividends received that day, USD.", min=0),
        Column("cost", F64, "Trading cost paid that day, USD.", min=0),
        Column("traded", F64, "Value bought plus value sold that day, USD.", min=0),
        Column(
            "ret",
            F64,
            "Time-weighted return of the account over the day, before tax: flows and "
            "tax payments taken out, trading costs left in. Not the headline measure, "
            "which is after tax.",
        ),
        Column("index_ret", F64, "Total return of the index over the day."),
        Column(
            "index_level",
            F64,
            "Index total-return level, normalised to 1.0 on the run's first day.",
            min=0,
        ),
        Column("decision", BOOL, "The strategy was asked for trades that day."),
        Column(
            "status",
            STR,
            "Status of the trade list; null when no decision was taken.",
            nullable=True,
            allowed=SOLVE_STATUS,
        ),
        Column(
            "forecast_te",
            F64,
            "Annualized forecast tracking error of the holdings after the trades, "
            "computed by the engine.",
            nullable=True,
            min=0,
        ),
        Column(
            "predicted_te",
            F64,
            "The strategy's own forecast of the same.",
            nullable=True,
            min=0,
        ),
        Column(
            "predicted_tax",
            F64,
            "Tax the strategy predicted for its trades, USD.",
            nullable=True,
        ),
        Column(
            "booked_tax",
            F64,
            "Tax on what those trades realized in the ledger, at the same rates, USD.",
            nullable=True,
        ),
        Column("names", I32, "Securities held at the close.", min=0),
        Column("lots", I32, "Open tax lots when the decision was taken.", nullable=True, min=0),
    ),
    key=("run_id", "date"),
    rules=(
        Rule("a decision has a status", C("decision") == C("status").is_not_null()),
        Rule("an undecided day trades nothing", C("decision") | (C("traded") == 0)),
        Rule(
            "forecast_te, predicted_te and lots are set exactly on decision days",
            (C("decision") == C("forecast_te").is_not_null())
            & (C("decision") == C("predicted_te").is_not_null())
            & (C("decision") == C("lots").is_not_null()),
        ),
    ),
)

TAX_YEAR = Table(
    "tax_year",
    "One row per calendar year of a backtest: what was realized and the tax on it. "
    "Losses are negative; carryforwards are positive amounts of loss. A year's "
    "`carry_in` is the year before's `carry_out`.",
    (
        Column("run_id", STR, "Id of the run."),
        Column("year", I32, "Calendar year.", min=0),
        Column("short_term", F64, "Net recognized short-term result, USD."),
        Column("long_term", F64, "Net recognized long-term result, USD."),
        Column("disallowed", F64, "Losses disallowed as wash sales, USD.", min=0),
        Column("dividends", F64, "Cash dividends received, USD.", min=0),
        Column(
            "carry_in_short",
            F64,
            "Short-term loss carried in, USD. Zero under the `unlimited` convention, "
            "as is every carry column.",
            min=0,
        ),
        Column("carry_in_long", F64, "Long-term loss carried in, USD.", min=0),
        Column("tax", F64, "Tax for the year, USD; negative: a saving."),
        Column("carry_out_short", F64, "Short-term loss carried forward, USD.", min=0),
        Column("carry_out_long", F64, "Long-term loss carried forward, USD.", min=0),
        Column(
            "carry_left",
            F64,
            "Loss carried forward out of the run's last year, short- and long-term "
            "together, USD; zero in every other year. No headline figure gives it a value.",
            min=0,
        ),
        Column(
            "settled", DATE, "Day the tax was settled; null if the run ended first.", nullable=True
        ),
        Column(
            "from_account",
            BOOL,
            "The tax was paid from (or into) the account's cash. Meaningful only when "
            "`settled` is set; false otherwise.",
        ),
    ),
    key=("run_id", "year"),
    rules=(
        Rule(
            "only a settled year is paid from the account",
            C("settled").is_not_null() | ~C("from_account"),
        ),
    ),
)

TABLES: tuple[Table, ...] = (
    SECURITY,
    TICKER_HISTORY,
    PRICE_DAILY,
    CORPORATE_ACTION,
    FUNDAMENTAL_PIT,
    SHARE_COUNT,
    ACTION_PROVENANCE,
    INDEX_MEMBERSHIP,
    EXPOSURE,
    FACTOR_RETURN,
    FACTOR_COV,
    SPECIFIC_RISK,
    RUN,
    TRADE,
    LOT_SNAPSHOT,
    REALIZATION,
    DIVIDEND_INCOME,
)
# Written by a backtest; listed in the contract document after ``TABLES``.
BACKTEST_TABLES: tuple[Table, ...] = (DAILY, TAX_YEAR)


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
        "- A row dated `t` holds only what was public by the close of `t`.",
        "- A corporate action takes effect on its ex-date before that day's trades.",
        "- Rows are sorted by the key unless a sort order is given. Key and sort",
        "  columns are never null.",
        "- Numbers are finite. Bounds and the extra checks listed under a table are",
        "  enforced with the types.",
        "- Names (`model`, `factor`, `source`, `concept`) are strings here and",
        "  dictionary-encoded on disk. Hot paths use arrays, not these long tables.",
        "- The ledger identifies a security by the string form of its `sid`.",
        "",
    ]
    for t in TABLES + BACKTEST_TABLES:
        lines += [f"## {t.name}", "", t.doc, ""]
        lines.append(f"Key: {', '.join(f'`{k}`' for k in t.key)}.")
        if t.sort:
            lines.append(f"Sorted by: {', '.join(f'`{k}`' for k in t.sort)}.")
        lines += ["", "| Column | Type | Null | Meaning |", "|---|---|---|---|"]
        for c in t.columns:
            doc = c.doc
            if c.allowed:
                doc += " One of: " + ", ".join(f"`{a}`" for a in c.allowed) + "."
            if c.min is not None:
                doc += f" {'Above' if c.positive else 'At least'} {c.min:g}."
            null = "yes" if c.nullable else "no"
            lines.append(f"| `{c.name}` | {_type_name(c.dtype)} | {null} | {doc} |")
        lines.append("")
        checks = [r.doc for r in t.rules] + [r.doc for r in t.frame_rules]
        if checks:
            lines += ["Also checked:", ""] + [f"- {doc}." for doc in checks]
            lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8", newline="\n")  # type: ignore[union-attr]
    sys.stdout.write(to_markdown())
