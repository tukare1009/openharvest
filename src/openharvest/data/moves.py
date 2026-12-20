"""Daily price moves the recorded actions do not explain, sorted by cause.

A close is compared with the close before it after allowing for that day's
actions: ``expected = previous close / split ratio - cash``. A cash amount
on the day of a split is per share after the split, as everywhere in the
store (``curated.confirm_by_price`` reads it the same way). A move
outside ``BAND`` is listed and given the first cause below that fits. The
causes are rules, not judgements, so the list can be recomputed and counted;
a case read against filings is settled in ``data/curated`` instead and then
no longer appears here (or appears as ``flagged``).

- ``flagged``: the close, or the one before it, carries the ``suspect_price``
  source. A reader forms no return from or to such a close.
- ``flagged distribution``: the day has a cash amount still flagged
  ``suspect_distribution``. A reader does not pay it and forms no return.
- ``exit day``: the security has an exit action dated within five trading
  days: the last prints before a merger closes or shares are cancelled.
- ``after a gap``: more than ``GAP_DAYS`` calendar days since the previous
  close (a halt, or days the vendor does not have).
- ``low priced``: the previous close or the close is under ``LOW_PRICE``.
  A cent is several percent of the price; these are real quotes.
- ``no volume``: the day traded nothing. Not known to be real; not flagged
  because it did not reverse (the reversal rule is ``curated.bad_prints``).
- ``traded``: none of the above: a large move on a day with volume and no
  recorded action. It is **not** taken as real on that ground. ``name_events``
  then looks for the issuer's own current report filed around the day: with
  one the cause becomes ``traded, filing`` and the filing is named; without
  one it becomes ``traded, no event found``, the place to look for a missing
  split, a missing distribution or a wrong join. A case read and found wrong
  is flagged ``suspect_price`` in ``data/curated`` and moves to ``flagged``.
"""

from __future__ import annotations

import polars as pl

from .curated import SUSPECT_PRICE, TERMINAL_KINDS

BAND = (0.6, 1.7)
GAP_DAYS = 10
LOW_PRICE = 1.0
CAUSES = (
    "flagged",
    "flagged distribution",
    "exit day",
    "after a gap",
    "low priced",
    "no volume",
    "traded",
    "traded, filing",
    "traded, no event found",
)


def unexplained(
    prices: pl.DataFrame | pl.LazyFrame, actions: pl.DataFrame, band: tuple[float, float] = BAND
) -> pl.DataFrame:
    """``sid``, ``date``, ``previous``, ``close``, ``move``, ``volume``,
    ``cause`` for every move outside ``band``. ``prices``: ``price_daily``
    (any number of securities); ``actions``: ``corporate_action``."""
    split = (
        actions.filter(pl.col("kind").is_in(["split", "stock_dividend"]))
        .group_by("sid", pl.col("ex_date").alias("date"))
        .agg(pl.col("ratio").product().alias("ratio"))
    )
    cash = (
        actions.filter(pl.col("kind").is_in(["cash_dividend", "return_of_capital"]))
        .group_by("sid", pl.col("ex_date").alias("date"))
        .agg(
            pl.col("cash").sum().alias("cash"),
            pl.col("source").str.ends_with("suspect_distribution").any().alias("unsure"),
        )
    )
    exits = actions.filter(pl.col("kind").is_in(TERMINAL_KINDS)).select(
        "sid", pl.col("ex_date").alias("exit")
    )
    frame = (
        prices.lazy()
        .select("sid", "date", "close", "volume", "source")
        .sort("sid", "date")
        .with_columns(
            pl.col("close").shift(1).over("sid").alias("previous"),
            pl.col("date").shift(1).over("sid").alias("previous_date"),
            pl.col("source").shift(1).over("sid").alias("previous_source"),
        )
        .join(split.lazy(), on=["sid", "date"], how="left")
        .join(cash.lazy(), on=["sid", "date"], how="left")
        .with_columns(
            (
                pl.col("close")
                / (
                    pl.col("previous") / pl.col("ratio").fill_null(1.0)
                    - pl.col("cash").fill_null(0.0)
                ).clip(lower_bound=1e-9)
            ).alias("move")
        )
        .filter(pl.col("previous").is_not_null() & ~pl.col("move").is_between(band[0], band[1]))
        .join(exits.lazy(), on="sid", how="left")
        .collect()
    )
    flagged = (pl.col("source") == SUSPECT_PRICE) | (pl.col("previous_source") == SUSPECT_PRICE)
    near_exit = pl.col("exit").is_not_null() & (
        (pl.col("exit") - pl.col("date")).dt.total_days().is_between(0, 7)
    )
    gap = (pl.col("date") - pl.col("previous_date")).dt.total_days() > GAP_DAYS
    low = (pl.col("previous") < LOW_PRICE) | (pl.col("close") < LOW_PRICE)
    cause = (
        pl.when(flagged)
        .then(pl.lit("flagged"))
        .when(pl.col("unsure").fill_null(False))
        .then(pl.lit("flagged distribution"))
        .when(near_exit)
        .then(pl.lit("exit day"))
        .when(gap)
        .then(pl.lit("after a gap"))
        .when(low)
        .then(pl.lit("low priced"))
        .when(pl.col("volume").fill_null(0) == 0)
        .then(pl.lit("no volume"))
        .otherwise(pl.lit("traded"))
    )
    return (
        frame.with_columns(cause.alias("cause"))
        .select("sid", "date", "previous", "close", "move", "volume", "cause")
        .unique(subset=["sid", "date"], keep="first")
        .sort("sid", "date")
    )


EVENT_DAYS = (-1, 4)  # a current report is due within four business days
NAMED, UNNAMED = "traded, filing", "traded, no event found"


def name_events(moves: pl.DataFrame, filings: pl.DataFrame) -> pl.DataFrame:
    """Add ``event`` to the ``traded`` moves: the issuer's own 8-K filed from
    the day before the move to four calendar days after it (form, items and
    accession), and split the cause into ``NAMED`` and ``UNNAMED``.
    ``filings``: ``cik``, ``form``, ``filed``, ``items``, ``accession``. A
    filing names an event; it does not prove the size of the move."""
    reports = filings.filter(pl.col("form").str.starts_with("8-K")).select(
        "cik", "filed", "items", "accession"
    )
    traded = moves.filter(pl.col("cause") == "traded").with_columns(
        (pl.col("sid") // 100).cast(pl.Int64).alias("cik")
    )
    near = (
        traded.join(reports, on="cik", how="left")
        .filter((pl.col("filed") - pl.col("date")).dt.total_days().is_between(*EVENT_DAYS))
        .sort("sid", "date", "filed")
        .group_by("sid", "date", maintain_order=True)
        .agg(
            pl.format("8-K {} items {} ({})", pl.col("filed"), pl.col("items"), pl.col("accession"))
            .first()
            .alias("event")
        )
    )
    out = moves.join(near, on=["sid", "date"], how="left")
    return out.with_columns(
        pl.when(pl.col("cause") != "traded")
        .then(pl.col("cause"))
        .when(pl.col("event").is_not_null())
        .then(pl.lit(NAMED))
        .otherwise(pl.lit(UNNAMED))
        .alias("cause")
    )


def by_cause(moves: pl.DataFrame) -> dict[str, int]:
    counts = dict(moves.group_by("cause").len().iter_rows())
    return {cause: int(counts.get(cause, 0)) for cause in CAUSES}
