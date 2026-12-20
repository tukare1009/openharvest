"""Share counts per security, point in time, each with a plausibility flag.

    uv run python -m openharvest.data.build shares

``fundamental_pit`` holds ``SharesOutstanding`` per *company*, attached to the
company's first security. That is wrong for an issuer with more than one
class of stock: the sibling securities have no count, the count may be the
total of all classes or one class against another's price, and issuers that
report shares only per class have no count at all (the company-facts archive
drops every fact that carries a dimension). This module builds
``share_count``: one series per security and share class.

Sources, in the order they are used:

- ``fsds``: the SEC's quarterly Financial Statement Data Sets, which keep the
  class-of-stock member (``sec.fetch_fsds_shares``). These are balance-sheet
  counts, dated at the period end.
  A row with no dimension is the issuer's one figure and is used as a
  company-level count.
- ``cover``: the cover page of a filing's financial report, read filing by
  filing (``fetch_cover``) for the large issuers that still have no count:
  those that state shares per class only on the cover. Dated as the cover
  dates it.
- ``companyfacts``: the company-level rows of ``fundamental_pit``. Used for
  an issuer with one class.

Company-level rows are always kept (``class_id = "all"``) beside the class
rows. Which of the two stands is decided by ``as_of`` again on every day,
from what was public that day: see its docstring. A count describing a day
more than ``MAX_AGE_DAYS`` ago is not in force: issuers change how they tag,
and a series that stopped is not carried forward for years.

Rules, each counted in the build statistics:

1. **Class to security** (``map_classes``). A class member is matched to a
   security by its label: the letter in ``CommonClassA`` against the
   security's share class, its ticker suffix (``BF-B``) or the class named in
   its exchange listing. A member and a security left over one to one are
   matched ``by elimination``. Anything else is not guessed: a class with no
   security is carried as an unlisted class of the issuer's first listed
   security (``listed = false``; it is valued at that security's price, one
   for one, which is an assumption and is why it is flagged), and a security
   with no class gets no count and is listed in ``ambiguous``. An issuer
   with one security and several classes none of which carries its label
   (Class A and Class B, ticker with no suffix) has every class carried on
   that security as ``listed = false``: its own count is unknown, the
   company total is known, and ``counts_on`` says which was used (``basis``).
2. **One count per filing.** A filing restates earlier balance sheets beside
   the new one. Only the latest period end in a filing is a candidate, and a
   count for a period older than one already filed is not (``comparatives``).
3. **Split basis** (``judge``). A split on or before the period end is in the
   count; one after the filing is not. One in between may be either (a
   balance-sheet count filed after a split is restated for it, a cover-page
   count usually is not): the reading closer to the last accepted count is
   taken, and with no earlier count, restated. ``basis_date`` records it.
4. **Plausibility** (``judge``), in the order counts became available, using
   nothing filed later. Rejected on the day: a count under ``MIN_SHARES``
   that no second figure in its filing repeats, and a count that at the
   day's close would be worth more than ``MAX_WORTH`` (the one check a first
   count can fail; it needs a price). Within ``JUMP`` of the count in force:
   ``accepted``. A first count is taken, and if the second filing disagrees
   before anything confirmed it, the second replaces it (the first is
   ``rejected`` from then on: 100 shares before a carve-out lists, a first
   filing in thousands). A step is ``accepted`` on the day when the filing
   itself gives a second, different figure near it or the public float over
   the price supports it; otherwise it is ``held``: the count in force stays
   until the next filing agrees with the held count (``accepted`` from that
   day) or does not (``rejected``). A step of 1,000 or 1,000,000 is
   ``unit_corrected`` only when the count in force is confirmed, four of
   the last six filings were on its scale as filed, and the filing's other
   statement shows the corrected figure. Against such a series a unit step
   with no price behind it is otherwise never taken, however often it is
   repeated, until the series as filed has moved: a filing in the wrong
   unit is wrong throughout.

Because a later filing can settle an earlier one, each row carries the flag
it had when it became available (``flag``), the flag a later filing gave it
(``final_flag``) and the day that took effect (``final_from``).
``flag_on(day)`` gives the flag as of any day and ``as_of`` the counts in
force; neither is changed by anything filed after that day. A test checks it.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date, time, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from ..schemas import SHARE_COUNT
from .fundamentals import available_dates, periods_frame
from .master import SID_SLOTS, CompanyLinks, class_label
from .paths import Layout
from .store import write_json, write_parquet

JUMP = 1.5  # a count this far from the last accepted one is not taken at once
UNIT_STEPS = (1e3, 1e-3, 1e6, 1e-6)  # filed in thousands or millions, or the reverse
USABLE = ("accepted", "unit_corrected")

# Axes whose member names a class of stock in the data sets' ``segments``.
CLASS_AXES = ("ClassOfStock", "EquityComponents")
NOT_COMMON = re.compile(
    r"Preferred|Treasury|Warrant|PaidIn|Retained|Accumulated|Noncontrolling|Parent$|"
    r"Restricted|Issuable|Redeemable|Unit|Total|Subscri|Option|Escrow|Exchangeable|Deferred"
)
COMMON_LIKE = re.compile(r"Common|Class|Capital|Voting|Ordinary|Shares")
LETTER = re.compile(r"Class([A-Z]\d?)(?![a-z])")
TICKER_CLASS = re.compile(r"^[A-Z]+-([A-Z])$")


def member_label(member: str) -> str | None:
    """The class a member of the class-of-stock axis names.

    ``CommonClassA`` and ``ClassACommonStock`` -> ``A``; ``CapitalClassC`` ->
    ``C``; ``NonvotingCommonStock`` -> ``NV``; ``CommonStock`` -> ``""`` (the
    issuer's plain common stock); None for a member that is not common stock
    (preferred, treasury, warrants, an equity component).
    """
    if NOT_COMMON.search(member) or not COMMON_LIKE.search(member):
        return None
    found = LETTER.search(member)
    if found:
        return found.group(1)
    if re.search(r"Non-?[Vv]oting", member):
        return "NV"
    return ""


def security_label(share_class: str | None, ticker: str | None, listing: str | None) -> str | None:
    """The class a security is, from what the master knows: its share class,
    else the class its exchange listing names, else its ticker's suffix
    (``BF-B`` -> ``B``). ``""`` for a ticker with no suffix and no class named
    (plain common); None when there is no ticker to go by."""
    if share_class and share_class != "old":
        return share_class
    named = class_label(listing)
    if named:
        return named
    if not ticker:
        return None
    found = TICKER_CLASS.match(ticker)
    return found.group(1) if found else ""


@dataclass(frozen=True)
class ClassMap:
    """How one issuer's classes go to its securities."""

    by_label: dict[str, tuple[int, str]]  # class label -> (sid, rule)
    unlisted: tuple[str, ...]  # class labels with no security
    unmapped: tuple[int, ...]  # securities with no class
    whole: int | None  # the one security that stands for the whole company, if so


def map_classes(labels: list[str], securities: list[tuple[int, str | None]]) -> ClassMap:
    """Match an issuer's class labels to its common securities.

    ``labels`` are the distinct ``member_label`` values the issuer has used
    so far (``assemble`` calls this once for each day the set grew);
    ``securities`` are ``(sid, security_label)`` in id order. With one
    security and one class, or no class at all, the security stands for the
    whole company (``whole``). Otherwise equal labels match (``label``); one
    label and one security left over match ``by elimination``; with one
    security and several classes none of which carries its label, the
    security again stands for the whole company and that is reported as
    ambiguous by the caller.
    """
    labels = sorted(set(labels))
    if not securities:
        return ClassMap({}, tuple(labels), (), None)
    if len(labels) <= 1 and len(securities) == 1:
        return ClassMap({}, (), (), securities[0][0])
    # A ticker with no suffix says nothing when the issuer has a class A that
    # no security claims: the bare ticker is usually that class A, not the
    # plain common stock. It is then matched by elimination or not at all.
    if "A" in labels and not any(label == "A" for _, label in securities):
        securities = [(sid, None if label == "" else label) for sid, label in securities]
    by_label: dict[str, tuple[int, str]] = {}
    free = list(securities)
    for label in labels:
        hit = [s for s in free if s[1] == label]
        if len(hit) == 1:
            by_label[label] = (hit[0][0], "label")
            free.remove(hit[0])
    left = [label for label in labels if label not in by_label]
    if len(left) == 1 and len(free) == 1 and len(securities) > 1:
        by_label[left[0]] = (free[0][0], "elimination")
        left, free = [], []
    if not by_label and len(securities) == 1:
        return ClassMap({}, (), (), securities[0][0])
    return ClassMap(by_label, tuple(left), tuple(s[0] for s in free), None)


COVER_TAG = "EntityCommonStockSharesOutstanding"


def segments_label(segments: str) -> str | None:
    """The class a data-set row is for, from its ``axis=member;`` pairs.

    One class axis: its member's label. Both class axes (a class on the
    statement of equity: ``ClassOfStock=CommonClassA;EquityComponents=
    CommonStock;``): the lettered label if the two do not contradict each
    other. None for any other axis, and for a member that is not common
    stock on either."""
    pairs = [part.split("=", 1) for part in segments.split(";") if part]
    if not pairs or any(len(pair) != 2 or pair[0] not in CLASS_AXES for pair in pairs):
        return None
    found = [member_label(member) for _, member in pairs]
    if any(label is None for label in found):
        return None
    named = {label for label in found if label}
    if len(named) > 1:
        return None
    return named.pop() if named else ""


def class_facts(fsds: pl.DataFrame) -> pl.DataFrame:
    """Class-level counts from the data-set rows: ``cik``, ``accession``,
    ``period_end``, ``label``, ``value``, ``form``, ``filed``, ``accepted``,
    ``kind`` (``cover`` for the cover-page tag, ``sheet`` for the balance
    sheet).

    Kept: rows on one class axis whose member is common stock. Where two
    members carry one label in one filing under one tag (``CommonClassA`` and
    a custom ``ClassACommonStock``), the larger count is kept.
    """
    rows = fsds.filter((pl.col("segments") != "") & (pl.col("value") > 0))
    labels = {seg: segments_label(seg) for seg in rows["segments"].unique().to_list()}
    rows = rows.with_columns(
        pl.col("segments")
        .replace_strict(labels, default=None, return_dtype=pl.String)
        .alias("label")
    ).filter(pl.col("label").is_not_null())
    return (
        rows.with_columns(
            pl.when(pl.col("tag") == COVER_TAG)
            .then(pl.lit("cover"))
            .otherwise(pl.lit("sheet"))
            .alias("kind")
        )
        .sort(["cik", "accession", "label", "kind", "period_end", "value"])
        .unique(subset=["cik", "accession", "label", "kind", "period_end"], keep="last")
        .select(
            "cik", "accession", "period_end", "label", "value", "form", "filed", "accepted", "kind"
        )
    )


NOT_SHARES = re.compile(r"(?i)preferred|depositary|warrant|unit|note|debenture|right")
NAMES_STOCK = re.compile(r"(?i)common|class|stock|ordinary|capital")
CLASS_TEXT = re.compile(r"(?i)\bclass\s+([A-Z]\d?)\b")
COVER_SCHEMA: dict[str, pl.DataType] = {
    "cik": pl.Int64(),
    "accession": pl.String(),
    "text": pl.String(),  # the class as the cover names it; null for a filing with no figure
    "day": pl.Date(),
    "value": pl.Float64(),  # in shares
    # What the page said its figures were in (1, 1e3, 1e6), already applied to
    # ``value``. Null: read before the heading was parsed, so ``value`` is the
    # figure as shown; small ones are read again (``COVER_REREAD``).
    "unit": pl.Float64(),
}
COVER_REREAD = 1e6  # a figure under this, read without its unit, may be in thousands or millions


def text_label(text: str) -> str | None:
    """The class a cover-page heading names: ``Class A common stock`` ->
    ``A``, ``Common Stock`` -> ``""``, ``Non-Voting Common Stock`` -> ``NV``;
    None for something that is not common stock, and for a heading that names
    no stock at all (an empty one, ``shares``): its figure cannot be placed."""
    if NOT_SHARES.search(text) or "[Line Items]" in text or not NAMES_STOCK.search(text):
        return None
    found = CLASS_TEXT.search(text)
    if found:
        return found.group(1).upper()
    if re.search(r"(?i)non-?\s?voting", text):
        return "NV"
    return ""


def cover_facts(cover: pl.DataFrame, filings: pl.DataFrame) -> pl.DataFrame:
    """Cover-page figures as class facts (the columns of ``class_facts``).

    Kept: filings whose cover gives two or more figures, each under a
    different class heading and dated. A single figure is the company-level
    count ``companyfacts`` already has."""
    rows = cover.filter(pl.col("text").is_not_null() & pl.col("day").is_not_null())
    if rows.is_empty():
        return pl.DataFrame(schema=CLASS_FACT_SCHEMA)
    texts = rows["text"].unique().to_list()
    labels = {t: text_label(t) for t in texts}
    rows = rows.with_columns(
        pl.col("text").replace_strict(labels, default=None, return_dtype=pl.String).alias("label")
    ).filter(pl.col("label").is_not_null() & (pl.col("value") > 0))
    by = ["cik", "accession"]
    rows = rows.filter(
        (pl.len().over(by) >= 2) & (pl.col("label").n_unique().over(by) == pl.len().over(by))
    )
    meta = filings.select("cik", "accession", "form", "filed").unique(subset=by)
    return (
        rows.join(meta, on=by, how="left")
        .with_columns(pl.lit(None, pl.Datetime("us")).alias("accepted"))
        .select(
            "cik",
            "accession",
            pl.col("day").alias("period_end"),
            "label",
            "value",
            "form",
            "filed",
            "accepted",
            pl.lit("cover").alias("kind"),
        )
        .cast(CLASS_FACT_SCHEMA)  # type: ignore[arg-type]
    )


CLASS_FACT_SCHEMA: dict[str, pl.DataType] = {
    "cik": pl.Int64(),
    "accession": pl.String(),
    "period_end": pl.Date(),
    "label": pl.String(),
    "value": pl.Float64(),
    "form": pl.String(),
    "filed": pl.Date(),
    "accepted": pl.Datetime("us"),
    "kind": pl.String(),
}


def cover_whole(cover: pl.DataFrame, filings: pl.DataFrame) -> pl.DataFrame:
    """The cover pages that give one dated figure: the company's count, for
    issuers whose cover figure is not in the company-facts archive. Columns
    of ``whole_facts``."""
    by = ["cik", "accession"]
    rows = cover.filter(pl.col("day").is_not_null() & (pl.col("value") > 0)).filter(
        ~pl.col("text").fill_null("").str.contains(NOT_SHARES.pattern)
    )
    rows = rows.filter(pl.len().over(by) == 1)
    meta = filings.select("cik", "accession", "form", "filed").unique(subset=by)
    return rows.join(meta, on=by, how="left").select(
        "cik",
        "accession",
        pl.col("day").alias("period_end"),
        "value",
        "form",
        "filed",
        pl.lit(None, pl.Datetime("us")).alias("accepted"),
        pl.lit("cover").alias("kind"),
    )


def whole_facts(fsds: pl.DataFrame) -> pl.DataFrame:
    """Company-level counts from the data-set rows that carry no dimension.
    Same columns as ``class_facts`` without ``label``. One row per filing,
    statement (``kind``) and period end (the larger, where a filing repeats a
    period)."""
    rows = fsds.filter((pl.col("segments") == "") & (pl.col("value") > 0)).with_columns(
        pl.when(pl.col("tag") == COVER_TAG)
        .then(pl.lit("cover"))
        .otherwise(pl.lit("sheet"))
        .alias("kind")
    )
    return (
        rows.sort(["cik", "accession", "kind", "period_end", "value"])
        .unique(subset=["cik", "accession", "kind", "period_end"], keep="last")
        .select("cik", "accession", "period_end", "value", "form", "filed", "accepted", "kind")
    )


SOURCE_RANK = {"fsds": 0, "cover": 1, "companyfacts": 2}


def latest_per_filing(facts: pl.DataFrame, by: list[str]) -> tuple[pl.DataFrame, int]:
    """Rule 2: one candidate per filing and series, then none older than what
    was already filed. ``facts`` needs ``available``, ``accepted``,
    ``accession``, ``period_end``, ``source``, ``kind`` and ``value``.

    Returns the candidates, each with ``others``: the figures the same filing
    gives for the same series on its other statement (the balance sheet for a
    cover-page count and the reverse), which ``judge`` uses as a second
    opinion; and how many rows were set aside as comparatives."""
    # Two sources can give one filing's count: the cover page is believed
    # before the balance sheet (it is not rounded).
    rank = pl.col("source").replace_strict(SOURCE_RANK, default=0, return_dtype=pl.Int8)
    key = [*by, "accession"]
    ranked = facts.with_columns(rank.alias("_rank")).sort([*key, "period_end", "_rank", "value"])
    newest = ranked.unique(subset=key, keep="last", maintain_order=True)
    # Per statement, the filing's latest figure; then those of the other kind.
    per_kind = ranked.unique(subset=[*key, "kind"], keep="last", maintain_order=True).select(
        *key, pl.col("kind").alias("other_kind"), pl.col("value").alias("other")
    )
    others = (
        newest.select(*key, "kind")
        .join(per_kind, on=key)
        .filter(pl.col("kind") != pl.col("other_kind"))
        .group_by(key)
        .agg(pl.col("other").sort().alias("others"))
    )
    newest = newest.join(others, on=key, how="left").drop("_rank")
    ordered = newest.sort([*by, "available", "accepted", "accession"])
    fresh = ordered.filter(
        pl.col("period_end") >= pl.col("period_end").cum_max().shift(1).over(by).fill_null(date.min)
    )
    return fresh, facts.height - fresh.height


@dataclass(frozen=True)
class Judged:
    flag: str
    factor: float | None
    shares: float | None
    basis_date: date
    reason: str


ANCHOR_WINDOW, ANCHOR_DEPTH = 6, 4  # of the last six filings, four on the scale in force
SAME_SCALE = math.log(3.0)  # counts this close are on one scale (unit steps are 1,000)
MIN_SHARES = 10_000.0  # a listed security with fewer shares than this is a unit error
MAX_WORTH = 1.0e13  # dollars: no company has been worth this; a count priced above it is not one
IMPLIED_BAND = (0.5, 30.0)  # a count against the float in its filing over the price


def judge(
    values: list[float],
    period_ends: list[date],
    availables: list[date],
    splits: list[tuple[date, float]],
    others: list[list[float]] | None = None,
    implied: list[float | None] | None = None,
    ceilings: list[float | None] | None = None,
    *,
    floor: bool = True,
) -> tuple[list[Judged], list[tuple[str | None, date | None]]]:
    """Rules 3 and 4 for one series, in the order it became available.

    Returns, per count, what was decided when it arrived and
    ``(final_flag, final_from)``: how a later filing changed that, and when.
    ``splits`` are ``(ex_date, ratio)`` of the security the series is priced
    with. Comparison is on a common share basis (every count divided by the
    splits it reflects). ``others[i]`` are the figures the same filing gives
    on its other statement; ``implied[i]`` is the public float in the filing
    over the price that day, where both are known. ``floor`` applies
    ``MIN_SHARES`` (not to a class that has no security of its own, which can
    be a handful of shares). ``ceilings[i]`` is the largest count the price
    on the day allows (``MAX_WORTH`` over the close, where the security has a
    price): a count above it is a unit error whatever the filing repeats, and
    is rejected on the day. It is the one check a first count can fail.

    A count is **backed** when a different figure in its own filing is within
    ``JUMP`` of it, or it lies within ``IMPLIED_BAND`` of the implied count
    (the float is only ever a witness for a count as filed: floats carry
    unit errors of their own, so no count is rescaled to fit one).
    The count in force is **settled** once a second filing agreed with it or
    it was backed. Nothing here uses a later row to decide an earlier one's
    ``flag``.
    """
    bound = math.log(JUMP)
    ex_dates = [d for d, _ in splits]
    logs = [math.log(r) for _, r in splits]

    def cum(day: date) -> float:
        return sum(lr for d, lr in zip(ex_dates, logs, strict=True) if d <= day)

    first: list[Judged] = []
    final: list[tuple[str | None, date | None]] = [(None, None)] * len(values)
    accepted = math.nan  # log count in force, on the common basis
    settled = False  # the count in force has been confirmed
    last_ok: int | None = None  # index of the row in force
    pending: tuple[int, float] | None = None  # a held row and its log count
    seen: list[float] = []  # counts as filed, on the common basis
    for i, (value, ended, avail) in enumerate(zip(values, period_ends, availables, strict=True)):
        raw = math.log(value)
        beside = [o for o in (others[i] if others else None) or [] if o > 0 and o != value]
        hint = implied[i] if implied else None

        def near(a: float, b: float) -> bool:
            return abs(a - b) <= bound

        def plausible(count: float) -> bool:
            return hint is not None and IMPLIED_BAND[0] <= count / hint <= IMPLIED_BAND[1]  # noqa: B023

        backed = any(near(math.log(o), raw) for o in beside) or plausible(value)
        # The filing's other statement fits the count times a unit step. Which
        # of the two figures is the wrong one, the filing does not say.
        by_other = None
        if not backed:
            by_other = next(
                (
                    u
                    for u in UNIT_STEPS
                    if any(near(math.log(o), raw + math.log(u)) for o in beside)
                ),
                None,
            )
        at_end, at_avail = cum(ended), cum(avail)
        level, basis = raw - at_avail, avail  # every split up to the filing is in the count
        if at_end != at_avail and not math.isnan(accepted):
            other = raw - at_end
            if abs(other - accepted) < abs(level - accepted):
                level, basis = other, ended
        if ended > avail:  # cannot happen in a valid table; keeps basis_date sane
            basis = avail

        def take(flag: str, why: str, factor: float | None = None) -> Judged:
            return Judged(flag, factor, value * (factor or 1.0), basis, why)  # noqa: B023

        def drop_pending(day: date) -> None:
            nonlocal pending
            if pending is not None:
                final[pending[0]] = ("rejected", day)
                pending = None

        fix = (
            None
            if math.isnan(accepted)
            else next((u for u in UNIT_STEPS if near(level + math.log(u), accepted)), None)
        )
        top = ceilings[i] if ceilings else None
        if top is not None and value > top:
            first.append(
                take("rejected", "worth more at that day's close than any company has been")
            )
            continue
        if floor and value < MIN_SHARES and not backed:
            first.append(
                take("rejected", "under 10,000 shares and no second figure in the filing agrees")
            )
            continue
        trail = seen[-ANCHOR_WINDOW:]
        seen.append(level)
        deep = sum(abs(x - accepted) <= SAME_SCALE for x in trail) >= ANCHOR_DEPTH
        # A unit step away from a count that most of the last filings were
        # on, with no price to support it: a filing in the wrong unit is wrong
        # throughout, so neither its own second figure nor the next filing
        # repeating it brings it into force. It is held until the series as
        # filed has moved (``deep`` fails after three filings on the new
        # scale), and the last good count stays in force meanwhile.
        guarded = settled and deep and fix is not None and not plausible(value)
        if settled and deep and fix is not None and fix == by_other:
            # A unit correction needs three witnesses: the count in force,
            # most of the filings before this one (as filed, they were on its
            # scale), and the other statement of this filing. The count in
            # force alone may be the one that is wrong.
            why = f"unit error, x{fix:g}: the filing's other statement and the series agree"
            first.append(take("unit_corrected", why, fix))
            drop_pending(avail)
            accepted, last_ok = level + math.log(fix), i
        elif math.isnan(accepted):
            first.append(take("accepted", "first count"))
            accepted, settled, last_ok = level, backed, i
        elif near(level, accepted):
            first.append(take("accepted", "within the band of the count in force"))
            drop_pending(avail)
            accepted, settled, last_ok = level, True, i
        elif not settled:
            # One unconfirmed count against another: the later one stands. A
            # first count never anchors a unit correction.
            assert last_ok is not None
            final[last_ok] = ("rejected", avail)
            first.append(take("accepted", "replaces a first count no filing confirmed"))
            accepted, settled, last_ok, pending = level, backed, i, None
        elif pending is not None and near(level, pending[1]) and not guarded:
            final[pending[0]] = ("accepted", avail)
            first.append(take("accepted", "confirms the count that was held"))
            accepted, last_ok, pending = level, i, None
        elif backed and not guarded:
            drop_pending(avail)
            away = math.exp(level - accepted)
            first.append(
                take("accepted", f"x{away:.4g} step, confirmed by a second figure in the filing")
            )
            accepted, last_ok = level, i
        else:
            # A step, or a change of scale (fix is not None): either way the
            # next filing decides. A unit step is never corrected on the
            # strength of the count in force alone: that count may be the one
            # that is wrong. Against a deep series (``guarded``) it waits for
            # the series itself to move.
            drop_pending(avail)
            away = math.exp(level - accepted)
            why = f"x{away:.4g} from the count in force"
            if guarded:
                why += ", a unit step against a settled series"
            first.append(Judged("held", None, value, basis, why))
            pending = (i, level)
    return first, final


def flag_on(table: pl.DataFrame, day: date) -> pl.DataFrame:
    """Rows public by the close of ``day`` with ``flag`` as it stood that day."""
    seen = table.filter(pl.col("available") <= day)
    settled = pl.col("final_from").is_not_null() & (pl.col("final_from") <= day)
    return seen.with_columns(
        pl.when(settled).then(pl.col("final_flag")).otherwise(pl.col("flag")).alias("flag")
    )


MAX_AGE_DAYS = 550  # a count describing a day longer ago than this is not in force
REPORTED_DAYS = 1100  # a class reported this recently must have a count in force
CLASS_LAG_DAYS = 200  # class counts this much older than the company count give way to it
SUM_BAND = 1.25  # the classes together against the company count
ONE_BAND = 1.1  # or one class against it (the company figure is often one class)
TOTAL_TOLERANCE = 0.005  # a class this close to the sum of the others restates them
PLAIN_TOTAL_BAND = 1.2  # an unlettered class this close to the lettered ones' sum is their total
OLD_BAND = 5.0  # classes summing to under a fifth of the last company count are not all of it
ROLES = ("economic", "no_economic_interest", "ads_ordinary")


def as_of(
    table: pl.DataFrame,
    day: date,
    splits: pl.DataFrame | None = None,
    *,
    max_age_days: int | None = MAX_AGE_DAYS,
) -> pl.DataFrame:
    """The counts in force at the close of ``day``, from rows public by then.

    Per issuer (the securities of one company id), in this order:

    1. The latest usable row of each class (``accepted`` or ``unit_corrected``
       under ``flag_on``), by the day it became usable, then by filing order.
       A row whose ``period_end`` is more than ``max_age_days`` before ``day``
       is not in force.
    2. ``shares`` restated for every split of ``sid`` with an ex-date after
       ``basis_date`` and on or before ``day`` (``splits``: ``split_rows`` of
       ``corporate_action``; without it ``shares`` is on the basis filed).
    3. A class that says nothing new is left out: one equal to another class
       (the listed, lettered one is kept), and one within
       ``TOTAL_TOLERANCE`` of the sum of the others (issuers tag the total
       under a plain common-stock member beside the classes).
    4. Classes or company count. The class counts stand when they are
       complete (every class the issuer reported in the last
       ``REPORTED_DAYS`` has a count in force: issuers drop a class from
       their tagging for a year or two, and the classes left are then not
       the company), not more than ``CLASS_LAG_DAYS`` older than the
       company count, and either their sum is within ``SUM_BAND`` of the
       company count in force, or one of them is within ``ONE_BAND`` of it
       (the company figure is often one class), or no company count is in
       force and their sum is not under 1/``OLD_BAND`` of the last one there was
       (an issuer that stops tagging its main class leaves a founders' class
       standing alone). Otherwise the company count (``all``) stands, if one
       is in force, and if not the issuer has no count. This is decided
       again on every day from what was public then.

    Nothing is counted twice: an issuer has class rows or one ``all`` row.
    """
    usable = (
        pl.when(pl.col("flag").is_in(USABLE))
        .then(pl.col("available"))
        .otherwise(pl.col("final_from"))
    )
    settled = pl.col("final_from").is_not_null() & (pl.col("final_from") <= day)
    home = (pl.col("sid") // SID_SLOTS).cast(pl.Int64).alias("home")
    whole = pl.col("class_id") == "all"
    seen = table.filter(pl.col("available") <= day).with_columns(home)
    rows = seen.with_columns(
        usable.alias("usable_from"),
        pl.when(settled).then(pl.col("final_flag")).otherwise(pl.col("flag")).alias("flag"),
    ).filter(pl.col("flag").is_in(USABLE))
    # One row per issuer and class: a class that moved to another security
    # as more became known is read where it was last put.
    best = rows.sort(
        ["home", "class_id", "usable_from", "available", "period_end", "accession", "sid"]
    ).unique(subset=["home", "class_id"], keep="last", maintain_order=True)
    stale = best.filter(pl.col("class_id") == "all")  # the last company count, however old
    recent = seen
    if max_age_days is not None:
        oldest = day - timedelta(days=max_age_days)
        best = best.filter(pl.col("period_end") >= oldest)
        recent = seen.filter(pl.col("period_end") >= day - timedelta(days=REPORTED_DAYS))
    best = pl.concat(
        [
            best.with_columns(pl.lit(True).alias("fresh")),
            stale.join(
                best.select("home", "class_id"), on=["home", "class_id"], how="anti"
            ).with_columns(pl.lit(False).alias("fresh")),
        ]
    )
    out = best.select(
        "fresh",
        "home",
        "sid",
        "class_id",
        "listed",
        "role",
        "shares",
        "basis_date",
        "period_end",
        "available",
        "flag",
    )
    if splits is not None and not splits.is_empty() and not out.is_empty():
        later = (
            out.select("sid", "class_id", "basis_date")
            .join(splits.select("sid", "ex_date", "ratio"), on="sid")
            .filter((pl.col("ex_date") > pl.col("basis_date")) & (pl.col("ex_date") <= day))
            .group_by("sid", "class_id")
            .agg(pl.col("ratio").product().alias("restate"))
        )
        out = (
            out.join(later, on=["sid", "class_id"], how="left")
            .with_columns((pl.col("shares") * pl.col("restate").fill_null(1.0)).alias("shares"))
            .drop("restate")
        )
    last_company = out.filter(whole & ~pl.col("fresh")).select(
        "home", pl.col("shares").alias("last_company")
    )
    out = out.filter(pl.col("fresh"))
    best = best.filter(pl.col("fresh"))
    company = out.filter(whole)
    classes = out.filter(~whole)
    # 3. Leave out a class that repeats another, then one that totals the rest.
    lettered = ~pl.col("class_id").is_in(["plain", "NV"])
    classes = (
        classes.with_columns(pl.col("shares").round(0).alias("_same"))
        .sort(
            ["home", "_same", "listed", lettered, "class_id"],
            descending=[False, False, True, True, False],
        )
        .unique(subset=["home", "_same"], keep="first", maintain_order=True)
        .drop("_same")
    )
    rest = pl.col("shares").sum().over("home") - pl.col("shares")
    # A lettered class with a security of its own is a class, whatever it
    # happens to equal (a class issued one for one to the holders of the
    # others is their sum on the day).
    totals = (
        (pl.len().over("home") >= 3)
        & ((pl.col("shares") - rest).abs() <= TOTAL_TOLERANCE * pl.col("shares"))
        & ~(lettered & pl.col("listed"))
    )
    classes = classes.filter(~totals)
    classes = classes.join(restating(classes, company), on=["home", "class_id"], how="anti")
    # 4. Complete, fresh enough, and not at odds with the company count.
    reported = recent.filter(~whole).select("home", "class_id").unique()
    missing = reported.join(
        best.filter(~whole).select("home", "class_id"), on=["home", "class_id"], how="anti"
    )["home"].unique()
    summary = classes.group_by("home").agg(
        pl.col("shares").sum().alias("class_sum"),
        pl.col("period_end").max().alias("class_end"),
    )
    judged = (
        summary.join(
            company.select(
                "home", pl.col("shares").alias("company"), pl.col("period_end").alias("company_end")
            ),
            on="home",
            how="left",
        )
        .join(last_company, on="home", how="left")
        .with_columns(
            (pl.col("class_sum") / pl.col("company")).alias("ratio"),
            (pl.col("class_sum") / pl.col("last_company")).alias("drift"),
        )
    )
    fits = (
        classes.select("home", "shares")
        .join(company.select("home", pl.col("shares").alias("company")), on="home")
        .filter((pl.col("shares") / pl.col("company")).log().abs() <= math.log(ONE_BAND))["home"]
        .unique()
    )
    stand = judged.filter(
        ~pl.col("home").is_in(missing.implode())
        & (
            (
                pl.col("company").is_null()
                & (pl.col("drift").is_null() | (pl.col("drift") >= 1.0 / OLD_BAND))
            )
            | (
                (pl.col("class_end") >= pl.col("company_end") - pl.duration(days=CLASS_LAG_DAYS))
                & (
                    (pl.col("ratio").log().abs() <= math.log(SUM_BAND))
                    | pl.col("home").is_in(fits.implode())
                )
            )
        )
    )["home"]
    chosen = pl.concat(
        [
            classes.filter(pl.col("home").is_in(stand.implode())),
            company.filter(~pl.col("home").is_in(stand.implode())),
        ]
    )
    return chosen.select(
        "sid",
        "class_id",
        "listed",
        "role",
        "shares",
        "basis_date",
        "period_end",
        "available",
        "flag",
    ).sort("sid", "class_id")


def restating(classes: pl.DataFrame, company: pl.DataFrame) -> pl.DataFrame:
    """Classes (``home``, ``class_id``) that restate the others from another
    day, so are not exactly their total: at most one per issuer.

    * An unlettered class beside two or more lettered ones, within
      ``PLAIN_TOTAL_BAND`` of their sum. Issuers tag the total under the plain
      common-stock member in the annual report and the classes each quarter,
      so the two are a quarter or more apart.
    * With a company count in force that the classes together exceed by more
      than ``SUM_BAND``: a class within ``ONE_BAND`` of the company count
      whose removal leaves the rest within ``ONE_BAND`` of it too, and which
      is not a lettered class with a security of its own. The one left out
      is unlettered before lettered, unlisted before listed, older before
      newer, a later letter before an earlier one.
    """
    if classes.is_empty():
        return classes.select("home", "class_id")
    plain = pl.col("class_id") == "plain"
    total = pl.col("shares").sum().over("home")
    rest = total - pl.col("shares")
    lettered = (~pl.col("class_id").is_in(["plain", "NV"])).sum().over("home")
    with_company = classes.join(
        company.select("home", pl.col("shares").alias("company")), on="home", how="left"
    )
    near = math.log(ONE_BAND)
    marked = with_company.with_columns(
        (
            plain
            & (lettered >= 2)
            & ((pl.col("shares") / rest).log().abs() <= math.log(PLAIN_TOTAL_BAND))
        ).alias("by_label"),
        (
            (pl.len().over("home") >= 2)
            & ~(~pl.col("class_id").is_in(["plain", "NV"]) & pl.col("listed"))
            & (total / pl.col("company") > SUM_BAND)
            & ((pl.col("shares") / pl.col("company")).log().abs() <= near)
            & ((rest / pl.col("company")).log().abs() <= near)
        )
        .fill_null(False)
        .alias("by_company"),
    ).filter(pl.col("by_label") | pl.col("by_company"))
    return (
        marked.sort(
            ["home", "by_label", plain, "listed", "period_end", "class_id"],
            descending=[False, True, True, False, False, True],
        )
        .unique(subset=["home"], keep="first", maintain_order=True)
        .select("home", "class_id")
    )


def shares_outstanding(
    table: pl.DataFrame,
    sid: int,
    day: date,
    splits: pl.DataFrame | None = None,
    *,
    company: bool = False,
    max_age_days: int | None = MAX_AGE_DAYS,
) -> float | None:
    """Shares of security ``sid`` outstanding at the close of ``day``, on that
    day's share basis, from filings public by then; None when no count is in
    force. With ``company`` the classes carried on the security that are not
    the security itself are added (one for one: see the module note)."""
    mine = table.filter(pl.col("sid") == sid)
    if splits is not None:
        splits = splits.filter(pl.col("sid") == sid)
    rows = as_of(mine, day, splits, max_age_days=max_age_days)
    if not company:
        rows = rows.filter(pl.col("listed"))
    if rows.is_empty():
        return None
    return float(rows["shares"].sum())


def counts_on(
    table: pl.DataFrame,
    day: date,
    splits: pl.DataFrame | None = None,
    *,
    max_age_days: int | None = MAX_AGE_DAYS,
) -> pl.DataFrame:
    """Every security's count at the close of ``day``.

    ``shares``: its own class (null when the issuer's classes could not be
    told apart: see ``ambiguous``). ``company_shares``: with the classes it
    carries that have no security of their own, leaving out classes with no
    economic interest. ``value_shares``: ``shares``, else ``company_shares``;
    ``basis`` says which (``class`` or ``company``). For a security quoted as
    depositary shares the counts are ordinary shares, ``basis`` is ``ads`` and
    ``value_shares`` is null: times the price it is not a market value.
    ``period_end`` and ``available`` are those of the newest row used.
    """
    rows = as_of(table, day, splits, max_age_days=max_age_days)
    listed = pl.col("listed")
    counted = pl.col("role") != "no_economic_interest"
    return (
        rows.group_by("sid")
        .agg(
            pl.col("shares").filter(listed).sum().alias("shares"),
            listed.any().alias("own"),
            pl.col("shares").filter(counted).sum().alias("company_shares"),
            (pl.col("role") == "ads_ordinary").any().alias("ads"),
            pl.col("period_end").max(),
            pl.col("available").max(),
        )
        .with_columns(
            pl.when(pl.col("own")).then(pl.col("shares")).otherwise(None).alias("shares"),
            pl.when(pl.col("ads"))
            .then(pl.lit("ads"))
            .when(pl.col("own"))
            .then(pl.lit("class"))
            .otherwise(pl.lit("company"))
            .alias("basis"),
        )
        .with_columns(
            pl.when(pl.col("ads"))
            .then(None)
            .otherwise(pl.coalesce("shares", "company_shares"))
            .alias("value_shares")
        )
        .select(
            "sid", "shares", "company_shares", "value_shares", "basis", "period_end", "available"
        )
        .sort("sid")
    )


def split_rows(actions: pl.DataFrame) -> pl.DataFrame:
    """The rows of ``corporate_action`` that restate a share count: splits and
    stock dividends. A vendor factor that is not a split ratio (the price
    adjustment of a spin-off, source ``tiingo:adjustment_factor``) changes the
    price series and no share count, and is left out."""
    return (
        actions.filter(
            pl.col("kind").is_in(["split", "stock_dividend"])
            & pl.col("ratio").is_not_null()
            & ~pl.col("source").str.ends_with("adjustment_factor")
        )
        .select("sid", "ex_date", "ratio")
        .sort("sid", "ex_date")
    )


@dataclass
class Built:
    table: pl.DataFrame  # SHARE_COUNT
    class_map: pl.DataFrame  # cik, label, sid, rule, listed
    ambiguous: pl.DataFrame  # sid, cik, why
    stats: dict[str, int]


CANDIDATE_SCHEMA: dict[str, pl.DataType] = {
    "sid": pl.Int32(),
    "class_id": pl.String(),
    "listed": pl.Boolean(),
    "period_end": pl.Date(),
    "accepted": pl.Datetime("us", "UTC"),
    "accession": pl.String(),
    "available": pl.Date(),
    "value": pl.Float64(),
    "source": pl.String(),
    "kind": pl.String(),
    "role": pl.String(),
}


def _with_available(frame: pl.DataFrame) -> pl.DataFrame:
    """``available`` from ``accepted`` (UTC) by the point-in-time rule of
    ``fundamentals``; rows flagged ``late_anyway`` wait for the next day."""
    local = pl.col("accepted").dt.convert_time_zone("America/New_York")
    frame = frame.with_columns(
        local.dt.date().alias("day"),
        (pl.col("late_anyway") | (local.dt.time() >= time(16, 0))).alias("late"),
    )
    pairs = frame.select("day", "late").unique().drop_nulls()
    return frame.join(available_dates(pairs), on=["day", "late"], how="left")


def assemble(
    company_counts: pl.DataFrame,
    fsds: pl.DataFrame,
    security: pl.DataFrame,
    tickers: dict[int, str],
    listings: dict[str, str],
    filings: pl.DataFrame,
    links: CompanyLinks | None,
    actions: pl.DataFrame,
    cover: pl.DataFrame | None = None,
    *,
    magnitude: pl.DataFrame | None = None,
    no_economic: set[tuple[int, str]] | None = None,
    closes: pl.DataFrame | None = None,
) -> Built:
    """Build ``share_count`` from its inputs. Pure.

    ``company_counts``: the ``SharesOutstanding`` rows of ``fundamental_pit``.
    ``fsds``: ``sec.FSDS_SHARES_SCHEMA`` rows. ``tickers``: each security's
    latest ticker. ``listings``: ticker -> exchange listing name.
    ``filings``: ``cik``, ``accession``, ``accepted`` (UTC). ``magnitude``:
    ``sid``, ``accession``, ``implied`` (the public float a filing states over
    the price on the float's day), a second opinion for ``judge``.
    ``closes``: ``sid``, ``date``, ``close`` as traded, for the worth of a
    count on the day it became public (``MAX_WORTH``).
    ``no_economic``: ``(company id, class label)`` of classes that carry votes
    and no claim on the company (``curated`` ``classes``).

    Every row is placed and judged from rows that were public before it: the
    same call on inputs cut off at any day gives the same rows up to that day
    (``truncation_differences`` checks it).
    """
    stats = dict.fromkeys(
        (
            "company_rows",
            "balance_sheet_rows",
            "cover_rows",
            "cover_rows_company",
            "class_rows",
            "class_rows_outside_company_period",
            "comparatives",
            "issuers_with_classes",
            "issuers_mapped_by_class",
            "issuers_whose_mapping_changed",
            "securities_by_label",
            "securities_by_elimination",
            "unlisted_classes",
            "securities_ambiguous",
            "rows",
            "accepted",
            "unit_corrected",
            "held",
            "rejected",
            "held_then_accepted",
            "held_then_rejected",
            "first_count_rejected",
            "accepted_on_a_second_figure",
            "under_the_floor",
            "over_the_worth_ceiling",
            "held_against_a_settled_series",
            "either_basis",
        ),
        0,
    )
    common = security.filter(pl.col("security_type").is_in(["common", "adr"]))
    ads = set(common.filter(pl.col("security_type") == "adr")["sid"].to_list())
    home = (pl.col("sid") // SID_SLOTS).cast(pl.Int64)
    live = common.filter(pl.col("share_class").fill_null("") != "old")
    old = common.filter(pl.col("share_class") == "old")
    by_home: dict[int, list[tuple[int, str | None]]] = {}
    for row in live.sort("sid").iter_rows(named=True):
        ticker = tickers.get(row["sid"])
        label = security_label(row["share_class"], ticker, listings.get(ticker or ""))
        by_home.setdefault(row["sid"] // SID_SLOTS, []).append((row["sid"], label))

    # Data-set facts, moved to the company their filer reports for.
    known = filings.select("cik", "accession", pl.col("accepted").alias("accepted_sec")).unique(
        subset=["cik", "accession"]
    )
    periods = periods_frame(links)
    inside = (pl.col("not_before").is_null() | (pl.col("day") >= pl.col("not_before"))) & (
        pl.col("not_after").is_null() | (pl.col("day") < pl.col("not_after"))
    )

    def place(facts: pl.DataFrame) -> tuple[pl.DataFrame, int]:
        facts = facts.join(known, on=["cik", "accession"], how="left").with_columns(
            pl.coalesce(
                "accepted_sec",
                pl.col("accepted")
                .dt.replace_time_zone("America/New_York", ambiguous="earliest", non_existent="null")
                .dt.convert_time_zone("UTC"),
                pl.col("filed")
                .cast(pl.Datetime("us"))
                .dt.replace_time_zone("America/New_York")
                .dt.offset_by("1d")
                .dt.offset_by("-1s")
                .dt.convert_time_zone("UTC"),
            ).alias("accepted"),
            (pl.col("accepted_sec").is_null() & pl.col("accepted").is_null()).alias("late_anyway"),
        )
        facts = _with_available(facts)
        facts = facts.join(periods, on="cik", how="left").with_columns(
            (pl.coalesce("link_sid", pl.col("cik") * SID_SLOTS) // SID_SLOTS).alias("home")
        )
        outside = facts.filter(~inside).height
        return facts.filter(inside & (pl.col("available") > pl.col("period_end"))), outside

    cf = class_facts(fsds).with_columns(pl.lit("fsds").alias("source"))
    stats["class_rows"] = cf.height
    if cover is not None and cover.height:
        more = cover_facts(cover, filings).with_columns(pl.lit("cover").alias("source"))
        stats["cover_rows"] = more.height
        cf = pl.concat([cf.cast(dict(more.schema)), more])  # type: ignore[arg-type]
    cf, stats["class_rows_outside_company_period"] = place(cf)
    wf, _ = place(whole_facts(fsds).with_columns(pl.lit("fsds").alias("source")))
    stats["balance_sheet_rows"] = wf.height
    if cover is not None and cover.height:
        single = cover_whole(cover, filings).with_columns(pl.lit("cover").alias("source"))
        stats["cover_rows_company"] = single.height
        wf = pl.concat([wf, place(single.cast({"filed": pl.Date}))[0].select(wf.columns)])

    # Rule 1: which class is which security, per issuer, decided again on
    # each day the issuer first reported another class. A row is placed by
    # the classes known when it became public, never by later ones.
    since: dict[int, list[tuple[date, str]]] = {}
    for h, label, first_day in (
        cf.group_by("home", "label").agg(pl.col("available").min()).iter_rows()
    ):
        since.setdefault(int(h), []).append((first_day, label))
    map_rows: list[dict[str, Any]] = []
    ambiguous: list[dict[str, Any]] = []
    for cik, seen in sorted(since.items()):
        securities = by_home.get(cik, [])
        if not securities:
            continue
        starts = sorted({d for d, _ in seen})
        placed: list[list[tuple[str, int, str, bool]]] = []
        for k, start in enumerate(starts):
            labels = sorted(label for d, label in seen if d <= start)
            until = starts[k + 1] if k + 1 < len(starts) else None
            last = until is None
            rows_k: list[tuple[str, int, str, bool]] = []
            if labels != [""]:  # plain common under an axis: the company count says the same
                found = map_classes(labels, securities)
                if found.whole is not None:
                    if len(labels) > 1:
                        # Every class is carried on the security, none as its own.
                        rows_k = [(x, found.whole, "unidentified", False) for x in labels]
                        if last:
                            ambiguous.append(
                                {
                                    "sid": found.whole,
                                    "cik": cik,
                                    "why": "one security, classes "
                                    + ", ".join(repr(x) for x in labels)
                                    + ": which one is listed is not known; "
                                    "the company total is used",
                                }
                            )
                else:
                    first_sid = securities[0][0]
                    rows_k = [
                        (label, sid, rule, True) for label, (sid, rule) in found.by_label.items()
                    ] + [(label, first_sid, "unlisted", False) for label in found.unlisted]
                    if last:
                        stats["issuers_mapped_by_class"] += 1
                        for _, (_, rule) in found.by_label.items():
                            key = (
                                "securities_by_label"
                                if rule == "label"
                                else "securities_by_elimination"
                            )
                            stats[key] += 1
                        stats["unlisted_classes"] += len(found.unlisted)
                        for sid in found.unmapped:
                            ambiguous.append(
                                {
                                    "sid": sid,
                                    "cik": cik,
                                    "why": "no class of "
                                    + ", ".join(repr(x) for x in labels)
                                    + " carries this security's label; no count of its own",
                                }
                            )
                if last:
                    stats["issuers_with_classes"] += 1
            placed.append(sorted(rows_k))
            for label, sid, rule, listed in rows_k:
                map_rows.append(
                    {
                        "cik": cik,
                        "label": label,
                        "sid": sid,
                        "rule": rule,
                        "listed": listed,
                        "effective": start,
                        "until": until,
                    }
                )
        # Later knowledge moved a class that had already been placed.
        moved = any(
            {(a, b) for a, b, _, _ in earlier} - {(a, b) for a, b, _, _ in placed[-1]}
            for earlier in placed[:-1]
        )
        stats["issuers_whose_mapping_changed"] += int(moved)
    stats["securities_ambiguous"] = len(ambiguous)
    class_map = pl.DataFrame(
        map_rows,
        schema={
            "cik": pl.Int64(),
            "label": pl.String(),
            "sid": pl.Int32(),
            "rule": pl.String(),
            "listed": pl.Boolean(),
            "effective": pl.Date(),
            "until": pl.Date(),
        },
    )
    without = pl.DataFrame(
        sorted(no_economic or ()), schema={"home": pl.Int64(), "label": pl.String()}, orient="row"
    ).with_columns(pl.lit(True).alias("voting_only"))

    def role_of(frame: pl.DataFrame) -> pl.Expr:
        del frame
        return (
            pl.when(pl.col("sid").is_in(sorted(ads)))
            .then(pl.lit("ads_ordinary"))
            .when(pl.col("voting_only").fill_null(False))
            .then(pl.lit("no_economic_interest"))
            .otherwise(pl.lit("economic"))
            .alias("role")
        )

    parts: list[pl.DataFrame] = []
    if class_map.height:
        classed = (
            cf.join(class_map.rename({"cik": "home"}), on=["home", "label"], how="inner")
            .filter(
                (pl.col("available") >= pl.col("effective"))
                & (pl.col("until").is_null() | (pl.col("available") < pl.col("until")))
            )
            .join(without, on=["home", "label"], how="left")
        )
        classed = classed.select(
            "sid",
            pl.when(pl.col("label") == "")
            .then(pl.lit("plain"))
            .otherwise(pl.col("label"))
            .alias("class_id"),
            "listed",
            "period_end",
            "accepted",
            "accession",
            "available",
            "value",
            "source",
            "kind",
            role_of(classed),
        )
        parts.append(classed.cast(CANDIDATE_SCHEMA))  # type: ignore[arg-type]

    # Company-level counts: kept for every issuer. Whether they or the class
    # counts stand is decided per day by the reader.
    cc = company_counts.filter(pl.col("value") > 0).with_columns(
        home.alias("home"), pl.lit("companyfacts").alias("source"), pl.lit("cover").alias("kind")
    )
    stats["company_rows"] = cc.height
    # The balance-sheet count goes to the issuer's first common security, as
    # the cover-page count does.
    first_of = pl.DataFrame(
        {"home": list(by_home), "sid": [rows[0][0] for rows in by_home.values()]},
        schema={"home": pl.Int64(), "sid": pl.Int32()},
    )
    sheet = wf.join(first_of, on="home").select(
        "sid",
        "period_end",
        "accepted",
        "accession",
        "available",
        "value",
        "home",
        "source",
        "kind",
    )
    cc = pl.concat(
        [cc.select(sheet.columns).cast(dict(sheet.schema)), sheet]  # type: ignore[arg-type]
    )
    # Shares cancelled in a reorganisation are their own security: the counts
    # for periods up to its last day are its counts, not the new shares'.
    if old.height:
        cuts = (
            old.with_columns(home.alias("home"))
            .select("home", pl.col("sid").alias("old_sid"), pl.col("delisted").alias("old_until"))
            .drop_nulls()
            .sort("old_until")
        )
        cc = (
            cc.sort("period_end")
            .join_asof(
                cuts, left_on="period_end", right_on="old_until", by="home", strategy="forward"
            )
            .with_columns(pl.coalesce("old_sid", "sid").alias("sid"))
        )
    cc = cc.with_columns(pl.lit(None, pl.Boolean).alias("voting_only"))
    parts.append(
        cc.select(
            "sid",
            pl.lit("all").alias("class_id"),
            pl.lit(True).alias("listed"),
            "period_end",
            "accepted",
            "accession",
            "available",
            "value",
            "source",
            "kind",
            role_of(cc),
        ).cast(CANDIDATE_SCHEMA)  # type: ignore[arg-type]
    )
    candidates = pl.concat(parts).filter(pl.col("sid").is_in(common["sid"].implode()))
    series = ["sid", "class_id"]
    candidates, stats["comparatives"] = latest_per_filing(candidates, series)
    if magnitude is not None and magnitude.height:
        hints = magnitude.select(
            "sid", "accession", "implied", pl.lit("all").alias("class_id")
        ).unique(subset=["sid", "accession"])
        candidates = candidates.join(hints, on=["sid", "class_id", "accession"], how="left")
    else:
        candidates = candidates.with_columns(pl.lit(None, pl.Float64).alias("implied"))
    if closes is not None and closes.height:
        # The last close on or before the day the count became public.
        candidates = (
            candidates.sort("available")
            .join_asof(
                closes.select("sid", pl.col("date").alias("available"), "close").sort("available"),
                on="available",
                by="sid",
                tolerance="10d",
            )
            .with_columns((MAX_WORTH / pl.col("close")).alias("ceiling"))
            .drop("close")
        )
    else:
        candidates = candidates.with_columns(pl.lit(None, pl.Float64).alias("ceiling"))
    candidates = candidates.sort([*series, "available", "accepted", "accession"])

    splits_of: dict[int, list[tuple[date, float]]] = {}
    for sid, ex_date, ratio in split_rows(actions).iter_rows():
        splits_of.setdefault(sid, []).append((ex_date, ratio))

    out_flag: list[str] = []
    out_factor: list[float | None] = []
    out_shares: list[float | None] = []
    out_basis: list[date] = []
    out_reason: list[str] = []
    out_final: list[str | None] = []
    out_from: list[date | None] = []
    for (sid, class_id), group in candidates.group_by(series, maintain_order=True):
        first, final = judge(
            group["value"].to_list(),
            group["period_end"].to_list(),
            group["available"].to_list(),
            splits_of.get(int(str(sid)), []),
            group["others"].to_list(),
            group["implied"].to_list(),
            group["ceiling"].to_list(),
            floor=class_id == "all" or bool(group["listed"][0]),
        )
        for decided, (final_flag, final_from) in zip(first, final, strict=True):
            out_flag.append(decided.flag)
            out_factor.append(decided.factor)
            out_shares.append(decided.shares)
            out_basis.append(decided.basis_date)
            out_reason.append(decided.reason)
            out_final.append(final_flag)
            out_from.append(final_from)
            stats[decided.flag] += 1
            if decided.flag == "held" and final_flag is not None:
                stats[f"held_then_{final_flag}"] += 1
            if decided.reason == "first count" and final_flag == "rejected":
                stats["first_count_rejected"] += 1
            if "second figure" in decided.reason:
                stats["accepted_on_a_second_figure"] += 1
            if decided.reason.startswith("under 10,000"):
                stats["under_the_floor"] += 1
            if decided.reason.startswith("worth more"):
                stats["over_the_worth_ceiling"] += 1
            if decided.reason.endswith("against a settled series"):
                stats["held_against_a_settled_series"] += 1
    table = candidates.with_columns(
        pl.Series("shares", out_shares, pl.Float64),
        pl.Series("basis_date", out_basis, pl.Date),
        pl.Series("flag", out_flag, pl.String),
        pl.Series("factor", out_factor, pl.Float64),
        pl.Series("final_flag", out_final, pl.String),
        pl.Series("final_from", out_from, pl.Date),
        pl.Series("reason", out_reason, pl.String),
    )
    stats["either_basis"] = table.filter(pl.col("basis_date") == pl.col("period_end")).height
    table = SHARE_COUNT.conform(table.select([c.name for c in SHARE_COUNT.columns]))
    stats["rows"] = table.height
    return Built(
        table,
        class_map.sort("cik", "label", "effective"),
        pl.DataFrame(ambiguous, schema={"sid": pl.Int32(), "cik": pl.Int64(), "why": pl.String()}),
        stats,
    )


def invariants(table: pl.DataFrame) -> dict[str, int]:
    """Checks on a built table that should read zero, and one that lists.

    ``majority_corrected_series``: series where most rows were unit-corrected
    (the anchor, not the rows, is what was wrong). ``corrected_rows_agreeing
    _with_their_series``: unit-corrected rows whose value as filed is within
    ``JUMP`` of the median of the series as filed (the correction moved them
    away from it). ``series_with_a_change_of_scale``: series with an accepted
    row 300 times or more from the series median: a wrong unit at the start
    that later filings replaced. Those rows were public and wrong; nothing
    filed at the time said so.
    """
    usable = table.filter(pl.col("flag").is_in(USABLE))
    by = ["sid", "class_id"]
    per = usable.group_by(by).agg(
        (pl.col("flag") == "unit_corrected").mean().alias("corrected"), pl.len().alias("n")
    )
    median = pl.col("value").median().over(by)
    fixed = usable.with_columns(median.alias("median")).filter(pl.col("flag") == "unit_corrected")
    off = usable.with_columns(median.alias("median")).filter(
        (pl.col("flag") == "accepted")
        & ((pl.col("value") / pl.col("median")).log().abs() >= math.log(300))
    )
    return {
        "majority_corrected_series": per.filter(
            (pl.col("corrected") > 0.5) & (pl.col("n") >= 3)
        ).height,
        "corrected_rows_agreeing_with_their_series": fixed.filter(
            (pl.col("value") / pl.col("median")).log().abs() <= math.log(JUMP)
        ).height,
        "series_with_a_change_of_scale": off.select(by).unique().height,
    }


def double_counts(table: pl.DataFrame, day: date, splits: pl.DataFrame | None = None) -> int:
    """Issuers whose classes in force on ``day`` still include one that equals
    another or totals the rest (zero after rule 3 of ``as_of``)."""
    rows = as_of(table, day, splits).filter(pl.col("class_id") != "all")
    rows = rows.with_columns((pl.col("sid") // SID_SLOTS).alias("home"))
    rest = pl.col("shares").sum().over("home") - pl.col("shares")
    own = ~pl.col("class_id").is_in(["plain", "NV"]) & pl.col("listed")
    bad = rows.filter(
        (
            (pl.len().over("home") >= 3)
            & ((pl.col("shares") - rest).abs() <= TOTAL_TOLERANCE * pl.col("shares"))
            & ~own
        )
        | (pl.len().over("home", pl.col("shares").round(0)) > 1)
    )
    return bad["home"].n_unique()


def over_the_company_count(
    table: pl.DataFrame, day: date, splits: pl.DataFrame | None = None
) -> pl.DataFrame:
    """Issuers whose classes in force on ``day`` together come to more than
    ``SUM_BAND`` times the company count in force that day: ``home``,
    ``class_sum``, ``company``, ``ratio``, largest first.

    A check from outside rule 3 of ``as_of``: a total or a repeat that the
    rule missed shows here as a ratio near 2. What is left when it works is
    issuers whose cover page counts one class only."""
    home = (pl.col("sid") // SID_SLOTS).cast(pl.Int64).alias("home")
    classes = (
        as_of(table, day, splits)
        .filter(pl.col("class_id") != "all")
        .with_columns(home)
        .group_by("home")
        .agg(pl.col("shares").sum().alias("class_sum"), pl.len().alias("classes"))
    )
    company = as_of(table.filter(pl.col("class_id") == "all"), day, splits).select(
        home, pl.col("shares").alias("company")
    )
    return (
        classes.join(company, on="home")
        .with_columns((pl.col("class_sum") / pl.col("company")).alias("ratio"))
        .filter(pl.col("ratio") > SUM_BAND)
        .sort("class_sum", descending=True)
    )


CHECK_DAYS = (
    date(2011, 6, 30),
    date(2014, 6, 30),
    date(2017, 6, 30),
    date(2020, 6, 30),
    date(2022, 7, 29),
    date(2024, 6, 28),
)


def truncation_differences(
    full: pl.DataFrame, inputs: dict[str, Any], days: tuple[date, ...] = CHECK_DAYS
) -> dict[str, int]:
    """Look-ahead check. For each day, build the table again from inputs cut
    off at that day and compare ``counts_on`` with the full table's: the
    number of securities whose count differs or is present in only one. Zero
    means nothing filed after a day changes what a reader gets for that day.
    ``inputs`` are the keyword arguments of ``assemble``.
    """
    out: dict[str, int] = {}
    filings = inputs["filings"]
    for day in days:
        kept = filings.filter(pl.col("filed") <= day)
        cover = inputs.get("cover")
        cut = {
            **inputs,
            "company_counts": inputs["company_counts"].filter(pl.col("available") <= day),
            "fsds": inputs["fsds"].filter(pl.col("filed") <= day),
            "filings": kept,
            "actions": inputs["actions"].filter(pl.col("ex_date") <= day),
            "cover": None
            if cover is None
            else cover.join(
                kept.select("cik", "accession").unique(), on=["cik", "accession"], how="semi"
            ),
        }
        part = assemble(**cut).table
        cols = ["sid", "shares", "company_shares", "value_shares", "basis"]
        a = counts_on(full, day, split_rows(inputs["actions"])).select(cols)
        b = counts_on(part, day, split_rows(cut["actions"])).select(cols)
        same = a.join(b, on="sid", how="full", coalesce=True, suffix="_cut").filter(
            pl.col("basis").eq_missing(pl.col("basis_cut"))
            & pl.col("shares").eq_missing(pl.col("shares_cut"))
            & pl.col("company_shares").eq_missing(pl.col("company_shares_cut"))
            & pl.col("value_shares").eq_missing(pl.col("value_shares_cut"))
        )
        total = a.join(b, on="sid", how="full", coalesce=True).height
        out[day.isoformat()] = total - same.height
    return out


def share_count_path(layout: Layout) -> Path:
    return layout.shares / "share_count.parquet"


def load(layout: Layout) -> pl.DataFrame:
    """The stored ``share_count`` table, validated. Empty if not built."""
    path = share_count_path(layout)
    if not path.exists():
        return SHARE_COUNT.empty()
    return SHARE_COUNT.validate(pl.read_parquet(path))


def latest_tickers(ticker_map: pl.DataFrame) -> dict[int, str]:
    """Each security's ticker with the latest vendor end date (or any, if none)."""
    rows = ticker_map.sort(["sid", "vendor_end"], nulls_last=False)
    return {int(sid): str(ticker) for sid, ticker in rows.select("sid", "ticker").iter_rows()}


def implied_counts(public_float: pl.DataFrame, prices: pl.LazyFrame) -> pl.DataFrame:
    """``sid``, ``accession``, ``implied``: the public float a filing states
    over the close on the float's day (the last close within ten days before
    it). Shares held by the public, so a floor under the count, for the
    securities that have prices."""
    floats = (
        public_float.filter(pl.col("value") > 0)
        .select("sid", "accession", pl.col("period_end").alias("day"), "value")
        .sort("day")
    )
    closes = (
        prices.filter(pl.col("sid").is_in(floats["sid"].unique().implode()))
        .select("sid", pl.col("date").alias("day"), "close")
        .collect()
        .sort("day")
    )
    return (
        floats.join_asof(closes, on="day", by="sid", tolerance="10d")
        .drop_nulls("close")
        .select("sid", "accession", (pl.col("value") / pl.col("close")).alias("implied"))
    )


def load_classes(layout: Layout) -> set[tuple[int, str]]:
    """``(company id, class label)`` of classes recorded in
    ``curated/classes.json`` as carrying no economic interest. Each entry has
    ``cik``, ``label``, ``role``, and the sentence of the filing relied on."""
    from .store import read_json

    path = layout.curated / "classes.json"
    if not path.exists():
        return set()
    entries: list[dict[str, Any]] = list(read_json(path))  # type: ignore[call-overload]
    return {
        (int(e["cik"]), str(e["label"])) for e in entries if e.get("role") == "no_economic_interest"
    }


def read_inputs(layout: Layout) -> dict[str, Any]:
    """The keyword arguments of ``assemble`` from the stored tables."""
    from . import backfill
    from .build import all_listings

    fsds_files = sorted((layout.sec_cache / "fsds").glob("*_shares.parquet"))
    fsds = (
        pl.concat([pl.read_parquet(p) for p in fsds_files])
        if fsds_files
        else pl.DataFrame(schema=_fsds_schema())
    )
    counts = (
        pl.scan_parquet(layout.fundamentals / "fundamental_pit.parquet")
        .filter(pl.col("concept").is_in(["SharesOutstanding", "PublicFloat"]))
        .collect()
    )
    ticker_map = pl.read_parquet(layout.master / "ticker_map.parquet")
    return {
        "company_counts": counts.filter(pl.col("concept") == "SharesOutstanding"),
        "fsds": fsds,
        "security": pl.read_parquet(layout.master / "security.parquet"),
        "tickers": latest_tickers(ticker_map),
        "listings": {t: row.name for t, row in all_listings(layout).items()},
        "filings": pl.read_parquet(
            layout.sec_cache / "filings.parquet",
            columns=["cik", "accession", "accepted", "form", "filed"],
        ),
        "links": CompanyLinks.load(layout.master / "company_links.json"),
        "actions": backfill.load_actions(layout),
        "cover": load_cover(layout),
        "magnitude": implied_counts(
            counts.filter(pl.col("concept") == "PublicFloat"), backfill.scan_prices(layout)
        ),
        "closes": backfill.scan_prices(layout)
        .filter(~pl.col("source").str.ends_with("suspect_price"))
        .select("sid", "date", "close")
        .collect(),
        "no_economic": load_classes(layout),
    }


def build(layout: Layout, *, check: bool = True) -> dict[str, object]:
    """Build ``share_count`` from the stored tables. Deterministic: the same
    inputs give the same file, and an unchanged result is not rewritten.
    With ``check`` the look-ahead check is run on the stored inputs and its
    result kept in ``stats.json`` beside the invariants."""
    inputs = read_inputs(layout)
    built = assemble(**inputs)
    target = share_count_path(layout)
    changed = not target.exists() or not pl.read_parquet(target).equals(built.table)
    if changed:
        write_parquet(target, built.table)
    write_parquet(layout.shares / "class_map.parquet", built.class_map)
    write_parquet(layout.shares / "ambiguous.parquet", built.ambiguous)
    splits = split_rows(inputs["actions"])
    stats: dict[str, object] = {
        **built.stats,
        "fsds_quarters": len(list((layout.sec_cache / "fsds").glob("*_shares.parquet"))),
        "securities": built.table["sid"].n_unique(),
        "rewritten": changed,
        "invariants": invariants(built.table),
        "double_counts": {
            day.isoformat(): double_counts(built.table, day, splits) for day in CHECK_DAYS
        },
        "classes_over_the_company_count": {
            day.isoformat(): {
                "issuers": over.height,
                "near_twice": over.filter(pl.col("ratio").is_between(1.8, 2.2)).height,
            }
            for day in CHECK_DAYS
            for over in [over_the_company_count(built.table, day, splits)]
        },
    }
    if check:
        stats["truncation_differences"] = truncation_differences(built.table, inputs)
    write_json(layout.shares / "stats.json", stats)
    return stats


def cover_path(layout: Layout) -> Path:
    return layout.sec_cache / "cover_counts.parquet"


def load_cover(layout: Layout) -> pl.DataFrame:
    path = cover_path(layout)
    if not path.exists():
        return pl.DataFrame(schema=COVER_SCHEMA)
    table = pl.read_parquet(path)
    if "unit" not in table.columns:
        table = table.with_columns(pl.lit(None, pl.Float64).alias("unit"))
    return table.select(list(COVER_SCHEMA))


FLOAT_CAP = 3e12  # no public float has been larger
FLOAT_JUMP = 30.0


def plausible_floats(public_float: pl.DataFrame) -> pl.DataFrame:
    """Public floats without the unit errors that can be told at the time: a
    float above ``FLOAT_CAP``, and one more than ``FLOAT_JUMP`` times every
    one of the issuer's three floats before it (a float filed in thousands
    too many: $1,658bn for a company worth $1.7bn)."""
    rows = public_float.filter((pl.col("value") > 0) & (pl.col("value") < FLOAT_CAP)).sort(
        "sid", "available", "period_end"
    )
    earlier = [pl.col("value").shift(k).over("sid") for k in (1, 2, 3)]
    largest = pl.max_horizontal(earlier)
    return rows.filter(largest.is_null() | (pl.col("value") <= FLOAT_JUMP * largest))


def coverage(
    table: pl.DataFrame,
    security: pl.DataFrame,
    public_float: pl.DataFrame,
    splits: pl.DataFrame,
    *,
    tops: tuple[int, ...] = (500, 1500),
    years: tuple[int, int] = (2010, 2026),
    before: pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Share-count coverage of the largest issuers at each 30 June.

    The largest issuers are ranked by the latest public float filed in the
    two years before that day (``public_float``: the ``PublicFloat`` rows of
    ``fundamental_pit``); their common securities listed on the day are the
    population. Returns one row per year (``n<top>``, ``own<top>``: with the
    security's own count, ``any<top>``: with its own or the company's,
    ``before<top>``: with any company-level count filed by then in ``before``,
    the ``SharesOutstanding`` rows of ``fundamental_pit``, which is what a
    reader had before this table; ``before_fresh<top>``: of those, with one
    no older than ``MAX_AGE_DAYS``), and the securities of the widest top
    with no count (``year``, ``sid``)."""
    common = security.filter(pl.col("security_type").is_in(["common", "adr"]))
    floats = plausible_floats(public_float)
    rows: list[dict[str, int]] = []
    missing: list[pl.DataFrame] = []
    for year in range(years[0], years[1] + 1):
        day = date(year, 6, 30)
        alive = common.filter(
            (pl.col("listed") <= day) & (pl.col("delisted").is_null() | (pl.col("delisted") > day))
        ).with_columns((pl.col("sid") // SID_SLOTS).alias("home"))
        latest = (
            floats.filter(
                (pl.col("available") <= day) & (pl.col("period_end") >= date(year - 2, 6, 30))
            )
            .sort("available")
            .unique(subset=["sid"], keep="last")
            .select((pl.col("sid") // SID_SLOTS).alias("home"), pl.col("value").alias("float"))
            .unique(subset=["home"], keep="last")
        )
        ranked = alive.join(latest, on="home").sort(["float", "sid"], descending=[True, False])
        homes = ranked.unique(subset=["home"], keep="first", maintain_order=True)["home"]
        now = counts_on(table, day, splits)
        was = (
            before.filter(pl.col("available") <= day)
            .group_by("sid")
            .agg(pl.col("period_end").max())
            if before is not None
            else None
        )
        row = {"year": year}
        for top in tops:
            members = ranked.filter(pl.col("home").is_in(homes.head(top).implode()))
            seen = members.join(now, on="sid", how="left")
            row[f"n{top}"] = members.height
            row[f"own{top}"] = seen.filter(pl.col("shares").is_not_null()).height
            row[f"any{top}"] = seen.filter(pl.col("value_shares").is_not_null()).height
            if was is not None:
                had = members.join(was, on="sid")
                row[f"before{top}"] = had.height
                row[f"before_fresh{top}"] = had.filter(
                    pl.col("period_end") >= day - timedelta(days=MAX_AGE_DAYS)
                ).height
            if top == max(tops):
                missing.append(
                    seen.filter(pl.col("value_shares").is_null()).select(
                        pl.lit(year).alias("year"), "sid", "home", "float"
                    )
                )
        rows.append(row)
    return pl.DataFrame(rows), pl.concat(missing)


def _coverage_inputs(layout: Layout) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    from . import backfill

    public_float = (
        pl.scan_parquet(layout.fundamentals / "fundamental_pit.parquet")
        .filter(pl.col("concept") == "PublicFloat")
        .collect()
    )
    security = pl.read_parquet(layout.master / "security.parquet")
    return security, public_float, split_rows(backfill.load_actions(layout))


def fetch_cover(layout: Layout, *, max_requests: int = 2000) -> dict[str, object]:
    """Read the cover pages of the large issuers that have no count.

    Targets: issuers among the 1,500 largest by public float at some 30 June
    with a listed common security that has no count in force that day. For
    each, every 10-K and 10-Q with a financial report that has not been read
    yet. One request per filing; the figures (or one empty row for a filing
    with none) are kept in ``sec/cache/cover_counts.parquet``, so a filing is
    never asked for twice. Run ``build shares`` afterwards."""
    from . import edgar, http

    # Judged without what was already read here, so the targets do not move
    # as the pages come in.
    table = load(layout).filter(pl.col("source") != "cover")
    security, public_float, splits = _coverage_inputs(layout)
    _, missing = coverage(table, security, public_float, splits, tops=(1500,))
    homes = missing["home"].unique()
    periods = periods_frame(CompanyLinks.load(layout.master / "company_links.json"))
    filers = (
        periods.with_columns((pl.col("link_sid") // SID_SLOTS).alias("home"))
        .filter(pl.col("home").is_in(homes.implode()))["cik"]
        .to_list()
    )
    ciks = sorted(set(homes.to_list()) | set(filers))
    filings = (
        pl.read_parquet(layout.sec_cache / "filings.parquet")
        .filter(
            pl.col("cik").is_in(ciks) & pl.col("form").is_in(["10-K", "10-Q"]) & pl.col("is_xbrl")
        )
        .sort("cik", "accepted")
    )
    have = load_cover(layout)
    done = set(have.select("cik", "accession").unique().iter_rows())
    todo = [(c, a) for c, a in filings.select("cik", "accession").iter_rows() if (c, a) not in done]
    # Filings read before the page's unit was parsed, with a figure small
    # enough to be in thousands or millions: read once more, first.
    again = sorted(
        set(
            have.filter(pl.col("unit").is_null() & (pl.col("value") < COVER_REREAD))
            .select("cik", "accession")
            .iter_rows()
        )
    )
    todo = again + todo
    reread = 0
    rows: list[dict[str, Any]] = []
    asked = absent = failed = streak = 0

    def save() -> None:
        nonlocal have, rows
        if rows:
            have = pl.concat([have, pl.DataFrame(rows, schema=COVER_SCHEMA)])
            write_parquet(cover_path(layout), have)
            rows = []

    for cik, accession in todo[:max_requests]:
        asked += 1
        try:
            page = edgar.cover_page(cik, accession)
        except (http.TransientError, LookupError):
            # Not recorded: the next run asks again. A run of failures stops the run.
            failed += 1
            streak += 1
            if streak >= 20:
                break
            continue
        streak = 0
        found = edgar.cover_counts(page) if page else []
        unit = edgar.cover_unit(page) if page else 1.0
        if page is None:
            absent += 1
        if (cik, accession) in done:
            reread += 1
            have = have.filter(~((pl.col("cik") == cik) & (pl.col("accession") == accession)))
        row = {"cik": cik, "accession": accession, "unit": unit}
        if not found:
            rows.append({**row, "text": None, "day": None, "value": None})
        for text, day, value in found:
            rows.append({**row, "text": text, "day": day, "value": value})
        if asked % 200 == 0:
            save()
            print(f"cover pages: {asked} of {min(len(todo), max_requests)}", flush=True)
    save()
    return {
        "issuers": len(ciks),
        "filings_wanted": filings.height,
        "requests": asked,
        "read_again_for_the_unit": reread,
        "no_cover_page": absent,
        "failed": failed,
        "left": max(0, len(todo) - asked + failed),
        "figures": have.filter(pl.col("value").is_not_null()).height,
    }


def _fsds_schema() -> dict[str, pl.DataType]:
    from .sec import FSDS_SHARES_SCHEMA

    return FSDS_SHARES_SCHEMA


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["cover"])
    parser.add_argument("--max-requests", type=int, default=2000)
    args = parser.parse_args()
    print(json.dumps(fetch_cover(Layout(), max_requests=args.max_requests)))
