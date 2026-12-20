"""Decisions taken from filings, with their evidence, and how they are applied.

The price vendor's files are the truth about prices but not about events: a
merger arrives as a series that simply stops, a spin-off as a "dividend", a
reorganisation as a jump with no split, another company's history under a
reused symbol. Each such case that has been read against the filings is one
entry in a JSON list under ``data/curated/``. Like the id registry these
files are append-only and live with the data, not in git; every entry names
the filing it rests on.

``actions.json``: an event the vendor does not have (a missing split, a
spin-off with its ratio). Fields: ``sid``, ``ex_date``, ``kind`` and the
``corporate_action`` columns that apply, plus the evidence fields below.

``terminal.json``: how a security that stopped pricing ended. ``kind`` is
``merger_cash`` (``cash``), ``merger_stock`` (``ratio``, ``other_sid`` and
any ``cash``), ``worthless``, or ``delisting`` (``cash``: what a holder could
sell for on the way out). ``ex_date`` is the trading day after the last day the
shares really traded (``last_traded_day``), which must agree with the
completion date the filing states (``completed``). Rows on or after it are
the vendor's quotes of shares that no longer exist: one with no volume is
dropped, one with volume is never dropped but kept under the source
``tiingo:suspect_price``. It replaces the derived last-close delisting row.
``verified`` is true only when the date, the terms and the counterparty
were each checked against the filing (``checked``: a list of those three).

``price_rules.json``: ``sid``, optionally ``symbol`` (the rule then applies
to that vendor symbol's file only, before a security's symbols are joined),
``start``, ``end`` (inclusive, either may be null) and ``rule``: ``drop``
(the rows are not this security: a reused symbol, a predecessor's history)
or ``suspect`` (the close cannot be stood behind; it is kept under the
source ``tiingo:suspect_price``).

``distributions.json``: what a cash amount flagged
``tiingo:suspect_distribution`` (or a vendor split) really was. ``sid``,
``ex_date``, ``kind`` (the vendor row's kind) and ``resolution``:
``special_dividend`` (it was cash: the flag is lifted), ``not_an_event``
(nothing happened on this series: the row is removed), ``per_pre_split``
(the amount is per share before that day's split: it is restated per share
after it), or ``replaced`` (an entry of ``actions.json`` stands in its place:
the row is removed).

A flagged amount with no entry here is settled by one rule
(``confirm_by_price``): if the price fell on the ex-date by between
``CONFIRM_BAND`` of the amount (after that day's split), value did leave
the share. The row becomes a ``return_of_capital`` under the source
``tiingo:distribution_confirmed``: the holder receives the amount and the
basis falls by it, and nothing is taxed as income, which is right for the
usual case (a spin-off the vendor wrote as cash) and an approximation for a
special cash dividend. If the amount is at least the whole price and the
price did not move (within ``REFUTE_MOVE`` of the amount), nothing was paid:
the row is removed as a vendor error. Otherwise it stays flagged.

Evidence fields on every entry: ``form``, ``accession``, ``url``, ``note``
(what the filing says, quoted where possible) and ``verified`` (false while
the reading is still to check against the filing).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from ..schemas import ACTION_PROVENANCE, CORPORATE_ACTION
from . import tiingo
from .store import read_json, write_json
from .tradingdays import next_trading_day, on_or_after, previous_trading_day

FILES = ("actions", "terminal", "price_rules", "distributions")
TERMINAL_KINDS = ("merger_cash", "merger_stock", "worthless", "delisting")
RESOLUTIONS = ("special_dividend", "not_an_event", "per_pre_split", "replaced")
SUSPECT_PRICE = f"{tiingo.SOURCE}:suspect_price"
CONFIRMED_DISTRIBUTION = f"{tiingo.SOURCE}:confirmed_special"
PRICE_CONFIRMED = f"{tiingo.SOURCE}:distribution_confirmed"
CONFIRM_BAND = (0.5, 1.5)
REFUTE_MOVE = 0.1
EVIDENCE = ("form", "accession", "url", "note", "verified")
REQUIRED: dict[str, tuple[str, ...]] = {
    "actions": ("sid", "ex_date", "kind"),
    "terminal": ("sid", "ex_date", "kind"),
    "price_rules": ("sid", "rule"),
    "distributions": ("sid", "ex_date", "kind", "resolution"),
}
KEYS: dict[str, tuple[str, ...]] = {
    "actions": ("sid", "ex_date", "kind"),
    "terminal": ("sid",),
    "price_rules": ("sid", "symbol", "start", "end", "rule"),
    "distributions": ("sid", "ex_date", "kind"),
}


def _day(value: Any) -> date | None:
    return date.fromisoformat(value) if value else None


def _check(name: str, entry: dict[str, Any]) -> None:
    missing = [k for k in REQUIRED[name] if entry.get(k) is None]
    if missing:
        raise ValueError(f"curated {name}: entry lacks {missing}: {entry}")
    if not entry.get("note"):
        raise ValueError(f"curated {name}: entry has no evidence note: {entry}")
    if name == "terminal" and entry["kind"] not in TERMINAL_KINDS:
        raise ValueError(f"curated terminal: kind {entry['kind']!r}")
    if name == "price_rules" and entry["rule"] not in ("drop", "suspect"):
        raise ValueError(f"curated price_rules: rule {entry['rule']!r}")
    if name == "distributions" and entry["resolution"] not in RESOLUTIONS:
        raise ValueError(f"curated distributions: resolution {entry['resolution']!r}")


@dataclass
class Curation:
    """Everything under ``data/curated/``, grouped by security."""

    entries: dict[str, list[dict[str, Any]]] = field(
        default_factory=lambda: {name: [] for name in FILES}
    )

    @staticmethod
    def load(folder: Path) -> Curation:
        out = Curation()
        for name in FILES:
            path = folder / f"{name}.json"
            if not path.exists():
                continue
            raw = read_json(path)
            if not isinstance(raw, list):
                raise ValueError(f"{path}: expected a list")
            for entry in raw:
                _check(name, entry)
            out.entries[name] = list(raw)
        return out

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            if self.entries[name]:
                write_json(folder / f"{name}.json", self.entries[name])

    def add(self, name: str, entry: dict[str, Any]) -> bool:
        """Add an entry, or replace the one with the same key. Returns whether
        anything changed, so adding the same entry twice is a no-op."""
        _check(name, entry)
        key = tuple(entry.get(k) for k in KEYS[name])
        rows = self.entries[name]
        for at, old in enumerate(rows):
            if tuple(old.get(k) for k in KEYS[name]) == key:
                if old == entry:
                    return False
                rows[at] = entry
                return True
        rows.append(entry)
        rows.sort(key=lambda e: json.dumps([e.get(k) for k in KEYS[name]], default=str))
        return True

    def of(self, name: str, sid: int) -> list[dict[str, Any]]:
        return [e for e in self.entries[name] if e["sid"] == sid]

    def sids(self) -> set[int]:
        return {int(e["sid"]) for rows in self.entries.values() for e in rows}

    def fingerprint(self, sid: int) -> str:
        """Changes when, and only when, an entry for this security changes."""
        mine = {name: self.of(name, sid) for name in FILES}
        if not any(mine.values()):
            return ""
        return hashlib.sha256(json.dumps(mine, sort_keys=True).encode()).hexdigest()[:16]


def _action_row(entry: dict[str, Any], source: str) -> dict[str, Any]:
    ex_date = _day(entry["ex_date"])
    assert ex_date is not None
    return {
        "action_id": tiingo.action_id(int(entry["sid"]), ex_date, entry["kind"]),
        "sid": int(entry["sid"]),
        "ex_date": ex_date,
        "pay_date": _day(entry.get("pay_date")),
        "kind": entry["kind"],
        "ratio": entry.get("ratio"),
        "cash": entry.get("cash"),
        "other_sid": entry.get("other_sid"),
        "basis_fraction": entry.get("basis_fraction"),
        "other_price": entry.get("other_price"),
        "source": source,
    }


def _provenance(action_id: int, entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "action_id": action_id,
        "form": entry.get("form"),
        "accession": entry.get("accession"),
        "url": entry.get("url"),
        "note": str(entry["note"]),
        "verified": bool(entry.get("verified", False)),
    }


def source_of(entry: dict[str, Any]) -> str:
    return f"sec:{entry['form']}" if entry.get("form") else "curated"


COUNT_KEYS = (
    "rows_dropped_by_rule",
    "rows_dropped_after_exit",
    "rows_flagged_after_exit",
    "suspect_prices_curated",
    "suspect_prices_bad_print",
    "actions_added",
    "distributions_confirmed",
    "distributions_removed",
    "distributions_restated",
    "distributions_confirmed_by_price",
    "distributions_refuted_by_price",
    "distributions_left_flagged",
)


@dataclass
class Applied:
    prices: pl.DataFrame
    actions: pl.DataFrame
    provenance: list[dict[str, Any]]
    counts: dict[str, int]


# A close with no volume that jumps outside this band and is back inside it,
# against the close before the jump, within ``BAD_PRINT_DAYS`` rows.
BAD_PRINT_BAND = (0.6, 1.7)
BAD_PRINT_DAYS = 3
BACK_BAND = (0.8, 1.25)
THIN_VOLUME, THIN_WINDOW = 0.02, 20


def bad_prints(prices: pl.DataFrame, actions: pl.DataFrame) -> pl.Series:
    """Mask of rows that are quote artefacts by the stated rule.

    A run of one to ``BAD_PRINT_DAYS`` closes, every one with no volume or
    thin volume, that starts with a move outside ``BAD_PRINT_BAND`` and after
    which the close is back within ``BACK_BAND`` of the close before the run,
    with no split, distribution or other action on any day of the run or the
    day after. Thin is at most ``THIN_VOLUME`` of the median volume of the
    ``THIN_WINDOW`` rows before the run: a few hundred shares printed away
    from the market in a name that trades a hundred thousand. A reversal on
    ordinary volume is never flagged by this rule: real spikes reverse too
    (a squeeze, a rumour denied the next day). The row is flagged, not
    dropped. ``prices`` is one security, sorted by date.
    """
    n = prices.height
    flagged = [False] * n
    if n < 3:
        return pl.Series(flagged, dtype=pl.Boolean)
    close = prices["close"].to_list()
    volume = prices["volume"].to_list()
    days = prices["date"].to_list()
    event_days = set(actions["ex_date"].to_list()) if actions.height else set()
    lo, hi = BAD_PRINT_BAND
    at = 1
    while at < n - 1:
        move = close[at] / close[at - 1]
        if lo <= move <= hi or days[at] in event_days:
            at += 1
            continue
        base = close[at - 1]
        before = sorted(v or 0 for v in volume[max(0, at - THIN_WINDOW) : at])
        thin = THIN_VOLUME * before[len(before) // 2]
        for length in range(1, BAD_PRINT_DAYS + 1):
            after = at + length
            if after >= n:
                break
            run = range(at, after)
            if any((volume[k] or 0) > thin or days[k] in event_days for k in run):
                break
            if days[after] in event_days:
                break
            if BACK_BAND[0] <= close[after] / base <= BACK_BAND[1]:
                for k in run:
                    flagged[k] = True
                at = after - 1
                break
        at += 1
    return pl.Series(flagged, dtype=pl.Boolean)


def confirm_by_price(
    sid: int, prices: pl.DataFrame, actions: pl.DataFrame
) -> tuple[pl.DataFrame, list[dict[str, Any]], int, int]:
    """Settle flagged distributions by the ex-date price (module note).
    Returns the events, provenance rows, how many were removed as refuted and
    how many stay flagged."""
    flagged = actions.filter(pl.col("source") == tiingo.SUSPECT_SOURCE)
    if flagged.is_empty():
        return actions, [], 0, 0
    days = prices["date"].to_list()
    close = dict(zip(days, prices["close"].to_list(), strict=True))
    before = dict(zip(days[1:], days[:-1], strict=True))
    splits = {
        d: r
        for d, r in actions.filter(pl.col("kind") == "split").select("ex_date", "ratio").iter_rows()
    }
    settled: dict[int, tuple[int, float]] = {}
    refuted: list[int] = []
    notes: list[dict[str, Any]] = []
    for action_id, ex_date, cash in flagged.select("action_id", "ex_date", "cash").iter_rows():
        if ex_date not in close or ex_date not in before or not cash:
            continue
        carried = close[before[ex_date]] / splits.get(ex_date, 1.0)
        share = (carried - close[ex_date]) / cash
        if cash >= carried and abs(share) < REFUTE_MOVE:
            refuted.append(action_id)
        elif CONFIRM_BAND[0] <= share <= CONFIRM_BAND[1]:
            new_id = tiingo.action_id(sid, ex_date, "return_of_capital")
            settled[action_id] = (new_id, share)
            notes.append(
                {
                    "action_id": new_id,
                    "form": None,
                    "accession": None,
                    "url": None,
                    "note": f"Vendor cash amount of {cash:g} a share, {cash / carried:.0%} of the "
                    f"price; the close fell by {share:.2f} of it on the ex-date. Value left the "
                    "share; spin-off or special dividend was not read from a filing.",
                    "verified": False,
                }
            )
    actions = actions.filter(~pl.col("action_id").is_in(refuted))
    left = flagged.height - len(settled) - len(refuted)
    if not settled:
        return actions, [], len(refuted), left
    hit = pl.col("action_id").is_in(list(settled))
    ids = {old: new for old, (new, _) in settled.items()}
    actions = actions.with_columns(
        pl.when(hit).then(pl.lit("return_of_capital")).otherwise(pl.col("kind")).alias("kind"),
        pl.when(hit).then(pl.lit(PRICE_CONFIRMED)).otherwise(pl.col("source")).alias("source"),
        pl.col("action_id").replace(ids).alias("action_id"),
    )
    return actions, notes, len(refuted), left


def apply_symbol_rules(
    sid: int, symbol: str, prices: pl.DataFrame, actions: pl.DataFrame, curation: Curation
) -> tuple[pl.DataFrame, pl.DataFrame, int]:
    """``drop`` rules that name a ``symbol``: applied to that symbol's own
    file before the security's symbols are joined. Returns prices, events and
    the number of rows dropped."""
    dropped = 0
    for rule in curation.of("price_rules", sid):
        if rule.get("symbol") != symbol or rule["rule"] != "drop":
            continue
        start, end = _day(rule.get("start")) or date.min, _day(rule.get("end")) or date.max
        dropped += prices.filter(pl.col("date").is_between(start, end)).height
        prices = prices.filter(~pl.col("date").is_between(start, end))
        actions = actions.filter(~pl.col("ex_date").is_between(start, end))
    return prices, actions, dropped


def apply_security(
    sid: int, prices: pl.DataFrame, actions: pl.DataFrame, curation: Curation
) -> Applied:
    """One security's stitched prices and vendor events after every stated
    rule and curated entry. Pure. ``prices`` and ``actions`` meet their
    contracts; so do the results. Terminal events are not added here (they
    replace the derived delisting row, which the caller writes)."""
    counts = dict.fromkeys(COUNT_KEYS, 0)
    provenance: list[dict[str, Any]] = []
    prices = prices.sort("date")
    for rule in curation.of("price_rules", sid):
        if rule.get("symbol") and rule["rule"] == "drop":
            continue  # applied to that symbol's file before the join
        start, end = _day(rule.get("start")) or date.min, _day(rule.get("end")) or date.max
        inside = pl.col("date").is_between(start, end)
        if rule["rule"] == "drop":
            counts["rows_dropped_by_rule"] += prices.filter(inside).height
            prices = prices.filter(~inside)
            # An event dated inside rows that are not this security is not its event.
            actions = actions.filter(~pl.col("ex_date").is_between(start, end))
        else:
            counts["suspect_prices_curated"] += prices.filter(inside).height
            prices = prices.with_columns(
                pl.when(inside)
                .then(pl.lit(SUSPECT_PRICE))
                .otherwise(pl.col("source"))
                .alias("source")
            )
    for exit_ in curation.of("terminal", sid):
        ex_date = _day(exit_["ex_date"])
        assert ex_date is not None
        after = pl.col("date") >= ex_date
        traded = after & (pl.col("volume").fill_null(0) > 0)
        counts["rows_dropped_after_exit"] += prices.filter(after & ~traded).height
        counts["rows_flagged_after_exit"] += prices.filter(traded).height
        prices = prices.filter(~after | traded).with_columns(
            pl.when(traded).then(pl.lit(SUSPECT_PRICE)).otherwise(pl.col("source")).alias("source")
        )
        actions = actions.filter(pl.col("ex_date") < ex_date)

    for fix in curation.of("distributions", sid):
        ex_date = _day(fix["ex_date"])
        hit = (pl.col("ex_date") == ex_date) & (pl.col("kind") == fix["kind"])
        found = actions.filter(hit)
        if found.is_empty():
            continue
        action_id = int(found["action_id"][0])
        how = fix["resolution"]
        if how in ("not_an_event", "replaced"):
            actions = actions.filter(~hit)
            counts["distributions_removed"] += 1
            continue
        if how == "special_dividend":
            actions = actions.with_columns(
                pl.when(hit)
                .then(pl.lit(CONFIRMED_DISTRIBUTION))
                .otherwise(pl.col("source"))
                .alias("source")
            )
            counts["distributions_confirmed"] += 1
        else:  # per_pre_split: restate per share after that day's split
            ratio = actions.filter((pl.col("ex_date") == ex_date) & (pl.col("kind") == "split"))
            if ratio.is_empty():
                raise ValueError(f"{sid} {ex_date}: per_pre_split needs a split that day")
            factor = float(ratio["ratio"][0])
            actions = actions.with_columns(
                pl.when(hit).then(pl.col("cash") / factor).otherwise(pl.col("cash")).alias("cash")
            )
            counts["distributions_restated"] += 1
        provenance.append(_provenance(action_id, fix))

    actions, notes, refuted, left = confirm_by_price(sid, prices, actions)
    provenance += notes
    counts["distributions_confirmed_by_price"] += len(notes)
    counts["distributions_refuted_by_price"] += refuted
    counts["distributions_left_flagged"] += left

    extra = [e for e in curation.of("actions", sid)]
    if extra:
        rows = [_action_row(e, source_of(e)) for e in extra]
        added = pl.DataFrame(rows, schema=CORPORATE_ACTION.schema())
        actions = pl.concat(
            [actions.filter(~pl.col("action_id").is_in(added["action_id"].implode())), added]
        )
        provenance += [_provenance(r["action_id"], e) for r, e in zip(rows, extra, strict=True)]
        counts["actions_added"] += len(rows)

    mask = bad_prints(prices, actions) & (prices["source"] != SUSPECT_PRICE)
    if mask.any():
        counts["suspect_prices_bad_print"] += int(mask.sum())
        prices = prices.with_columns(
            pl.when(mask).then(pl.lit(SUSPECT_PRICE)).otherwise(pl.col("source")).alias("source")
        )
    return Applied(prices, actions.sort("sid", "ex_date", "action_id"), provenance, counts)


def last_traded_day(prices: pl.DataFrame, completed: date) -> date | None:
    """The last day with volume on or before the day the filing says the deal
    closed. The vendor goes on printing the final close after a merger, now
    and then with a few shares of volume; those days are not trading days of
    the old shares, and the completion date is what tells them apart."""
    traded = prices.filter((pl.col("volume").fill_null(0) > 0) & (pl.col("date") <= completed))
    return traded["date"].max() if traded.height else None  # type: ignore[return-value]


def exit_day(prices: pl.DataFrame, completed: date) -> tuple[date | None, bool]:
    """The day an exit takes effect (the trading day after the last traded
    day) and whether the price history agrees with the filing: the shares
    last traded on the completion day or the trading day before it."""
    last = last_traded_day(prices, completed)
    if last is None:
        return None, False
    close = on_or_after(completed)
    return next_trading_day(last), previous_trading_day(close) <= last <= close


def terminal_rows(
    curation: Curation, last: pl.DataFrame
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Action rows and their provenance for the curated exits of securities
    that have prices (``last`` has ``sid``)."""
    priced = set(last["sid"].to_list())
    rows, notes = [], []
    for entry in curation.entries["terminal"]:
        if entry["sid"] not in priced:
            continue
        row = _action_row(entry, source_of(entry))
        rows.append(row)
        notes.append(_provenance(row["action_id"], entry))
    return rows, notes


def provenance_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    if not rows:
        return ACTION_PROVENANCE.empty()
    frame = pl.DataFrame(rows, schema=ACTION_PROVENANCE.schema())
    return frame.unique(subset=["action_id"], keep="last").sort("action_id")
