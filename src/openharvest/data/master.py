"""The security master: ``security`` and ``ticker_history``.

Identity is the SEC company id (CIK), never the ticker or the name. A security
id is ``cik * 100 + n``: ``n`` is 0 for the first security registered for the
company and counts up for further ones, in the order they were first
registered. The registry is kept on disk and only ever grows, so an id is
never reused and never changes meaning.

A listed security is registered under its **ticker**. Nothing that can change
from one day's files to the next (the order of the SEC's list, the wording of
an exchange's security name) takes part in the key. A ticker change is an
explicit second key for the same id. A company that changes its CIK in a
reorganisation keeps one id: the old CIK is linked to the new company's
primary security in ``CompanyLinks``, also kept on disk and append-only.

Three kinds of evidence, in order of trust:

1. **Nightly snapshots** of the SEC's company-ticker map (from 2026-12-11):
   an exact record of which company held which ticker on each day.
2. **The price vendor's ticker list**, which gives each symbol's first and
   last price date. For a listed security it extends the history back to the
   first price, under the vendor's current symbol: earlier symbol changes are
   *not* recovered, so before the snapshots the ticker label is the vendor's,
   not necessarily the one used on the day (``link = "confirmed"``).
3. **For dead companies**, whose EDGAR ticker list is empty: the ticker-like
   prefix of their XBRL instance file names (``celg-20181231.xml``), accepted
   only when a vendor row for that symbol has dates that fit the company's
   filing history. This is evidence, not proof: the link stays
   ``provisional`` until the vendor's name for the symbol has been compared
   with the company's names (the price backfill does that).

A vendor row that a listed company holds today is never given to another
company on ticker evidence: subsidiaries file under their parent's prefix.

``docs/data.md`` lists what this leaves unresolved.
"""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from ..schemas import SECURITY, TICKER_HISTORY
from .filings import DELIST_15, DELIST_25, PERIODIC, SUCCESSOR_NOTICE
from .store import read_json, write_json

SID_SLOTS = 100
MAX_CIK = (2**31 - 1) // SID_SLOTS


def primary_sid(cik: int) -> int:
    """The id of the first security registered for a company."""
    if not 0 <= cik <= MAX_CIK:
        raise ValueError(f"CIK {cik} does not fit the security-id scheme")
    return cik * SID_SLOTS


def cik_of(sid: int) -> int:
    return sid // SID_SLOTS


class Registry:
    """Append-only map of ``(cik, key)`` to a security id.

    ``key`` names a security within its company: the ticker for a security
    seen listed, ``""`` for the sole security of a company gone before the
    snapshots began, ``"T:<symbol>"`` for shares cancelled in a
    reorganisation. Several keys may name one id (a ticker change adds the
    new ticker as a second key). Slot 0 goes to the first key registered for
    a company and stays there.
    """

    def __init__(self, entries: Iterable[tuple[int, str, int]] = ()) -> None:
        self._by_key: dict[tuple[int, str], int] = {}
        self._used: dict[int, int] = {}
        self._keys: dict[int, list[str]] = {}
        for cik, key, sid in entries:
            if (cik, key) in self._by_key or cik_of(sid) != cik:
                raise ValueError(f"bad registry entry {(cik, key, sid)}")
            self._by_key[(cik, key)] = sid
            self._keys.setdefault(cik, []).append(key)
            self._used[cik] = max(self._used.get(cik, 0), sid % SID_SLOTS + 1)

    @staticmethod
    def load(path: Path) -> Registry:
        if not path.exists():
            return Registry()
        raw = read_json(path)
        if not isinstance(raw, list):
            raise ValueError(f"{path}: expected a list")
        return Registry((int(e["cik"]), str(e["key"]), int(e["sid"])) for e in raw)

    def save(self, path: Path) -> None:
        # Insertion order within a company is kept: it is the order of registration.
        entries = [
            {"cik": cik, "key": key, "sid": self._by_key[(cik, key)]}
            for cik in sorted(self._keys)
            for key in self._keys[cik]
        ]
        write_json(path, entries)

    def get(self, cik: int, key: str) -> int | None:
        return self._by_key.get((cik, key))

    def keys_of(self, cik: int) -> list[str]:
        """Keys registered for a company, in the order they were registered."""
        return self._keys.get(cik, [])

    def assign(self, cik: int, key: str) -> int:
        """The id for ``(cik, key)``, registering it if new."""
        found = self._by_key.get((cik, key))
        if found is not None:
            return found
        slot = self._used.get(cik, 0)
        if slot >= SID_SLOTS:
            raise ValueError(f"CIK {cik} has more than {SID_SLOTS} securities")
        sid = primary_sid(cik) + slot
        self._by_key[(cik, key)] = sid
        self._keys.setdefault(cik, []).append(key)
        self._used[cik] = slot + 1
        return sid

    def alias(self, cik: int, key: str, sid: int) -> int:
        """Register ``key`` as another name for an id the company already has."""
        found = self._by_key.get((cik, key))
        if found is not None:
            return found
        if cik_of(sid) != cik or sid not in {self._by_key[(cik, k)] for k in self.keys_of(cik)}:
            raise ValueError(f"{sid} is not a registered security of CIK {cik}")
        self._by_key[(cik, key)] = sid
        self._keys[cik].append(key)
        return sid

    def __len__(self) -> int:
        """Number of securities (not keys)."""
        return len(set(self._by_key.values()))


class CompanyLinks:
    """Append-only record of companies that changed CIK: which security each
    CIK reports for, and over which days.

    A holding-company reorganisation gives the same shares a new CIK (Disney
    in 2019, Google in 2015). Two kinds of link, both ``cik -> sid``:

    - ``before``: ``cik`` was replaced before the nightly snapshots began. Its
      facts and earlier tickers belong to ``sid``, the primary security of the
      company that holds its ticker now. ``until`` is the day that company's
      own reports begin: the old CIK often goes on filing as a subsidiary
      (Google Inc. did), and what it files from then on is not counted.
    - ``after``: the snapshots showed a ticker move overnight from a listed
      company to ``cik``, a filer new that day. The security keeps the id it
      was given (``sid``, under the first CIK); ``cik`` reports for it from
      ``until`` on and the first CIK's later filings are not counted.

    Once recorded a link is applied in every later build, whatever the rules
    say then.
    """

    KINDS = ("before", "after")

    def __init__(self, entries: Iterable[tuple[int, int, str, date, str]] = ()) -> None:
        self._links: dict[int, tuple[int, str, date, str]] = {}
        for cik, sid, ticker, until, kind in entries:
            self.add(cik, sid, ticker, until, kind)

    @staticmethod
    def load(path: Path) -> CompanyLinks:
        if not path.exists():
            return CompanyLinks()
        raw = read_json(path)
        if not isinstance(raw, list):
            raise ValueError(f"{path}: expected a list")
        return CompanyLinks(
            (
                int(e["cik"]),
                int(e["sid"]),
                str(e["ticker"]),
                date.fromisoformat(e["until"]),
                str(e["kind"]),
            )
            for e in raw
        )

    def save(self, path: Path) -> None:
        write_json(
            path,
            [
                {
                    "cik": cik,
                    "sid": sid,
                    "ticker": ticker,
                    "until": until.isoformat(),
                    "kind": kind,
                }
                for cik, sid, ticker, until, kind in self.items()
            ],
        )

    def add(self, cik: int, sid: int, ticker: str, until: date, kind: str = "before") -> None:
        if kind not in self.KINDS:
            raise ValueError(f"unknown link kind {kind!r}")
        known = self._links.get(cik)
        if known is not None and known[0] != sid:
            raise ValueError(f"CIK {cik} is already linked to {known[0]}, not {sid}")
        if cik_of(sid) == cik:
            raise ValueError(f"CIK {cik} cannot be linked to itself")
        if sid != primary_sid(cik_of(sid)):
            raise ValueError(f"{sid} is not a company's primary security")
        self._links.setdefault(cik, (sid, ticker, until, kind))

    def get(self, cik: int) -> int | None:
        """The security a linked CIK reports for, following chains."""
        seen = set()
        sid: int | None = None
        while cik in self._links and cik not in seen:
            seen.add(cik)
            sid = self._links[cik][0]
            cik = cik_of(sid)
        return sid

    def home(self, cik: int) -> int:
        """The CIK a company's security ids are numbered under."""
        linked = self.get(cik)
        return cik_of(linked) if linked is not None else cik

    def sid_for(self, cik: int) -> int:
        """The security that company-level facts of ``cik`` attach to."""
        linked = self.get(cik)
        return linked if linked is not None else primary_sid(cik)

    def current(self, home: int) -> int:
        """The CIK that files for the company numbered under ``home`` today."""
        after = [
            (until, cik)
            for cik, (sid, _, until, kind) in self._links.items()
            if kind == "after" and cik_of(sid) == home
        ]
        return max(after)[1] if after else home

    def members(self, home: int) -> list[int]:
        """Every CIK that reports, or reported, for the company under ``home``."""
        return [home, *(cik for cik in sorted(self._links) if self.home(cik) == home)]

    def periods(self) -> list[tuple[int, int, date | None, date | None]]:
        """``(cik, sid, not_before, not_after)`` for every CIK whose filings
        count only for part of time or for another company's security. A
        filing counts if it was accepted on or after ``not_before`` and before
        ``not_after``."""
        out: list[tuple[int, int, date | None, date | None]] = []
        handovers: dict[int, list[tuple[date, int]]] = {}
        for cik, (sid, _, until, kind) in sorted(self._links.items()):
            if kind == "before":
                out.append((cik, self.sid_for(cik), None, until))
            else:
                handovers.setdefault(cik_of(sid), []).append((until, cik))
        for home, changes in sorted(handovers.items()):
            changes.sort()
            sid = self.sid_for(home)
            if home not in self._links:
                out.append((home, sid, None, changes[0][0]))
            for (since, cik), following in zip(changes, [*changes[1:], None], strict=True):
                out.append((cik, sid, since, following[0] if following else None))
        return sorted(out)

    def items(self) -> list[tuple[int, int, str, date, str]]:
        return [(cik, *link) for cik, link in sorted(self._links.items())]

    def __contains__(self, cik: int) -> bool:
        return cik in self._links

    def __len__(self) -> int:
        return len(self._links)


# --- reading the nightly snapshots -------------------------------------------------


@dataclass(frozen=True)
class SecMapDay:
    """The SEC company-ticker map as published on one day, in file order."""

    day: date
    rows: tuple[tuple[int, str, str, str | None], ...]  # (cik, name, ticker, exchange)


def snapshot_day(path: Path) -> date:
    return date.fromisoformat(path.name[:10])


def read_sec_map(path: Path) -> SecMapDay:
    doc = json.loads(path.read_text(encoding="utf-8"))
    at = {name: doc["fields"].index(name) for name in ("cik", "name", "ticker", "exchange")}
    rows = tuple(
        (int(r[at["cik"]]), str(r[at["name"]]), str(r[at["ticker"]]).upper(), r[at["exchange"]])
        for r in doc["data"]
        if r[at["ticker"]]
    )
    return SecMapDay(snapshot_day(path), rows)


def sec_style(symbol: str) -> str:
    """Exchange-file and vendor symbols in the SEC's style: ``BRK.B`` -> ``BRK-B``,
    ``BAC$B`` and ``BAC-P-B`` -> ``BAC-PB``."""
    symbol = symbol.upper().strip()
    symbol = symbol.replace("$", "-P").replace(".", "-")
    return re.sub(r"-P-(?=\w)", "-P", symbol)


@dataclass(frozen=True)
class Listing:
    """One row of a Nasdaq Trader symbol directory."""

    ticker: str  # SEC style
    name: str
    etf: bool
    exchange: str


EXCHANGE_CODES = {
    "A": "NYSE American",
    "N": "NYSE",
    "P": "NYSE Arca",
    "Z": "Cboe BZX",
    "V": "IEX",
    "Q": "Nasdaq",
}


def read_listings(nasdaq_text: str | None, other_text: str | None) -> dict[str, Listing]:
    """Listed symbols by SEC-style ticker, from the two directory files of one day."""
    from ..collect import parse_symbol_directory

    out: dict[str, Listing] = {}
    for row in parse_symbol_directory(nasdaq_text) if nasdaq_text else []:
        if row["Test Issue"] == "Y":
            continue
        ticker = sec_style(row["Symbol"])
        out[ticker] = Listing(ticker, row["Security Name"], row["ETF"] == "Y", "Nasdaq")
    for row in parse_symbol_directory(other_text) if other_text else []:
        if row["Test Issue"] == "Y":
            continue
        ticker = sec_style(row["ACT Symbol"])
        exchange = EXCHANGE_CODES.get(row["Exchange"], row["Exchange"])
        out[ticker] = Listing(ticker, row["Security Name"], row["ETF"] == "Y", exchange)
    return out


@dataclass(frozen=True)
class VendorRow:
    """One row of the price vendor's ticker list."""

    symbol: str  # as the vendor writes it; this is what the API is asked for
    exchange: str
    asset_type: str
    currency: str
    start: date
    end: date

    @property
    def ticker(self) -> str:
        return sec_style(self.symbol)


def read_vendor_list(path: Path) -> list[VendorRow]:
    """Rows of a stored ``supported_tickers.zip`` that have a price history."""
    with zipfile.ZipFile(path) as archive:
        text = archive.read(archive.namelist()[0]).decode("utf-8")
    rows = []
    for row in csv.DictReader(io.StringIO(text)):
        if not (row["startDate"] and row["endDate"] and row["ticker"]):
            continue
        rows.append(
            VendorRow(
                row["ticker"].upper(),
                row["exchange"],
                row["assetType"],
                row["priceCurrency"],
                date.fromisoformat(row["startDate"][:10]),
                date.fromisoformat(row["endDate"][:10]),
            )
        )
    return rows


# --- classification ----------------------------------------------------------------

CLASS_LABEL = re.compile(r"\bClass ([A-Z]\d?|\d)\b")


def class_label(name: str | None) -> str | None:
    """``Alphabet Inc. - Class C Capital Stock`` -> ``C``."""
    found = CLASS_LABEL.search(name or "")
    return found.group(1) if found else None


def security_type(name: str | None, etf: bool, ticker: str) -> str:
    """Kind of security from its exchange-file name, and from the ticker's shape
    when the name does not say (one exchange file gives only the company's
    name, ``Visa Inc.``, for its common stock) or there is no name
    (over-the-counter symbols are not in the exchange files).

    Depositary shares are ``adr`` unless the ticker is shaped like a preferred
    (``TFC-PI``, ``WAFDP``): banks list preferred series as depositary shares.
    """
    if etf:
        return "etf"
    root, _, suffix = ticker.partition("-")
    preferred_shape = suffix.startswith("P") or (len(root) == 5 and not suffix and root[-1] == "P")
    if name:
        low = name.lower()
        words = set(re.findall(r"[a-z]+", low))
        if words & {"warrant", "warrants"}:
            return "warrant"
        if words & {"unit", "units"}:
            return "unit"
        if words & {"right", "rights"}:
            return "other"
        if words & {"preferred", "pfd", "preference"}:
            return "preferred"
        if words & {"notes", "note", "debentures", "debenture", "bonds", "bond"} or "% " in low:
            return "other"
        if "depositary" in low or words & {"ads", "adr", "adrs"}:
            return "preferred" if preferred_shape else "adr"
        if words & {"common", "ordinary", "class", "shares", "stock"}:
            return "common"
        if words & {"trust", "fund", "etn", "certificates", "securities", "strats"}:
            return "other"
        # A bare company name: the ticker's shape decides, as for no name.
    if suffix.startswith("P"):
        return "preferred"
    if suffix in ("WT", "W", "WS"):
        return "warrant"
    if suffix in ("U", "UN"):
        return "unit"
    if suffix in ("R", "RT"):
        return "other"
    if len(root) == 5 and not suffix:
        return {"W": "warrant", "U": "unit", "P": "preferred", "R": "other", "Y": "adr"}.get(
            root[-1], "common"
        )
    return "common"


def shown_type(kind: str, named: bool, sibling_listed: bool) -> str:
    """The type a security row carries, given its issuer's other lines.

    A symbol with no exchange listing (over the counter) that the ticker's
    shape alone made ``common`` is ``other`` when the same issuer has common
    or depositary shares listed on an exchange: such a second line is a
    preferred series, a note or a when-issued line far more often than a
    second class of common, and nothing says which. It keeps its id; only
    the type differs.
    """
    return "other" if kind == "common" and not named and sibling_listed else kind


# Legal forms and filler words that say nothing about which company a name is.
# Words that tell companies apart (Bancorp, Trust, Fund, REIT) are not here.
NAME_NOISE = {
    "INC",
    "INCORPORATED",
    "CORP",
    "CORPORATION",
    "CO",
    "COMPANY",
    "LTD",
    "LIMITED",
    "PLC",
    "LLC",
    "LP",
    "HOLDINGS",
    "HOLDING",
    "GROUP",
    "THE",
    "NV",
    "SA",
    "AG",
    "AND",
    "OF",
    "COMMON",
    "STOCK",
    "SHARES",
    "ORDINARY",
}
SHARE_CLASS = re.compile(r"\b(?:CLASS|CL|SERIES)\s+([A-Z]\d?|\d)\b")


def name_tokens(name: str) -> list[str]:
    """The words of a company name that identify it, in order, upper case.

    EDGAR's state and status tags (``/DE/``, ``/NEW/``), the price vendor's
    trailing ``- New`` and a share-class designation are removed along with
    legal forms.
    """
    cleaned = re.sub(r"/[A-Z]{2,3}/?", " ", name.upper())
    cleaned = re.sub(r"\s-\s*NEW\s*$", " ", cleaned)  # the vendor's tag for reissued shares
    cleaned = SHARE_CLASS.sub(" ", cleaned)
    cleaned = cleaned.replace("&", " AND ").replace("'", "").replace(".", "")
    return [t for t in re.findall(r"[A-Z0-9]+", cleaned) if t not in NAME_NOISE]


def name_class(name: str) -> str | None:
    """``Liberty Media Corp Class A`` -> ``A``; None when no class is named."""
    found = SHARE_CLASS.search(name.upper())
    return found.group(1) if found else None


def names_match(vendor_name: str, company_names: Iterable[str]) -> bool:
    """Whether a vendor's name for a symbol names the company.

    After dropping legal forms, filler words and class designations, the two
    names must be the same words in the same order. One extra word on either
    side is a different company more often than not (First Financial Corp and
    First Financial Bancorp; American Capital and American Capital Agency), or
    another security of the company (a preferred share, a warrant). If both
    names carry a share class the classes must agree. Deliberately strict: a
    wrong match attaches another company's prices, a missed match only leaves
    a gap that is counted. The dates are checked separately, before a name is
    ever compared (``_fits_last``, ``_fits_former``) and again on the
    downloaded history.
    """
    mine = name_tokens(vendor_name)
    if not mine:
        return False
    my_class = name_class(vendor_name)
    for other in company_names:
        if name_tokens(other) != mine:
            continue
        their_class = name_class(other)
        if my_class is None or their_class is None or my_class == their_class:
            return True
    return False


def vendor_name_fits(vendor_name: str, symbol: str, company_names: Iterable[str]) -> bool:
    """Whether the vendor's name for a symbol is this company's common stock.

    The names must match word for word, which already rules out a preferred
    share, warrant or unit of the company (their names carry extra words)
    without rejecting a company whose own name has such a word (Unit Corp).
    """
    del symbol  # the name decides; the vendor names most common stock by company name alone
    return names_match(vendor_name, company_names)


# --- the build ---------------------------------------------------------------------

TICKER_MAP_SCHEMA: dict[str, pl.DataType] = {
    "sid": pl.Int32(),
    "ticker": pl.String(),
    "symbol": pl.String(),  # what to ask the price vendor for; null if it has no row
    "vendor_start": pl.Date(),
    "vendor_end": pl.Date(),
    "method": pl.String(),  # snapshot | instance_prefix | former_ticker | old_shares
    # confirmed: identity checked (a snapshot, or the vendor's name matches the company)
    # provisional: ticker evidence and dates fit, name not yet compared; used
    # candidate: a possible bankruptcy symbol, dates fit; not used until the name is compared
    # rejected: the vendor's name for the symbol is another company's; not used
    "status": pl.String(),
    "shadowed": pl.Boolean(),  # a later vendor row reuses the symbol, so the API serves that one
}

SUCCESSOR_SCHEMA: dict[str, pl.DataType] = {
    "old_cik": pl.Int64(),
    "new_cik": pl.Int64(),
    "ticker": pl.String(),
    "applied": pl.Boolean(),  # the old CIK is linked to the new company's primary security
    "reason": pl.String(),  # why, or why not
}


@dataclass
class MasterInputs:
    companies: pl.DataFrame  # filings.COMPANY_SCHEMA
    filings: pl.DataFrame  # filings.FILING_SCHEMA
    prefixes: pl.DataFrame  # filings.instance_prefixes
    sec_maps: list[SecMapDay]  # nightly snapshots, any order
    listings: dict[str, Listing]  # each ticker's latest row in the exchange directories
    vendor: list[VendorRow]  # latest vendor ticker list
    vendor_names: dict[str, str] = field(
        default_factory=dict
    )  # symbol -> vendor's name, if fetched
    stale_days: int = 540  # no filing for this long and no live ticker: treated as gone
    # Shares cancelled in a reorganisation whose symbol the vendor carries on
    # into the new shares: ``(company id, vendor symbol, last day of the old
    # shares)``. From ``master/cancelled_shares.json``, each with its filing.
    # A fourth member names the security that held the symbol before (another
    # company's, whose days the vendor files under the symbol's new holder).
    cancelled: list[tuple[int, str, date, int | None]] = field(default_factory=list)
    # (sid, the day it really ended, why, [(ticker, first day, last day)]):
    # securities that traded on after the last price row the vendor can serve.
    continued: list[tuple[int, date | None, str, list[tuple[str, date, date]]]] = field(
        default_factory=list
    )


@dataclass
class Master:
    security: pl.DataFrame
    ticker_history: pl.DataFrame
    ticker_map: pl.DataFrame
    successor_candidates: pl.DataFrame
    stats: dict[str, int]


def summarize_filings(filings: pl.DataFrame) -> pl.DataFrame:
    """Per company: the dates the delisting logic needs."""
    base = pl.col("form").str.replace(r"/A$", "")
    is_8k = base == "8-K"
    return filings.group_by("cik").agg(
        pl.col("filed").filter(base.is_in(PERIODIC)).min().alias("first_periodic"),
        pl.col("filed").filter(base.is_in(PERIODIC)).max().alias("last_periodic"),
        pl.col("filed").filter(base.is_in(DELIST_25)).max().alias("last_25"),
        pl.col("filed").filter(base.is_in(DELIST_25)).alias("all_25"),
        pl.col("filed").filter(base.is_in(DELIST_15)).max().alias("last_15"),
        pl.col("filed").filter(base.is_in(SUCCESSOR_NOTICE)).alias("successor_notices"),
        pl.col("filed")
        .filter(is_8k & pl.col("items").str.contains("1.03", literal=True))
        .alias("bankruptcy_8k"),
        pl.col("filed")
        .filter(
            is_8k
            & (
                pl.col("items").str.contains("5.01", literal=True)
                | pl.col("items").str.contains("2.01", literal=True)
            )
        )
        .alias("control_8k"),
    )


def delist_reason(
    delisted: date,
    bankruptcy_8k: list[date],
    control_8k: list[date],
    last_25: date | None,
    last_15: date | None,
    *,
    bankruptcy_symbol: bool = False,
) -> str:
    """Why a security stopped trading, from 8-K items and delisting forms.

    ``bankrupt``: an 8-K reported a bankruptcy or receivership (item 1.03) from
    three years before to one year after the last trading day. Checked first,
    because a reorganisation also reports a change of control.
    ``acquired``: an 8-K reported a completed acquisition or change of control
    (item 2.01 or 5.01) within 45 days of the last trading day.
    ``bankrupt`` again: the last symbol was a bankruptcy symbol (five letters
    ending in Q) and a bankruptcy was reported at any earlier time; such shares
    can trade over the counter for years before they are cancelled.
    ``voluntary``: deregistered (Form 15) with no exchange delisting (Form 25).
    ``other``: none of these. Liquidations are not told apart.
    """
    if any(
        delisted - timedelta(days=3 * 365) <= d <= delisted + timedelta(days=365)
        for d in bankruptcy_8k
    ):
        return "bankrupt"
    if any(abs((d - delisted).days) <= 45 for d in control_8k):
        return "acquired"
    if bankruptcy_symbol and any(d <= delisted for d in bankruptcy_8k):
        return "bankrupt"
    if last_15 is not None and last_25 is None:
        return "voluntary"
    return "other"


def _follow_cik_changes(sec_maps: list[SecMapDay], links: CompanyLinks) -> list[SecMapDay]:
    """Spot companies whose CIK changed between two snapshots, record the
    link, and return the snapshots with every CIK replaced by the one its
    security ids are numbered under.

    The mark is a ticker that one listed company held yesterday and that a
    filer never seen in the map before holds today, the first company (and
    any CIK already standing in for it) having left the map.
    """
    out: list[SecMapDay] = []
    holder: dict[str, int] | None = None
    known: set[int] = set()
    for snap in sorted(sec_maps, key=lambda s: s.day):
        today: dict[str, int] = {}
        for cik, _, ticker, _ in snap.rows:
            today.setdefault(ticker, cik)
        present = set(today.values())
        if holder is not None:
            took: dict[int, dict[int, str]] = {}
            for ticker, cik in today.items():
                before = holder.get(ticker)
                if cik in known or cik in links or before is None or before == cik:
                    continue
                took.setdefault(cik, {}).setdefault(before, ticker)
            for cik, olds in sorted(took.items()):
                if len(olds) != 1:
                    continue
                ((old, ticker),) = olds.items()
                if any(links.home(c) == old for c in present if c != cik):
                    continue  # the first company is still listed: not a replacement
                links.add(cik, primary_sid(old), ticker, snap.day, "after")
        out.append(SecMapDay(snap.day, tuple((links.home(c), n, t, e) for c, n, t, e in snap.rows)))
        holder = {t: links.home(c) for t, c in today.items()}
        known |= present
    return out


def _live_assignments(
    inputs: MasterInputs, registry: Registry
) -> tuple[dict[tuple[int, str], tuple[date, date]], dict[int, dict[str, object]]]:
    """Walk the snapshots in date order, giving every (company, ticker) seen an id.

    A ticker is the registry key, so neither the order of the SEC's list nor
    an exchange's wording can move an id. When exactly one of a company's
    tickers disappears from one snapshot to the next and exactly one new one
    appears, that is a ticker change: the new ticker becomes a second key of
    the same id. Any other new ticker is a new security.

    Returns the first and last day each (sid, ticker) was seen, and per sid the
    attributes from the last snapshot it appeared in.
    """
    seen: dict[tuple[int, str], tuple[date, date]] = {}
    attrs: dict[int, dict[str, object]] = {}
    previous: dict[int, list[str]] | None = None
    for snap in sorted(inputs.sec_maps, key=lambda s: s.day):
        by_cik: dict[int, list[tuple[str, str, str | None]]] = {}
        for cik, name, ticker, exchange in snap.rows:
            if all(ticker != t for t, _, _ in by_cik.get(cik, [])):
                by_cik.setdefault(cik, []).append((ticker, name, exchange))
        for cik, rows in by_cik.items():
            kinds = {}
            for ticker, _, _ in rows:
                listing = inputs.listings.get(ticker)
                kinds[ticker] = security_type(
                    listing.name if listing else None, bool(listing and listing.etf), ticker
                )
            tickers = [t for t, _, _ in rows]
            new = [t for t in tickers if registry.get(cik, t) is None]
            before = (previous or {}).get(cik, [])
            vanished = [t for t in before if t not in tickers]
            if previous is not None and len(new) == 1 and len(vanished) == 1:
                old_sid = registry.get(cik, vanished[0])
                gone_listing = inputs.listings.get(vanished[0])
                gone_kind = security_type(
                    gone_listing.name if gone_listing else None,
                    bool(gone_listing and gone_listing.etf),
                    vanished[0],
                )
                # Only a share's ticker is renamed; a preferred series or warrant
                # that goes as another arrives is a new security.
                shares = ("common", "adr", "etf")
                if old_sid is not None and kinds[new[0]] in shares and gone_kind in shares:
                    registry.alias(cik, new[0], old_sid)  # a ticker change
                    new = []
            # First registration: the first common share, depositary share or fund
            # in the SEC's order takes slot 0. Decided once; later days cannot move it.
            new.sort(key=lambda t: kinds[t] not in ("common", "adr", "etf"))
            for ticker in new:
                dead_era = registry.get(cik, "")
                if dead_era is not None and all(k == "" for k in registry.keys_of(cik)):
                    # Known only as a company without a ticker until now.
                    registry.alias(cik, ticker, dead_era)
                else:
                    registry.assign(cik, ticker)
            for ticker, name, exchange in rows:
                sid = registry.get(cik, ticker)
                assert sid is not None
                listing = inputs.listings.get(ticker)
                first, _ = seen.get((sid, ticker), (snap.day, snap.day))
                seen[(sid, ticker)] = (first, snap.day)
                attrs[sid] = {
                    "cik": cik,
                    "share_class": (class_label(listing.name) if listing else None)
                    if len(rows) > 1
                    else None,
                    "name": name,
                    "security_type": shown_type(
                        kinds[ticker],
                        listing is not None,
                        any(
                            t != ticker and kinds[t] in ("common", "adr") and t in inputs.listings
                            for t, _, _ in rows
                        ),
                    ),
                    "exchange": (listing.exchange if listing else None) or exchange,
                }
        previous = {cik: [t for t, _, _ in rows] for cik, rows in by_cik.items()}
    return seen, attrs


# A company replaced by the holder of its ticker was still filing within this
# many days of the new company's first periodic report...
SUCCESSOR_GAP_DAYS = 200
# ...had been filing for at least this long before it...
SUCCESSOR_HISTORY_DAYS = 180
# ...and "stopped" means its last periodic report is no later than this after it.
SUCCESSOR_OVERLAP_DAYS = 100


def _successor_reason(
    old: dict[str, Any] | None, switch: date | None, row: VendorRow | None
) -> str | None:
    """None if the old company can have been replaced, at ``switch``, by the
    company that holds its ticker now; otherwise why not.

    ``switch`` is the first periodic report of the new company (or, further
    back along a chain, of the company already linked to it).
    """
    first, last = (old or {}).get("first_periodic"), (old or {}).get("last_periodic")
    if first is None or last is None:
        return "the old company filed no periodic report"
    if switch is None:
        return "the new company filed no periodic report"
    if last < switch - timedelta(days=SUCCESSOR_GAP_DAYS):
        return "the old company stopped filing long before the new one began"
    if first > switch - timedelta(days=SUCCESSOR_HISTORY_DAYS):
        return "began reporting after the new company did (a subsidiary or affiliate)"
    if row is None:
        return "no price history for the ticker"
    if row.start > switch - timedelta(days=SUCCESSOR_HISTORY_DAYS):
        return "the ticker's price history begins at the switch (newly listed shares)"
    return None


def _link_successors(
    candidates: list[tuple[int, int, str]],
    summary: dict[int, dict[str, Any]],
    prefix_first: dict[tuple[int, str], date],
    live_row_of: dict[str, VendorRow],
    registry: Registry,
    links: CompanyLinks,
    stats: dict[str, int],
    names_of: Callable[[int], list[str]],
) -> list[dict[str, object]]:
    """Decide which candidate predecessors are linked, and record why for each.

    For each listed company, step back in time: the one company that was
    reporting under its ticker when its own reports began is its predecessor;
    then the one before that, and so on. Where more than one company was
    reporting under the ticker at a switch (a parent and its subsidiaries),
    the one whose reports stop there is taken; if that does not single one
    out, nothing is linked.
    """
    by_new: dict[int, list[tuple[int, str]]] = {}
    for old_cik, new_cik, ticker in candidates:
        by_new.setdefault(new_cik, []).append((old_cik, ticker))
    out: list[dict[str, object]] = []
    for new_cik, olds in sorted(by_new.items()):
        notices: list[date] = list((summary.get(new_cik) or {}).get("successor_notices") or [])
        direct_switch = (summary.get(new_cik) or {}).get("first_periodic")

        def same_company(
            old_cik: int,
            switch: date,
            new_cik: int = new_cik,
            notices: list[date] = notices,
            direct_switch: date | None = direct_switch,
        ) -> bool:
            if any(
                "".join(name_tokens(a)) == "".join(name_tokens(b)) != ""
                for a in names_of(old_cik)
                for b in names_of(new_cik)
            ):
                return True
            # The notice comes with the reorganisation, shortly before the new
            # company's first report. It vouches only for the direct predecessor.
            return switch == direct_switch and any(
                switch - timedelta(days=SUCCESSOR_GAP_DAYS) <= d <= switch + timedelta(days=30)
                for d in notices
            )

        reasons: dict[tuple[int, str], str | None] = {}
        pending = sorted(set(olds))
        for old_cik, ticker in pending:
            known = links.get(old_cik)
            if known is not None:
                reasons[(old_cik, ticker)] = (
                    None if cik_of(known) == new_cik else "linked earlier to another company"
                )
        switch = (summary.get(new_cik) or {}).get("first_periodic")
        # Resume the walk where an earlier build left it: behind every company
        # already linked to this one, whether or not it is a candidate today.
        linked_starts = [
            (summary.get(old) or {}).get("first_periodic")
            for old, sid, _, _, kind in links.items()
            if kind == "before" and cik_of(sid) == new_cik
        ]
        if switch is not None and any(d is not None for d in linked_starts):
            switch = min([switch, *(d for d in linked_starts if d is not None)])
        while True:
            open_ = [c for c in pending if c not in reasons]
            fits: list[tuple[int, str]] = []
            why_not: dict[tuple[int, str], str] = {}
            for old_cik, ticker in open_:
                why = _successor_reason(summary.get(old_cik), switch, live_row_of.get(ticker))
                used_from = prefix_first.get((old_cik, ticker))
                if (
                    why is None
                    and switch is not None
                    and used_from is not None
                    and used_from >= switch + timedelta(days=SUCCESSOR_OVERLAP_DAYS)
                ):
                    why = "used the ticker only after the new company began (a subsidiary)"
                if why is None and switch is not None and not same_company(old_cik, switch):
                    # A ticker reissued to an unrelated company while the old one
                    # was still filing looks the same by dates alone.
                    why = "names differ and the new company filed no successor notice"
                if why is None:
                    fits.append((old_cik, ticker))
                else:
                    why_not[(old_cik, ticker)] = why
            assert switch is not None or not fits
            stops = [
                c
                for c in fits
                if switch is not None
                and summary[c[0]]["last_periodic"]
                <= switch + timedelta(days=SUCCESSOR_OVERLAP_DAYS)
            ]
            chosen = stops if len({c[0] for c in stops}) == 1 else fits
            if len({c[0] for c in chosen}) != 1 or switch is None:
                for c in fits:
                    why_not[c] = "more than one company reported under the ticker at the switch"
                reasons.update(why_not)
                break
            old_cik = chosen[0][0]
            new_keys = registry.keys_of(new_cik)
            links.add(old_cik, registry.assign(new_cik, new_keys[0]), chosen[0][1], switch)
            for c in open_:
                if c[0] == old_cik:
                    reasons[c] = None
            switch = summary[old_cik]["first_periodic"]
        for old_cik, ticker in pending:
            why = reasons[(old_cik, ticker)]
            out.append(
                {
                    "old_cik": old_cik,
                    "new_cik": new_cik,
                    "ticker": ticker,
                    "applied": why is None,
                    "reason": why or "reported under the ticker until the new company began",
                }
            )
    listed = {(row["old_cik"], row["new_cik"]) for row in out if row["applied"]}
    for old_cik, sid, ticker, _, kind in links.items():
        if kind == "before" and (old_cik, cik_of(sid)) not in listed:
            out.append(
                {
                    "old_cik": old_cik,
                    "new_cik": cik_of(sid),
                    "ticker": ticker,
                    "applied": True,
                    "reason": "linked by an earlier build",
                }
            )
    return out


TRUST = {"snapshot": 0, "confirmed": 1, "provisional": 2}
Interval = tuple[str, date, date | None, int, str]  # ticker, start, end, sid, link


def _resolve_intervals(intervals: list[Interval], stats: dict[str, int]) -> list[Interval]:
    """Make a ticker mean one security on any day.

    A better-evidenced interval keeps its days: what the SEC's map showed
    beats a vendor history with a checked owner, which beats one still
    unchecked. Between two of the same standing the later one takes over
    from its start (the earlier listing ended, whatever the vendor's last
    date says).
    """
    far = date.max
    by_ticker: dict[str, list[Interval]] = {}
    for item in intervals:
        by_ticker.setdefault(item[0], []).append(item)
    out: list[Interval] = []
    for ticker in sorted(by_ticker):
        kept: list[Interval] = []
        for level in sorted({TRUST[i[4]] for i in by_ticker[ticker]}):
            same = sorted(
                (i for i in by_ticker[ticker] if TRUST[i[4]] == level),
                key=lambda i: (i[1], i[3]),
            )
            tier: list[Interval] = []
            for item in same:
                _, start, end, sid, link = item
                if end is not None and end < start:
                    stats["ticker_intervals_dropped"] += 1
                    continue
                resumed: Interval | None = None
                if tier:
                    _, p_start, p_end, p_sid, p_link = tier[-1]
                    if (p_end or far) >= start:
                        if start <= p_start:
                            stats["ticker_intervals_dropped"] += 1
                            continue
                        tier[-1] = (ticker, p_start, start - timedelta(days=1), p_sid, p_link)
                        stats["ticker_intervals_clipped"] += 1
                        if p_end is None and end is not None:
                            # Still listed today: it has the ticker again once
                            # the interruption ends.
                            resumed = (ticker, end + timedelta(days=1), None, p_sid, p_link)
                tier.append(item)
                if resumed is not None:
                    tier.append(resumed)
            # Cut out the days that better evidence already covers.
            for _, start, end, sid, link in tier:
                pieces: list[tuple[date, date]] = [(start, end or far)]
                for _, k_start, k_end, _, _ in kept:
                    k_last = k_end or far
                    cut: list[tuple[date, date]] = []
                    for lo, hi in pieces:
                        if k_last < lo or k_start > hi:
                            cut.append((lo, hi))
                            continue
                        if lo < k_start:
                            cut.append((lo, k_start - timedelta(days=1)))
                        if k_last < hi:
                            cut.append((k_last + timedelta(days=1), hi))
                    pieces = cut
                if pieces != [(start, end or far)]:
                    stats["ticker_intervals_clipped" if pieces else "ticker_intervals_dropped"] += 1
                out.extend((ticker, lo, None if hi == far else hi, sid, link) for lo, hi in pieces)
            kept.extend(tier)
    return sorted(out, key=lambda i: (i[0], i[1]))


# Days with no listing between two symbols of one company before the second is
# taken to be newly issued shares, not a renamed listing.
REISSUE_GAP_DAYS = 180


@dataclass(frozen=True)
class _Claim:
    """A company's claim on a vendor row, from one piece of ticker evidence."""

    cik: int
    row: VendorRow
    evidence: int  # filings that used the prefix
    exact: bool  # the symbol is the prefix itself (or prefix + Q), not a longer Q symbol
    last: bool  # the row is the company's last listing, not an earlier one


def _reissued(row: VendorRow, later: list[tuple[date, str]], bankruptcies: list[date]) -> bool:
    """Whether the next listing after ``row`` is newly issued shares.

    True when the row ends around a bankruptcy and the company's next symbol
    starts more than ``REISSUE_GAP_DAYS`` later and is not a bankruptcy symbol.
    A bankruptcy symbol that follows is the same shares, however late the
    vendor's history for it begins.
    """
    following = [(start, symbol) for start, symbol in later if start > row.end]
    if not following or not any(
        b - timedelta(days=30) <= row.end <= b + timedelta(days=3 * 365) for b in bankruptcies
    ):
        return False
    start, symbol = following[0]
    same_case = len(symbol) == 5 and symbol.endswith("Q")
    return not same_case and (start - row.end).days > REISSUE_GAP_DAYS


def _fits_last(row: VendorRow, dates: dict[str, Any], last_filed: date) -> bool:
    """Whether a vendor row can be the last listing of a company that is gone.

    Either its prices stop within 60 days before to 45 days after one of the
    company's Form 25 delisting notices, or they start before the last
    periodic report and run to within 200 days of it. A five-letter symbol
    ending in Q (a company in bankruptcy, traded over the counter) may trade on
    for years. Any other symbol must stop within 45 days of the last delisting
    form, or within 400 days of the last filing when there is none; a row that
    runs on past that belongs to a later owner of the symbol.
    """
    for form_25 in dates.get("all_25") or []:
        if form_25 - timedelta(days=60) <= row.end <= form_25 + timedelta(days=45):
            return True
    last_periodic = dates.get("last_periodic")
    if last_periodic is None:
        return False
    if row.end < last_periodic - timedelta(days=200):
        return False
    if row.symbol.endswith("Q") and len(row.symbol) == 5:
        # The vendor may start a Q symbol's history only when it moved over the counter.
        return row.start <= last_filed
    if row.start >= last_periodic:
        return False
    forms = [d for d in (dates.get("last_25"), dates.get("last_15")) if d is not None]
    last_delist = max(forms) if forms else None
    limit = (
        last_delist + timedelta(days=45)
        if last_delist is not None and last_delist >= last_periodic - timedelta(days=200)
        else last_filed + timedelta(days=400)
    )
    return row.end <= limit


def _fits_former(row: VendorRow, evidence: dict[str, Any], bankruptcies: list[date]) -> bool:
    """Whether an ended vendor row can be an earlier ticker (or cancelled shares)
    of a company: its prices overlap the time the company's filings used that
    prefix, and stop no later than 400 days after the last such filing. A Q
    symbol may run on for three years after a bankruptcy filing."""
    first, last = evidence["first"], evidence["last"]
    if not (row.start <= last and row.end >= first - timedelta(days=30)):
        return False
    if row.end <= last + timedelta(days=400):
        return True
    return row.symbol.endswith("Q") and any(
        b <= row.end <= b + timedelta(days=3 * 365) for b in bankruptcies
    )


def build(inputs: MasterInputs, registry: Registry, links: CompanyLinks | None = None) -> Master:
    """Build the master. Registers new ids in ``registry`` and new company
    links in ``links`` (the caller saves both)."""
    links = links if links is not None else CompanyLinks()
    known_links = len(links)
    inputs = replace(inputs, sec_maps=_follow_cik_changes(inputs.sec_maps, links))
    latest_day = max((s.day for s in inputs.sec_maps), default=None)
    first_day = min((s.day for s in inputs.sec_maps), default=None)
    vendor_end = max((r.end for r in inputs.vendor), default=None)
    by_symbol: dict[str, list[VendorRow]] = {}
    for row in inputs.vendor:
        by_symbol.setdefault(row.symbol, []).append(row)
    by_ticker: dict[str, list[VendorRow]] = {}
    for row in inputs.vendor:
        by_ticker.setdefault(row.ticker, []).append(row)

    def shadowed(row: VendorRow) -> bool:
        return any(o is not row and o.start > row.end for o in by_symbol[row.symbol])

    stats = {
        "live_securities": 0,
        "dead_companies": 0,
        "dead_mapped": 0,
        "dead_unmapped": 0,
        "dead_shadowed": 0,
        "old_share_securities": 0,
        "cancelled_shares_not_found": 0,
        "symbol_days_returned_to_earlier_holder": 0,
        "listings_continued": 0,
        "vendor_rows_contested": 0,
        "ticker_intervals_clipped": 0,
        "ticker_intervals_dropped": 0,
        "listed_after_delisted_nulled": 0,
        "live_rows_refused_to_other_companies": 0,
        "successor_links": 0,
        "successor_links_new": 0,
        "cik_changes_seen_in_snapshots": 0,
    }

    seen, attrs = _live_assignments(inputs, registry)
    summary = {row["cik"]: row for row in summarize_filings(inputs.filings).iter_rows(named=True)}
    company = {row["cik"]: row for row in inputs.companies.iter_rows(named=True)}

    securities: dict[int, dict[str, object]] = {}
    intervals: list[Interval] = []
    maps: list[dict[str, object]] = []
    live_row_holder: dict[int, int] = {}  # id of a vendor row a listed company holds -> its CIK
    live_row_of: dict[str, VendorRow] = {}  # ticker held today -> its vendor row

    # 1. Securities seen in the nightly snapshots.
    live_ciks: set[int] = set()
    live_tickers_by_cik: dict[int, set[str]] = {}
    spans_by_sid: dict[int, list[tuple[str, date, date]]] = {}
    for (sid, ticker), (first, last) in seen.items():
        spans_by_sid.setdefault(sid, []).append((ticker, first, last))
    for sid, spans in sorted(spans_by_sid.items()):
        info = attrs[sid]
        cik = int(info["cik"])  # type: ignore[call-overload]
        current = any(last == latest_day for _, _, last in spans)
        if current:
            live_ciks.add(cik)
        listed: date | None = None
        for ticker, first, last in sorted(spans, key=lambda s: s[1]):
            start = first
            rows = [
                r
                for r in by_ticker.get(ticker, [])
                if vendor_end and r.end >= vendor_end - timedelta(days=10)
            ]
            live_row = rows[-1] if rows else None
            if live_row is not None and first == first_day and live_row.start < first:
                # The vendor's history, back-labelled with today's symbol. The
                # security is right; the label may not be the ticker of the day.
                start = live_row.start
                intervals.append((ticker, start, first - timedelta(days=1), sid, "confirmed"))
            if last == latest_day:
                live_tickers_by_cik.setdefault(cik, set()).add(ticker)
                if live_row is not None:
                    live_row_holder[id(live_row)] = cik
                    live_row_of[ticker] = live_row
            intervals.append((ticker, first, None if last == latest_day else last, sid, "snapshot"))
            listed = start if listed is None else min(listed, start)
            maps.append(
                {
                    "sid": sid,
                    "ticker": ticker,
                    "symbol": live_row.symbol if live_row else None,
                    "vendor_start": live_row.start if live_row else None,
                    "vendor_end": live_row.end if live_row else None,
                    "method": "snapshot",
                    "status": "confirmed",
                    "shadowed": False,
                }
            )
        last_seen = max(last for _, _, last in spans)
        facts = company.get(cik, {})
        securities[sid] = {
            "sid": sid,
            "cik": cik,
            "share_class": info["share_class"],
            "name": facts.get("name") or info["name"],
            "security_type": info["security_type"],
            "sic": facts.get("sic"),
            "exchange": info["exchange"],
            "listed": listed,
            # A ticker that left the SEC's map after the snapshots began: the last
            # day seen is the best date known until a delisting form says more.
            "delisted": None if current else last_seen,
            "delist_reason": None if current else "other",
        }
        stats["live_securities"] += current

    # 2. Vendor rows claimed through ticker evidence: the last listing of a
    #    company gone before the snapshots began, and earlier tickers or
    #    cancelled shares of any company.
    today = latest_day or max(
        (c["last_filed"] for c in company.values() if c["last_filed"]), default=date(2000, 1, 1)
    )
    prefixes: dict[int, list[dict[str, Any]]] = {}
    for prefix_row in inputs.prefixes.iter_rows(named=True):
        prefixes.setdefault(prefix_row["cik"], []).append(prefix_row)
    # Over-the-counter symbols of bankrupt companies: five letters ending in Q,
    # beginning with the old ticker (JCP -> JCPNQ, EK -> EKDKQ).
    q_rows: dict[str, list[VendorRow]] = {}
    for row in inputs.vendor:
        if len(row.symbol) == 5 and row.symbol.endswith("Q") and row.symbol.isalpha():
            for k in range(1, 4):
                q_rows.setdefault(row.symbol[:k], []).append(row)
    live_holder = {t: cik for cik, tickers in live_tickers_by_cik.items() for t in tickers}
    snapshot_ciks = {int(a["cik"]) for a in attrs.values()}  # type: ignore[call-overload]
    used_live = {
        (cik_of(int(m["sid"])), m["symbol"])  # type: ignore[call-overload]
        for m in maps
        if m["symbol"] is not None
    }

    def names_of(cik: int) -> list[str]:
        facts = company.get(cik)
        if facts is None:
            return []
        return [facts["name"], *(f["name"] for f in json.loads(facts["former_names"]))]

    def names_of_company(home: int) -> list[str]:
        return [name for cik in links.members(home) for name in names_of(cik)]

    # 2a. Companies replaced by the one that holds their ticker today. A
    #     reorganisation gives the same shares a new CIK; the old CIK then has no
    #     security of its own. Walked from the most recent backwards so that a
    #     chain of replacements links up.
    candidates: list[tuple[int, int, str]] = []
    for cik in sorted(company):
        if cik in snapshot_ciks or links.home(cik) in snapshot_ciks:
            continue
        for evidence in prefixes.get(cik, []):
            holder = live_holder.get(str(evidence["prefix"]))
            if holder is not None and holder != cik:
                candidates.append((cik, holder, str(evidence["prefix"])))
    prefix_first = {
        (cik, str(e["prefix"])): e["first"] for cik, rows in prefixes.items() for e in rows
    }
    successors = _link_successors(
        candidates, summary, prefix_first, live_row_of, registry, links, stats, names_of
    )
    stats["successor_links"] = len(links)
    stats["cik_changes_seen_in_snapshots"] = sum(kind == "after" for *_, kind in links.items())
    stats["successor_links_new"] = len(links) - known_links

    def carried_by(cik: int) -> int | None:
        """The company that took over ``cik``, if it was replaced."""
        sid = links.get(cik)
        return cik_of(sid) if sid is not None else None

    def ended(row: VendorRow) -> bool:
        return vendor_end is None or row.end < vendor_end - timedelta(days=10)

    claims: dict[int, list[_Claim]] = {}
    for cik, facts in sorted(company.items()):
        dates = summary.get(cik)
        if not dates or facts["last_filed"] is None:
            continue
        gone = cik not in snapshot_ciks and carried_by(cik) is None
        bankruptcies: list[date] = list(dates["bankruptcy_8k"] or [])
        for evidence in prefixes.get(cik, []):
            prefix = str(evidence["prefix"])
            exact = list(by_symbol.get(prefix, []))
            if len(prefix) == 4:
                exact += by_symbol.get(prefix + "Q", [])
            loose = q_rows.get(prefix, []) if len(prefix) < 4 and bankruptcies else []
            for row, is_exact in [(r, True) for r in exact] + [(r, False) for r in loose]:
                if row.asset_type != "Stock" or row.currency != "USD":
                    continue
                if (cik, row.symbol) in used_live:
                    continue
                if live_row_holder.get(id(row), cik) != cik:
                    # A listed company holds this row today. A subsidiary files
                    # under its parent's prefix; that does not make the ticker its own.
                    stats["live_rows_refused_to_other_companies"] += 1
                    continue
                is_last = gone and _fits_last(row, dates, facts["last_filed"])
                if not is_last and not (ended(row) and _fits_former(row, evidence, bankruptcies)):
                    continue
                if not is_exact and not any(
                    row.start - timedelta(days=90) <= b <= row.end for b in bankruptcies
                ):
                    continue
                claims.setdefault(id(row), []).append(
                    _Claim(cik, row, int(evidence["n"]), is_exact, is_last)
                )
    won: dict[int, list[tuple[_Claim, str]]] = {}
    for contenders in claims.values():
        judged = []
        for claim in contenders:
            name = inputs.vendor_names.get(claim.row.symbol)
            if shadowed(claim.row) or name is None:
                status = "provisional" if claim.exact else "candidate"
            else:
                fits = vendor_name_fits(
                    name, claim.row.symbol, names_of_company(links.home(claim.cik))
                )
                status = "confirmed" if fits else "rejected"
            judged.append((claim, status))
        usable = [j for j in judged if j[1] in ("confirmed", "provisional")]
        if len({j[0].cik for j in usable}) > 1:
            stats["vendor_rows_contested"] += 1
        best = max(
            usable,
            key=lambda j: (j[1] == "confirmed", j[0].last, j[0].evidence, -j[0].cik),
            default=None,
        )
        for claim, status in judged:
            if status in ("candidate", "rejected") or (best is not None and claim is best[0]):
                # Earlier tickers of a replaced company belong to its successor.
                owner = carried_by(claim.cik) or claim.cik
                won.setdefault(owner, []).append((claim, status))

    for cik, facts in sorted(company.items()):
        if carried_by(cik) is not None:
            continue  # no security of its own: see CompanyLinks
        dates = summary.get(cik) or {}
        gone = cik not in snapshot_ciks
        judged_rows = sorted(won.get(cik, []), key=lambda j: (j[0].row.start, j[0].row.symbol))
        bankruptcies = list(dates.get("bankruptcy_8k") or [])
        # A listing that stops at a bankruptcy and is followed, after a gap, by a
        # later listing of the same company is the old shares, not the last
        # listing (Frontier: FTR to April 2020, FYBR from May 2021). A symbol
        # change during the case has no gap and stays one security.
        later = sorted(
            (c.row.start, c.row.symbol) for c, s in judged_rows if s in ("confirmed", "provisional")
        )

        judged_rows = [
            (replace(c, last=False) if c.last and _reissued(c.row, later, bankruptcies) else c, s)
            for c, s in judged_rows
        ]
        usable_rows = [(c, s) for c, s in judged_rows if s in ("confirmed", "provisional")]
        live_keys = registry.keys_of(cik)
        primary: int | None = (
            registry.get(cik, live_keys[0]) if cik in snapshot_ciks and live_keys else None
        )
        last_rows = [c.row for c, _ in usable_rows if c.last]
        if gone:
            if facts["last_filed"] is None:
                continue
            stale = (today - facts["last_filed"]).days > inputs.stale_days
            if (
                not judged_rows
                and not stale
                and not dates.get("last_25")
                and not dates.get("last_15")
            ):
                # Still filing, never seen with a ticker, no delisting form: not a
                # listed company (a private filer, a fund, a subsidiary). No security.
                continue
            stats["dead_companies"] += 1
            existing = registry.keys_of(cik)
            primary = registry.assign(cik, existing[0] if existing else "")
            still_quoted = any(not ended(r) for r in last_rows)
            if last_rows:
                stats["dead_mapped"] += 1
                delisted: date | None = None if still_quoted else max(r.end for r in last_rows)
            else:
                stats["dead_unmapped"] += 1
                delisted = (
                    dates.get("last_25")
                    or dates.get("last_15")
                    or dates.get("last_periodic")
                    or facts["last_filed"]
                )
            reason = None
            if delisted is not None:
                reason = delist_reason(
                    delisted,
                    bankruptcies,
                    list(dates.get("control_8k") or []),
                    dates.get("last_25"),
                    dates.get("last_15"),
                    bankruptcy_symbol=any(
                        len(r.symbol) == 5 and r.symbol.endswith("Q") for r in last_rows
                    ),
                )
            securities[primary] = {
                "sid": primary,
                "cik": cik,
                "share_class": None,
                "name": facts["name"],
                "security_type": "common" if facts["entity_type"] == "operating" else "other",
                "sic": facts["sic"],
                "exchange": last_rows[-1].exchange if last_rows else None,
                "listed": min((r.start for r in last_rows), default=None),
                "delisted": delisted,
                "delist_reason": reason,
            }
        assert primary is not None
        later_end = max(
            (r.end for r in last_rows),
            default=None if gone else date.max,
        )
        for claim, status in judged_rows:
            row = claim.row
            hidden = shadowed(row)
            sid = primary
            method = "instance_prefix" if claim.last else "former_ticker"
            use = status in ("confirmed", "provisional")
            cancelled = (
                not claim.last
                and later_end is not None
                and later_end > row.end
                and any(
                    b - timedelta(days=30) <= row.end <= b + timedelta(days=3 * 365)
                    for b in bankruptcies
                )
                # The same shares moving to their bankruptcy symbol (SGMO to SGMOQ).
                and not any(
                    symbol == row.symbol + "Q" and 0 < (start - row.end).days <= 30
                    for start, symbol in later
                )
            )
            if use and cancelled:
                # Shares cancelled in a reorganisation; the company went on with new
                # ones. A separate security under the same company.
                sid = registry.assign(cik, f"T:{row.symbol}")
                method = "old_shares"
                stats["old_share_securities"] += 1
                securities[sid] = {
                    "sid": sid,
                    "cik": cik,
                    "share_class": "old",
                    "name": facts["name"],
                    "security_type": "common",
                    "sic": facts["sic"],
                    "exchange": row.exchange,
                    "listed": row.start,
                    "delisted": row.end,
                    "delist_reason": "bankrupt",
                }
            if use:
                stats["dead_shadowed"] += hidden
                open_ended = claim.last and not ended(row)
                intervals.append(
                    (
                        row.ticker,
                        row.start,
                        None if open_ended else row.end,
                        sid,
                        "confirmed" if status == "confirmed" else "provisional",
                    )
                )
                if not cancelled and sid in securities:
                    listed_so_far = securities[sid]["listed"]
                    if listed_so_far is None or row.start < listed_so_far:  # type: ignore[operator]
                        securities[sid]["listed"] = row.start
            maps.append(
                {
                    "sid": sid,
                    "ticker": row.ticker,
                    "symbol": row.symbol,
                    "vendor_start": row.start,
                    "vendor_end": row.end,
                    "method": method,
                    "status": status,
                    "shadowed": hidden,
                }
            )

    # 3. A ticker means one security on any day; better evidence keeps its days.
    clean = _resolve_intervals(intervals, stats)

    # 4. One vendor row that holds two securities, so the rule above cannot
    # see the break. (a) Shares cancelled under a symbol that went on to the
    # new shares: the old shares get their own security, as Frontier's do; the
    # security that was there keeps its id and is the new shares from the next
    # day. (b) A symbol that passed to another company in a merger, whose
    # earlier days the vendor files under the new holder (``earlier``: the
    # security that held it before): those days go back to that security.
    for cik, symbol, last_day, earlier in sorted(inputs.cancelled, key=lambda c: c[:3]):
        hits = [
            at
            for at, m in enumerate(maps)
            if m["symbol"] == symbol
            and int(str(m["sid"])) // SID_SLOTS == cik
            and m["method"] not in ("old_shares", "earlier_holder")
            and isinstance(m["vendor_start"], date)
            and m["vendor_start"] <= last_day
        ]
        found = len(hits) == 1 and int(str(maps[hits[0]]["sid"])) in securities
        if not found or (earlier is not None and earlier not in securities):
            stats["cancelled_shares_not_found"] += 1
            continue
        mapped = maps[hits[0]]
        new_sid = int(str(mapped["sid"]))
        next_day = last_day + timedelta(days=1)
        was = securities[new_sid]
        still = mapped["vendor_end"]
        goes_on = isinstance(still, date) and still > last_day
        if earlier is None:
            old_sid = registry.assign(cik, f"T:{symbol}")
            securities[old_sid] = {
                **was,
                "sid": old_sid,
                "share_class": "old",
                "security_type": "common",
                "delisted": last_day,
                "delist_reason": "bankrupt",
            }
            was["listed"] = next_day
            stats["old_share_securities"] += 1
            method = "old_shares"
        else:
            old_sid = earlier
            securities[old_sid]["listed"] = mapped["vendor_start"]
            securities[old_sid]["delisted"] = last_day
            securities[old_sid]["exchange"] = securities[old_sid]["exchange"] or was["exchange"]
            others = [
                m["vendor_start"]
                for m in maps
                if m["sid"] == new_sid and m is not mapped and isinstance(m["vendor_start"], date)
            ]
            was["listed"] = min([*others, next_day])
            stats["symbol_days_returned_to_earlier_holder"] += 1
            method = "earlier_holder"
        maps.append({**mapped, "sid": old_sid, "vendor_end": last_day, "method": method})
        if goes_on:
            mapped["vendor_start"] = next_day
        else:
            del maps[hits[0]]
        split: list[Interval] = []
        for ticker, start, end, sid, link in clean:
            if sid != new_sid or ticker != mapped["ticker"] or start > last_day:
                split.append((ticker, start, end, sid, link))
            elif end is not None and end <= last_day:
                split.append((ticker, start, end, old_sid, link))
            else:
                split.append((ticker, start, last_day, old_sid, link))
                split.append((ticker, next_day, end, sid, link))
        clean = split

    # 5. Securities that went on trading after the last price row the vendor
    #    can serve (their later symbol was reissued to another company). Each
    #    is recorded with the filing that ends it; the tickers it traded under
    #    in those years take those days from whoever holds the symbol now.
    for sid, ends, why, tickers in inputs.continued:
        if sid not in securities:
            continue
        securities[sid]["delisted"] = ends
        securities[sid]["delist_reason"] = why if ends is not None else None
        stats["listings_continued"] += 1
        for ticker, start, end in tickers:
            kept: list[Interval] = []
            for other, a, b, holder, link in clean:
                if other != ticker or holder == sid or a > end or (b is not None and b < start):
                    kept.append((other, a, b, holder, link))
                    continue
                if a < start:
                    kept.append((other, a, start - timedelta(days=1), holder, link))
                if b is None or b > end:
                    kept.append((other, end + timedelta(days=1), b, holder, link))
            clean = [*kept, (ticker, start, end, sid, "confirmed")]

    for record in securities.values():
        # The filer of today, where the snapshots showed the CIK change.
        numbered_under = int(record["cik"])  # type: ignore[call-overload]
        filer = links.current(numbered_under)
        if filer != numbered_under:
            record["cik"] = filer
            record["name"] = (company.get(filer) or {}).get("name") or record["name"]
            record["sic"] = (company.get(filer) or {}).get("sic") or record["sic"]
        listed_on, delisted_on = record["listed"], record["delisted"]
        if listed_on is not None and delisted_on is not None and delisted_on < listed_on:  # type: ignore[operator]
            record["listed"] = None
            stats["listed_after_delisted_nulled"] += 1

    security = SECURITY.conform(
        pl.DataFrame(list(securities.values()), schema=SECURITY.schema(), orient="row")
        if securities
        else SECURITY.empty()
    )
    history = TICKER_HISTORY.conform(
        pl.DataFrame(clean, schema=["ticker", "start", "end", "sid", "link"], orient="row").cast(
            TICKER_HISTORY.schema()  # type: ignore[arg-type]
        )
        if clean
        else TICKER_HISTORY.empty()
    )
    ticker_map = pl.DataFrame(maps, schema=TICKER_MAP_SCHEMA).sort("sid", "ticker", "vendor_start")
    return Master(
        security,
        history,
        ticker_map,
        pl.DataFrame(successors, schema=SUCCESSOR_SCHEMA)
        .unique(subset=["old_cik", "new_cik", "ticker"], keep="first", maintain_order=True)
        .sort("old_cik", "new_cik", "ticker"),
        stats,
    )


def lookup(ticker_history: pl.DataFrame, ticker: str, day: date) -> int | None:
    """The security a ticker meant on a day, or None. Never ambiguous: the
    contract forbids two securities sharing a ticker on one day."""
    hit = ticker_history.filter(
        (pl.col("ticker") == ticker.upper())
        & (pl.col("start") <= day)
        & (pl.col("end").is_null() | (pl.col("end") >= day))
    )
    if hit.height > 1:
        raise ValueError(f"{ticker} on {day} matches {hit.height} securities")
    return int(hit["sid"][0]) if hit.height else None
