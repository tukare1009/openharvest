"""Company and filing tables extracted from EDGAR ``submissions.zip``.

One pass over the archive, one company at a time, produces two tables kept
under ``data/sec/cache/``:

- ``companies``: one row per SEC company id with its current name, former
  names, SIC code, entity type and current tickers.
- ``filings``: the filings needed downstream. Every filing that carries XBRL
  (to give each reported fact its acceptance time), periodic reports, the
  delisting forms 25 and 15, and 8-Ks that report a bankruptcy, a completed
  acquisition, a delisting notice or a change of control.

Acceptance times in the archive are UTC. A time of exactly midnight New York
is EDGAR's placeholder for "time not recorded" and is flagged, not trusted.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from datetime import date, datetime
from pathlib import Path
from typing import Any

import polars as pl

from . import sec

PERIODIC = ("10-K", "10-Q", "20-F", "40-F", "10-KT", "10-QT", "10-K405", "10-KSB", "10-QSB")
DELIST_25 = ("25", "25-NSE")
DELIST_15 = ("15-12B", "15-12G", "15-15D", "15F-12B", "15F-12G", "15F-15D")
# A successor issuer's notice that it has taken over another registrant's
# registration: the mark of a reorganisation that changes the CIK.
SUCCESSOR_NOTICE = ("8-K12B", "8-K12G3", "8-K15D5")
EVENT_ITEMS = ("1.03", "2.01", "3.01", "5.01")
INSTANCE = re.compile(r"^([a-z]{1,6})-\d{8}")

COMPANY_SCHEMA: dict[str, pl.DataType] = {
    "cik": pl.Int64(),
    "name": pl.String(),
    "former_names": pl.String(),  # JSON list of {"name", "from", "to"}
    "sic": pl.Int32(),
    "entity_type": pl.String(),
    "category": pl.String(),
    "tickers": pl.List(pl.String()),
    "exchanges": pl.List(pl.String()),
    "first_filed": pl.Date(),
    "last_filed": pl.Date(),
}

FILING_SCHEMA: dict[str, pl.DataType] = {
    "cik": pl.Int64(),
    "accession": pl.String(),
    "form": pl.String(),
    "filed": pl.Date(),
    "accepted": pl.Datetime("us", "UTC"),
    "items": pl.String(),
    "prefix": pl.String(),  # ticker-like start of the XBRL instance name, when present
    "is_xbrl": pl.Boolean(),
}


def base_form(form: str) -> str:
    """``10-K/A`` -> ``10-K``."""
    return form.removesuffix("/A")


def _wanted_filing(form: str, items: str, is_xbrl: bool) -> bool:
    base = base_form(form)
    if is_xbrl or base in PERIODIC + DELIST_25 + DELIST_15 + SUCCESSOR_NOTICE:
        return True
    return base == "8-K" and any(code in items for code in EVENT_ITEMS)


def filing_rows(cik: int, block: dict[str, Any]) -> Iterator[tuple[Any, ...]]:
    """Rows of one filing list (the ``recent`` block or an overflow file)."""
    count = len(block["accessionNumber"])
    items = block.get("items") or [""] * count
    xbrl = block.get("isXBRL") or [0] * count
    docs = block.get("primaryDocument") or [""] * count
    for i in range(count):
        form = block["form"][i]
        if not _wanted_filing(form, items[i] or "", bool(xbrl[i])):
            continue
        found = INSTANCE.match(docs[i] or "")
        yield (
            cik,
            block["accessionNumber"][i],
            form,
            block["filingDate"][i],
            block["acceptanceDateTime"][i],
            items[i] or "",
            found.group(1).upper() if found else None,
            bool(xbrl[i]),
        )


def _span(blocks: Iterable[dict[str, Any]]) -> tuple[str | None, str | None]:
    dates = [d for block in blocks for d in block["filingDate"] if d]
    return (min(dates), max(dates)) if dates else (None, None)


def extract(path: Path, wanted: set[int] | None) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Read ``submissions.zip`` once. Returns ``(companies, filings)``."""
    companies: dict[int, dict[str, Any]] = {}
    spans: dict[int, list[tuple[str | None, str | None]]] = {}
    rows: list[tuple[Any, ...]] = []
    for cik, name, doc in sec.iter_members(path, wanted, overflow=True):
        if "-submissions-" in name:
            block = doc
        else:
            block = doc["filings"]["recent"]
            sic = doc.get("sic") or ""
            companies[cik] = {
                "cik": cik,
                "name": doc.get("name") or "",
                "former_names": json.dumps(
                    [
                        {
                            "name": f.get("name"),
                            "from": (f.get("from") or "")[:10],
                            "to": (f.get("to") or "")[:10],
                        }
                        for f in doc.get("formerNames") or []
                    ]
                ),
                "sic": int(sic) if sic.isdigit() else None,
                "entity_type": doc.get("entityType") or "",
                "category": doc.get("category") or "",
                "tickers": [t.upper() for t in doc.get("tickers") or []],
                "exchanges": [e or "" for e in doc.get("exchanges") or []],
            }
        spans.setdefault(cik, []).append(_span([block]))
        rows.extend(filing_rows(cik, block))
    for cik, company in companies.items():
        firsts = [a for a, _ in spans.get(cik, []) if a]
        lasts = [b for _, b in spans.get(cik, []) if b]
        company["first_filed"] = date.fromisoformat(min(firsts)) if firsts else None
        company["last_filed"] = date.fromisoformat(max(lasts)) if lasts else None
    company_frame = pl.DataFrame(list(companies.values()), schema=COMPANY_SCHEMA).sort("cik")
    raw = pl.DataFrame(
        rows,
        schema={**FILING_SCHEMA, "filed": pl.String(), "accepted": pl.String()},
        orient="row",
    )
    filing_frame = (
        raw.with_columns(
            pl.col("filed").str.to_date("%Y-%m-%d"),
            pl.col("accepted")
            .str.slice(0, 19)
            .str.to_datetime("%Y-%m-%dT%H:%M:%S", time_unit="us", strict=False)
            .dt.replace_time_zone("UTC"),
        )
        .unique(subset=["cik", "accession"], keep="first", maintain_order=True)
        .sort("cik", "filed", "accession")
    )
    return company_frame, filing_frame


def placeholder_time(accepted: pl.Expr) -> pl.Expr:
    """True where an acceptance time is exactly midnight in New York."""
    local = accepted.dt.convert_time_zone("America/New_York")
    return (local.dt.hour() == 0) & (local.dt.minute() == 0) & (local.dt.second() == 0)


def parse_fsds_sub(text: str) -> pl.DataFrame:
    """Filing list of one Financial Statement Data Set: who filed what, when,
    under which name, and the XBRL instance file name."""
    lines = text.splitlines()
    header = lines[0].split("\t")
    need = ("adsh", "cik", "name", "form", "filed", "accepted", "instance")
    at = {name: header.index(name) for name in need}
    rows = []
    for line in lines[1:]:
        cells = line.split("\t")
        if len(cells) < len(header):
            continue
        found = INSTANCE.match(cells[at["instance"]])
        rows.append(
            (
                int(cells[at["cik"]]),
                cells[at["adsh"]],
                cells[at["name"]],
                cells[at["form"]],
                datetime.strptime(cells[at["filed"]], "%Y%m%d").date(),
                found.group(1).upper() if found else None,
            )
        )
    return pl.DataFrame(
        rows,
        schema={
            "cik": pl.Int64(),
            "accession": pl.String(),
            "name": pl.String(),
            "form": pl.String(),
            "filed": pl.Date(),
            "prefix": pl.String(),
        },
        orient="row",
    )


def instance_prefixes(filings: pl.DataFrame, fsds: pl.DataFrame | None) -> pl.DataFrame:
    """Per company, each ticker-like instance-name prefix it used: how often,
    first and last filing date. Evidence for a dead company's ticker; not proof."""
    parts = [filings.select("cik", "accession", "filed", "prefix")]
    if fsds is not None and fsds.height:
        parts.append(fsds.select("cik", "accession", "filed", "prefix"))
    return (
        pl.concat(parts)
        .filter(pl.col("prefix").is_not_null())
        .unique(subset=["cik", "accession"])
        .group_by("cik", "prefix")
        .agg(
            pl.len().alias("n"),
            pl.col("filed").min().alias("first"),
            pl.col("filed").max().alias("last"),
        )
        .sort("cik", "prefix")
    )
