"""Small hand-made inputs for the data-stream tests. Nothing here is vendor data:
companies, tickers and numbers are invented, shaped like the real files."""

from __future__ import annotations

import io
import json
import zipfile
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from openharvest.data import filings as filings_mod
from openharvest.data.master import Listing, MasterInputs, SecMapDay, VendorRow

D = date.fromisoformat
LIST_END = D("2026-12-18")


def company(
    cik: int,
    name: str,
    *,
    former: tuple[str, ...] = (),
    last_filed: str,
    sic: int = 3570,
    entity_type: str = "operating",
    first_filed: str = "2005-01-10",
) -> dict[str, Any]:
    return {
        "cik": cik,
        "name": name,
        "former_names": json.dumps([{"name": n, "from": "", "to": ""} for n in former]),
        "sic": sic,
        "entity_type": entity_type,
        "category": "",
        "tickers": [],
        "exchanges": [],
        "first_filed": D(first_filed),
        "last_filed": D(last_filed),
    }


def filing(
    cik: int,
    form: str,
    filed: str,
    *,
    items: str = "",
    prefix: str | None = None,
    accession: str | None = None,
    accepted: str | None = None,
) -> dict[str, Any]:
    return {
        "cik": cik,
        "accession": accession
        or f"{cik:010d}-{filed[2:4]}-{abs(hash((form, filed, items))) % 10**6:06d}",
        "form": form,
        "filed": D(filed),
        "accepted": accepted or f"{filed}T21:00:00+00:00",
        "items": items,
        "prefix": prefix,
        "is_xbrl": prefix is not None,
    }


def companies_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=filings_mod.COMPANY_SCHEMA)


def filings_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    frame = pl.DataFrame(rows, schema={**filings_mod.FILING_SCHEMA, "accepted": pl.String()})
    return frame.with_columns(pl.col("accepted").str.to_datetime(time_zone="UTC", time_unit="us"))


def vendor(
    symbol: str, start: str, end: str | None = None, *, kind: str = "Stock", exchange: str = "NYSE"
) -> VendorRow:
    return VendorRow(symbol, exchange, kind, "USD", D(start), D(end) if end else LIST_END)


def sec_map(day: str, *rows: tuple[int, str, str, str | None]) -> SecMapDay:
    return SecMapDay(D(day), tuple(rows))


def listing(ticker: str, name: str, *, etf: bool = False, exchange: str = "Nasdaq") -> Listing:
    return Listing(ticker, name, etf, exchange)


def inputs(
    *, companies, filings, sec_maps, vendor_rows, listings=(), vendor_names=None
) -> MasterInputs:
    filing_frame = filings_frame(filings)
    return MasterInputs(
        companies=companies_frame(companies),
        filings=filing_frame,
        prefixes=filings_mod.instance_prefixes(filing_frame, None),
        sec_maps=list(sec_maps),
        listings={item.ticker: item for item in listings},
        vendor=list(vendor_rows),
        vendor_names=vendor_names or {},
    )


def write_zip(path: Path, members: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, doc in members.items():
            archive.writestr(name, doc if isinstance(doc, str | bytes) else json.dumps(doc))
    path.write_bytes(buffer.getvalue())
    return path


def fact(
    end: str, val: float, accn: str, filed: str, *, start: str | None = None, form: str = "10-K"
) -> dict[str, Any]:
    out: dict[str, Any] = {"end": end, "val": val, "accn": accn, "form": form, "filed": filed}
    if start:
        out["start"] = start
    return out


def facts_doc(
    cik: int, tags: dict[tuple[str, str], dict[str, list[dict[str, Any]]]]
) -> dict[str, Any]:
    doc: dict[str, Any] = {"cik": cik, "entityName": f"Company {cik}", "facts": {}}
    for (taxonomy, tag), units in tags.items():
        doc["facts"].setdefault(taxonomy, {})[tag] = {"units": units}
    return doc
