"""Single EDGAR filings, fetched once and kept on disk.

The bulk archives say *that* a company filed an 8-K with item 2.01; what the
merger paid is in the filing's text. This module fetches one filing's
complete submission through the SEC client (declared contact, throttled well
under the SEC's limit), stores it compressed under ``sec/cache/docs/`` and
never asks for it again.

    text = edgar.filing_text(layout, cik, "0001193125-16-793560")

``plain`` turns a document into text; ``sentences_with`` pulls the sentences
that mention a pattern, which is how evidence is quoted in
``data/curated/``.
"""

from __future__ import annotations

import gzip
import html
import re
from datetime import date
from pathlib import Path

from . import http
from .paths import Layout, load_secrets
from .sec import sec_headers
from .store import write_bytes

ARCHIVE = "https://www.sec.gov/Archives/edgar/data/{cik}/{folder}/{accession}.txt"
MAX_BYTES = 40 << 20  # a submission larger than this is not text worth reading
_THROTTLE = http.Throttle(0.25)  # at most four requests a second


def filing_url(cik: int, accession: str) -> str:
    return ARCHIVE.format(cik=cik, folder=accession.replace("-", ""), accession=accession)


def cache_path(layout: Layout, cik: int, accession: str) -> Path:
    return layout.sec_cache / "docs" / str(cik) / f"{accession}.txt.gz"


def filing_text(
    layout: Layout,
    cik: int,
    accession: str,
    *,
    transport: http.Transport = http.urllib_transport,
    throttle: http.Throttle | None = None,
) -> str:
    """The complete submission text of one filing, from the cache or the SEC."""
    path = cache_path(layout, cik, accession)
    if path.exists():
        return gzip.decompress(path.read_bytes()).decode("utf-8", errors="replace")
    load_secrets()
    (throttle or _THROTTLE).wait()
    reply = http.get(filing_url(cik, accession), sec_headers(), transport=transport)
    if reply.status != 200:
        raise LookupError(f"{accession}: HTTP {reply.status}")
    body = reply.body[:MAX_BYTES]
    write_bytes(path, gzip.compress(body, 6))
    return body.decode("utf-8", errors="replace")


DOCUMENT = re.compile(r"<DOCUMENT>(.*?)</DOCUMENT>", re.S)
TYPE = re.compile(r"<TYPE>([^\n<]+)")
BINARY = re.compile(r"^begin \d{3} ", re.M)


def documents(submission: str) -> list[tuple[str, str]]:
    """``(type, body)`` of each text document in a submission, in filing order.
    Pictures and other encoded attachments are left out."""
    out = []
    for body in DOCUMENT.findall(submission):
        kind = TYPE.search(body)
        if BINARY.search(body[:4000]) or "<PDF>" in body[:2000]:
            continue
        out.append((kind.group(1).strip() if kind else "", body))
    return out


TAG = re.compile(r"<[^>]{0,2000}>")
SPACE = re.compile(r"[ \t\r\f\v ]+")


def plain(document: str) -> str:
    """Text of an HTML or SGML document: tags removed, entities decoded,
    runs of blanks collapsed, block ends kept as line breaks."""
    text = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", document)
    text = re.sub(r"(?i)</(p|div|tr|li|h\d|table)>|<br[^>]*>", "\n", text)
    text = html.unescape(TAG.sub(" ", text))
    text = SPACE.sub(" ", text)
    return re.sub(r"\n\s*\n+", "\n", text).strip()


def sentences_with(text: str, pattern: str, *, limit: int = 5, width: int = 600) -> list[str]:
    """Up to ``limit`` sentences (or ``width``-character windows) of ``text``
    that match ``pattern``, each once, in order."""
    out: list[str] = []
    seen: set[str] = set()
    flat = text.replace("\n", " ")
    for found in re.finditer(pattern, flat, re.I):
        start = max(flat.rfind(". ", 0, found.start()) + 2, found.start() - width // 2, 0)
        stop = flat.find(". ", found.end())
        stop = min(stop + 1 if stop >= 0 else len(flat), found.end() + width // 2)
        piece = flat[start:stop].strip()
        if piece not in seen:
            seen.add(piece)
            out.append(piece)
        if len(out) >= limit:
            break
    return out


# --- the cover page of a financial report -----------------------------------
#
# companyfacts drops every fact that carries a dimension, so an issuer that
# states its shares outstanding per class on the cover page has no count
# there at all. The rendered cover page (``R1.htm`` of the filing's financial
# report) has them: one small request per filing.

ROW = re.compile(r"<tr.*?</tr>", re.S | re.I)
CELL = re.compile(r"<t[hd][^>]*>(.*?)</t[hd]>", re.S | re.I)
COVER_DATE = re.compile(r"([A-Z][a-z]{2})\. (\d{1,2}), (\d{4})")
MONTHS = {
    name: at + 1
    for at, name in enumerate(
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    )
}
COUNT_ROW = "Entity Common Stock, Shares Outstanding"
NUMBER = re.compile(r"^[\d,]+(?:\.\d+)?$")


def cover_url(cik: int, accession: str) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/R1.htm"


def _cell_text(cell: str) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", " ", cell)).replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


SHARES_IN = re.compile(r"(?i)\bshares in (thousands|millions|billions)\b")
SHARE_UNITS = {"thousands": 1e3, "millions": 1e6, "billions": 1e9}


def cover_unit(page: str) -> float:
    """What the page's heading says its share figures are in (``shares in
    Millions``): the number to multiply them by. 1 when it says nothing."""
    found = SHARES_IN.search(re.sub(r"<[^>]+>", " ", page[: page.lower().find("</tr>") + 5]))
    return SHARE_UNITS[found.group(1).lower()] if found else 1.0


def cover_counts(page: str) -> list[tuple[str, date | None, float]]:
    """Shares outstanding as the cover page states them: ``(class text, day
    the count is for, count)``, one per figure, in shares (a figure shown in
    thousands or millions is multiplied out: see ``cover_unit``). The class
    text is the column heading after its date, or the member row the figure
    sits under; ``""`` when the page names no class."""
    page = re.sub(r"<script.*?</script>|<style.*?</style>", "", page, flags=re.S | re.I)
    unit = cover_unit(page)
    heads: list[str] = []
    section = ""
    out: list[tuple[str, date | None, float]] = []
    for row in ROW.findall(page):
        cells = [_cell_text(c) for c in CELL.findall(row)]
        if not cells:
            continue
        if "<th" in row.lower() and any(COVER_DATE.search(c) for c in cells):
            heads = [c for c in cells if COVER_DATE.search(c)]
            continue
        first, rest = cells[0], cells[1:]
        if first.startswith("- Definition") or first == "X":
            break  # the element definitions follow the table
        if not any(rest) and first:
            if "[Member]" in first or re.search(r"(?i)\bclass\b|common", first):
                section = first.replace("[Member]", "").strip()
            continue
        if not first.startswith(COUNT_ROW):
            continue
        for at, cell in enumerate(rest):
            if not NUMBER.match(cell):
                continue
            head = heads[at] if at < len(heads) else ""
            found = COVER_DATE.search(head)
            day = (
                date(int(found.group(3)), MONTHS[found.group(1)], int(found.group(2)))
                if found and found.group(1) in MONTHS
                else None
            )
            named = head[found.end() :].replace("[Member]", "").strip() if found else ""
            out.append((named or section, day, float(cell.replace(",", "")) * unit))
    return out


def cover_page(
    cik: int,
    accession: str,
    *,
    transport: http.Transport = http.urllib_transport,
    throttle: http.Throttle | None = None,
) -> str | None:
    """The cover page of one filing's financial report; None if it has none."""
    load_secrets()
    (throttle or _THROTTLE).wait()
    reply = http.get(cover_url(cik, accession), sec_headers(), transport=transport)
    if reply.status == 404:
        return None
    if reply.status != 200:
        raise LookupError(f"{accession}: HTTP {reply.status}")
    return reply.body.decode("utf-8", errors="replace")
