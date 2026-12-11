"""Phase 2 feasibility spike: do free sources still know about dead companies?

For a hand-picked set of large US companies that left the market between 2010
and 2024 (mergers and failures), check:

* SEC EDGAR: is the company in the XBRL "frames" for shares outstanding, how
  many share-count observations does it have, and do its filings show a
  delisting form (25 or 15)?
* Tiingo: does the public list of supported tickers include the old ticker,
  with an end date near the exit?
* Yahoo: does the chart API still return prices for the old ticker?

It also counts how many companies report shares outstanding each year, which
is the raw material for a point-in-time universe.

    uv run python scripts/feasibility_spike.py

Responses are cached under data/spike/, so a rerun is fast. The results are
written up in docs/data.md.
"""

from __future__ import annotations

import csv
import io
import json
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

CACHE = Path(__file__).parent.parent / "data" / "spike"
UA = "openharvest-research/0.1"
SEC = "https://data.sec.gov"
TIINGO_TICKERS = "https://apimedia.tiingo.com/docs/tiingo/daily/supported_tickers.zip"

# (label, text to find in the EDGAR entity name or the CIK, old ticker, how it left, year)
# EDGAR shows each company under its *current* name, so three of these need the CIK:
# J.C. Penney is now "Old Copper Company" and Chesapeake is now "Expand Energy".
COMPANIES = [
    ("Celgene", "CELGENE CORP", "CELG", "merger", 2019),
    ("Monsanto", "MONSANTO CO", "MON", "merger", 2018),
    ("EMC", "EMC CORP", "EMC", "merger", 2016),
    ("Time Warner Cable", "TIME WARNER CABLE", "TWC", "merger", 2016),
    ("Allergan", "ALLERGAN PLC", "AGN", "merger", 2020),
    ("Anadarko Petroleum", "ANADARKO PETROLEUM", "APC", "merger", 2019),
    ("Twitter", "TWITTER", "TWTR", "merger", 2022),
    ("Tiffany", "TIFFANY & CO", "TIF", "merger", 2021),
    ("Xilinx", "XILINX", "XLNX", "merger", 2022),
    ("Kansas City Southern", "KANSAS CITY SOUTHERN", "KSU", "merger", 2021),
    ("Alexion", "ALEXION PHARMA", "ALXN", "merger", 2021),
    ("Red Hat", "RED HAT", "RHT", "merger", 2019),
    ("Aetna", "AETNA INC", "AET", "merger", 2018),
    ("LinkedIn", "LINKEDIN", "LNKD", "merger", 2016),
    ("Whole Foods Market", "WHOLE FOODS MARKET", "WFM", "merger", 2017),
    ("Activision Blizzard", "ACTIVISION BLIZZARD", "ATVI", "merger", 2023),
    ("SunTrust Banks", "SUNTRUST BANKS", "STI", "merger", 2019),
    ("Genzyme", "GENZYME", "GENZ", "merger", 2011),
    ("Eastman Kodak (old shares)", "EASTMAN KODAK", "EK", "failure", 2012),
    ("Sears Holdings", "SEARS HOLDINGS", "SHLD", "failure", 2018),
    ("RadioShack", "RADIOSHACK", "RSH", "failure", 2015),
    ("SVB Financial", "SVB FINANCIAL", "SIVB", "failure", 2023),
    ("First Republic Bank", "FIRST REPUBLIC BANK", "FRC", "failure", 2023),
    ("Bed Bath & Beyond", "BED BATH & BEYOND", "BBBY", "failure", 2023),
    ("SunEdison", "SUNEDISON", "SUNE", "failure", 2016),
    ("Frontier Communications", "FRONTIER COMMUNICATIONS", "FTR", "failure", 2020),
    ("J.C. Penney", 1166126, "JCP", "failure", 2020),
    ("MF Global", "MF GLOBAL", "MF", "failure", 2011),
    ("Windstream", "WINDSTREAM HOLDINGS", "WIN", "failure", 2019),
    ("Dean Foods", "DEAN FOODS", "DF", "failure", 2019),
    ("Mallinckrodt", "MALLINCKRODT", "MNK", "failure", 2020),
    ("Chesapeake Energy (old shares)", 895126, "CHK", "failure", 2020),
    ("Diamond Offshore (old shares)", "DIAMOND OFFSHORE", "DO", "failure", 2020),
    ("Revlon", "REVLON, INC", "REV", "failure", 2022),
]

# Bankrupt companies move to an over-the-counter ticker, usually with a Q added.
# Tiingo files the whole history under that final ticker.
FINAL_TICKERS = {
    "EK": ["EKDKQ"],
    "SHLD": ["SHLDQ"],
    "SIVB": ["SIVBQ"],
    "FRC": ["FRCB"],
    "BBBY": ["BBBYQ"],
    "JCP": ["JCPNQ"],
    "MF": ["MFGLQ"],
    "WIN": ["WINMQ"],
    "DF": ["DFODQ"],
    "MNK": ["MNKKQ"],
    "CHK": ["CHKAQ"],
    "DO": ["DOFSQ"],
    "REV": ["REVRQ"],
}

SHARE_TAGS = [
    ("dei", "EntityCommonStockSharesOutstanding"),
    ("us-gaap", "CommonStockSharesOutstanding"),
]


def fetch(url: str, name: str, *, agent: str = UA, pause: float = 0.25) -> bytes | None:
    """GET with an on-disk cache. Returns None on HTTP 404."""
    path = CACHE / name
    if path.exists():
        return path.read_bytes() or None
    time.sleep(pause)
    request = urllib.request.Request(url, headers={"User-Agent": agent})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            body = response.read()
    except urllib.error.HTTPError as err:
        if err.code != 404:
            raise
        body = b""
    path.write_bytes(body)
    return body or None


def frame(taxonomy: str, tag: str, year: int) -> list[dict]:
    body = fetch(
        f"{SEC}/api/xbrl/frames/{taxonomy}/{tag}/shares/CY{year}Q4I.json",
        f"frame_{taxonomy}_{tag}_{year}.json",
    )
    return json.loads(body)["data"] if body else []


def yahoo_has_prices(ticker: str, year: int) -> bool:
    start = int(time.mktime((year - 3, 1, 1, 0, 0, 0, 0, 0, 0)))
    end = int(time.mktime((year, 1, 1, 0, 0, 0, 0, 0, 0)))
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
        f"?period1={start}&period2={end}&interval=1mo"
    )
    try:
        body = fetch(url, f"yahoo_{ticker}.json", agent="Mozilla/5.0", pause=0.5)
    except urllib.error.HTTPError:
        return False
    if not body:
        return False
    result = json.loads(body)["chart"]["result"]
    return bool(result and result[0].get("timestamp"))


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    out = sys.stdout

    # 1. Universe size by year, and a name -> CIK map that includes dead companies.
    names: dict[int, str] = {}
    out.write(
        "| Year-end | Companies with cover-page shares (dei) | With balance-sheet shares (us-gaap) | Either |\n|---|---|---|---|\n"
    )
    for year in range(2009, 2025):
        seen: list[set[int]] = []
        for taxonomy, tag in SHARE_TAGS:
            rows = frame(taxonomy, tag, year)
            seen.append({r["cik"] for r in rows})
            names.update({r["cik"]: r["entityName"] for r in rows})
        out.write(
            f"| {year} | {len(seen[0]):,} | {len(seen[1]):,} | {len(seen[0] | seen[1]):,} |\n"
        )

    # 2. Tiingo's public ticker list (no key needed).
    body = fetch(TIINGO_TICKERS, "tiingo_supported_tickers.zip")
    tiingo: dict[str, list[dict]] = {}
    if body:
        with zipfile.ZipFile(io.BytesIO(body)) as archive:
            text = archive.read(archive.namelist()[0]).decode("utf-8")
        for row in csv.DictReader(io.StringIO(text)):
            tiingo.setdefault(row["ticker"].upper(), []).append(row)

    # 3. The dead companies, one by one.
    out.write(
        "\n| Company | Exit | EDGAR CIK | Share counts (first to last) | Delisting form | SIC | Tiingo ticker range | Yahoo |\n|---|---|---|---|---|---|---|---|\n"
    )
    tally = {"edgar": 0, "form": 0, "tiingo": 0, "yahoo": 0}
    for label, needle, ticker, kind, year in COMPANIES:
        if isinstance(needle, int):
            matches = [needle]
        else:
            matches = sorted(cik for cik, name in names.items() if needle in name.upper())
        best, dates, forms, sic = None, [], "", ""
        for cik in matches:
            facts = fetch(f"{SEC}/api/xbrl/companyfacts/CIK{cik:010d}.json", f"facts_{cik}.json")
            found = []
            if facts:
                data = json.loads(facts).get("facts", {})
                for taxonomy, tag in SHARE_TAGS:
                    units = data.get(taxonomy, {}).get(tag, {}).get("units", {})
                    found += [row["end"] for row in units.get("shares", [])]
            if len(found) > len(dates):
                best, dates = cik, sorted(set(found))
        if best is not None:
            sub = fetch(f"{SEC}/submissions/CIK{best:010d}.json", f"sub_{best}.json")
            if sub:
                info = json.loads(sub)
                sic = info.get("sic", "")
                recent = info["filings"]["recent"]["form"]
                forms = ", ".join(sorted({f for f in recent if f.startswith(("25", "15-"))}))
        # A stock row counts if its history starts before the exit year and runs up to it.
        listed = [
            r
            for t in (ticker, *FINAL_TICKERS.get(ticker, ()))
            for r in tiingo.get(t, [])
            if r["assetType"] == "Stock"
            and r["startDate"][:4].isdigit()
            and int(r["startDate"][:4]) < year
            and int(r["endDate"][:4]) >= year - 1
        ]
        span = (
            f"{listed[0]['ticker'].upper()}: {listed[0]['startDate'][:10]} to {listed[0]['endDate'][:10]}"
            if listed
            else "no"
        )
        yahoo = yahoo_has_prices(ticker, year)
        tally["edgar"] += bool(dates)
        tally["form"] += bool(forms)
        tally["tiingo"] += bool(listed)
        tally["yahoo"] += yahoo
        shares = f"{len(dates)} ({dates[0]} to {dates[-1]})" if dates else "none"
        out.write(
            f"| {label} | {kind} {year} | {best or 'not found'} | {shares} | {forms or 'none in recent list'} "
            f"| {sic} | {span} | {'yes' if yahoo else 'no'} |\n"
        )

    n = len(COMPANIES)
    out.write(
        f"\nOf {n} companies: {tally['edgar']} have EDGAR share counts, {tally['form']} show a "
        f"delisting form, {tally['tiingo']} are in Tiingo's ticker list with a history up to the exit, "
        f"{tally['yahoo']} still have Yahoo prices.\n"
    )


if __name__ == "__main__":
    main()
