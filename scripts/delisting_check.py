"""What the built tables know about the 34 dead companies from the feasibility spike.

Reads only the tables under the data root (no network). For each company:
the security found, its symbols and how sure the link is, the delisting date
and reason, and whether prices are stored up to that date.

    uv run python scripts/delisting_check.py

The exit year and kind in ``EXPECTED`` are public record, typed in by hand.
"""

from __future__ import annotations

import sys

import polars as pl

from openharvest.data.backfill import SymbolLog, load_prices
from openharvest.data.paths import Layout

# (label, SEC company id or None when it never filed with the SEC, kind, exit year)
EXPECTED: list[tuple[str, int | None, str, int]] = [
    ("Celgene", 816284, "merger", 2019),
    ("Monsanto", 1110783, "merger", 2018),
    ("EMC", 790070, "merger", 2016),
    ("Time Warner Cable", 1377013, "merger", 2016),
    ("Allergan", 1578845, "merger", 2020),
    ("Anadarko Petroleum", 773910, "merger", 2019),
    ("Twitter", 1418091, "merger", 2022),
    ("Tiffany", 98246, "merger", 2021),
    ("Xilinx", 743988, "merger", 2022),
    ("Kansas City Southern", 54480, "merger", 2021),
    ("Alexion", 899866, "merger", 2021),
    ("Red Hat", 1087423, "merger", 2019),
    ("Aetna", 1122304, "merger", 2018),
    ("LinkedIn", 1271024, "merger", 2016),
    ("Whole Foods Market", 865436, "merger", 2017),
    ("Activision Blizzard", 718877, "merger", 2023),
    ("SunTrust Banks", 750556, "merger", 2019),
    ("Genzyme", 732485, "merger", 2011),
    ("Eastman Kodak (old shares)", 31235, "failure", 2013),
    ("Sears Holdings", 1310067, "failure", 2018),
    ("RadioShack", 96289, "failure", 2015),
    ("SVB Financial", 719739, "failure", 2023),
    ("First Republic Bank", None, "failure", 2023),
    ("Bed Bath & Beyond", 886158, "failure", 2023),
    ("SunEdison", 945436, "failure", 2016),
    ("Frontier Communications (old shares)", 20520, "failure", 2021),
    ("J.C. Penney", 1166126, "failure", 2020),
    ("MF Global", 1401106, "failure", 2011),
    ("Windstream", 1282266, "failure", 2020),
    ("Dean Foods", 931336, "failure", 2020),
    ("Mallinckrodt", 1567892, "failure", 2023),
    ("Chesapeake Energy (old shares)", 895126, "failure", 2021),
    ("Diamond Offshore (old shares)", 949039, "failure", 2021),
    ("Revlon", 887921, "failure", 2023),
]
REASON = {"merger": "acquired", "failure": "bankrupt"}


def check(layout: Layout) -> pl.DataFrame:
    security = pl.read_parquet(layout.master / "security.parquet").filter(
        pl.col("security_type") == "common"
    )
    links = pl.read_parquet(layout.master / "ticker_map.parquet")
    prices = load_prices(layout)
    last_price = dict(prices.group_by("sid").agg(pl.col("date").max()).iter_rows())
    mismatched = {
        (r["sid"], r["symbol"])
        for r in SymbolLog(layout.tiingo).records
        if r["outcome"] == "wrong_security"
    }
    rows = []
    for label, cik, kind, year in EXPECTED:
        row: dict[str, object] = {"company": label, "kind": kind, "exit": year}
        found = security.filter(pl.col("cik") == cik) if cik is not None else security.clear()
        # A company that reorganised has two securities: the question is about the dead one.
        dead = found.filter(pl.col("delisted").is_not_null()).sort("delisted")
        pick = dead if dead.height else found
        if pick.is_empty():
            rows.append(row | {"verdict": "not an SEC filer" if cik is None else "no security"})
            continue
        sec = pick.row(0, named=True)
        mine = links.filter((pl.col("sid") == sec["sid"]) & (pl.col("status") != "rejected"))
        usable = mine.filter(~pl.col("shadowed") & (pl.col("status") != "candidate"))
        priced_to = last_price.get(sec["sid"])
        delisted = sec["delisted"]
        still_listed = delisted is None and not any(
            symbol.endswith("Q") for symbol in usable["symbol"].to_list()
        )
        if still_listed:
            # The company reorganised and trades today: its cancelled shares
            # were not separated from the new ones.
            verdict = "old shares not separated"
        elif priced_to is not None:
            verdict = "priced"
        elif usable.height and all(
            (sec["sid"], symbol) in mismatched for symbol in usable["symbol"].to_list()
        ):
            verdict = "vendor serves another history"
        elif usable.height:
            verdict = "reachable, not fetched yet"
        elif mine.filter(pl.col("shadowed")).height:
            verdict = "hidden: ticker reused"
        else:
            verdict = "no price history listed"
        rows.append(
            row
            | {
                "sid": sec["sid"],
                "symbols": "/".join(mine["symbol"].to_list()),
                "delisted": delisted,
                "year_ok": delisted is not None and abs(delisted.year - year) <= 1,
                "reason": sec["delist_reason"],
                "reason_ok": sec["delist_reason"] == REASON[kind],
                "priced_to": priced_to,
                "verdict": verdict,
            }
        )
    return pl.DataFrame(rows, infer_schema_length=None)


def main() -> int:
    table = check(Layout())
    with pl.Config(tbl_rows=50, tbl_cols=12, tbl_width_chars=220, fmt_str_lengths=36):
        print(table)
    print(table.group_by("kind", "verdict").len().sort("kind", "verdict"))
    known = table.filter(pl.col("sid").is_not_null())
    print(
        f"exit year within one of the record: {known['year_ok'].sum()} of {known.height}; "
        f"reason matches: {known['reason_ok'].sum()} of {known.height}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
