"""What does a free Tiingo key really return for dead companies?

Follows scripts/feasibility_spike.py, which only looked at Tiingo's public
ticker list. This asks the API for daily prices of a few companies that left
the market, plus one live stock with a split, and reports what came back and
any limits the API states.

    uv run python scripts/tiingo_check.py

Needs TIINGO_API_KEY in .env. It uses eight symbols of the free tier's monthly
unique-symbol allowance. Responses are cached under data/spike/.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from openharvest._env import load_env, require

CACHE = Path(__file__).parent.parent / "data" / "spike"

# (ticker to ask for, what it is, last trading year expected)
CASES = [
    ("CELG", "Celgene, merged 2019", 2019),
    ("TWTR", "Twitter, bought 2022", 2022),
    ("EMC", "EMC, merged 2016", 2016),
    ("SHLDQ", "Sears, bankrupt 2018", 2018),
    ("BBBYQ", "Bed Bath & Beyond, bankrupt 2023", 2023),
    ("RSH", "RadioShack, bankrupt 2015", 2015),
    ("SIVBQ", "SVB Financial, failed 2023", 2023),
    ("AAPL", "Apple, live, split 4-for-1 in 2020", 2026),
]


def get(ticker: str, token: str) -> tuple[int, dict, list | dict]:
    path = CACHE / f"tiingo_{ticker}.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        return saved["status"], saved["headers"], saved["body"]
    time.sleep(1)
    url = f"https://api.tiingo.com/tiingo/daily/{ticker}/prices?startDate=2005-01-01&format=json"
    request = urllib.request.Request(
        url, headers={"Authorization": f"Token {token}", "Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            status, headers, raw = response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as err:
        status, headers, raw = err.code, dict(err.headers), err.read()
    try:
        body = json.loads(raw)
    except ValueError:
        body = {"text": raw.decode("utf-8", "replace")[:300]}
    path.write_text(
        json.dumps({"status": status, "headers": headers, "body": body}), encoding="utf-8"
    )
    return status, headers, body


def main() -> None:
    load_env()
    token = require("TIINGO_API_KEY")
    CACHE.mkdir(parents=True, exist_ok=True)
    print("| Ticker | Company | Days | First | Last | Splits | Dividends | Last close | Note |")
    print("|---|---|---|---|---|---|---|---|---|")
    limits: dict[str, str] = {}
    for ticker, what, year in CASES:
        status, headers, body = get(ticker, token)
        limits |= {
            k: v for k, v in headers.items() if "limit" in k.lower() or "remain" in k.lower()
        }
        if status != 200 or not isinstance(body, list) or not body:
            detail = body.get("detail", body) if isinstance(body, dict) else "empty"
            print(f"| {ticker} | {what} | 0 | | | | | | HTTP {status}: {str(detail)[:90]} |")
            continue
        splits = sum(1 for row in body if row.get("splitFactor", 1) != 1)
        dividends = sum(1 for row in body if row.get("divCash", 0) != 0)
        last = body[-1]["date"][:10]
        note = "" if int(last[:4]) >= year else f"ends before {year}"
        print(
            f"| {ticker} | {what} | {len(body):,} | {body[0]['date'][:10]} | {last} "
            f"| {splits} | {dividends} | {body[-1]['close']} | {note} |"
        )
    print("\nFields:", ", ".join(body[0]) if isinstance(body, list) and body else "n/a")
    print("Limit headers:", limits or "none sent")


if __name__ == "__main__":
    main()
