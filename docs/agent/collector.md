# Forward collector: operations

## Where it runs

On the owner's Windows desktop since 2026-12-11, as the scheduled task
`openharvest-collect`: daily at 9:30 PM local (Eastern) time, runs late if the
PC was off at that time, as the logged-in user with no console window.

```
<repo>\.venv\Scripts\pythonw.exe -m openharvest.collect --root <repo>\data\collected
```

The owner hopes to move it to a Mac mini later. To move: copy `data/collected/`
whole (files, `manifest.jsonl`, `collect.log`), copy `.env`, run
`python -m openharvest.collect --verify` on the new machine, schedule it there
(launchd or cron), then remove the Windows task. Do not run both for long:
each machine would write its own copy of the same day.

## Checking on it

- `data/collected/collect.log`: one line per source per run, and any crash.
- `data/collected/manifest.jsonl`: every attempt with size and SHA-256.
- `uv run python -m openharvest.collect --verify`: confirms no stored file is
  missing or changed.
- `Get-ScheduledTaskInfo openharvest-collect` shows the last result (0 is good).

A day with no line in the log means the PC was off all day. That day's files
are gone for good; note the gap rather than back-filling from a later copy.

## What it stores

| Source | Why it has to be captured daily |
|---|---|
| Nasdaq Trader symbol directories (two files) | Only today's listings are published |
| Tiingo supported-tickers list | Shows each ticker's last price date; a reused ticker overwrites the old row |
| SEC CIK-ticker-exchange map | Lists live companies only, so old copies are the record of who left |

SEC filings and index files are not collected: EDGAR keeps them permanently,
so they can be fetched whenever needed.

## Known gaps

- **No daily prices yet.** The free Tiingo tier limits the number of symbols,
  so it cannot snapshot the whole market each night. See `docs/data.md`.
- **No backup.** `data/collected/` exists only on this PC. It is small (about
  2 MB a day) and cannot be re-created, so it needs one.
- The day label is the New York calendar date. A run after midnight Eastern
  is labelled with the new day.
