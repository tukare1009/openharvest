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
- `uv run python -m openharvest.collect --check-stale 1`: exits 1 and names
  the source if any source's newest snapshot is more than one trading day
  old. Weekends and holidays do not count. Nothing runs this on a schedule
  yet; it is meant for a second scheduled task or a morning check.
- `Get-ScheduledTaskInfo openharvest-collect` shows the last result (0 is good).

A day with no line in the log means the PC was off all day. That day's files
are gone for good; note the gap rather than back-filling from a later copy.

## How a run behaves

- Each download has a 60-second timeout and is retried (up to four attempts)
  on network errors and on HTTP 5xx, with exponential backoff and jitter. A
  4xx is not retried.
- Files are written under a temporary name and renamed, and an existing file
  is never overwritten, so a killed run leaves nothing partial and a second
  run on the same day changes nothing. Leftover temporary files are swept at
  the start of the next run.
- A failure of one source is logged and recorded in the manifest; the other
  sources still run, and the exit code is 1.
- With less than 500 MB free on the drive the run still collects, logs a
  `FAIL low disk space` line and exits 1.

## Backup

Owner decision, 2026-12-19: `data/collected/` is copied to
`D:\Backups\openharvest` every night. The lead creates the scheduled task
after the data stream merges. The command, run from the main checkout:

```
<repo>\.venv\Scripts\pythonw.exe -m openharvest.collect --root <repo>\data\collected --backup D:\Backups\openharvest\collected
```

Suggested trigger: daily at 10:00 PM local, half an hour after the collector,
"run as soon as possible after a missed start", as the logged-in user.

What it does: copies files the destination does not have, refreshes the
manifest and log there, and compares every copied file with its recorded
hash. It only reads the collection. In the destination it never deletes, and
it rewrites a snapshot only when its size differs from the collection's (a
copy cut short). Exit code 0 when the copy matches the manifest, 1 when a
file is missing or differs (the lines say which).

Safe in each of these cases:

- The PC was off: the next run copies everything that is missing, however
  many days that is.
- Two copies at once, or one while the collector is writing: every file is
  written under a temporary name and renamed, and an existing file is left
  alone, so the worst case is a file copied twice.
- `D:` missing or full: the run fails with a non-zero exit code and changes
  nothing in the collection.

The same command also copies `data/master/sid_registry.json` and
`data/master/company_links.json` (the folder beside `--root`) to
`D:\Backups\openharvest\master` (the folder beside the destination). They
are the promise that a security id never changes meaning, and the master
refuses to rebuild without the registry. Both only ever grow, so a source
that is missing or smaller than the copy is reported (exit code 1) and the
copy is kept: that is the sign the original was lost or renumbered.

Not covered: `data/tiingo/` (the request ledger, the outcome log and the raw
price files). It can be fetched again, but only at the vendor's pace.

## Price backfill task

Owner decision, 2026-12-19: stay on the free price tier and run the backfill
every hour as a scheduled task, created by the lead after the merge.

```
<repo>\.venv\Scripts\pythonw.exe -m openharvest.data.backfill run --max-requests 40
```

Start in `<repo>`; hourly; "do not start a new instance if one is running"
(the job also enforces that itself); as the logged-in user. It reads the key
from `<repo>\.env` and writes only under `<repo>\data`.

Each run takes the pipeline lock (`data/locks/pipeline.lock`), sends at most
40 requests within the caps in `data/tiingo/budget.json` (defaults: 40 an
hour, 900 a day, 1.8 GB in 30 days), then rebuilds the master and the price
tables if anything new arrived. One line per step goes to
`data/reports/runs.jsonl`.

Safe in each of these cases:

- The PC was off: nothing is lost. The caps are counted over the last hour,
  day and 30 days from the ledger, so the next run simply continues.
- Another instance, or a table build, is running: the new one writes one
  line ("not started: ... has held pipeline.lock since ...") and exits 0.
  A lock whose process is gone, or that is more than six hours old, is taken
  over.
- The budget is spent, or the vendor refused a request and the cool-off is
  on: one line ("budget: ...") and exit 0, before anything large is read.
- Killed mid-run: the ledger counts the request that was in flight, the
  outcome log drops a half-written last line, and the price tables stay on
  the last complete version.

Check on it with `uv run python -m openharvest.data.backfill status` (reads
only; safe while a run is going; `progress` shows symbols fetched and
remaining for the top-500 names, the top-1,000 and the whole plan) and the "Price vendor usage" section of
`data/reports/quality.md`.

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
- **No backup is running yet.** `data/collected/` exists only on this PC. It
  is small (about 2 MB a day) and cannot be re-created. The destination is
  decided and the command is above; both scheduled tasks were created on 2026-12-19 (`openharvest-backfill`, `openharvest-backup`).
- **Nobody is told when a night is missed.** `--check-stale` only sets an
  exit code; wiring it to a notification is open.
- The day label is the New York calendar date. A run after midnight Eastern
  is labelled with the new day.
