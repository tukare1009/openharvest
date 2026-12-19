"""NYSE trading days, by rule, from 2000 on. No download needed.

Used for two things: the ``available`` date of a filing (the acceptance day in
New York, or the next trading day if accepted after the 16:00 close or on a
day the market was shut), and the collector's staleness alarm.

Half days are treated as full days: a filing accepted between an early 13:00
close and 16:00 is counted as public that day. That is a handful of filings a
year and errs by hours, not days.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from functools import cache
from zoneinfo import ZoneInfo

NEW_YORK = ZoneInfo("America/New_York")
CLOSE = time(16, 0)

# Closures that follow no rule: 9/11, days of mourning, Hurricane Sandy.
SPECIAL_CLOSURES = frozenset(
    {
        date(2001, 9, 11),
        date(2001, 9, 12),
        date(2001, 9, 13),
        date(2001, 9, 14),
        date(2004, 6, 11),
        date(2007, 1, 2),
        date(2012, 10, 29),
        date(2012, 10, 30),
        date(2018, 12, 5),
        date(2025, 1, 9),
    }
)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    nxt = date(year + (month == 12), month % 12 + 1, 1)
    last = nxt - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _easter(year: int) -> date:
    """Gregorian Easter Sunday (anonymous algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    m = (32 + 2 * e + 2 * i - h - k) % 7
    n = (a + 11 * h + 22 * m) // 451
    month, day = divmod(h + m - 7 * n + 114, 31)
    return date(year, month, day + 1)


def _observed(day: date) -> date | None:
    """A fixed-date holiday moves from Sunday to Monday and from Saturday to
    Friday, except that New Year's Day on a Saturday is not observed at all."""
    if day.weekday() == 6:
        return day + timedelta(days=1)
    if day.weekday() == 5:
        return None if (day.month, day.day) == (1, 1) else day - timedelta(days=1)
    return day


@cache
def holidays(year: int) -> frozenset[date]:
    """Days in ``year`` the NYSE is shut besides weekends."""
    fixed = [date(year, 1, 1), date(year, 7, 4), date(year, 12, 25)]
    if year >= 2022:
        fixed.append(date(year, 6, 19))  # Juneteenth, first observed by the exchange in 2022
    days = {d for f in fixed if (d := _observed(f)) is not None}
    days |= {
        _nth_weekday(year, 1, 0, 3),  # Martin Luther King Jr. Day
        _nth_weekday(year, 2, 0, 3),  # Washington's Birthday
        _easter(year) - timedelta(days=2),  # Good Friday
        _last_weekday(year, 5, 0),  # Memorial Day
        _nth_weekday(year, 9, 0, 1),  # Labor Day
        _nth_weekday(year, 11, 3, 4),  # Thanksgiving
    }
    return frozenset(days | {d for d in SPECIAL_CLOSURES if d.year == year})


def is_trading_day(day: date) -> bool:
    return day.weekday() < 5 and day not in holidays(day.year)


def next_trading_day(day: date) -> date:
    """The first trading day strictly after ``day``."""
    day += timedelta(days=1)
    while not is_trading_day(day):
        day += timedelta(days=1)
    return day


def on_or_after(day: date) -> date:
    return day if is_trading_day(day) else next_trading_day(day)


def previous_trading_day(day: date) -> date:
    day -= timedelta(days=1)
    while not is_trading_day(day):
        day -= timedelta(days=1)
    return day


def trading_days_between(start: date, end: date) -> int:
    """Trading days after ``start`` up to and including ``end`` (0 if end <= start)."""
    count, day = 0, start
    while day < end:
        day += timedelta(days=1)
        count += is_trading_day(day)
    return count


def available_date(accepted: datetime) -> date:
    """First trading day on which a filing accepted at ``accepted`` was public
    before the close. ``accepted`` must carry a time zone."""
    if accepted.tzinfo is None:
        raise ValueError("accepted needs a time zone")
    local = accepted.astimezone(NEW_YORK)
    day = local.date()
    if is_trading_day(day) and local.time() < CLOSE:
        return day
    return next_trading_day(day)


def utc(value: datetime) -> datetime:
    return value.astimezone(UTC)
