from __future__ import annotations

from datetime import date, datetime, timedelta
from datetime import time as clock_time
from zoneinfo import ZoneInfo

import holidays

TAIPEI = ZoneInfo("Asia/Taipei")


def is_taiwan_workday(day: date) -> bool:
    if day.weekday() >= 5:
        return False
    taiwan_holidays = holidays.country_holidays("TW", years=[day.year])
    return day not in taiwan_holidays


def is_market_workday(day: date, market_session: str) -> bool:
    if market_session == "tw":
        return is_taiwan_workday(day)
    if market_session == "us":
        if day.weekday() >= 5:
            return False
        return day not in holidays.NYSE(years=[day.year])
    raise ValueError(f"Unknown market session: {market_session}")


def next_market_workday(day: date, market_session: str) -> date:
    candidate = day
    while not is_market_workday(candidate, market_session):
        candidate += timedelta(days=1)
    return candidate


def next_run_at_or_after(now: datetime) -> datetime:
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    local_now = now.astimezone(TAIPEI)
    candidate = datetime.combine(local_now.date(), clock_time(5), tzinfo=TAIPEI)
    if candidate < local_now:
        candidate += timedelta(days=1)
    while not is_taiwan_workday(candidate.date()):
        candidate += timedelta(days=1)
    return candidate


def next_market_run_at_or_after(now: datetime) -> datetime:
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    local_now = now.astimezone(TAIPEI)
    candidates = [
        datetime.combine(local_now.date(), clock_time(hour, minute), tzinfo=TAIPEI)
        for hour, minute in ((5, 0), (14, 30))
    ]
    candidates = [candidate for candidate in candidates if candidate >= local_now]
    if candidates:
        return min(candidates)
    return datetime.combine(
        local_now.date() + timedelta(days=1), clock_time(5, 0), tzinfo=TAIPEI
    )
