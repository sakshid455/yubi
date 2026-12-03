"""Holiday calendars and business-day adjustment conventions."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Protocol

from bondengine.errors import CalendarError


class BusinessDayConvention(StrEnum):
    """Standard ISDA business-day adjustment conventions."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


def parse_business_day_convention(value: str | BusinessDayConvention) -> BusinessDayConvention:
    """Parse a business-day convention string (case- and separator-insensitive)."""
    if isinstance(value, BusinessDayConvention):
        return value
    normalized = "_".join(value.strip().upper().replace("-", " ").split())
    try:
        return BusinessDayConvention(normalized)
    except ValueError as exc:
        valid = [c.value for c in BusinessDayConvention]
        raise CalendarError(
            f"Unknown business-day convention {value!r}. Available: {valid}"
        ) from exc


class Calendar(Protocol):
    """Protocol for business-day calendars."""

    name: str

    def is_business_day(self, d: date) -> bool:
        """Return True if ``d`` is a business day (not a weekend or holiday)."""
        ...


_CALENDAR_REGISTRY: dict[str, Calendar] = {}


def _normalize_cal_key(name: str) -> str:
    return "_".join(name.strip().upper().replace("-", " ").split())


def register_calendar(name: str, cal: Calendar) -> None:
    """Register a calendar instance under ``name``."""
    _CALENDAR_REGISTRY[_normalize_cal_key(name)] = cal


def get_calendar(name: str) -> Calendar:
    """Look up a registered calendar by name.

    Raises:
        CalendarError: If ``name`` is not registered.
    """
    key = _normalize_cal_key(name)
    if key not in _CALENDAR_REGISTRY:
        available = sorted({c.name for c in _CALENDAR_REGISTRY.values()})
        raise CalendarError(f"Unknown calendar {name!r}. Available: {available}")
    return _CALENDAR_REGISTRY[key]


def list_calendars() -> list[str]:
    """Return sorted names of all registered calendars."""
    return sorted({c.name for c in _CALENDAR_REGISTRY.values()})


@dataclass(frozen=True)
class WeekendOnlyCalendar:
    """Calendar where only Saturdays and Sundays are non-business days."""

    name: str = "WEEKEND_ONLY"

    def is_business_day(self, d: date) -> bool:
        return d.weekday() < 5


@dataclass(frozen=True)
class HolidayCalendar:
    """Weekend-excluding calendar augmented with an explicit set of holiday dates."""

    name: str
    holidays: frozenset[date] = field(default_factory=frozenset)
    is_sample_data: bool = False

    def is_business_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self.holidays


def load_calendar_from_json(path: Path) -> HolidayCalendar:
    """Load a ``HolidayCalendar`` from a ``holidays_*.json`` file.

    Raises:
        CalendarError: If the file cannot be read or contains invalid JSON/dates.
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CalendarError(f"Failed to load holiday calendar from {path}: {exc}") from exc

    if not isinstance(raw, dict) or "name" not in raw or "holidays" not in raw:
        raise CalendarError(
            f"Holiday calendar file {path} must contain 'name' and 'holidays' keys"
        )

    try:
        holidays = frozenset(date.fromisoformat(item) for item in raw["holidays"])
    except (TypeError, ValueError) as exc:
        raise CalendarError(f"Invalid holiday date in {path}: {exc}") from exc

    return HolidayCalendar(
        name=str(raw["name"]).strip().upper(),
        holidays=holidays,
        is_sample_data=bool(raw.get("is_sample_data", False)),
    )


def _discover_default_calendars() -> None:
    register_calendar("WEEKEND_ONLY", WeekendOnlyCalendar())
    data_dir = Path(__file__).resolve().parents[2] / "data"
    if data_dir.is_dir():
        for json_path in sorted(data_dir.glob("holidays_*.json")):
            cal = load_calendar_from_json(json_path)
            register_calendar(cal.name, cal)


def adjust_date(
    d: date,
    convention: str | BusinessDayConvention,
    calendar: Calendar | str,
) -> date:
    """Adjust ``d`` according to ``convention`` on ``calendar``.

    Conventions:
        - ``UNADJUSTED``: Return ``d`` unchanged.
        - ``FOLLOWING``: Move forward to the next business day.
        - ``PRECEDING``: Move backward to the previous business day.
        - ``MODIFIED_FOLLOWING``: Move forward to the next business day unless that
          crosses into a new calendar month, in which case move backward instead.
    """
    bdc = parse_business_day_convention(convention)
    cal = get_calendar(calendar) if isinstance(calendar, str) else calendar

    if bdc is BusinessDayConvention.UNADJUSTED or cal.is_business_day(d):
        return d

    if bdc is BusinessDayConvention.FOLLOWING:
        cur = d
        while not cal.is_business_day(cur):
            cur += timedelta(days=1)
        return cur

    if bdc is BusinessDayConvention.PRECEDING:
        cur = d
        while not cal.is_business_day(cur):
            cur -= timedelta(days=1)
        return cur

    # MODIFIED_FOLLOWING: try forward first; if month changes, step backward from d.
    cur = d
    while not cal.is_business_day(cur):
        cur += timedelta(days=1)
    if cur.month != d.month:
        cur = d
        while not cal.is_business_day(cur):
            cur -= timedelta(days=1)
    return cur


def add_business_days(d: date, offset: int, calendar: Calendar | str) -> date:
    """Shift ``d`` by ``offset`` business days (positive forward, negative backward)."""
    cal = get_calendar(calendar) if isinstance(calendar, str) else calendar
    if offset == 0:
        return d
    step = 1 if offset > 0 else -1
    remaining = abs(offset)
    cur = d
    while remaining > 0:
        cur += timedelta(days=step)
        if cal.is_business_day(cur):
            remaining -= 1
    return cur


def register_calendar_decorator(name: str) -> Callable[[type[Calendar]], type[Calendar]]:
    """Decorator to register a parameterless ``Calendar`` class."""

    def decorator(cls: type[Calendar]) -> type[Calendar]:
        register_calendar(name, cls())
        return cls

    return decorator


_discover_default_calendars()
