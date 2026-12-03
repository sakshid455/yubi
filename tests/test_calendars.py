"""Unit, edge-case, and invariant tests for ``bondengine.calendars``."""

from datetime import date, timedelta
from pathlib import Path

import pytest

from bondengine.calendars import (
    add_business_days,
    adjust_date,
    get_calendar,
    list_calendars,
    load_calendar_from_json,
)
from bondengine.errors import CalendarError


def test_default_calendars_registered() -> None:
    cals = list_calendars()
    assert "WEEKEND_ONLY" in cals
    assert "IN_SAMPLE" in cals
    in_cal = get_calendar("IN_SAMPLE")
    assert getattr(in_cal, "is_sample_data", False) is True


def test_unknown_calendar_or_convention_raises_calendar_error() -> None:
    with pytest.raises(CalendarError):
        get_calendar("NON_EXISTENT_CAL")
    with pytest.raises(CalendarError):
        adjust_date(date(2025, 1, 4), "INVALID_BDC", "WEEKEND_ONLY")


def test_business_day_adjustments_on_weekend_and_holiday() -> None:
    # 2025-01-26 is Sunday (and Republic Day in IN_SAMPLE); 2025-01-27 is Monday.
    d = date(2025, 1, 26)
    assert adjust_date(d, "UNADJUSTED", "WEEKEND_ONLY") == d
    assert adjust_date(d, "FOLLOWING", "WEEKEND_ONLY") == date(2025, 1, 27)
    assert adjust_date(d, "PRECEDING", "WEEKEND_ONLY") == date(2025, 1, 24)
    assert adjust_date(d, "MODIFIED_FOLLOWING", "WEEKEND_ONLY") == date(2025, 1, 27)

    # 2025-08-15 (Friday) is Independence Day in IN_SAMPLE -> Following skips weekend to Monday.
    hol = date(2025, 8, 15)
    assert adjust_date(hol, "FOLLOWING", "IN_SAMPLE") == date(2025, 8, 18)
    assert adjust_date(hol, "PRECEDING", "IN_SAMPLE") == date(2025, 8, 14)


def test_modified_following_never_crosses_month_boundary_invariant() -> None:
    cal = get_calendar("IN_SAMPLE")
    # Check every day across 2024–2026: Modified Following must stay in the same month
    # and always land on a business day.
    cur = date(2024, 1, 1)
    end = date(2026, 12, 31)
    while cur <= end:
        adj = adjust_date(cur, "MODIFIED_FOLLOWING", cal)
        assert adj.month == cur.month
        assert adj.year == cur.year
        assert cal.is_business_day(adj)
        cur += timedelta(days=1)


def test_following_and_preceding_always_return_business_days() -> None:
    cal = get_calendar("WEEKEND_ONLY")
    sat = date(2025, 5, 31)  # Saturday at month end
    assert adjust_date(sat, "FOLLOWING", cal) == date(2025, 6, 2)
    assert adjust_date(sat, "MODIFIED_FOLLOWING", cal) == date(2025, 5, 30)
    assert adjust_date(sat, "PRECEDING", cal) == date(2025, 5, 30)


def test_add_business_days() -> None:
    # 2025-08-14 (Thu) + 1 business day on IN_SAMPLE skips Aug 15 (holiday) & Aug 16-17 (weekend).
    assert add_business_days(date(2025, 8, 14), 1, "IN_SAMPLE") == date(2025, 8, 18)
    assert add_business_days(date(2025, 8, 18), -1, "IN_SAMPLE") == date(2025, 8, 14)
    assert add_business_days(date(2025, 8, 14), 0, "IN_SAMPLE") == date(2025, 8, 14)


def test_malformed_holiday_json_raises_calendar_error(tmp_path: Path) -> None:
    bad_file = tmp_path / "holidays_bad.json"
    bad_file.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(CalendarError):
        load_calendar_from_json(bad_file)
