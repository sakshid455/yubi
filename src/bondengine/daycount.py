"""Day-count conventions and year-fraction calculations using ``Decimal``."""

from __future__ import annotations

import calendar
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Protocol

from bondengine.errors import InvalidTermSheet


class DayCountConvention(Protocol):
    """Protocol implemented by all registered day-count conventions."""

    name: str

    def day_count(
        self,
        d1: date,
        d2: date,
        *,
        end_of_month: bool = False,
        termination_date: date | None = None,
    ) -> int:
        """Return the integer day count between ``d1`` and ``d2``."""
        ...

    def year_fraction(
        self,
        d1: date,
        d2: date,
        *,
        ref_start: date | None = None,
        ref_end: date | None = None,
        frequency: int | None = None,
        end_of_month: bool = False,
        termination_date: date | None = None,
    ) -> Decimal:
        """Return the year fraction between ``d1`` and ``d2`` as a ``Decimal``."""
        ...


_DAYCOUNT_REGISTRY: dict[str, DayCountConvention] = {}


def _normalize_key(name: str) -> str:
    return " ".join(name.strip().upper().replace("_", " ").split())


def register_daycount(
    name: str,
    *,
    aliases: tuple[str, ...] = (),
) -> Callable[[type[DayCountConvention]], type[DayCountConvention]]:
    """Register a day-count convention class under ``name`` and optional aliases."""

    def decorator(cls: type[DayCountConvention]) -> type[DayCountConvention]:
        instance = cls()
        _DAYCOUNT_REGISTRY[_normalize_key(name)] = instance
        for alias in aliases:
            _DAYCOUNT_REGISTRY[_normalize_key(alias)] = instance
        return cls

    return decorator


def get_daycount(name: str) -> DayCountConvention:
    """Look up a registered day-count convention by name.

    Raises:
        InvalidTermSheet: If ``name`` is not a registered day-count convention.
    """
    key = _normalize_key(name)
    if key not in _DAYCOUNT_REGISTRY:
        available = sorted({conv.name for conv in _DAYCOUNT_REGISTRY.values()})
        raise InvalidTermSheet(
            f"Unknown day-count convention {name!r}. Available: {available}"
        )
    return _DAYCOUNT_REGISTRY[key]


def _validate_date_order(d1: date, d2: date) -> None:
    if d2 < d1:
        raise InvalidTermSheet(f"d2 ({d2}) must be on or after d1 ({d1})")


def _is_last_day_of_feb(d: date) -> bool:
    return d.month == 2 and d.day == calendar.monthrange(d.year, 2)[1]


def _thirty_360_formula(d1_y: int, d1_m: int, d1_d: int, d2_y: int, d2_m: int, d2_d: int) -> int:
    return 360 * (d2_y - d1_y) + 30 * (d2_m - d1_m) + (d2_d - d1_d)


@register_daycount("30/360 US", aliases=("30/360", "30/360 BOND BASIS"))
@dataclass(frozen=True)
class Thirty360US:
    """30/360 US (Bond Basis, ISDA 2006 Section 4.16(f)).

    Formula:
        ``(360 * (Y2 - Y1) + 30 * (M2 - M1) + (D2 - D1)) / 360``
        where ``D1 = 30`` if ``D1 == 31`` (or if ``end_of_month`` is True and ``d1`` is the
        last day of February), and ``D2 = 30`` if ``D2 == 31`` and ``D1 == 30`` (or if
        ``end_of_month`` is True and both ``d1`` and ``d2`` are the last day of February).
    """

    name: str = "30/360 US"

    def day_count(
        self,
        d1: date,
        d2: date,
        *,
        end_of_month: bool = False,
        termination_date: date | None = None,
    ) -> int:
        _validate_date_order(d1, d2)
        if d1 == d2:
            return 0
        d1_day = d1.day
        d2_day = d2.day

        if end_of_month and _is_last_day_of_feb(d1):
            if _is_last_day_of_feb(d2):
                d2_day = 30
            d1_day = 30

        if d1_day == 31:
            d1_day = 30
        if d2_day == 31 and d1_day == 30:
            d2_day = 30

        return _thirty_360_formula(d1.year, d1.month, d1_day, d2.year, d2.month, d2_day)

    def year_fraction(
        self,
        d1: date,
        d2: date,
        *,
        ref_start: date | None = None,
        ref_end: date | None = None,
        frequency: int | None = None,
        end_of_month: bool = False,
        termination_date: date | None = None,
    ) -> Decimal:
        days = self.day_count(d1, d2, end_of_month=end_of_month)
        return Decimal(days) / Decimal(360)


@register_daycount("30E/360", aliases=("30E/360 EUROBOND", "EUROBOND BASIS"))
@dataclass(frozen=True)
class ThirtyE360:
    """30E/360 (Eurobond Basis, ISDA 2006 Section 4.16(g)).

    Formula:
        ``(360 * (Y2 - Y1) + 30 * (M2 - M1) + (D2 - D1)) / 360``
        where ``D1 = min(d1.day, 30)`` and ``D2 = min(d2.day, 30)``.
    """

    name: str = "30E/360"

    def day_count(
        self,
        d1: date,
        d2: date,
        *,
        end_of_month: bool = False,
        termination_date: date | None = None,
    ) -> int:
        _validate_date_order(d1, d2)
        if d1 == d2:
            return 0
        d1_day = 30 if d1.day == 31 else d1.day
        d2_day = 30 if d2.day == 31 else d2.day
        return _thirty_360_formula(d1.year, d1.month, d1_day, d2.year, d2.month, d2_day)

    def year_fraction(
        self,
        d1: date,
        d2: date,
        *,
        ref_start: date | None = None,
        ref_end: date | None = None,
        frequency: int | None = None,
        end_of_month: bool = False,
        termination_date: date | None = None,
    ) -> Decimal:
        days = self.day_count(d1, d2)
        return Decimal(days) / Decimal(360)


@register_daycount("30E/360 ISDA")
@dataclass(frozen=True)
class ThirtyE360ISDA:
    """30E/360 ISDA (ISDA 2006 Section 4.16(h)).

    Formula:
        ``(360 * (Y2 - Y1) + 30 * (M2 - M1) + (D2 - D1)) / 360``
        where ``D1 = 30`` if ``d1`` is the last day of February or ``d1.day == 31``,
        and ``D2 = 30`` if ``d2.day == 31`` or (``d2`` is the last day of February
        and ``d2 != termination_date``).
    """

    name: str = "30E/360 ISDA"

    def day_count(
        self,
        d1: date,
        d2: date,
        *,
        end_of_month: bool = False,
        termination_date: date | None = None,
    ) -> int:
        _validate_date_order(d1, d2)
        if d1 == d2:
            return 0
        d1_day = 30 if (d1.day == 31 or _is_last_day_of_feb(d1)) else d1.day
        is_term = termination_date is not None and d2 == termination_date
        d2_day = 30 if (d2.day == 31 or (_is_last_day_of_feb(d2) and not is_term)) else d2.day
        return _thirty_360_formula(d1.year, d1.month, d1_day, d2.year, d2.month, d2_day)

    def year_fraction(
        self,
        d1: date,
        d2: date,
        *,
        ref_start: date | None = None,
        ref_end: date | None = None,
        frequency: int | None = None,
        end_of_month: bool = False,
        termination_date: date | None = None,
    ) -> Decimal:
        days = self.day_count(d1, d2, termination_date=termination_date)
        return Decimal(days) / Decimal(360)


@register_daycount("ACT/360", aliases=("ACTUAL/360",))
@dataclass(frozen=True)
class Act360:
    """Actual/360 (ISDA 2006 Section 4.16(e)).

    Formula:
        ``(d2 - d1).days / 360``
    """

    name: str = "ACT/360"

    def day_count(
        self,
        d1: date,
        d2: date,
        *,
        end_of_month: bool = False,
        termination_date: date | None = None,
    ) -> int:
        _validate_date_order(d1, d2)
        return (d2 - d1).days

    def year_fraction(
        self,
        d1: date,
        d2: date,
        *,
        ref_start: date | None = None,
        ref_end: date | None = None,
        frequency: int | None = None,
        end_of_month: bool = False,
        termination_date: date | None = None,
    ) -> Decimal:
        return Decimal(self.day_count(d1, d2)) / Decimal(360)


@register_daycount("ACT/365F", aliases=("ACTUAL/365F", "ACT/365 FIXED"))
@dataclass(frozen=True)
class Act365Fixed:
    """Actual/365 Fixed (ISDA 2006 Section 4.16(d)).

    Formula:
        ``(d2 - d1).days / 365`` (denominator is always 365, even in leap years).
    """

    name: str = "ACT/365F"

    def day_count(
        self,
        d1: date,
        d2: date,
        *,
        end_of_month: bool = False,
        termination_date: date | None = None,
    ) -> int:
        _validate_date_order(d1, d2)
        return (d2 - d1).days

    def year_fraction(
        self,
        d1: date,
        d2: date,
        *,
        ref_start: date | None = None,
        ref_end: date | None = None,
        frequency: int | None = None,
        end_of_month: bool = False,
        termination_date: date | None = None,
    ) -> Decimal:
        return Decimal(self.day_count(d1, d2)) / Decimal(365)


@register_daycount("ACT/ACT ISDA", aliases=("ACTUAL/ACTUAL ISDA", "ACT/ACT"))
@dataclass(frozen=True)
class ActActISDA:
    """Actual/Actual ISDA (ISDA 2006 Section 4.16(b)).

    Formula:
        Sum over each calendar year ``y`` touched by ``[d1, d2)`` of
        ``days_in_year_y / (366 if is_leap(y) else 365)``.
    """

    name: str = "ACT/ACT ISDA"

    def day_count(
        self,
        d1: date,
        d2: date,
        *,
        end_of_month: bool = False,
        termination_date: date | None = None,
    ) -> int:
        _validate_date_order(d1, d2)
        return (d2 - d1).days

    def year_fraction(
        self,
        d1: date,
        d2: date,
        *,
        ref_start: date | None = None,
        ref_end: date | None = None,
        frequency: int | None = None,
        end_of_month: bool = False,
        termination_date: date | None = None,
    ) -> Decimal:
        _validate_date_order(d1, d2)
        if d1 == d2:
            return Decimal("0")

        total = Decimal("0")
        for year in range(d1.year, d2.year + 1):
            start = max(d1, date(year, 1, 1))
            end = min(d2, date(year + 1, 1, 1))
            if end > start:
                denom = 366 if calendar.isleap(year) else 365
                total += Decimal((end - start).days) / Decimal(denom)
        return total


@register_daycount("ACT/ACT ICMA", aliases=("ACTUAL/ACTUAL ICMA", "ACT/ACT AFB"))
@dataclass(frozen=True)
class ActActICMA:
    """Actual/Actual ICMA (Rule 251, ISDA 2006 Section 4.16(c)).

    Formula:
        ``(d2 - d1).days / (frequency * (ref_end - ref_start).days)``
        where ``[ref_start, ref_end]`` is the regular (or quasi) coupon period and
        ``frequency`` is the annual coupon frequency (1, 2, 4, or 12).
    """

    name: str = "ACT/ACT ICMA"

    def day_count(
        self,
        d1: date,
        d2: date,
        *,
        end_of_month: bool = False,
        termination_date: date | None = None,
    ) -> int:
        _validate_date_order(d1, d2)
        return (d2 - d1).days

    def year_fraction(
        self,
        d1: date,
        d2: date,
        *,
        ref_start: date | None = None,
        ref_end: date | None = None,
        frequency: int | None = None,
        end_of_month: bool = False,
        termination_date: date | None = None,
    ) -> Decimal:
        _validate_date_order(d1, d2)
        if ref_start is None or ref_end is None or frequency is None:
            raise InvalidTermSheet(
                "ACT/ACT ICMA requires ref_start, ref_end, and frequency"
            )
        if ref_end <= ref_start:
            raise InvalidTermSheet(
                f"ACT/ACT ICMA requires ref_end ({ref_end}) > ref_start ({ref_start})"
            )
        if frequency <= 0:
            raise InvalidTermSheet(f"ACT/ACT ICMA requires frequency > 0, got {frequency}")
        if d1 == d2:
            return Decimal("0")

        period_days = (ref_end - ref_start).days
        return Decimal((d2 - d1).days) / (Decimal(frequency) * Decimal(period_days))
