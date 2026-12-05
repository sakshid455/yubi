"""Coupon schedule generation with stub, EOM, and business-day adjustment support."""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date, timedelta

from bondengine.calendars import adjust_date
from bondengine.errors import InvalidTermSheet
from bondengine.models import TermSheet


@dataclass(frozen=True)
class SchedulePeriod:
    """Single accrual and payment period in a bond's coupon schedule.

    Attributes:
        accrual_start: Unadjusted start date of the accrual period.
        accrual_end: Unadjusted end date of the accrual period.
        pay_date: Business-day adjusted payment date corresponding to ``accrual_end``.
        ref_start: Notional regular period start date (used by ``ACT/ACT ICMA`` stubs).
        ref_end: Notional regular period end date (used by ``ACT/ACT ICMA`` stubs).
        is_stub: True if the period length differs from a regular coupon period.
    """

    accrual_start: date
    accrual_end: date
    pay_date: date
    ref_start: date
    ref_end: date
    is_stub: bool = False


def _is_eom(d: date) -> bool:
    return d.day == calendar.monthrange(d.year, d.month)[1]


def add_months(
    d: date,
    months: int,
    *,
    end_of_month: bool = False,
    anchor_day: int | None = None,
) -> date:
    """Shift ``d`` by ``months`` calendar months, honouring ``end_of_month`` when enabled."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    target_year, zero_based_month = divmod(total_months, 12)
    target_month = zero_based_month + 1
    last_day = calendar.monthrange(target_year, target_month)[1]

    if end_of_month and _is_eom(d):
        target_day = last_day
    else:
        base_day = anchor_day if anchor_day is not None else d.day
        target_day = min(base_day, last_day)

    return date(target_year, target_month, target_day)


def _step_from_anchor(anchor: date, step_index: int, step_months: int, eom: bool) -> date:
    return (
        add_months(
            anchor,
            step_index * step_months,
            end_of_month=eom and _is_eom(anchor),
            anchor_day=anchor.day,
        )
        + timedelta(days=1)
    )


def generate_schedule(term_sheet: TermSheet) -> list[SchedulePeriod]:
    """Generate a deterministic, chronologically ordered coupon schedule.

    Standard market convention generates regular coupon dates backward from
    ``maturity_date``. If ``first_coupon_date`` is provided:
    - When ``first_coupon_date`` lies on the backward grid from ``maturity_date``,
      ``[issue_date, first_coupon_date]`` forms a regular, short-first, or long-first period.
    - When ``first_coupon_date`` is off-grid, regular periods roll forward from
      ``first_coupon_date`` until ``maturity_date``, producing a short last stub.
    """
    bdc = term_sheet.business_day_convention
    cal = term_sheet.calendar

    if term_sheet.frequency == 0:
        pay_date = adjust_date(term_sheet.maturity_date, bdc, cal)
        return [
            SchedulePeriod(
                accrual_start=term_sheet.issue_date,
                accrual_end=term_sheet.maturity_date,
                pay_date=pay_date,
                ref_start=term_sheet.issue_date,
                ref_end=term_sheet.maturity_date,
                is_stub=False,
            )
        ]

    step_months = 12 // term_sheet.frequency
    eom = term_sheet.end_of_month
    issue = term_sheet.issue_date
    maturity = term_sheet.maturity_date
    first_cpn = term_sheet.first_coupon_date

    if first_cpn is None:
        return _build_backward_schedule(issue, maturity, step_months, eom, bdc, cal)

    # Check whether first_coupon_date aligns with backward stepping from maturity_date.
    backward_dates = [maturity]
    k = 1
    while True:
        prev = _step_from_anchor(maturity, -k, step_months, eom)
        if prev <= first_cpn:
            break
        backward_dates.append(prev)
        k += 1

    if prev == first_cpn:
        # Aligned with maturity_date; first period [issue, first_cpn] may be regular/short/long.
        regular_dates = list(reversed(backward_dates))
        one_back = _step_from_anchor(first_cpn, -1, step_months, eom)
        is_first_stub = issue != one_back
        periods = [
            SchedulePeriod(
                accrual_start=issue,
                accrual_end=first_cpn,
                pay_date=adjust_date(first_cpn, bdc, cal),
                ref_start=one_back,
                ref_end=first_cpn,
                is_stub=is_first_stub,
            )
        ]
        prev_d = first_cpn
        for next_d in regular_dates:
            periods.append(
                SchedulePeriod(
                    accrual_start=prev_d,
                    accrual_end=next_d,
                    pay_date=adjust_date(next_d, bdc, cal),
                    ref_start=prev_d,
                    ref_end=next_d,
                    is_stub=False,
                )
            )
            prev_d = next_d
        return periods

    # Off-grid first_coupon_date: roll forward from first_coupon_date, creating a last stub.
    one_back = _step_from_anchor(first_cpn, -1, step_months, eom)
    periods = [
        SchedulePeriod(
            accrual_start=issue,
            accrual_end=first_cpn,
            pay_date=adjust_date(first_cpn, bdc, cal),
            ref_start=one_back,
            ref_end=first_cpn,
            is_stub=(issue != one_back),
        )
    ]
    prev_d = first_cpn
    m = 1
    while prev_d < maturity:
        next_regular = _step_from_anchor(first_cpn, m, step_months, eom)
        if next_regular >= maturity:
            is_last_stub = next_regular > maturity
            periods.append(
                SchedulePeriod(
                    accrual_start=prev_d,
                    accrual_end=maturity,
                    pay_date=adjust_date(maturity, bdc, cal),
                    ref_start=prev_d,
                    ref_end=next_regular,
                    is_stub=is_last_stub,
                )
            )
            break
        periods.append(
            SchedulePeriod(
                accrual_start=prev_d,
                accrual_end=next_regular,
                pay_date=adjust_date(next_regular, bdc, cal),
                ref_start=prev_d,
                ref_end=next_regular,
                is_stub=False,
            )
        )
        prev_d = next_regular
        m += 1

    if periods[-1].accrual_end != maturity:
        raise InvalidTermSheet("Schedule failed to terminate on maturity_date")
    return periods


def _build_backward_schedule(
    issue: date,
    maturity: date,
    step_months: int,
    eom: bool,
    bdc: str,
    cal: str,
) -> list[SchedulePeriod]:
    dates_desc = [maturity]
    k = 1
    while True:
        prev = _step_from_anchor(maturity, -k, step_months, eom)
        if prev <= issue:
            break
        dates_desc.append(prev)
        k += 1

    dates_asc = list(reversed(dates_desc))
    first_end = dates_asc[0]
    is_first_stub = prev < issue

    periods = [
        SchedulePeriod(
            accrual_start=issue,
            accrual_end=first_end,
            pay_date=adjust_date(first_end, bdc, cal),
            ref_start=prev,
            ref_end=first_end,
            is_stub=is_first_stub,
        )
    ]
    for idx in range(len(dates_asc) - 1):
        start_d = dates_asc[idx]
        end_d = dates_asc[idx + 1]
        periods.append(
            SchedulePeriod(
                accrual_start=start_d,
                accrual_end=end_d,
                pay_date=adjust_date(end_d, bdc, cal),
                ref_start=start_d,
                ref_end=end_d,
                is_stub=False,
            )
        )
    return periods
