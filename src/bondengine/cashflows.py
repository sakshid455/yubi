"""Deterministic ``Decimal`` cashflow generation for fixed, zero, amortizing, and step-up bonds."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from bondengine.daycount import DayCountConvention, get_daycount
from bondengine.models import StepUpItem, TermSheet
from bondengine.schedule import SchedulePeriod, add_months, generate_schedule


@dataclass(frozen=True)
class CashFlow:
    """Single contractual bond cashflow event.

    Attributes:
        pay_date: Business-day adjusted payment date.
        accrual_start: Unadjusted start date of the accrual period.
        accrual_end: Unadjusted end date of the accrual period.
        coupon_amount: Coupon interest paid on ``pay_date`` (``Decimal``).
        principal_amount: Principal repaid on ``pay_date`` (``Decimal``).
    """

    pay_date: date
    accrual_start: date
    accrual_end: date
    coupon_amount: Decimal
    principal_amount: Decimal

    @property
    def total_amount(self) -> Decimal:
        """Total cashflow (coupon + principal) paid on ``pay_date``."""
        return self.coupon_amount + self.principal_amount


def _effective_coupon_rate(
    accrual_start: date,
    base_rate: Decimal,
    step_up: list[StepUpItem] | None,
) -> Decimal:
    if not step_up:
        return base_rate
    rate = base_rate
    for item in step_up:
        if item.effective_date <= accrual_start:
            rate = item.coupon_rate
        else:
            break
    return rate


def _period_year_fraction(
    period: SchedulePeriod,
    daycount: DayCountConvention,
    term_sheet: TermSheet,
) -> Decimal:
    # Handle long first stubs under ACT/ACT ICMA by splitting at notional ref_start.
    if (
        daycount.name == "ACT/ACT ICMA"
        and period.accrual_start < period.ref_start
        and term_sheet.frequency > 0
    ):
        step_months = 12 // term_sheet.frequency
        prev_ref = add_months(
            period.ref_start,
            -step_months,
            end_of_month=term_sheet.end_of_month,
            anchor_day=period.ref_end.day,
        )
        stub_yf = daycount.year_fraction(
            period.accrual_start,
            period.ref_start,
            ref_start=prev_ref,
            ref_end=period.ref_start,
            frequency=term_sheet.frequency,
            end_of_month=term_sheet.end_of_month,
            termination_date=term_sheet.maturity_date,
        )
        reg_yf = daycount.year_fraction(
            period.ref_start,
            period.accrual_end,
            ref_start=period.ref_start,
            ref_end=period.ref_end,
            frequency=term_sheet.frequency,
            end_of_month=term_sheet.end_of_month,
            termination_date=term_sheet.maturity_date,
        )
        return stub_yf + reg_yf

    return daycount.year_fraction(
        period.accrual_start,
        period.accrual_end,
        ref_start=period.ref_start,
        ref_end=period.ref_end,
        frequency=term_sheet.frequency,
        end_of_month=term_sheet.end_of_month,
        termination_date=term_sheet.maturity_date,
    )


def generate_cashflows(term_sheet: TermSheet) -> list[CashFlow]:
    """Generate all contractual ``CashFlow`` events for ``term_sheet``.

    Rules:
        - Outstanding principal starts at ``face_value`` (100% notional) and decreases
          after each amortization event falling in ``(accrual_start, accrual_end]``.
        - Coupon for each period is ``outstanding * rate * year_fraction``.
        - Total principal repaid across all flows equals ``face_value * redemption_pct / 100``.
    """
    schedule = generate_schedule(term_sheet)
    daycount = get_daycount(term_sheet.day_count)
    redemption_mult = term_sheet.redemption_pct / Decimal("100")

    remaining_pct = Decimal("100")
    amort_items = term_sheet.amortization or []
    amort_idx = 0

    flows: list[CashFlow] = []
    n_periods = len(schedule)

    for idx, period in enumerate(schedule):
        is_last = idx == n_periods - 1
        outstanding = term_sheet.face_value * (remaining_pct / Decimal("100"))

        if term_sheet.frequency == 0:
            coupon_amount = Decimal("0")
        else:
            rate = _effective_coupon_rate(
                period.accrual_start, term_sheet.coupon_rate, term_sheet.step_up
            )
            yf = _period_year_fraction(period, daycount, term_sheet)
            coupon_amount = outstanding * rate * yf

        repaid_pct = Decimal("0")
        while amort_idx < len(amort_items):
            item = amort_items[amort_idx]
            if item.payment_date <= period.accrual_end:
                repaid_pct += item.principal_pct
                amort_idx += 1
            else:
                break

        remaining_pct -= repaid_pct
        if is_last and remaining_pct > Decimal("0"):
            repaid_pct += remaining_pct
            remaining_pct = Decimal("0")

        principal_amount = term_sheet.face_value * (repaid_pct / Decimal("100")) * redemption_mult

        flows.append(
            CashFlow(
                pay_date=period.pay_date,
                accrual_start=period.accrual_start,
                accrual_end=period.accrual_end,
                coupon_amount=coupon_amount,
                principal_amount=principal_amount,
            )
        )

    return flows
