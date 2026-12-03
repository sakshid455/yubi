"""Analytic and finite-difference interest-rate risk metrics."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from bondengine.cashflows import generate_cashflows
from bondengine.daycount import get_daycount
from bondengine.errors import InvalidTermSheet
from bondengine.models import TermSheet
from bondengine.pricer import (
    VALID_COMPOUNDING,
    _accrued_and_ex_coupon,
    _find_current_period,
    _period_fraction_remaining,
    price_from_yield,
)
from bondengine.rounding import working_context
from bondengine.schedule import generate_schedule


@dataclass(frozen=True)
class RiskMetrics:
    """Interest-rate sensitivity metrics for a bond at a given yield.

    Attributes:
        macaulay_duration: Present-value weighted average time to cashflows (years).
        modified_duration: Percentage price sensitivity to a unit change in yield.
        convexity: Second-order price sensitivity (curvature) in ``years^2``.
        dv01: Dollar value of 1 basis point (``0.0001`` yield change), positive for long bonds.
        dirty_price: Dirty price at ``yield_``.
    """

    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal
    dirty_price: Decimal


def compute_risk(
    termsheet: TermSheet,
    settlement_date: date,
    yield_: Decimal,
    compounding: str = "periodic",
) -> RiskMetrics:
    """Compute analytic Macaulay duration, modified duration, convexity, and DV01."""
    comp = compounding.strip().lower()
    if comp not in VALID_COMPOUNDING:
        raise InvalidTermSheet(
            f"Unknown compounding {compounding!r}. Available: {sorted(VALID_COMPOUNDING)}"
        )

    y_dec = Decimal(yield_)

    with working_context():
        price_res = price_from_yield(termsheet, settlement_date, y_dec, compounding=comp)
        dirty = price_res.dirty
        if dirty <= Decimal("0"):
            raise InvalidTermSheet("Cannot compute duration for non-positive dirty price")

        schedule = generate_schedule(termsheet)
        flows = generate_cashflows(termsheet)
        daycount = get_daycount(termsheet.day_count)
        cur_idx, cur_period = _find_current_period(schedule, settlement_date)
        _, is_ex = _accrued_and_ex_coupon(
            termsheet, settlement_date, cur_period, flows[cur_idx], daycount
        )

        is_zero = termsheet.frequency == 0
        freq = Decimal(termsheet.frequency if termsheet.frequency > 0 else 2)
        n_future = len(price_res.pv_breakdown)
        w = (
            _period_fraction_remaining(settlement_date, cur_period, daycount, termsheet)
            if not is_zero
            else Decimal("0")
        )
        is_last_simple = comp == "periodic" and (not is_zero) and n_future == 1

        times_years: list[Decimal] = []
        for k_idx, pv_item in enumerate(price_res.pv_breakdown):
            if comp == "periodic":
                if is_zero:
                    t_yr = daycount.year_fraction(
                        settlement_date,
                        pv_item.accrual_end,
                        ref_start=termsheet.issue_date,
                        ref_end=termsheet.maturity_date,
                        frequency=2,
                        end_of_month=termsheet.end_of_month,
                        termination_date=termsheet.maturity_date,
                    )
                elif is_last_simple:
                    t_yr = w / freq
                else:
                    t_yr = (Decimal(k_idx) + w) / freq
            else:
                t_yr = daycount.year_fraction(
                    settlement_date,
                    pv_item.accrual_end,
                    ref_start=cur_period.ref_start,
                    ref_end=cur_period.ref_end,
                    frequency=max(termsheet.frequency, 1),
                    end_of_month=termsheet.end_of_month,
                    termination_date=termsheet.maturity_date,
                )
            times_years.append(t_yr)

        if len(times_years) == 1:
            macaulay = times_years[0]
        else:
            weighted_t = sum(
                (
                    t_yr * pv_item.present_value
                    for t_yr, pv_item in zip(times_years, price_res.pv_breakdown, strict=True)
                ),
                Decimal("0"),
            )
            macaulay = weighted_t / dirty

        if comp == "periodic":
            if is_last_simple:
                t1 = times_years[0]
                denom = Decimal("1") + y_dec * t1
                modified = macaulay / denom
                convexity = (Decimal("2") * t1 * t1) / (denom * denom)
            else:
                base = Decimal("1") + (y_dec / freq)
                modified = macaulay / base
                inv_freq = Decimal("1") / freq
                conv_sum = sum(
                    (
                        t_yr * (t_yr + inv_freq) * pv_item.present_value
                        for t_yr, pv_item in zip(times_years, price_res.pv_breakdown, strict=True)
                    ),
                    Decimal("0"),
                )
                convexity = conv_sum / (dirty * base * base)
        elif comp == "annual":
            base = Decimal("1") + y_dec
            modified = macaulay / base
            conv_sum = sum(
                (
                    t_yr * (t_yr + Decimal("1")) * pv_item.present_value
                    for t_yr, pv_item in zip(times_years, price_res.pv_breakdown, strict=True)
                ),
                Decimal("0"),
            )
            convexity = conv_sum / (dirty * base * base)
        else:
            modified = macaulay
            conv_sum = sum(
                (
                    t_yr * t_yr * pv_item.present_value
                    for t_yr, pv_item in zip(times_years, price_res.pv_breakdown, strict=True)
                ),
                Decimal("0"),
            )
            convexity = conv_sum / dirty

        dv01 = modified * dirty * Decimal("0.0001")
        _ = is_ex

    return RiskMetrics(
        macaulay_duration=macaulay,
        modified_duration=modified,
        convexity=convexity,
        dv01=dv01,
        dirty_price=dirty,
    )


def finite_difference_risk(
    termsheet: TermSheet,
    settlement_date: date,
    yield_: Decimal,
    *,
    compounding: str = "periodic",
    bump: Decimal = Decimal("0.0001"),
) -> RiskMetrics:
    """Cross-check modified duration, convexity, and DV01 via central finite differences."""
    y_dec = Decimal(yield_)
    bump_dec = Decimal(bump)
    with working_context():
        p0 = price_from_yield(termsheet, settlement_date, y_dec, compounding=compounding).dirty
        p_up = price_from_yield(
            termsheet, settlement_date, y_dec + bump_dec, compounding=compounding
        ).dirty
        p_down = price_from_yield(
            termsheet, settlement_date, y_dec - bump_dec, compounding=compounding
        ).dirty

        dp_dy = (p_up - p_down) / (Decimal("2") * bump_dec)
        d2p_dy2 = (p_up + p_down - Decimal("2") * p0) / (bump_dec * bump_dec)

        modified = -dp_dy / p0
        convexity = d2p_dy2 / p0
        dv01 = -dp_dy * Decimal("0.0001")
        # Macaulay is inferred from modified under periodic/annual for comparison.
        if compounding == "periodic":
            freq = Decimal(termsheet.frequency if termsheet.frequency > 0 else 2)
            macaulay = modified * (Decimal("1") + y_dec / freq)
        elif compounding == "annual":
            macaulay = modified * (Decimal("1") + y_dec)
        else:
            macaulay = modified

    return RiskMetrics(
        macaulay_duration=macaulay,
        modified_duration=modified,
        convexity=convexity,
        dv01=dv01,
        dirty_price=p0,
    )
