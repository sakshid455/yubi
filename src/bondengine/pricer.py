"""High-precision ``Decimal`` reference bond pricer."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from bondengine.calendars import add_business_days
from bondengine.cashflows import CashFlow, generate_cashflows
from bondengine.daycount import DayCountConvention, get_daycount
from bondengine.errors import InvalidTermSheet
from bondengine.models import TermSheet
from bondengine.rounding import working_context
from bondengine.schedule import SchedulePeriod, generate_schedule

VALID_COMPOUNDING = frozenset({"periodic", "annual", "continuous"})
MAX_ABS_YIELD = Decimal("100")


@dataclass(frozen=True)
class CashFlowPV:
    """Present value breakdown for a single future cashflow."""

    pay_date: date
    accrual_start: date
    accrual_end: date
    coupon_amount: Decimal
    principal_amount: Decimal
    total_amount: Decimal
    discount_factor: Decimal
    present_value: Decimal


@dataclass(frozen=True)
class PriceResult:
    """Full explainable bond pricing output from the ``Decimal`` reference engine."""

    clean: Decimal
    dirty: Decimal
    accrued: Decimal
    yield_: Decimal
    settlement_date: date
    face_value: Decimal
    pv_breakdown: tuple[CashFlowPV, ...]

    @property
    def clean_pct(self) -> Decimal:
        """Clean price quoted per 100 of face value."""
        return (self.clean * Decimal("100")) / self.face_value

    @property
    def dirty_pct(self) -> Decimal:
        """Dirty (full) price quoted per 100 of face value."""
        return (self.dirty * Decimal("100")) / self.face_value

    @property
    def accrued_pct(self) -> Decimal:
        """Accrued interest quoted per 100 of face value."""
        return (self.accrued * Decimal("100")) / self.face_value


def settlement_date_from_trade(trade_date: date, termsheet: TermSheet) -> date:
    """Compute the settlement date as ``trade_date + settlement_days`` business days."""
    return add_business_days(trade_date, termsheet.settlement_days, termsheet.calendar)


def _find_current_period(
    schedule: list[SchedulePeriod],
    settlement_date: date,
) -> tuple[int, SchedulePeriod]:
    for idx, period in enumerate(schedule):
        if period.accrual_start <= settlement_date < period.accrual_end:
            return idx, period
    raise InvalidTermSheet(
        f"Could not locate accrual period containing settlement_date ({settlement_date})"
    )


def _accrued_and_ex_coupon(
    termsheet: TermSheet,
    settlement_date: date,
    current_period: SchedulePeriod,
    current_flow: CashFlow,
    daycount: DayCountConvention,
) -> tuple[Decimal, bool]:
    """Return ``(accrued_interest, is_ex_coupon)`` for ``settlement_date``."""
    if termsheet.frequency == 0:
        return Decimal("0"), False

    is_ex = False
    if termsheet.ex_coupon_days is not None and termsheet.ex_coupon_days > 0:
        ex_date = add_business_days(
            current_period.pay_date, -termsheet.ex_coupon_days, termsheet.calendar
        )
        if settlement_date >= ex_date:
            is_ex = True

    if settlement_date == current_period.accrual_start and not is_ex:
        return Decimal("0"), False

    yf_period = daycount.year_fraction(
        current_period.accrual_start,
        current_period.accrual_end,
        ref_start=current_period.ref_start,
        ref_end=current_period.ref_end,
        frequency=termsheet.frequency,
        end_of_month=termsheet.end_of_month,
        termination_date=termsheet.maturity_date,
    )
    if yf_period == Decimal("0"):
        return Decimal("0"), is_ex

    if is_ex:
        yf_rem = daycount.year_fraction(
            settlement_date,
            current_period.accrual_end,
            ref_start=current_period.ref_start,
            ref_end=current_period.ref_end,
            frequency=termsheet.frequency,
            end_of_month=termsheet.end_of_month,
            termination_date=termsheet.maturity_date,
        )
        accrued = -(current_flow.coupon_amount * (yf_rem / yf_period))
        return accrued, True

    yf_acc = daycount.year_fraction(
        current_period.accrual_start,
        settlement_date,
        ref_start=current_period.ref_start,
        ref_end=current_period.ref_end,
        frequency=termsheet.frequency,
        end_of_month=termsheet.end_of_month,
        termination_date=termsheet.maturity_date,
    )
    accrued = current_flow.coupon_amount * (yf_acc / yf_period)
    return accrued, False


def _period_fraction_remaining(
    settlement_date: date,
    current_period: SchedulePeriod,
    daycount: DayCountConvention,
    termsheet: TermSheet,
) -> Decimal:
    """Fraction ``w in (0, 1]`` of the current coupon period remaining after settlement."""
    if settlement_date == current_period.accrual_start and not current_period.is_stub:
        return Decimal("1")

    yf_rem = daycount.year_fraction(
        settlement_date,
        current_period.accrual_end,
        ref_start=current_period.ref_start,
        ref_end=current_period.ref_end,
        frequency=termsheet.frequency,
        end_of_month=termsheet.end_of_month,
        termination_date=termsheet.maturity_date,
    )
    yf_ref = daycount.year_fraction(
        current_period.ref_start,
        current_period.ref_end,
        ref_start=current_period.ref_start,
        ref_end=current_period.ref_end,
        frequency=termsheet.frequency,
        end_of_month=termsheet.end_of_month,
        termination_date=termsheet.maturity_date,
    )
    if yf_ref == Decimal("0"):
        return Decimal("1")
    return yf_rem / yf_ref


def price_from_yield(
    termsheet: TermSheet,
    settlement_date: date,
    yield_: Decimal,
    compounding: str = "periodic",
) -> PriceResult:
    """Price a bond from its yield using the ``Decimal`` reference path.

    Args:
        termsheet: Validated bond term sheet.
        settlement_date: Settlement date (must satisfy ``issue_date <= settlement < maturity``).
        yield_: Annualized yield as a decimal (e.g. ``Decimal('0.06')`` for 6%).
        compounding: One of ``'periodic'`` (street convention), ``'annual'``, or ``'continuous'``.

    Returns:
        A frozen ``PriceResult`` with ``clean``, ``dirty``, ``accrued``, and per-cashflow PVs.
    """
    if settlement_date < termsheet.issue_date:
        raise InvalidTermSheet(
            f"settlement_date ({settlement_date}) cannot be before issue_date "
            f"({termsheet.issue_date})"
        )
    if settlement_date >= termsheet.maturity_date:
        raise InvalidTermSheet(
            f"settlement_date ({settlement_date}) must be strictly before maturity_date "
            f"({termsheet.maturity_date})"
        )

    comp = compounding.strip().lower()
    if comp not in VALID_COMPOUNDING:
        raise InvalidTermSheet(
            f"Unknown compounding {compounding!r}. Available: {sorted(VALID_COMPOUNDING)}"
        )

    y_dec = Decimal(yield_)
    if not y_dec.is_finite():
        raise InvalidTermSheet(f"yield_ must be finite, got {yield_}")
    if abs(y_dec) > MAX_ABS_YIELD:
        raise InvalidTermSheet(
            f"yield_ ({y_dec}) exceeds maximum supported magnitude ({MAX_ABS_YIELD})"
        )

    with working_context():
        schedule = generate_schedule(termsheet)
        flows = generate_cashflows(termsheet)
        daycount = get_daycount(termsheet.day_count)

        cur_idx, cur_period = _find_current_period(schedule, settlement_date)
        cur_flow = flows[cur_idx]

        accrued, is_ex = _accrued_and_ex_coupon(
            termsheet, settlement_date, cur_period, cur_flow, daycount
        )

        future_flows = flows[cur_idx:]
        n_future = len(future_flows)

        if comp == "periodic":
            freq = Decimal(termsheet.frequency if termsheet.frequency > 0 else 2)
            base = Decimal("1") + (y_dec / freq)
            if base <= Decimal("0"):
                raise InvalidTermSheet(
                    f"Yield {y_dec} is invalid for periodic compounding (1 + y/f <= 0)"
                )
        elif comp == "annual":
            base = Decimal("1") + y_dec
            if base <= Decimal("0"):
                raise InvalidTermSheet(
                    f"Yield {y_dec} is invalid for annual compounding (1 + y <= 0)"
                )

        w = (
            _period_fraction_remaining(settlement_date, cur_period, daycount, termsheet)
            if termsheet.frequency > 0
            else Decimal("0")
        )

        breakdown: list[CashFlowPV] = []
        dirty = Decimal("0")

        for k_idx, cf in enumerate(future_flows):
            coupon = Decimal("0") if (k_idx == 0 and is_ex) else cf.coupon_amount
            principal = cf.principal_amount
            total = coupon + principal

            if comp == "periodic":
                if termsheet.frequency == 0:
                    t_years = daycount.year_fraction(
                        settlement_date,
                        cf.accrual_end,
                        ref_start=termsheet.issue_date,
                        ref_end=termsheet.maturity_date,
                        frequency=2,
                        end_of_month=termsheet.end_of_month,
                        termination_date=termsheet.maturity_date,
                    )
                    n_periods = t_years * freq
                    df = base ** (-n_periods)
                elif n_future == 1:
                    # Final coupon period: street-convention simple-interest discounting.
                    simple_denom = Decimal("1") + (y_dec / freq) * w
                    if simple_denom <= Decimal("0"):
                        raise InvalidTermSheet(
                            f"Yield {y_dec} causes non-positive simple discount denominator"
                        )
                    df = Decimal("1") / simple_denom
                else:
                    exponent = Decimal(k_idx) + w
                    df = base ** (-exponent)
            elif comp == "annual":
                t_years = daycount.year_fraction(
                    settlement_date,
                    cf.accrual_end,
                    ref_start=cur_period.ref_start,
                    ref_end=cur_period.ref_end,
                    frequency=max(termsheet.frequency, 1),
                    end_of_month=termsheet.end_of_month,
                    termination_date=termsheet.maturity_date,
                )
                df = base ** (-t_years)
            else:
                # Continuous compounding
                t_years = daycount.year_fraction(
                    settlement_date,
                    cf.accrual_end,
                    ref_start=cur_period.ref_start,
                    ref_end=cur_period.ref_end,
                    frequency=max(termsheet.frequency, 1),
                    end_of_month=termsheet.end_of_month,
                    termination_date=termsheet.maturity_date,
                )
                df = (-y_dec * t_years).exp()

            pv = total * df
            dirty += pv
            breakdown.append(
                CashFlowPV(
                    pay_date=cf.pay_date,
                    accrual_start=cf.accrual_start,
                    accrual_end=cf.accrual_end,
                    coupon_amount=coupon,
                    principal_amount=principal,
                    total_amount=total,
                    discount_factor=df,
                    present_value=pv,
                )
            )

        clean = dirty - accrued

    return PriceResult(
        clean=clean,
        dirty=dirty,
        accrued=accrued,
        yield_=y_dec,
        settlement_date=settlement_date,
        face_value=termsheet.face_value,
        pv_breakdown=tuple(breakdown),
    )
