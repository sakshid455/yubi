"""Property-based tests for ``bondengine`` using Hypothesis."""

from __future__ import annotations

import os
from datetime import date, timedelta
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.batch import price_batch
from bondengine.models import AmortizationItem, StepUpItem, TermSheet
from bondengine.pricer import price_from_yield
from bondengine.schedule import add_months, generate_schedule
from bondengine.yield_solver import yield_from_price

MAX_EXAMPLES = int(os.environ.get("BONDENGINE_HYPOTHESIS_MAX_EXAMPLES", "50"))

ALL_DAY_COUNTS = (
    "30/360 US",
    "30E/360",
    "30E/360 ISDA",
    "ACT/360",
    "ACT/365F",
    "ACT/ACT ISDA",
    "ACT/ACT ICMA",
)
PAR_DAY_COUNTS = ("30/360 US", "30E/360", "30E/360 ISDA", "ACT/ACT ICMA")
FREQUENCIES = (0, 1, 2, 4, 12)
BDC_OPTIONS = ("UNADJUSTED", "FOLLOWING", "MODIFIED_FOLLOWING", "PRECEDING")
CALENDARS = ("WEEKEND_ONLY", "IN_SAMPLE")


@st.composite
def valid_bond_and_settlement(draw: st.DrawFn) -> tuple[TermSheet, date]:
    """Generate a random valid TermSheet (with optional features) and settlement_date."""
    freq = draw(st.sampled_from(FREQUENCIES))
    day_count = draw(st.sampled_from(ALL_DAY_COUNTS))
    bdc = draw(st.sampled_from(BDC_OPTIONS))
    calendar = draw(st.sampled_from(CALENDARS))
    eom = draw(st.booleans())
    face_value = Decimal(str(draw(st.sampled_from([100, 1000, 10000, 100000]))))
    redemption_pct = Decimal(str(draw(st.sampled_from([100, 100, 100, 102, 105]))))

    issue_offset = draw(st.integers(min_value=0, max_value=3650))
    issue_date = date(2015, 1, 1) + timedelta(days=issue_offset)
    tenor_days = draw(st.integers(min_value=180, max_value=3650))
    maturity_date = issue_date + timedelta(days=tenor_days)

    if freq == 0:
        coupon_rate = Decimal("0")
        first_coupon_date = None
        ex_coupon_days = None
    else:
        coupon_bps = draw(st.integers(min_value=50, max_value=1200))
        coupon_rate = Decimal(coupon_bps) / Decimal("10000")
        use_stub = draw(st.booleans())
        if use_stub and (maturity_date - issue_date).days > 60:
            stub_offset = draw(
                st.integers(min_value=30, max_value=min(365, (maturity_date - issue_date).days - 1))
            )
            first_coupon_date = issue_date + timedelta(days=stub_offset)
        else:
            first_coupon_date = None
        ex_coupon_days = draw(st.one_of(st.none(), st.integers(min_value=0, max_value=7)))

    # Optional amortization
    amortization: list[AmortizationItem] | None = None
    if draw(st.booleans()) and (maturity_date - issue_date).days > 90:
        n_amort = draw(st.integers(min_value=1, max_value=3))
        total_days = (maturity_date - issue_date).days
        offsets = sorted(
            draw(
                st.lists(
                    st.integers(min_value=30, max_value=total_days),
                    min_size=n_amort,
                    max_size=n_amort,
                    unique=True,
                )
            )
        )
        pct_each = Decimal(str(draw(st.integers(min_value=5, max_value=25))))
        amortization = [
            AmortizationItem(
                payment_date=issue_date + timedelta(days=off),
                principal_pct=pct_each,
            )
            for off in offsets
        ]

    # Optional step-up (only for coupon-bearing bonds)
    step_up: list[StepUpItem] | None = None
    if freq > 0 and draw(st.booleans()) and (maturity_date - issue_date).days > 90:
        n_steps = draw(st.integers(min_value=1, max_value=2))
        total_days = (maturity_date - issue_date).days
        offsets = sorted(
            draw(
                st.lists(
                    st.integers(min_value=30, max_value=total_days),
                    min_size=n_steps,
                    max_size=n_steps,
                    unique=True,
                )
            )
        )
        step_up = [
            StepUpItem(
                effective_date=issue_date + timedelta(days=off),
                coupon_rate=Decimal(draw(st.integers(min_value=50, max_value=1400)))
                / Decimal("10000"),
            )
            for off in offsets
        ]

    ts = TermSheet(
        isin="PROP001",
        face_value=face_value,
        issue_date=issue_date,
        maturity_date=maturity_date,
        coupon_rate=coupon_rate,
        frequency=freq,
        day_count=day_count,
        business_day_convention=bdc,
        calendar=calendar,
        redemption_pct=redemption_pct,
        end_of_month=eom,
        first_coupon_date=first_coupon_date,
        amortization=amortization,
        step_up=step_up,
        ex_coupon_days=ex_coupon_days,
    )

    total_days = (maturity_date - issue_date).days
    settle_offset = draw(st.integers(min_value=0, max_value=total_days - 1))
    settlement_date = issue_date + timedelta(days=settle_offset)
    return ts, settlement_date


@st.composite
def valid_par_bullet_bond(draw: st.DrawFn) -> tuple[TermSheet, date]:
    """Generate a regular fixed-rate bullet bond and an interior coupon settlement date."""
    freq = draw(st.sampled_from((1, 2, 4, 12)))
    day_count = draw(st.sampled_from(PAR_DAY_COUNTS))
    face_value = Decimal(str(draw(st.sampled_from([100, 1000, 10000]))))
    coupon_bps = draw(st.integers(min_value=50, max_value=1200))
    coupon_rate = Decimal(coupon_bps) / Decimal("10000")

    years = draw(st.integers(min_value=2, max_value=10))
    issue_date = date(2020, 1, 15)
    maturity_date = add_months(issue_date, years * 12, end_of_month=False)

    ts = TermSheet(
        isin="PAR001",
        face_value=face_value,
        issue_date=issue_date,
        maturity_date=maturity_date,
        coupon_rate=coupon_rate,
        frequency=freq,
        day_count=day_count,
        business_day_convention="UNADJUSTED",
        calendar="WEEKEND_ONLY",
        redemption_pct=Decimal("100"),
        end_of_month=False,
    )
    schedule = generate_schedule(ts)
    idx = draw(st.integers(min_value=0, max_value=len(schedule) - 1))
    settlement_date = schedule[idx].accrual_start
    return ts, settlement_date


@settings(max_examples=MAX_EXAMPLES, derandomize=True, deadline=None)
@given(data=valid_bond_and_settlement())
def test_schedule_dates_strictly_increase(data: tuple[TermSheet, date]) -> None:
    ts, _ = data
    schedule = generate_schedule(ts)
    assert len(schedule) >= 1
    for i, period in enumerate(schedule):
        assert period.accrual_start < period.accrual_end
        if i > 0:
            assert schedule[i - 1].accrual_start < period.accrual_start
            assert schedule[i - 1].accrual_end == period.accrual_start
            assert schedule[i - 1].pay_date <= period.pay_date


@settings(max_examples=MAX_EXAMPLES, derandomize=True, deadline=None)
@given(
    data=valid_bond_and_settlement(),
    y_bps=st.integers(min_value=-200, max_value=2000),
)
def test_dirty_clean_accrued_and_pv_sum_invariants(
    data: tuple[TermSheet, date],
    y_bps: int,
) -> None:
    ts, settle = data
    y = Decimal(y_bps) / Decimal("10000")
    res = price_from_yield(ts, settle, y)
    assert abs(res.dirty - (res.clean + res.accrued)) <= Decimal("1e-20")
    pv_sum = sum((cf.present_value for cf in res.pv_breakdown), Decimal("0"))
    assert abs(pv_sum - res.dirty) <= Decimal("1e-20")


@settings(max_examples=MAX_EXAMPLES, derandomize=True, deadline=None)
@given(
    data=valid_bond_and_settlement(),
    y1_bps=st.integers(min_value=-200, max_value=1500),
    delta_bps=st.integers(min_value=1, max_value=500),
)
def test_price_strictly_decreases_as_yield_rises(
    data: tuple[TermSheet, date],
    y1_bps: int,
    delta_bps: int,
) -> None:
    ts, settle = data
    y1 = Decimal(y1_bps) / Decimal("10000")
    y2 = Decimal(y1_bps + delta_bps) / Decimal("10000")
    r1 = price_from_yield(ts, settle, y1)
    r2 = price_from_yield(ts, settle, y2)
    assert r1.dirty > r2.dirty
    assert r1.clean > r2.clean


@settings(max_examples=MAX_EXAMPLES, derandomize=True, deadline=None)
@given(data=valid_par_bullet_bond())
def test_par_on_coupon_date_when_yield_equals_coupon(data: tuple[TermSheet, date]) -> None:
    ts, settle = data
    res = price_from_yield(ts, settle, ts.coupon_rate)
    assert res.accrued == Decimal("0")
    assert abs(res.clean - ts.face_value) <= Decimal("1e-18")
    assert abs(res.dirty - ts.face_value) <= Decimal("1e-18")


@settings(max_examples=MAX_EXAMPLES, derandomize=True, deadline=None)
@given(
    data=valid_bond_and_settlement(),
    y_bps=st.integers(min_value=-100, max_value=1500),
)
def test_yield_from_price_round_trip(
    data: tuple[TermSheet, date],
    y_bps: int,
) -> None:
    ts, settle = data
    y = Decimal(y_bps) / Decimal("10000")
    pr = price_from_yield(ts, settle, y)
    if pr.clean <= Decimal("0"):
        return
    yr = yield_from_price(ts, settle, pr.clean)
    assert abs(float(yr.yield_) - float(y)) <= 1e-9


@settings(max_examples=MAX_EXAMPLES, derandomize=True, deadline=None)
@given(
    data=valid_bond_and_settlement(),
    y_bps=st.integers(min_value=-100, max_value=1500),
)
def test_batch_price_matches_reference(
    data: tuple[TermSheet, date],
    y_bps: int,
) -> None:
    ts, settle = data
    y = Decimal(y_bps) / Decimal("10000")
    ref = price_from_yield(ts, settle, y)
    batch = price_batch([ts], [settle], [float(y)])
    assert float(ref.clean) == pytest.approx(float(batch.clean[0]), abs=1e-9, rel=1e-9)
    assert float(ref.dirty) == pytest.approx(float(batch.dirty[0]), abs=1e-9, rel=1e-9)
    assert float(ref.accrued) == pytest.approx(float(batch.accrued[0]), abs=1e-9, rel=1e-9)


@settings(max_examples=MAX_EXAMPLES, derandomize=True, deadline=None)
@given(
    data=valid_bond_and_settlement(),
    y_bps=st.integers(min_value=-100, max_value=1500),
)
def test_identical_outputs_across_repeated_runs(
    data: tuple[TermSheet, date],
    y_bps: int,
) -> None:
    ts, settle = data
    y = Decimal(y_bps) / Decimal("10000")
    r1 = price_from_yield(ts, settle, y)
    r2 = price_from_yield(ts, settle, y)
    assert r1 == r2
