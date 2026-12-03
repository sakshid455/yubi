"""Unit, edge-case, and invariant tests for ``bondengine.pricer`` and ``bondengine.rounding``."""

from datetime import date
from decimal import Decimal

import pytest

from bondengine.errors import InvalidTermSheet
from bondengine.models import TermSheet
from bondengine.pricer import price_from_yield, settlement_date_from_trade
from bondengine.rounding import quantize_cash, quantize_price


def _bullet_ts(**overrides: object) -> TermSheet:
    defaults: dict[str, object] = {
        "isin": "BOND001",
        "face_value": Decimal("100"),
        "issue_date": date(2024, 1, 15),
        "maturity_date": date(2029, 1, 15),
        "coupon_rate": Decimal("0.06"),
        "frequency": 2,
        "day_count": "30/360 US",
        "business_day_convention": "UNADJUSTED",
        "calendar": "WEEKEND_ONLY",
        "settlement_days": 2,
    }
    defaults.update(overrides)
    return TermSheet.from_dict(defaults)


def test_yield_equals_coupon_on_coupon_date_gives_par_invariant() -> None:
    ts = _bullet_ts(face_value=Decimal("100"))
    # Issue date (t=0) and an interior coupon date (2025-07-15)
    for settle in (date(2024, 1, 15), date(2025, 7, 15)):
        res = price_from_yield(ts, settle, Decimal("0.06"))
        assert res.accrued == Decimal("0")
        assert abs(res.clean - Decimal("100")) <= Decimal("1e-24")
        assert abs(res.clean_pct - Decimal("100")) <= Decimal("1e-24")
        assert res.dirty == res.clean + res.accrued
        assert sum(pv.present_value for pv in res.pv_breakdown) == res.dirty


def test_price_strictly_decreases_as_yield_increases_invariant() -> None:
    ts = _bullet_ts(face_value=Decimal("1000"))
    settle = date(2025, 4, 15)
    yields = [Decimal("-0.01"), Decimal("0"), Decimal("0.03"), Decimal("0.06"), Decimal("0.12")]
    results = [price_from_yield(ts, settle, y) for y in yields]

    for idx in range(len(results) - 1):
        assert results[idx].dirty > results[idx + 1].dirty
        assert results[idx].clean > results[idx + 1].clean


def test_dirty_equals_clean_plus_accrued_and_pv_sum_invariant() -> None:
    ts = _bullet_ts(face_value=Decimal("1000"), day_count="ACT/ACT ICMA")
    settle = date(2025, 4, 15)
    res = price_from_yield(ts, settle, Decimal("0.055"))
    assert res.dirty == res.clean + res.accrued
    assert sum(pv.present_value for pv in res.pv_breakdown) == res.dirty
    assert quantize_cash(res.dirty) >= Decimal("0")
    assert quantize_price(res.clean_pct) > Decimal("0")


def test_deterministic_across_100_repeated_calls() -> None:
    ts = _bullet_ts(face_value=Decimal("1000"))
    settle = date(2025, 3, 10)
    baseline = price_from_yield(ts, settle, Decimal("0.0525"))
    for _ in range(100):
        assert price_from_yield(ts, settle, Decimal("0.0525")) == baseline


def test_zero_coupon_bond_matches_closed_form_formula() -> None:
    ts = _bullet_ts(
        face_value=Decimal("1000"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        coupon_rate=Decimal("0"),
        frequency=0,
        day_count="30/360 US",
    )
    settle = date(2024, 1, 15)
    y = Decimal("0.06")
    res = price_from_yield(ts, settle, y, compounding="periodic")
    # 5 years, semi-annual compounding -> n = 10 periods
    expected = Decimal("1000") / ((Decimal("1") + y / Decimal("2")) ** 10)
    assert res.accrued == Decimal("0")
    assert abs(res.clean - expected) <= Decimal("1e-24")
    assert res.dirty == res.clean


def test_ex_coupon_period_produces_negative_accrued_and_excludes_coupon() -> None:
    ts = _bullet_ts(
        face_value=Decimal("100"),
        ex_coupon_days=7,
        calendar="WEEKEND_ONLY",
    )
    # Next coupon pay_date is 2025-07-15 (Tue). 7 business days before is 2025-07-04 (Fri).
    settle = date(2025, 7, 10)
    res = price_from_yield(ts, settle, Decimal("0.06"))
    assert res.accrued < Decimal("0")
    assert res.pv_breakdown[0].coupon_amount == Decimal("0")
    assert abs(res.dirty - (res.clean + res.accrued)) <= Decimal("1e-25")
    assert sum(pv.present_value for pv in res.pv_breakdown) == res.dirty


def test_last_coupon_period_uses_simple_interest() -> None:
    ts = _bullet_ts(face_value=Decimal("100"))
    # Last coupon period is [2028-07-15, 2029-01-15]. Halfway through: 2028-10-15 -> w = 0.5.
    settle = date(2028, 10, 15)
    y = Decimal("0.08")
    res = price_from_yield(ts, settle, y)
    assert len(res.pv_breakdown) == 1
    expected_df = Decimal("1") / (Decimal("1") + (y / Decimal("2")) * Decimal("0.5"))
    assert abs(res.pv_breakdown[0].discount_factor - expected_df) <= Decimal("1e-26")
    assert res.dirty == Decimal("103") * expected_df


def test_negative_yield_prices_above_par() -> None:
    ts = _bullet_ts(face_value=Decimal("100"), coupon_rate=Decimal("0.02"))
    res = price_from_yield(ts, date(2024, 1, 15), Decimal("-0.01"))
    assert res.clean > Decimal("100")


def test_settlement_after_maturity_or_before_issue_raises_typed_error() -> None:
    ts = _bullet_ts()
    with pytest.raises(InvalidTermSheet):
        price_from_yield(ts, date(2029, 1, 15), Decimal("0.05"))
    with pytest.raises(InvalidTermSheet):
        price_from_yield(ts, date(2029, 6, 1), Decimal("0.05"))
    with pytest.raises(InvalidTermSheet):
        price_from_yield(ts, date(2023, 12, 1), Decimal("0.05"))


def test_settlement_date_from_trade_uses_calendar() -> None:
    ts = _bullet_ts(settlement_days=2, calendar="IN_SAMPLE")
    # 2025-08-14 (Thu) + 2 business days skips Aug 15 (holiday) & Aug 16-17 (weekend) -> Aug 19
    assert settlement_date_from_trade(date(2025, 8, 14), ts) == date(2025, 8, 19)
