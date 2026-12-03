"""Unit, edge-case, and invariant tests for ``bondengine.risk``."""

from datetime import date
from decimal import Decimal

import pytest

from bondengine.models import TermSheet
from bondengine.risk import compute_risk, finite_difference_risk


def _make_ts(**overrides: object) -> TermSheet:
    defaults: dict[str, object] = {
        "isin": "RISK001",
        "face_value": Decimal("100"),
        "issue_date": date(2024, 1, 15),
        "maturity_date": date(2029, 1, 15),
        "coupon_rate": Decimal("0.06"),
        "frequency": 2,
        "day_count": "30/360 US",
        "business_day_convention": "UNADJUSTED",
        "calendar": "WEEKEND_ONLY",
    }
    defaults.update(overrides)
    return TermSheet.from_dict(defaults)


def test_zero_coupon_macaulay_duration_equals_time_to_maturity() -> None:
    ts = _make_ts(
        coupon_rate=Decimal("0"),
        frequency=0,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
    )
    risk = compute_risk(ts, date(2024, 1, 15), Decimal("0.05"))
    assert risk.macaulay_duration == Decimal("5")
    assert risk.modified_duration == Decimal("5") / (Decimal("1") + Decimal("0.05") / Decimal("2"))
    assert risk.convexity > Decimal("0")


def test_modified_duration_equals_macaulay_over_one_plus_y_over_f() -> None:
    ts = _make_ts(frequency=2, coupon_rate=Decimal("0.06"))
    y = Decimal("0.075")
    risk = compute_risk(ts, date(2025, 4, 15), y)
    expected_mod = risk.macaulay_duration / (Decimal("1") + y / Decimal("2"))
    assert abs(risk.modified_duration - expected_mod) <= Decimal("1e-24")
    assert risk.convexity > Decimal("0")


@pytest.mark.parametrize(
    "y",
    [Decimal("-0.01"), Decimal("0.05"), Decimal("0.20"), Decimal("1.00")],
)
def test_analytic_risk_matches_finite_difference(y: Decimal) -> None:
    ts = _make_ts()
    settle = date(2025, 3, 15)
    analytic = compute_risk(ts, settle, y)
    fd = finite_difference_risk(ts, settle, y, bump=Decimal("0.00001"))

    assert abs(analytic.modified_duration - fd.modified_duration) < Decimal("1e-6")
    assert abs(analytic.convexity - fd.convexity) < Decimal("1e-4")
    assert abs(analytic.dv01 - fd.dv01) < Decimal("1e-7")


def test_short_maturity_last_period_analytic_matches_finite_difference() -> None:
    ts = _make_ts(issue_date=date(2024, 1, 15), maturity_date=date(2024, 7, 15))
    settle = date(2024, 6, 15)
    y = Decimal("0.06")
    analytic = compute_risk(ts, settle, y)
    fd = finite_difference_risk(ts, settle, y, bump=Decimal("0.00001"))

    assert analytic.convexity > Decimal("0")
    assert abs(analytic.modified_duration - fd.modified_duration) < Decimal("1e-6")
    assert abs(analytic.convexity - fd.convexity) < Decimal("1e-4")
    assert abs(analytic.dv01 - fd.dv01) < Decimal("1e-7")
