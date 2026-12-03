"""Unit, edge-case, and invariant tests for ``bondengine.cashflows``."""

from datetime import date
from decimal import Decimal

import pytest

from bondengine.cashflows import generate_cashflows
from bondengine.models import TermSheet


@pytest.mark.parametrize("day_count", ["30/360 US", "ACT/ACT ICMA"])
def test_regular_fixed_coupon_equals_rate_over_frequency(day_count: str) -> None:
    ts = TermSheet.from_dict(
        {
            "isin": "FIXED001",
            "face_value": Decimal("1000"),
            "issue_date": date(2024, 1, 15),
            "maturity_date": date(2026, 1, 15),
            "coupon_rate": Decimal("0.08"),
            "frequency": 2,
            "day_count": day_count,
        }
    )
    flows = generate_cashflows(ts)
    assert len(flows) == 4
    for cf in flows:
        assert cf.coupon_amount == Decimal("40")
    assert sum(cf.principal_amount for cf in flows) == Decimal("1000")


def test_zero_coupon_bond_single_flow() -> None:
    ts = TermSheet.from_dict(
        {
            "isin": "ZERO001",
            "face_value": Decimal("1000"),
            "issue_date": date(2024, 1, 15),
            "maturity_date": date(2029, 1, 15),
            "coupon_rate": Decimal("0"),
            "frequency": 0,
            "day_count": "ACT/ACT ICMA",
            "redemption_pct": Decimal("105"),
        }
    )
    flows = generate_cashflows(ts)
    assert len(flows) == 1
    assert flows[0].coupon_amount == Decimal("0")
    assert flows[0].principal_amount == Decimal("1050")


def test_amortizing_bond_outstanding_drives_coupon_and_principal_invariant() -> None:
    ts = TermSheet.from_dict(
        {
            "isin": "AMORT001",
            "face_value": Decimal("1000"),
            "issue_date": date(2024, 1, 1),
            "maturity_date": date(2026, 1, 1),
            "coupon_rate": Decimal("0.10"),
            "frequency": 1,
            "day_count": "30/360 US",
            "redemption_pct": Decimal("100"),
            "amortization": [
                {"payment_date": date(2025, 1, 1), "principal_pct": Decimal("40")},
            ],
        }
    )
    flows = generate_cashflows(ts)
    assert len(flows) == 2
    # Year 1: outstanding 1000 -> coupon 100, principal 400
    assert flows[0].coupon_amount == Decimal("100")
    assert flows[0].principal_amount == Decimal("400")
    # Year 2: outstanding 600 -> coupon 60, principal 600
    assert flows[1].coupon_amount == Decimal("60")
    assert flows[1].principal_amount == Decimal("600")
    assert sum(cf.principal_amount for cf in flows) == ts.face_value * ts.redemption_pct / 100


def test_step_up_bond_coupon_rates() -> None:
    ts = TermSheet.from_dict(
        {
            "isin": "STEP001",
            "face_value": Decimal("1000"),
            "issue_date": date(2024, 1, 1),
            "maturity_date": date(2027, 1, 1),
            "coupon_rate": Decimal("0.04"),
            "frequency": 1,
            "day_count": "30/360 US",
            "step_up": [
                {"effective_date": date(2025, 1, 1), "coupon_rate": Decimal("0.06")},
                {"effective_date": date(2026, 1, 1), "coupon_rate": Decimal("0.08")},
            ],
        }
    )
    flows = generate_cashflows(ts)
    assert [cf.coupon_amount for cf in flows] == [
        Decimal("40"),
        Decimal("60"),
        Decimal("80"),
    ]
    assert sum(cf.principal_amount for cf in flows) == Decimal("1000")


def test_long_first_stub_icma_coupon() -> None:
    # Issue 2023-10-16, first coupon 2024-07-15, regular semi-annual 01-15 / 07-15.
    # Notional previous period [2023-07-15, 2024-01-15] has 184 days;
    # [2023-10-16, 2024-01-15] is 91 days -> 91/(2*184) + 0.5
    ts = TermSheet.from_dict(
        {
            "isin": "STUB_ICMA",
            "face_value": Decimal("1000"),
            "issue_date": date(2023, 10, 16),
            "first_coupon_date": date(2024, 7, 15),
            "maturity_date": date(2025, 7, 15),
            "coupon_rate": Decimal("0.06"),
            "frequency": 2,
            "day_count": "ACT/ACT ICMA",
        }
    )
    flows = generate_cashflows(ts)
    expected_yf = Decimal(91) / Decimal(2 * 184) + Decimal("0.5")
    assert flows[0].coupon_amount == Decimal("1000") * Decimal("0.06") * expected_yf
    assert flows[1].coupon_amount == Decimal("30")
    assert flows[2].coupon_amount == Decimal("30")


@pytest.mark.parametrize("redemption_pct", [Decimal("100"), Decimal("102.5"), Decimal("98")])
def test_total_principal_equals_face_times_redemption_invariant(redemption_pct: Decimal) -> None:
    ts = TermSheet.from_dict(
        {
            "isin": "INV_PRIN",
            "face_value": Decimal("5000"),
            "issue_date": date(2024, 3, 15),
            "maturity_date": date(2027, 3, 15),
            "coupon_rate": Decimal("0.05"),
            "frequency": 2,
            "day_count": "ACT/365F",
            "redemption_pct": redemption_pct,
            "amortization": [
                {"payment_date": date(2025, 3, 15), "principal_pct": Decimal("25")},
                {"payment_date": date(2026, 3, 15), "principal_pct": Decimal("25")},
            ],
        }
    )
    flows = generate_cashflows(ts)
    expected_total = ts.face_value * redemption_pct / Decimal("100")
    assert sum(cf.principal_amount for cf in flows) == expected_total
