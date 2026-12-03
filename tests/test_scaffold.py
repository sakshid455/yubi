"""Scaffold smoke test for bondengine."""

from datetime import date
from decimal import Decimal

from bondengine import InvalidTermSheet, TermSheet


def test_termsheet_smoke() -> None:
    ts = TermSheet(
        isin="US912828ZT04",
        face_value=Decimal("1000"),
        issue_date=date(2020, 5, 15),
        maturity_date=date(2030, 5, 15),
        coupon_rate=Decimal("0.00625"),
        frequency=2,
        day_count="ACT/ACT_ICMA",
    )
    assert ts.redemption_pct == Decimal("100")
    assert ts.frequency == 2


def test_termsheet_from_dict_raises_typed_exception() -> None:
    try:
        TermSheet.from_dict(
            {
                "isin": "BAD001",
                "face_value": "1000",
                "issue_date": "2030-01-01",
                "maturity_date": "2025-01-01",
                "coupon_rate": "0.05",
                "frequency": 2,
                "day_count": "ACT/365F",
            }
        )
    except InvalidTermSheet:
        return
    raise AssertionError("Expected InvalidTermSheet to be raised")
