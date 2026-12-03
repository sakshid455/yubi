"""Unit, edge-case, and invariant tests for ``bondengine.schedule``."""

from datetime import date
from decimal import Decimal

from bondengine.models import TermSheet
from bondengine.schedule import generate_schedule


def _make_ts(**overrides: object) -> TermSheet:
    defaults: dict[str, object] = {
        "isin": "TEST001",
        "face_value": Decimal("1000"),
        "issue_date": date(2024, 1, 15),
        "maturity_date": date(2026, 1, 15),
        "coupon_rate": Decimal("0.06"),
        "frequency": 2,
        "day_count": "30/360 US",
        "business_day_convention": "UNADJUSTED",
        "calendar": "WEEKEND_ONLY",
    }
    defaults.update(overrides)
    return TermSheet.from_dict(defaults)


def test_regular_backward_schedule_strictly_increasing_and_deterministic() -> None:
    ts = _make_ts()
    s1 = generate_schedule(ts)
    s2 = generate_schedule(ts)
    assert s1 == s2
    assert len(s1) == 4
    assert [(p.accrual_start, p.accrual_end) for p in s1] == [
        (date(2024, 1, 15), date(2024, 7, 15)),
        (date(2024, 7, 15), date(2025, 1, 15)),
        (date(2025, 1, 15), date(2025, 7, 15)),
        (date(2025, 7, 15), date(2026, 1, 15)),
    ]
    assert all(not p.is_stub for p in s1)
    for idx in range(len(s1) - 1):
        assert s1[idx].accrual_end == s1[idx + 1].accrual_start
        assert s1[idx].pay_date < s1[idx + 1].pay_date


def test_stubs_short_first_long_first_short_last() -> None:
    # Short first stub: issue 2024-03-01, maturity 2026-01-15 (semi-annual)
    ts_short_first = _make_ts(issue_date=date(2024, 3, 1), maturity_date=date(2026, 1, 15))
    s_sf = generate_schedule(ts_short_first)
    assert s_sf[0].is_stub is True
    assert (s_sf[0].accrual_start, s_sf[0].accrual_end) == (date(2024, 3, 1), date(2024, 7, 15))
    assert (s_sf[0].ref_start, s_sf[0].ref_end) == (date(2024, 1, 15), date(2024, 7, 15))
    assert all(not p.is_stub for p in s_sf[1:])

    # Long first stub: issue 2023-11-01, first_coupon_date 2024-07-15, maturity 2026-01-15
    ts_long_first = _make_ts(
        issue_date=date(2023, 11, 1),
        first_coupon_date=date(2024, 7, 15),
        maturity_date=date(2026, 1, 15),
    )
    s_lf = generate_schedule(ts_long_first)
    assert s_lf[0].is_stub is True
    assert (s_lf[0].accrual_start, s_lf[0].accrual_end) == (date(2023, 11, 1), date(2024, 7, 15))
    assert (s_lf[0].ref_start, s_lf[0].ref_end) == (date(2024, 1, 15), date(2024, 7, 15))
    assert all(not p.is_stub for p in s_lf[1:])

    # Short last stub: off-grid first_coupon_date 2024-07-15, maturity 2025-04-15
    ts_short_last = _make_ts(
        issue_date=date(2024, 1, 15),
        first_coupon_date=date(2024, 7, 15),
        maturity_date=date(2025, 4, 15),
    )
    s_sl = generate_schedule(ts_short_last)
    assert len(s_sl) == 3
    assert s_sl[-1].is_stub is True
    assert (s_sl[-1].accrual_start, s_sl[-1].accrual_end) == (date(2025, 1, 15), date(2025, 4, 15))
    assert (s_sl[-1].ref_start, s_sl[-1].ref_end) == (date(2025, 1, 15), date(2025, 7, 15))


def test_eom_maturity_feb_28_29_and_30_31() -> None:
    # Feb 29 leap-year maturity with EOM=True -> Feb 28 in non-leap, Aug 31 in August
    ts_feb29 = _make_ts(
        issue_date=date(2023, 2, 28),
        maturity_date=date(2024, 2, 29),
        end_of_month=True,
    )
    s_feb29 = generate_schedule(ts_feb29)
    assert [(p.accrual_start, p.accrual_end) for p in s_feb29] == [
        (date(2023, 2, 28), date(2023, 8, 31)),
        (date(2023, 8, 31), date(2024, 2, 29)),
    ]

    # Apr 30 maturity with EOM=True -> Oct 31 in October
    ts_apr30 = _make_ts(
        issue_date=date(2024, 4, 30),
        maturity_date=date(2025, 4, 30),
        end_of_month=True,
    )
    s_apr30 = generate_schedule(ts_apr30)
    assert [(p.accrual_start, p.accrual_end) for p in s_apr30] == [
        (date(2024, 4, 30), date(2024, 10, 31)),
        (date(2024, 10, 31), date(2025, 4, 30)),
    ]

    # Apr 30 maturity with EOM=False -> Oct 30 in October
    ts_no_eom = _make_ts(
        issue_date=date(2024, 4, 30),
        maturity_date=date(2025, 4, 30),
        end_of_month=False,
    )
    s_no_eom = generate_schedule(ts_no_eom)
    assert [(p.accrual_start, p.accrual_end) for p in s_no_eom] == [
        (date(2024, 4, 30), date(2024, 10, 30)),
        (date(2024, 10, 30), date(2025, 4, 30)),
    ]


def test_payment_dates_on_holidays_roll_per_convention() -> None:
    # 2025-08-15 is a Friday holiday in IN_SAMPLE.
    ts_fol = _make_ts(
        issue_date=date(2025, 2, 15),
        maturity_date=date(2026, 2, 15),
        business_day_convention="FOLLOWING",
        calendar="IN_SAMPLE",
    )
    s_fol = generate_schedule(ts_fol)
    assert s_fol[0].accrual_end == date(2025, 8, 15)
    assert s_fol[0].pay_date == date(2025, 8, 18)  # Monday after holiday + weekend
    # 2026-02-15 is Sunday -> Monday 2026-02-16
    assert s_fol[1].pay_date == date(2026, 2, 16)

    ts_prec = _make_ts(
        issue_date=date(2025, 2, 15),
        maturity_date=date(2026, 2, 15),
        business_day_convention="PRECEDING",
        calendar="IN_SAMPLE",
    )
    s_prec = generate_schedule(ts_prec)
    assert s_prec[0].pay_date == date(2025, 8, 14)  # Thursday
    assert s_prec[1].pay_date == date(2026, 2, 13)  # Friday
