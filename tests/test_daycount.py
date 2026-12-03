"""Unit, edge-case, and invariant tests for ``bondengine.daycount``."""

from datetime import date
from decimal import Decimal

import pytest

from bondengine.daycount import get_daycount
from bondengine.errors import InvalidTermSheet

ALL_CONVENTIONS = [
    "30/360 US",
    "30E/360",
    "30E/360 ISDA",
    "ACT/360",
    "ACT/365F",
    "ACT/ACT ISDA",
    "ACT/ACT ICMA",
]


def test_registry_lookup_and_aliases() -> None:
    assert get_daycount("ACT/365F").name == "ACT/365F"
    assert get_daycount("act/365f").name == "ACT/365F"
    assert get_daycount("ACT/ACT_ICMA").name == "ACT/ACT ICMA"
    assert get_daycount("30/360_US").name == "30/360 US"


def test_unknown_convention_raises_invalid_termsheet() -> None:
    with pytest.raises(InvalidTermSheet):
        get_daycount("ACT/999")


def test_d2_before_d1_raises_invalid_termsheet() -> None:
    for name in ALL_CONVENTIONS:
        conv = get_daycount(name)
        with pytest.raises(InvalidTermSheet):
            conv.day_count(date(2025, 6, 1), date(2025, 5, 1))


@pytest.mark.parametrize("name", ALL_CONVENTIONS)
def test_zero_length_interval_returns_zero(name: str) -> None:
    conv = get_daycount(name)
    d = date(2024, 2, 29)
    assert conv.day_count(d, d) == 0
    if name == "ACT/ACT ICMA":
        yf = conv.year_fraction(
            d, d, ref_start=date(2024, 1, 1), ref_end=date(2024, 7, 1), frequency=2
        )
    else:
        yf = conv.year_fraction(d, d)
    assert yf == Decimal("0")


@pytest.mark.parametrize("name", ALL_CONVENTIONS)
def test_feb_28_29_mar_1_leap_and_non_leap_boundaries(name: str) -> None:
    conv = get_daycount(name)
    # 2024 is a leap year; 2025 is a non-leap year.
    d_leap_28 = date(2024, 2, 28)
    d_leap_29 = date(2024, 2, 29)
    d_leap_mar1 = date(2024, 3, 1)

    d_nonleap_28 = date(2025, 2, 28)
    d_nonleap_mar1 = date(2025, 3, 1)

    if name.startswith("ACT"):
        assert conv.day_count(d_leap_28, d_leap_29) == 1
        assert conv.day_count(d_leap_29, d_leap_mar1) == 1
        assert conv.day_count(d_leap_28, d_leap_mar1) == 2
        assert conv.day_count(d_nonleap_28, d_nonleap_mar1) == 1
    else:
        # 30/360 family: Feb 28 -> Feb 29 (with termination_date=Feb 29 for ISDA) is 1 day.
        assert conv.day_count(d_leap_28, d_leap_29, termination_date=d_leap_29) == 1
        if name == "30E/360 ISDA":
            # In 30E/360 ISDA, D1=Feb 29 (or Feb 28 in non-leap) adjusts to 30 -> 1 day to Mar 1.
            assert conv.day_count(d_leap_29, d_leap_mar1) == 1
            assert conv.day_count(d_nonleap_28, d_nonleap_mar1) == 1
            # Without termination_date, d2=Feb 29 adjusts to 30 -> 2 days from Feb 28.
            assert conv.day_count(d_leap_28, d_leap_29) == 2
        else:
            assert conv.day_count(d_leap_29, d_leap_mar1) == 2
            assert conv.day_count(d_nonleap_28, d_nonleap_mar1) == 3


def test_thirty_360_end_of_month_and_31st_rules() -> None:
    us = get_daycount("30/360 US")
    euro = get_daycount("30E/360")
    isda = get_daycount("30E/360 ISDA")

    # Jan 31 to Feb 28 (non-leap):
    # - 30/360 US: D1=30, D2=28 -> 28 days (or with EOM=True & Feb 28 not both Feb -> 28 days)
    # - 30E/360: D1=30, D2=28 -> 28 days
    # - 30E/360 ISDA (not termination): D1=30, D2=30 -> 30 days
    assert us.day_count(date(2025, 1, 31), date(2025, 2, 28)) == 28
    assert euro.day_count(date(2025, 1, 31), date(2025, 2, 28)) == 28
    assert isda.day_count(date(2025, 1, 31), date(2025, 2, 28)) == 30
    assert (
        isda.day_count(
            date(2025, 1, 31), date(2025, 2, 28), termination_date=date(2025, 2, 28)
        )
        == 28
    )

    # Jan 30 to Jan 31:
    # - 30/360 US: D1=30, D2=30 -> 0 days
    # - 30E/360: D1=30, D2=30 -> 0 days
    assert us.day_count(date(2025, 1, 30), date(2025, 1, 31)) == 0
    assert euro.day_count(date(2025, 1, 30), date(2025, 1, 31)) == 0

    # Jan 29 to Jan 31:
    # - 30/360 US: D1=29, D2=31 (unchanged because D1 != 30) -> 2 days
    # - 30E/360: D1=29, D2=30 -> 1 day
    assert us.day_count(date(2025, 1, 29), date(2025, 1, 31)) == 2
    assert euro.day_count(date(2025, 1, 29), date(2025, 1, 31)) == 1

    # Feb 29 (leap) to Feb 28 (non-leap):
    # - 30/360 US with end_of_month=True: D1=30, D2=30 -> 360 days (1.0 year)
    assert us.day_count(date(2024, 2, 29), date(2025, 2, 28), end_of_month=True) == 360


def test_act_act_isda_across_leap_year_boundary() -> None:
    # Textbook ISDA 2006 / OpenGamma "Interest Rate Instruments and Market Conventions Guide":
    # 2023-10-01 to 2024-04-01 spans 92 days in 2023 (non-leap, /365)
    # and 91 days in 2024 (leap, /366).
    conv = get_daycount("ACT/ACT ISDA")
    d1 = date(2023, 10, 1)
    d2 = date(2024, 4, 1)
    expected = Decimal(92) / Decimal(365) + Decimal(91) / Decimal(366)
    assert conv.year_fraction(d1, d2) == expected


def test_known_textbook_values() -> None:
    # 1. ACT/ACT ICMA (ICMA Rule 251 / Fabozzi):
    #    Semi-annual US Treasury coupon period 2024-05-15 to 2024-11-15 (184 days),
    #    settlement 2024-08-15 (92 days accrued): 92 / (2 * 184) = 0.25.
    icma = get_daycount("ACT/ACT ICMA")
    yf_icma = icma.year_fraction(
        date(2024, 5, 15),
        date(2024, 8, 15),
        ref_start=date(2024, 5, 15),
        ref_end=date(2024, 11, 15),
        frequency=2,
    )
    assert yf_icma == Decimal("0.25")

    # 2. ACT/360 (Money-market convention, Hull):
    #    90 actual days -> 90 / 360 = 0.25.
    act360 = get_daycount("ACT/360")
    assert act360.year_fraction(date(2025, 1, 1), date(2025, 4, 1)) == Decimal("0.25")

    # 3. ACT/365F (UK/India G-Sec convention):
    #    73 actual days -> 73 / 365 = 0.2.
    act365 = get_daycount("ACT/365F")
    assert act365.year_fraction(date(2025, 1, 1), date(2025, 3, 15)) == Decimal("0.2")


def test_act_conventions_additivity_invariant() -> None:
    d1 = date(2023, 11, 15)
    d2 = date(2024, 2, 29)
    d3 = date(2024, 5, 15)

    for name in ("ACT/360", "ACT/365F", "ACT/ACT ISDA"):
        conv = get_daycount(name)
        assert conv.day_count(d1, d3) == conv.day_count(d1, d2) + conv.day_count(d2, d3)
        lhs = conv.year_fraction(d1, d3)
        rhs = conv.year_fraction(d1, d2) + conv.year_fraction(d2, d3)
        assert abs(lhs - rhs) <= Decimal("1e-26")

    icma = get_daycount("ACT/ACT ICMA")
    lhs_icma = icma.year_fraction(
        d1, d3, ref_start=d1, ref_end=d3, frequency=2
    )
    rhs_icma = icma.year_fraction(
        d1, d2, ref_start=d1, ref_end=d3, frequency=2
    ) + icma.year_fraction(
        d2, d3, ref_start=d1, ref_end=d3, frequency=2
    )
    assert abs(lhs_icma - rhs_icma) <= Decimal("1e-26")


def test_icma_requires_reference_period_and_frequency() -> None:
    icma = get_daycount("ACT/ACT ICMA")
    with pytest.raises(InvalidTermSheet):
        icma.year_fraction(date(2024, 1, 1), date(2024, 4, 1))
    with pytest.raises(InvalidTermSheet):
        icma.year_fraction(
            date(2024, 1, 1),
            date(2024, 4, 1),
            ref_start=date(2024, 7, 1),
            ref_end=date(2024, 1, 1),
            frequency=2,
        )
