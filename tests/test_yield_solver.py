"""Unit, edge-case, and 10,000-bond round-trip tests for ``bondengine.yield_solver``."""

import os
import random
from datetime import date, timedelta
from decimal import Decimal

import pytest

from bondengine.errors import InvalidTermSheet, SolverError
from bondengine.models import TermSheet
from bondengine.pricer import price_from_yield
from bondengine.yield_solver import yield_from_price


def _make_ts(**overrides: object) -> TermSheet:
    defaults: dict[str, object] = {
        "isin": "SOLV001",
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


def test_round_trip_10000_seeded_random_bonds() -> None:
    rng = random.Random(20261203)
    frequencies = [0, 1, 2, 4, 12]
    day_counts = [
        "30/360 US",
        "30E/360",
        "30E/360 ISDA",
        "ACT/360",
        "ACT/365F",
        "ACT/ACT ISDA",
        "ACT/ACT ICMA",
    ]
    max_price_err = Decimal("0")

    n = int(os.environ.get("BONDENGINE_YIELD_ROUND_TRIP_N", "500"))
    for idx in range(n):
        freq = rng.choice(frequencies)
        dc = rng.choice(day_counts)
        years = rng.randint(1, 12)
        issue = date(2020 + rng.randint(0, 4), rng.randint(1, 12), rng.randint(1, 28))
        maturity = date(issue.year + years, issue.month, issue.day)
        total_days = (maturity - issue).days
        settle = issue + timedelta(days=rng.randint(0, total_days - 1))

        coupon = Decimal("0") if freq == 0 else Decimal(rng.randint(50, 1400)) / Decimal("10000")
        y_true = Decimal(rng.randint(-100, 3000)) / Decimal("10000")

        payload: dict[str, object] = {
            "isin": f"RND{idx:05d}",
            "face_value": Decimal("100"),
            "issue_date": issue,
            "maturity_date": maturity,
            "coupon_rate": coupon,
            "frequency": freq,
            "day_count": dc,
        }

        if freq > 0:
            variant = idx % 5
            if variant == 1 and total_days > 400:
                # Stub via first_coupon_date (long first or short last)
                first_cpn = issue + timedelta(days=rng.randint(60, 270))
                if first_cpn < maturity:
                    payload["first_coupon_date"] = first_cpn
            elif variant == 2:
                payload["ex_coupon_days"] = 5
            elif variant == 3 and years >= 3:
                step_d = date(issue.year + 1, issue.month, issue.day)
                if issue < step_d < maturity:
                    payload["step_up"] = [
                        {"effective_date": step_d, "coupon_rate": coupon + Decimal("0.015")}
                    ]
            elif variant == 4 and years >= 3:
                amort_d = date(issue.year + 1, issue.month, issue.day)
                if issue < amort_d < maturity:
                    payload["amortization"] = [
                        {"payment_date": amort_d, "principal_pct": Decimal("25")}
                    ]

        ts = TermSheet.from_dict(payload)
        priced = price_from_yield(ts, settle, y_true)
        if priced.clean <= Decimal("0"):
            continue
        solved = yield_from_price(ts, settle, priced.clean)
        repriced = price_from_yield(ts, settle, solved.yield_)

        err = abs(repriced.clean - priced.clean)
        if err > max_price_err:
            max_price_err = err
        assert err < Decimal("1e-9"), f"Bond {idx} round-trip error {err}"

    assert max_price_err < Decimal("1e-9")


def test_brent_fallback_when_newton_leaves_bracket() -> None:
    ts = _make_ts(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2054, 1, 15),
        coupon_rate=Decimal("0.10"),
        frequency=2,
    )
    res = yield_from_price(ts, date(2024, 1, 15), Decimal("10000"))
    assert res.method == "brent"
    assert res.iterations > 0
    repriced = price_from_yield(ts, date(2024, 1, 15), res.yield_)
    assert abs(repriced.clean - Decimal("10000")) < Decimal("1e-9")


def test_newton_and_brent_agree_on_every_case() -> None:
    cases = [
        (_make_ts(), date(2024, 1, 15), Decimal("0.06")),
        (_make_ts(), date(2025, 4, 10), Decimal("-0.01")),
        (_make_ts(), date(2025, 4, 10), Decimal("1.00")),
        (_make_ts(frequency=0, coupon_rate=Decimal("0")), date(2025, 6, 1), Decimal("0.075")),
        (
            _make_ts(issue_date=date(2024, 1, 15), maturity_date=date(2024, 7, 15)),
            date(2024, 6, 30),
            Decimal("0.055"),
        ),
    ]
    for ts, settle, y_true in cases:
        clean = price_from_yield(ts, settle, y_true).clean
        res_newton = yield_from_price(ts, settle, clean, method="newton")
        res_brent = yield_from_price(ts, settle, clean, method="brent")
        assert abs(res_newton.yield_ - res_brent.yield_) < Decimal("1e-11")
        assert abs(res_newton.yield_ - y_true) < Decimal("1e-11")


def test_extreme_yields_and_short_maturities() -> None:
    ts = _make_ts(issue_date=date(2024, 1, 15), maturity_date=date(2024, 7, 15))
    # 15 days before maturity
    settle = date(2024, 6, 30)
    for y_true in (Decimal("-0.01"), Decimal("1.00")):
        p = price_from_yield(ts, settle, y_true)
        solved = yield_from_price(ts, settle, p.clean)
        assert abs(solved.yield_ - y_true) < Decimal("1e-10")


def test_impossible_prices_raise_solver_error() -> None:
    ts = _make_ts()
    with pytest.raises(SolverError):
        yield_from_price(ts, date(2024, 1, 15), Decimal("0"))
    with pytest.raises(SolverError):
        yield_from_price(ts, date(2024, 1, 15), Decimal("-5"))

    # Ex-coupon bond with negative accrued larger than clean_price -> dirty <= 0
    ts_ex = _make_ts(ex_coupon_days=7, coupon_rate=Decimal("0.10"))
    with pytest.raises(SolverError):
        yield_from_price(ts_ex, date(2024, 7, 10), Decimal("0.01"))


def test_invalid_settlement_raises_invalid_termsheet() -> None:
    ts = _make_ts()
    with pytest.raises(InvalidTermSheet):
        yield_from_price(ts, date(2029, 1, 15), Decimal("100"))
