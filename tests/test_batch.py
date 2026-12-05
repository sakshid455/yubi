"""Tests for ``bondengine.batch`` vectorized pricing, yield solving, risk, and parity."""

from __future__ import annotations

import os
from datetime import date, timedelta
from decimal import Decimal

import numpy as np

from bondengine.batch import (
    check_parity,
    prepare_batch,
    price_batch,
    risk_batch,
    yield_batch,
)
from bondengine.models import TermSheet
from bondengine.pricer import price_from_yield
from bondengine.risk import compute_risk
from bondengine.yield_solver import yield_from_price

DAY_COUNTS = ("30/360 US", "ACT/365F", "ACT/360", "ACT/ACT ICMA")
FREQUENCIES = (0, 1, 2, 4, 12)


def _make_seeded_bonds(
    n: int,
    seed: int = 2026,
) -> tuple[list[TermSheet], list[date], list[float]]:
    rng = np.random.default_rng(seed)
    termsheets: list[TermSheet] = []
    settlements: list[date] = []
    yields: list[float] = []

    base_issue = date(2020, 1, 15)
    freqs = rng.choice(FREQUENCIES, size=n)
    dcs = rng.choice(DAY_COUNTS, size=n)
    tenors = rng.integers(1, 21, size=n)
    issue_offsets = rng.integers(0, 730, size=n)
    coupons = np.round(rng.uniform(0.01, 0.12, size=n), 4)
    y_vals = np.round(rng.uniform(0.005, 0.14, size=n), 5)
    faces = rng.choice((100, 1000), size=n)

    for i in range(n):
        freq = int(freqs[i])
        dc = str(dcs[i])
        issue = base_issue + timedelta(days=int(issue_offsets[i]))
        maturity = date(issue.year + int(tenors[i]), issue.month, min(issue.day, 28))
        total_days = (maturity - issue).days
        settle = issue + timedelta(days=int(rng.integers(0, max(total_days - 30, 1))))
        coupon_str = "0" if freq == 0 else f"{coupons[i]:.4f}"

        ts = TermSheet(
            isin=f"TEST{i:06d}",
            face_value=Decimal(str(int(faces[i]))),
            issue_date=issue,
            maturity_date=maturity,
            coupon_rate=Decimal(coupon_str),
            frequency=freq,
            day_count=dc,
            business_day_convention="UNADJUSTED",
            calendar="WEEKEND_ONLY",
            settlement_days=2,
        )
        termsheets.append(ts)
        settlements.append(settle)
        yields.append(float(y_vals[i]))

    return termsheets, settlements, yields


def test_parity_seeded_random_bonds() -> None:
    n = int(os.environ.get("BONDENGINE_PARITY_N", "1000"))
    termsheets, settlements, yields = _make_seeded_bonds(n, seed=42)
    report = check_parity(termsheets, settlements, yields, tol=1e-9)
    print(
        f"\n[{n:,}-bond parity] max_clean_diff={report.max_clean_diff:.3e}, "
        f"mean_clean_diff={report.mean_clean_diff:.3e}, "
        f"max_dirty_diff={report.max_dirty_diff:.3e}"
    )
    assert report.count == n
    assert report.max_clean_diff < 1e-9
    assert report.max_dirty_diff < 1e-9
    assert report.max_accrued_diff < 1e-9
    assert report.passed


def test_batch_result_order_equals_one_by_one() -> None:
    termsheets, settlements, yields = _make_seeded_bonds(25, seed=99)
    batch_res = price_batch(termsheets, settlements, yields)

    for i, (ts, settle, y) in enumerate(zip(termsheets, settlements, yields, strict=True)):
        ref = price_from_yield(ts, settle, Decimal(str(y)))
        assert abs(batch_res.clean[i] - float(ref.clean)) < 1e-11
        assert abs(batch_res.dirty[i] - float(ref.dirty)) < 1e-11
        assert abs(batch_res.accrued[i] - float(ref.accrued)) < 1e-11


def test_empty_and_single_bond_batches() -> None:
    empty_prep = prepare_batch([], [])
    assert empty_prep.size == 0
    assert empty_prep.max_flows == 0

    empty_price = price_batch([], [], [])
    assert empty_price.clean.shape == (0,)
    assert empty_price.dirty.shape == (0,)
    assert empty_price.accrued.shape == (0,)

    empty_yield = yield_batch([], [], [])
    assert empty_yield.yields.shape == (0,)
    assert empty_yield.converged.shape == (0,)

    empty_risk = risk_batch([], [], [])
    assert empty_risk.macaulay_duration.shape == (0,)

    empty_parity = check_parity([], [], [])
    assert empty_parity.count == 0
    assert empty_parity.passed

    ts_list, settle_list, y_list = _make_seeded_bonds(1, seed=7)
    single_price = price_batch(ts_list, settle_list, y_list)
    ref_price = price_from_yield(ts_list[0], settle_list[0], Decimal(str(y_list[0])))
    assert single_price.clean.shape == (1,)
    assert abs(single_price.clean[0] - float(ref_price.clean)) < 1e-11

    single_yield = yield_batch(ts_list, settle_list, single_price.clean)
    assert single_yield.converged[0]
    assert abs(single_yield.yields[0] - y_list[0]) < 1e-10

    single_risk = risk_batch(ts_list, settle_list, y_list)
    ref_risk = compute_risk(ts_list[0], settle_list[0], Decimal(str(y_list[0])))
    assert abs(single_risk.modified_duration[0] - float(ref_risk.modified_duration)) < 1e-10


def test_reference_values() -> None:
    # 1) 2Y annual 5% at 6% = 98.166607
    ts_2y_ann = TermSheet(
        isin="REF_2Y_ANN",
        face_value=Decimal("100"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
        coupon_rate=Decimal("0.05"),
        frequency=1,
        day_count="30/360 US",
        business_day_convention="UNADJUSTED",
        calendar="WEEKEND_ONLY",
    )
    # 2) 3Y zero at 5% = 86.383760 (annual compounding: 100 / 1.05^3 = 86.38375985...)
    ts_3y_zero = TermSheet(
        isin="REF_3Y_ZERO",
        face_value=Decimal("100"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2027, 1, 15),
        coupon_rate=Decimal("0"),
        frequency=0,
        day_count="30/360 US",
        business_day_convention="UNADJUSTED",
        calendar="WEEKEND_ONLY",
    )
    # 3) 2Y semi-annual 6% at 8% = 96.370105
    ts_2y_semi = TermSheet(
        isin="REF_2Y_SEMI",
        face_value=Decimal("100"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        day_count="30/360 US",
        business_day_convention="UNADJUSTED",
        calendar="WEEKEND_ONLY",
    )

    settle = date(2024, 1, 15)
    p1_ref = price_from_yield(ts_2y_ann, settle, Decimal("0.06"), compounding="periodic")
    p2_ref_ann = price_from_yield(ts_3y_zero, settle, Decimal("0.05"), compounding="annual")
    p2_ref_per = price_from_yield(ts_3y_zero, settle, Decimal("0.05"), compounding="periodic")
    p3_ref = price_from_yield(ts_2y_semi, settle, Decimal("0.08"), compounding="periodic")

    b_per = price_batch(
        [ts_2y_ann, ts_2y_semi],
        [settle, settle],
        [0.06, 0.08],
        compounding="periodic",
    )
    b_zero_ann = price_batch([ts_3y_zero], [settle], [0.05], compounding="annual")

    print(
        f"\n[Reference Values]\n"
        f"  2Y annual 5% at 6%      : ref={p1_ref.clean:.8f}, batch={b_per.clean[0]:.8f}, "
        f"expected=98.166607\n"
        f"  3Y zero at 5% (annual)  : ref={p2_ref_ann.clean:.8f}, batch={b_zero_ann.clean[0]:.8f}, "
        f"expected=86.383760\n"
        f"  3Y zero at 5% (periodic): ref={p2_ref_per.clean:.8f}\n"
        f"  2Y semi-ann 6% at 8%    : ref={p3_ref.clean:.8f}, batch={b_per.clean[1]:.8f}, "
        f"expected=96.370105"
    )

    assert abs(b_per.clean[0] - 98.166607) < 1e-6
    assert abs(b_zero_ann.clean[0] - 86.383760) < 1e-6
    assert abs(b_per.clean[1] - 96.370105) < 1e-6


def test_batch_yield_and_risk_match_reference() -> None:
    termsheets, settlements, yields = _make_seeded_bonds(40, seed=123)
    for comp in ("periodic", "annual", "continuous"):
        p_res = price_batch(termsheets, settlements, yields, compounding=comp)
        y_res = yield_batch(termsheets, settlements, p_res.clean, compounding=comp)
        r_res = risk_batch(termsheets, settlements, yields, compounding=comp)

        assert np.all(y_res.converged)
        assert np.max(np.abs(y_res.yields - np.asarray(yields))) < 1e-9

        for i in range(5):
            ref_y = yield_from_price(
                termsheets[i],
                settlements[i],
                Decimal(f"{p_res.clean[i]:.12f}"),
                compounding=comp,
            )
            assert abs(y_res.yields[i] - float(ref_y.yield_)) < 1e-9

            ref_r = compute_risk(
                termsheets[i],
                settlements[i],
                Decimal(str(yields[i])),
                compounding=comp,
            )
            assert abs(r_res.macaulay_duration[i] - float(ref_r.macaulay_duration)) < 1e-9
            assert abs(r_res.modified_duration[i] - float(ref_r.modified_duration)) < 1e-9
            assert abs(r_res.convexity[i] - float(ref_r.convexity)) < 1e-9
            assert abs(r_res.dv01[i] - float(ref_r.dv01)) < 1e-9


def test_yield_batch_unconverged_impossible_price_returns_nan() -> None:
    ts_valid = TermSheet(
        isin="VALID_BOND",
        face_value=Decimal("100"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
        coupon_rate=Decimal("0.05"),
        frequency=2,
        day_count="30/360 US",
        business_day_convention="UNADJUSTED",
        calendar="WEEKEND_ONLY",
    )
    # 1-year zero-coupon bond (100 face) cannot have clean price 500 under periodic compounding
    # without violating (1 + y/2) > 0, and even more generally 1Y 5% bond max undiscounted = 105.
    ts_impossible = TermSheet(
        isin="IMPOSSIBLE_PRICE",
        face_value=Decimal("100"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2025, 1, 15),
        coupon_rate=Decimal("0.05"),
        frequency=1,
        day_count="30/360 US",
        business_day_convention="UNADJUSTED",
        calendar="WEEKEND_ONLY",
    )
    settle = date(2024, 7, 15)
    valid_price = float(price_from_yield(ts_valid, settle, Decimal("0.06")).clean)
    # Max reachable price within min_domain (-1.998) is ~105,000; 1,000,000 is unreachable.
    impossible_price = 1_000_000.0

    res = yield_batch(
        [ts_valid, ts_impossible],
        [settle, settle],
        [valid_price, impossible_price],
        fallback_to_reference=True,
    )
    assert bool(res.converged[0]) is True
    assert abs(res.yields[0] - 0.06) < 1e-10
    assert bool(res.converged[1]) is False
    assert np.isnan(res.yields[1])

    # Also verify unconverged Newton (without fallback) returns NaN rather than a stale iterate.
    res_short = yield_batch(
        [ts_valid, ts_impossible],
        [settle, settle],
        [valid_price, impossible_price],
        max_iter=1,
        fallback_to_reference=False,
    )
    assert bool(res_short.converged[1]) is False
    assert np.isnan(res_short.yields[1])


def test_regression_boundary_clamping_does_not_false_converge() -> None:
    """Regression test for boundary-clamping false-convergence bug.

    With an unreachable price (1,000,000 on a 100-face 1Y bond, where max
    reachable price at min_domain=-1.998 is ~105,000), repeated Newton steps
    clamp ``y_next = 0.5 * (y_rem + lo_bound)``. After ~42 halvings,
    ``|y_next - y_rem| <= 1e-12`` even though ``|f(y)| > 890,000``. The old
    step-size convergence rule falsely marked this as converged; the fixed
    solver must report ``converged=False`` and ``NaN``.
    """
    ts = TermSheet(
        isin="REGR_CLAMP",
        face_value=Decimal("100"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2025, 1, 15),
        coupon_rate=Decimal("0.05"),
        frequency=1,
        day_count="30/360 US",
        business_day_convention="UNADJUSTED",
        calendar="WEEKEND_ONLY",
    )
    res = yield_batch(
        [ts],
        [date(2024, 7, 15)],
        [1_000_000.0],
        tol=1e-12,
        max_iter=60,
        fallback_to_reference=False,
    )
    assert bool(res.converged[0]) is False
    assert np.isnan(res.yields[0])
    assert abs(res.residuals[0]) > 1e5


def test_chunked_matches_unchunked_within_tol() -> None:
    # Pairwise summation in NumPy over different Kmax padding widths can differ by
    # ~1-2 float64 ULPs (~1e-13 on prices ~1000), so we verify agreement within 1e-12.
    termsheets, settlements, yields = _make_seeded_bonds(35, seed=77)
    p_full = price_batch(termsheets, settlements, yields, chunk_size=None)
    p_chunk = price_batch(termsheets, settlements, yields, chunk_size=10)
    assert np.allclose(p_full.clean, p_chunk.clean, rtol=0.0, atol=1e-12)
    assert np.allclose(p_full.dirty, p_chunk.dirty, rtol=0.0, atol=1e-12)
    assert np.array_equal(p_full.accrued, p_chunk.accrued)

    y_full = yield_batch(termsheets, settlements, p_full.clean, chunk_size=None)
    y_chunk = yield_batch(termsheets, settlements, p_full.clean, chunk_size=10)
    assert np.allclose(y_full.yields, y_chunk.yields, rtol=0.0, atol=1e-12, equal_nan=True)
    assert np.array_equal(y_full.converged, y_chunk.converged)

    r_full = risk_batch(termsheets, settlements, yields, chunk_size=None)
    r_chunk = risk_batch(termsheets, settlements, yields, chunk_size=10)
    assert np.allclose(r_full.modified_duration, r_chunk.modified_duration, rtol=0.0, atol=1e-12)
    assert np.allclose(r_full.dv01, r_chunk.dv01, rtol=0.0, atol=1e-12)
