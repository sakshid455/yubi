"""Unit, edge-case, and invariant tests for ``bondengine.curve``."""

from datetime import date
from decimal import Decimal

import pytest

from bondengine.curve import (
    ParInstrument,
    bootstrap_curve,
    load_market_curve_csv,
    price_from_curve,
    spread_to_benchmark,
    z_spread,
)
from bondengine.errors import InvalidTermSheet, SolverError
from bondengine.models import TermSheet
from bondengine.pricer import price_from_yield
from bondengine.risk import compute_risk
from bondengine.yield_solver import yield_from_price


def _sample_bond() -> TermSheet:
    return TermSheet.from_dict(
        {
            "isin": "CURVE001",
            "face_value": Decimal("100"),
            "issue_date": date(2024, 1, 15),
            "maturity_date": date(2029, 1, 15),
            "coupon_rate": Decimal("0.07"),
            "frequency": 2,
            "day_count": "ACT/365F",
            "business_day_convention": "UNADJUSTED",
            "calendar": "WEEKEND_ONLY",
        }
    )


def test_curve_reprices_its_own_input_par_instruments() -> None:
    val_date = date(2024, 1, 15)
    insts = load_market_curve_csv()
    curve = bootstrap_curve(val_date, insts, interpolator="cubic_spline")

    for inst in insts:
        repriced = curve.reprice_par_instrument(inst)
        assert abs(repriced - 1.0) < 1e-8, f"Tenor {inst.tenor_years} repriced to {repriced}"


def test_z_spread_of_bond_priced_off_curve_is_zero() -> None:
    val_date = date(2024, 1, 15)
    curve = bootstrap_curve(val_date, interpolator="cubic_spline")
    ts = _sample_bond()

    priced = price_from_curve(ts, val_date, curve)
    z = z_spread(ts, val_date, priced.clean, curve)
    assert abs(z.yield_) < Decimal("1e-11")

    # Price off a +50bp bumped curve -> z_spread on base curve should recover +50bp (0.0050).
    bumped_price = price_from_curve(ts, val_date, curve.bump(Decimal("50"))).clean
    z_bumped = z_spread(ts, val_date, bumped_price, curve)
    assert abs(z_bumped.yield_ - Decimal("0.0050")) < Decimal("1e-9")


def test_discount_factors_positive_and_strictly_decreasing() -> None:
    val_date = date(2024, 1, 15)
    for interp in ("cubic_spline", "linear", "nss"):
        curve = bootstrap_curve(val_date, interpolator=interp)  # type: ignore[arg-type]
        tenors = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0]
        dfs = [curve.discount_factor(t) for t in tenors]
        assert all(Decimal("0") < df <= Decimal("1") for df in dfs)
        for i in range(len(dfs) - 1):
            assert dfs[i] > dfs[i + 1]


def test_bumping_curve_1bp_changes_price_by_approx_minus_dv01() -> None:
    val_date = date(2024, 1, 15)
    curve = bootstrap_curve(val_date, interpolator="cubic_spline")
    ts = _sample_bond()

    p0 = price_from_curve(ts, val_date, curve)
    p_up = price_from_curve(ts, val_date, curve.bump(Decimal("1")))
    delta_p = p_up.dirty - p0.dirty

    # Solve yield at p0.clean and compute analytic DV01
    y0 = yield_from_price(ts, val_date, p0.clean).yield_
    dv01 = compute_risk(ts, val_date, y0).dv01

    assert delta_p < Decimal("0")
    assert abs(delta_p + dv01) < Decimal("0.002")


def test_interpolators_agree_at_knot_points() -> None:
    val_date = date(2024, 1, 15)
    c_spline = bootstrap_curve(val_date, interpolator="cubic_spline")
    c_linear = bootstrap_curve(val_date, interpolator="linear")
    c_nss = bootstrap_curve(val_date, interpolator="nss", seed=42)

    for t, z_knot in zip(c_spline.knots_t, c_spline.knots_z, strict=True):
        assert abs(c_spline.zero_rate(t) - z_knot) < 1e-12
        assert abs(c_linear.zero_rate(t) - z_knot) < 1e-12
        assert abs(c_spline.zero_rate(t) - c_linear.zero_rate(t)) < 1e-12
        # Smooth NSS parametric fit is within 10 bps of exact bootstrapped knots.
        assert abs(c_nss.zero_rate(t) - z_knot) < 0.001

    # NSS fitting is deterministic with fixed seed.
    c_nss_2 = bootstrap_curve(val_date, interpolator="nss", seed=42)
    assert c_nss.zero_rate(5.0) == c_nss_2.zero_rate(5.0)


def test_spread_to_benchmark_and_invalid_inputs() -> None:
    val_date = date(2024, 1, 15)
    curve = bootstrap_curve(val_date, interpolator="cubic_spline")
    ts = _sample_bond()
    p = price_from_curve(ts, val_date, curve)
    sp = spread_to_benchmark(ts, val_date, p.clean, curve)
    assert abs(sp) < Decimal("0.005")

    with pytest.raises(SolverError):
        z_spread(ts, val_date, Decimal("0"), curve)


def test_flat_annual_curve_matches_price_from_yield_and_extrapolates_flat() -> None:
    val = date(2025, 1, 15)
    flat_insts = [
        ParInstrument(tenor_years=1.0, par_yield=0.05, frequency=1),
        ParInstrument(tenor_years=2.0, par_yield=0.05, frequency=1),
        ParInstrument(tenor_years=5.0, par_yield=0.05, frequency=1),
    ]
    c_flat = bootstrap_curve(val, flat_insts, interpolator="cubic_spline")
    assert abs(float(c_flat.discount_factor(2.0)) - 1.05**-2) < 1e-12
    assert c_flat.zero_rate(10.0) == pytest.approx(c_flat.zero_rate(5.0), abs=1e-12)

    b = TermSheet.from_dict(
        {
            "isin": "FLAT5",
            "face_value": Decimal("100"),
            "issue_date": date(2025, 1, 15),
            "maturity_date": date(2027, 1, 15),
            "coupon_rate": Decimal("0.05"),
            "frequency": 1,
            "day_count": "ACT/365F",
        }
    )
    pc = price_from_curve(b, val, c_flat)
    py = price_from_yield(b, val, Decimal("0.05"), compounding="annual")
    assert abs(pc.clean - py.clean) < Decimal("1e-12")


def test_bad_curve_inputs_raise_invalid_termsheet() -> None:
    val = date(2024, 1, 15)
    # Duplicate tenors
    with pytest.raises(InvalidTermSheet):
        bootstrap_curve(val, [ParInstrument(1.0, 0.05, 1), ParInstrument(1.0, 0.06, 1)])
    # Unsorted tenors
    with pytest.raises(InvalidTermSheet):
        bootstrap_curve(val, [ParInstrument(2.0, 0.06, 1), ParInstrument(1.0, 0.05, 1)])
    # Non-positive discount factor
    with pytest.raises(InvalidTermSheet):
        bootstrap_curve(val, [ParInstrument(1.0, -1.5, 1), ParInstrument(2.0, 0.05, 1)])
    # Polish loop fails to converge within tight iteration budget
    with pytest.raises(SolverError):
        bootstrap_curve(val, max_polish_iters=1)


def test_below_first_knot_flat_zero_rate_extrapolation() -> None:
    val = date(2024, 1, 15)
    c = bootstrap_curve(
        val,
        [ParInstrument(1.0, 0.05, 1), ParInstrument(2.0, 0.06, 1)],
        interpolator="cubic_spline",
    )
    z1 = c.zero_rate(1.0)
    assert c.zero_rate(0.0) == z1
    assert c.zero_rate(0.25) == z1
    assert c.zero_rate(0.5) == z1
    assert c.discount_factor(0.0) == Decimal("1")
    assert Decimal("0") < c.discount_factor(0.5) < c.discount_factor(0.25) < Decimal("1")
