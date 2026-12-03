"""Unit, edge-case, and invariant tests for ``bondengine.elasticity``."""

from datetime import date
from decimal import Decimal

import pytest

from bondengine.elasticity import (
    Order,
    analyze_order_book,
    fit_constant_elasticity,
    fit_linear_demand,
    generate_synthetic_order_book,
    load_order_book_csv,
)
from bondengine.errors import InvalidTermSheet
from bondengine.models import TermSheet
from bondengine.pricer import price_from_yield


def test_recover_known_elasticity_and_90pct_ci_coverage() -> None:
    true_e = 2.5
    orders = generate_synthetic_order_book(
        n_orders=300, true_elasticity=true_e, noise_std=0.05, seed=42
    )
    fit = fit_constant_elasticity(orders, n_boot=500, seed=42)
    assert abs(fit.elasticity - true_e) < 0.15
    assert fit.ci_low <= true_e <= fit.ci_high

    # Across 100 seeded trials, 95% bootstrap CI should cover true_e in >= 90% of trials.
    covered = 0
    n_trials = 100
    for trial in range(n_trials):
        trial_orders = generate_synthetic_order_book(
            n_orders=120, true_elasticity=true_e, noise_std=0.06, seed=1000 + trial
        )
        trial_fit = fit_constant_elasticity(trial_orders, n_boot=250, seed=2000 + trial)
        if trial_fit.ci_low <= true_e <= trial_fit.ci_high:
            covered += 1
    assert covered >= 90, f"CI covered true elasticity in only {covered}/{n_trials} trials"


def test_inelastic_demand_e_le_1_returns_no_finite_optimum() -> None:
    orders = generate_synthetic_order_book(
        n_orders=200, true_elasticity=0.7, noise_std=0.02, seed=7
    )
    rec = analyze_order_book(orders, unit_cost=95.0, seed=7)
    assert rec.constant_fit.elasticity <= 1.0
    assert rec.status == "no_finite_optimum"
    assert rec.recommended_price is None
    assert rec.recommended_yield is None
    assert rec.expected_quantity is None


def test_linear_optimum_sits_where_abs_elasticity_equals_one() -> None:
    orders = generate_synthetic_order_book(
        n_orders=200, true_elasticity=2.0, noise_std=0.03, seed=11
    )
    lin = fit_linear_demand(orders)
    p_star = lin.revenue_maximizing_price
    e_at_opt = lin.point_elasticity(p_star)
    assert abs(abs(e_at_opt) - 1.0) < 1e-12


def test_elasticity_is_unit_free_and_invariant_to_price_rescaling() -> None:
    orders = load_order_book_csv()
    fit_base = fit_constant_elasticity(orders, n_boot=300, seed=42)

    # Rescale prices from per-100 to per-1000 (x10) and per-1 (x0.01)
    for scale in (10.0, 0.01):
        rescaled = [Order(price=o.price * scale, quantity=o.quantity) for o in orders]
        fit_scaled = fit_constant_elasticity(rescaled, n_boot=300, seed=42)
        assert abs(fit_scaled.elasticity - fit_base.elasticity) < 1e-12
        assert abs(fit_scaled.ci_low - fit_base.ci_low) < 1e-12
        assert abs(fit_scaled.ci_high - fit_base.ci_high) < 1e-12


def test_degenerate_order_book_raises_typed_error() -> None:
    same_price = [Order(price=100.0, quantity=float(100 + i)) for i in range(10)]
    with pytest.raises(InvalidTermSheet):
        fit_constant_elasticity(same_price)
    with pytest.raises(InvalidTermSheet):
        fit_linear_demand(same_price)

    with pytest.raises(InvalidTermSheet):
        fit_constant_elasticity([Order(price=100.0, quantity=10.0)])
    with pytest.raises(InvalidTermSheet):
        fit_constant_elasticity(
            [
                Order(price=-100.0, quantity=10.0),
                Order(price=101.0, quantity=9.0),
                Order(price=102.0, quantity=8.0),
            ]
        )


def test_recommendation_yield_matches_yield_solver() -> None:
    ts = TermSheet.from_dict(
        {
            "isin": "ELAS001",
            "face_value": Decimal("100"),
            "issue_date": date(2024, 1, 15),
            "maturity_date": date(2029, 1, 15),
            "coupon_rate": Decimal("0.07"),
            "frequency": 2,
            "day_count": "30/360 US",
        }
    )
    orders = generate_synthetic_order_book(
        n_orders=200, true_elasticity=12.0, noise_std=0.02, seed=42
    )
    rec = analyze_order_book(
        orders, unit_cost=94.0, termsheet=ts, settlement_date=date(2024, 1, 15), seed=42
    )
    assert rec.status == "optimal"
    assert rec.recommended_price is not None
    assert rec.recommended_yield is not None
    repriced = price_from_yield(ts, date(2024, 1, 15), rec.recommended_yield)
    assert abs(repriced.clean - rec.recommended_price) < Decimal("1e-8")


def test_exact_closed_form_const_and_linear_optima() -> None:
    # Exact noiseless constant-elasticity data with e=2.0, c=90 -> P* = 90*2/(2-1) = 180
    exact_const = [
        Order(price=p, quantity=1000.0 * ((p / 100.0) ** (-2.0)))
        for p in (90.0, 95.0, 100.0, 105.0, 110.0)
    ]
    rec = analyze_order_book(exact_const, unit_cost=90.0, seed=42)
    assert rec.status == "optimal"
    assert rec.recommended_price is not None
    assert abs(rec.recommended_price - Decimal("180")) < Decimal("1e-6")

    # Exact noiseless linear demand Q = 1000 - 5P -> P* = 1000/(2*5) = 100, |e(100)| = 1
    exact_lin = [Order(price=p, quantity=1000.0 - 5.0 * p) for p in (80.0, 90.0, 100.0, 110.0)]
    lin_fit = fit_linear_demand(exact_lin)
    assert lin_fit.revenue_maximizing_price == pytest.approx(100.0, abs=1e-12)
    assert abs(lin_fit.point_elasticity(100.0)) == pytest.approx(1.0, abs=1e-12)


def test_feasibility_cap_with_curve_and_explicit_max_price() -> None:
    from bondengine.curve import bootstrap_curve

    orders = load_order_book_csv()
    ts = TermSheet.from_dict(
        {
            "isin": "CAP001",
            "face_value": Decimal("100"),
            "issue_date": date(2024, 1, 15),
            "maturity_date": date(2029, 1, 15),
            "coupon_rate": Decimal("0.07"),
            "frequency": 2,
            "day_count": "ACT/365F",
        }
    )
    curve = bootstrap_curve(date(2024, 1, 15))
    rec = analyze_order_book(
        orders,
        unit_cost=95.0,
        termsheet=ts,
        settlement_date=date(2024, 1, 15),
        curve=curve,
        seed=42,
    )
    assert rec.status == "optimal"
    assert rec.unconstrained_price is not None and rec.unconstrained_price > Decimal("140")
    assert rec.cap_binds is True
    assert rec.capped_price == rec.recommended_price
    assert rec.capped_price is not None and rec.capped_price < Decimal("105")
    assert rec.recommended_yield is not None
    assert Decimal("0.05") < rec.recommended_yield < Decimal("0.10")


def test_linear_demand_non_positive_intercept_or_slope_raises() -> None:
    from bondengine.elasticity import LinearDemandFit

    with pytest.raises(InvalidTermSheet):
        _ = LinearDemandFit(intercept=0.0, slope=5.0).revenue_maximizing_price
    with pytest.raises(InvalidTermSheet):
        _ = LinearDemandFit(intercept=-10.0, slope=5.0).revenue_maximizing_price
    with pytest.raises(InvalidTermSheet):
        _ = LinearDemandFit(intercept=100.0, slope=0.0).revenue_maximizing_price
    with pytest.raises(InvalidTermSheet):
        _ = LinearDemandFit(intercept=100.0, slope=-2.0).revenue_maximizing_price
