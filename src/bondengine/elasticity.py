"""Demand-elasticity estimation, model comparison, and optimal bond pricing."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Literal

import numpy as np

from bondengine.curve import DiscountCurve, price_from_curve
from bondengine.errors import InvalidTermSheet
from bondengine.models import TermSheet
from bondengine.yield_solver import yield_from_price


@dataclass(frozen=True)
class Order:
    """Single investor order ``(price, quantity)`` in an order book."""

    price: float
    quantity: float


@dataclass(frozen=True)
class ConstantElasticityFit:
    """Log-log OLS fit of ``Q = Q0 * (P / P0)^(-elasticity)``."""

    elasticity: float
    ci_low: float
    ci_high: float
    p0: float
    q0: float

    def predict(self, price: float) -> float:
        """Predict quantity demanded at ``price``."""
        return self.q0 * ((price / self.p0) ** (-self.elasticity))


@dataclass(frozen=True)
class LinearDemandFit:
    """OLS fit of ``Q = intercept - slope * P``."""

    intercept: float
    slope: float

    def predict(self, price: float) -> float:
        """Predict quantity demanded at ``price``."""
        return self.intercept - self.slope * price

    def point_elasticity(self, price: float) -> float:
        """Point price elasticity ``(dQ/dP) * (P/Q) = -slope * P / Q``."""
        q = self.predict(price)
        if q <= 0.0:
            raise InvalidTermSheet(f"Predicted linear demand is non-positive ({q}) at P={price}")
        return -self.slope * price / q

    @property
    def revenue_maximizing_price(self) -> float:
        """Revenue-maximizing price ``P* = a / (2b)`` where ``|elasticity| == 1``."""
        if self.slope <= 0.0 or self.intercept <= 0.0:
            raise InvalidTermSheet(
                f"Linear demand must have intercept > 0 and slope > 0, "
                f"got a={self.intercept}, b={self.slope}"
            )
        return self.intercept / (2.0 * self.slope)


@dataclass(frozen=True)
class ElasticityRecommendation:
    """Full elasticity analysis, model comparison, and pricing recommendation."""

    constant_fit: ConstantElasticityFit
    linear_fit: LinearDemandFit
    oos_rmse_constant: float
    oos_rmse_linear: float
    better_model: Literal["constant_elasticity", "linear"]
    status: Literal["optimal", "no_finite_optimum"]
    recommended_price: Decimal | None
    recommended_yield: Decimal | None
    expected_quantity: float | None
    linear_revenue_opt_price: float | None
    note: str
    unconstrained_price: Decimal | None = None
    capped_price: Decimal | None = None
    cap_binds: bool = False


def generate_synthetic_order_book(
    n_orders: int = 200,
    *,
    true_elasticity: float = 2.5,
    p0: float = 100.0,
    q0: float = 1000.0,
    price_low: float = 96.0,
    price_high: float = 104.0,
    noise_std: float = 0.05,
    seed: int = 42,
) -> list[Order]:
    """Generate a deterministic synthetic order book from a known constant-elasticity curve."""
    if n_orders < 3:
        raise InvalidTermSheet(f"n_orders must be >= 3, got {n_orders}")
    rng = np.random.default_rng(seed)
    levels = np.linspace(price_low, price_high, 9)
    prices = rng.choice(levels, size=n_orders)
    log_q = math.log(q0) - true_elasticity * np.log(prices / p0) + rng.normal(
        0.0, noise_std, size=n_orders
    )
    quantities = np.exp(log_q)
    return [
        Order(price=float(p), quantity=float(q))
        for p, q in zip(prices, quantities, strict=True)
    ]


def save_order_book_csv(orders: list[Order], path: Path) -> None:
    """Write a synthetic order book CSV with a clear header comment."""
    with path.open("w", encoding="utf-8", newline="") as fh:
        fh.write("# SYNTHETIC SAMPLE ORDER BOOK - FOR OFFLINE TESTING AND DEMONSTRATION ONLY\n")
        writer = csv.writer(fh)
        writer.writerow(["price", "quantity"])
        for o in orders:
            writer.writerow([f"{o.price:.4f}", f"{o.quantity:.6f}"])


def load_order_book_csv(path: Path | None = None) -> list[Order]:
    """Load investor orders from ``data/sample_order_book.csv`` (or ``path``)."""
    csv_path = path or (Path(__file__).resolve().parents[2] / "data" / "sample_order_book.csv")
    if not csv_path.is_file():
        raise InvalidTermSheet(f"Order book file not found: {csv_path}")
    orders: list[Order] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        filtered = (line for line in fh if line.strip() and not line.lstrip().startswith("#"))
        reader = csv.DictReader(filtered)
        for row in reader:
            orders.append(Order(price=float(row["price"]), quantity=float(row["quantity"])))
    return orders


def _validate_orders(orders: list[Order]) -> tuple[np.ndarray, np.ndarray]:
    if len(orders) < 3:
        raise InvalidTermSheet(f"Need at least 3 orders to estimate demand, got {len(orders)}")
    prices = np.array([o.price for o in orders], dtype=float)
    quantities = np.array([o.quantity for o in orders], dtype=float)
    if np.any(prices <= 0.0) or np.any(quantities <= 0.0):
        raise InvalidTermSheet("All order prices and quantities must be strictly positive")
    if np.ptp(prices) == 0.0:
        raise InvalidTermSheet("Degenerate order book: all orders have the same price")
    return prices, quantities


def _ols_log_log(log_p: np.ndarray, log_q: np.ndarray) -> tuple[float, float]:
    """Fit ``log_q = alpha - e * log_p``; returns ``(alpha, e)``."""
    x_mean = float(np.mean(log_p))
    y_mean = float(np.mean(log_q))
    dx = log_p - x_mean
    denom = float(np.dot(dx, dx))
    if denom <= 0.0:
        raise InvalidTermSheet("Degenerate price variation in log-log regression")
    slope = float(np.dot(dx, log_q - y_mean)) / denom
    alpha = y_mean - slope * x_mean
    return alpha, -slope


def fit_constant_elasticity(
    orders: list[Order],
    *,
    n_boot: int = 500,
    seed: int = 42,
) -> ConstantElasticityFit:
    """Fit ``Q = Q0 * (P / P0)^(-e)`` via log-log OLS with a seeded 95% bootstrap CI."""
    prices, quantities = _validate_orders(orders)
    log_p = np.log(prices)
    log_q = np.log(quantities)
    p0 = float(np.mean(prices))

    alpha, e_hat = _ols_log_log(log_p, log_q)
    q0 = math.exp(alpha - e_hat * math.log(p0))

    rng = np.random.default_rng(seed)
    n = len(prices)
    boot_e: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        lp_b = log_p[idx]
        if np.ptp(lp_b) == 0.0:
            continue
        _, e_b = _ols_log_log(lp_b, log_q[idx])
        boot_e.append(e_b)

    if len(boot_e) < 10:
        raise InvalidTermSheet("Bootstrap failed due to insufficient price variation")

    ci_low, ci_high = (float(x) for x in np.percentile(boot_e, [2.5, 97.5]))
    return ConstantElasticityFit(
        elasticity=e_hat,
        ci_low=ci_low,
        ci_high=ci_high,
        p0=p0,
        q0=q0,
    )


def fit_linear_demand(orders: list[Order]) -> LinearDemandFit:
    """Fit linear demand ``Q = intercept - slope * P`` via OLS."""
    prices, quantities = _validate_orders(orders)
    p_mean = float(np.mean(prices))
    q_mean = float(np.mean(quantities))
    dp = prices - p_mean
    denom = float(np.dot(dp, dp))
    if denom <= 0.0:
        raise InvalidTermSheet("Degenerate price variation in linear regression")
    b_ols = float(np.dot(dp, quantities - q_mean)) / denom
    intercept = q_mean - b_ols * p_mean
    return LinearDemandFit(intercept=intercept, slope=-b_ols)


def _out_of_sample_rmse(
    orders: list[Order],
    *,
    n_folds: int = 5,
    seed: int = 42,
) -> tuple[float, float]:
    """Deterministic k-fold cross-validation RMSE on ``Q`` for constant vs linear models."""
    prices, quantities = _validate_orders(orders)
    n = len(orders)
    k = min(n_folds, n)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k)

    sq_err_const = 0.0
    sq_err_lin = 0.0
    count = 0

    for fold_idx in range(k):
        test_idx = folds[fold_idx]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != fold_idx])
        train_orders = [orders[i] for i in train_idx]

        p_train = prices[train_idx]
        q_train = quantities[train_idx]
        if np.ptp(p_train) == 0.0:
            continue

        alpha, e_hat = _ols_log_log(np.log(p_train), np.log(q_train))
        p0_tr = float(np.mean(p_train))
        q0_tr = math.exp(alpha - e_hat * math.log(p0_tr))
        lin_tr = fit_linear_demand(train_orders)

        for ti in test_idx:
            p_val = float(prices[ti])
            q_val = float(quantities[ti])
            q_pred_const = q0_tr * ((p_val / p0_tr) ** (-e_hat))
            q_pred_lin = lin_tr.predict(p_val)
            sq_err_const += (q_val - q_pred_const) ** 2
            sq_err_lin += (q_val - q_pred_lin) ** 2
            count += 1

    if count == 0:
        raise InvalidTermSheet("Unable to evaluate out-of-sample error")
    return math.sqrt(sq_err_const / count), math.sqrt(sq_err_lin / count)


def analyze_order_book(
    orders: list[Order],
    *,
    unit_cost: float = 95.0,
    termsheet: TermSheet | None = None,
    settlement_date: date | None = None,
    max_price: float | None = None,
    curve: DiscountCurve | None = None,
    seed: int = 42,
) -> ElasticityRecommendation:
    """Estimate demand elasticity, compare models out-of-sample, and recommend a price/yield.

    Assumptions:
        - ``unit_cost`` is the issuer's reserve price ``c`` (cost of funds per unit face),
          used in the constant-elasticity profit-maximizing rule ``P* = c * e / (e - 1)``.
        - Constant-elasticity demand has no finite choke price, so unconstrained ``P*`` can
          exceed market fair value (e.g. ``158.33`` for ``e=2.5, c=95``). When ``max_price``
          or ``curve`` (with ``termsheet`` and ``settlement_date``) is supplied, ``P*`` is
          capped at ``min(P*, max_price)`` and ``cap_binds`` records whether the cap bound.

    Args:
        orders: Investor ``(price, quantity)`` orders.
        unit_cost: Issuer's reserve price ``c`` (cost of funds per unit face).
        termsheet: Optional bond term sheet to convert ``P*`` into an equivalent yield.
        settlement_date: Optional settlement date for yield conversion and curve fair value.
        max_price: Optional explicit upper price cap.
        curve: Optional ``DiscountCurve``; if ``max_price`` is omitted and ``curve`` is
            provided with ``termsheet`` and ``settlement_date``, ``max_price`` defaults to
            ``price_from_curve(termsheet, settlement_date, curve).clean``.
        seed: Random seed for deterministic bootstrap CI and cross-validation.
    """
    if unit_cost <= 0.0:
        raise InvalidTermSheet(f"unit_cost must be strictly positive, got {unit_cost}")
    if max_price is not None and max_price <= 0.0:
        raise InvalidTermSheet(f"max_price must be strictly positive, got {max_price}")

    effective_cap = max_price
    if (
        effective_cap is None
        and curve is not None
        and termsheet is not None
        and settlement_date is not None
    ):
        effective_cap = float(price_from_curve(termsheet, settlement_date, curve).clean)

    const_fit = fit_constant_elasticity(orders, seed=seed)
    lin_fit = fit_linear_demand(orders)
    rmse_const, rmse_lin = _out_of_sample_rmse(orders, seed=seed)
    better: Literal["constant_elasticity", "linear"] = (
        "constant_elasticity" if rmse_const <= rmse_lin else "linear"
    )

    try:
        lin_opt: float | None = lin_fit.revenue_maximizing_price
    except InvalidTermSheet:
        lin_opt = None

    e = const_fit.elasticity
    if e <= 1.0:
        return ElasticityRecommendation(
            constant_fit=const_fit,
            linear_fit=lin_fit,
            oos_rmse_constant=rmse_const,
            oos_rmse_linear=rmse_lin,
            better_model=better,
            status="no_finite_optimum",
            recommended_price=None,
            recommended_yield=None,
            expected_quantity=None,
            linear_revenue_opt_price=lin_opt,
            note=f"Estimated elasticity e={e:.4f} <= 1: no finite profit-maximizing price.",
            unconstrained_price=None,
            capped_price=None,
            cap_binds=False,
        )

    p_unconstrained = unit_cost * e / (e - 1.0)
    cap_binds = effective_cap is not None and p_unconstrained > effective_cap
    p_effective = (
        min(p_unconstrained, effective_cap)
        if effective_cap is not None
        else p_unconstrained
    )

    p_unconstrained_dec = Decimal(f"{p_unconstrained:.8f}")
    p_effective_dec = Decimal(f"{p_effective:.8f}")
    exp_q = const_fit.predict(p_effective)

    rec_yield: Decimal | None = None
    if termsheet is not None and settlement_date is not None:
        rec_yield = yield_from_price(termsheet, settlement_date, p_effective_dec).yield_

    return ElasticityRecommendation(
        constant_fit=const_fit,
        linear_fit=lin_fit,
        oos_rmse_constant=rmse_const,
        oos_rmse_linear=rmse_lin,
        better_model=better,
        status="optimal",
        recommended_price=p_effective_dec,
        recommended_yield=rec_yield,
        expected_quantity=exp_q,
        linear_revenue_opt_price=lin_opt,
        note=f"Constant-elasticity optimum P* = c*e/(e-1) at e={e:.4f}.",
        unconstrained_price=p_unconstrained_dec,
        capped_price=p_effective_dec,
        cap_binds=cap_binds,
    )
