"""Bootstrapped zero-rate discount curves, interpolators, curve pricing, and spread analytics."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Literal

import numpy as np

from bondengine.cashflows import generate_cashflows
from bondengine.daycount import get_daycount
from bondengine.errors import InvalidTermSheet, SolverError
from bondengine.models import TermSheet
from bondengine.pricer import (
    CashFlowPV,
    PriceResult,
    _accrued_and_ex_coupon,
    _find_current_period,
)
from bondengine.rounding import working_context
from bondengine.schedule import generate_schedule
from bondengine.yield_solver import DEFAULT_TOL, YieldResult, yield_from_price

InterpolatorType = Literal["cubic_spline", "linear", "nss"]


@dataclass(frozen=True)
class ParInstrument:
    """Single market par-yield quote used to bootstrap a zero curve."""

    tenor_years: float
    par_yield: float
    frequency: int = 2
    day_count: str = "ACT/365F"


def load_market_curve_csv(path: Path | None = None) -> list[ParInstrument]:
    """Load par-yield instruments from ``data/market_curve.csv`` (or ``path``)."""
    csv_path = path or (Path(__file__).resolve().parents[2] / "data" / "market_curve.csv")
    if not csv_path.is_file():
        raise InvalidTermSheet(f"Market curve file not found: {csv_path}")

    instruments: list[ParInstrument] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        filtered = (line for line in fh if line.strip() and not line.lstrip().startswith("#"))
        reader = csv.DictReader(filtered)
        for row in reader:
            instruments.append(
                ParInstrument(
                    tenor_years=float(row["tenor_years"]),
                    par_yield=float(row["par_yield"]),
                    frequency=int(row.get("frequency", 2)),
                    day_count=str(row.get("day_count", "ACT/365F")).strip(),
                )
            )

    instruments.sort(key=lambda x: x.tenor_years)
    if len(instruments) < 2:
        raise InvalidTermSheet("At least 2 par instruments are required to build a curve")
    return instruments


@dataclass(frozen=True)
class NaturalCubicSpline:
    """Natural cubic spline (``S''(x_0) = S''(x_n) = 0``) with flat boundary extrapolation."""

    x: np.ndarray
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    d: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray) -> NaturalCubicSpline:
        """Fit a natural cubic spline through strictly increasing knots ``(x, y)``."""
        n = len(x)
        if n < 2:
            raise InvalidTermSheet("Cubic spline requires at least 2 knot points")
        h = np.diff(x)
        if np.any(h <= 0):
            raise InvalidTermSheet("Spline knots x must be strictly increasing")

        if n == 2:
            slope = (y[1] - y[0]) / h[0]
            return cls(
                x=x.copy(),
                a=y[:-1].copy(),
                b=np.array([slope]),
                c=np.array([0.0]),
                d=np.array([0.0]),
            )

        alpha = np.zeros(n)
        for i in range(1, n - 1):
            alpha[i] = (3.0 / h[i]) * (y[i + 1] - y[i]) - (3.0 / h[i - 1]) * (y[i] - y[i - 1])

        l_arr = np.ones(n)
        mu = np.zeros(n)
        z = np.zeros(n)
        for i in range(1, n - 1):
            l_arr[i] = 2.0 * (x[i + 1] - x[i - 1]) - h[i - 1] * mu[i - 1]
            mu[i] = h[i] / l_arr[i]
            z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l_arr[i]

        c = np.zeros(n)
        b = np.zeros(n - 1)
        d = np.zeros(n - 1)
        for j in range(n - 2, -1, -1):
            c[j] = z[j] - mu[j] * c[j + 1]
            b[j] = (y[j + 1] - y[j]) / h[j] - h[j] * (c[j + 1] + 2.0 * c[j]) / 3.0
            d[j] = (c[j + 1] - c[j]) / (3.0 * h[j])

        return cls(x=x.copy(), a=y[:-1].copy(), b=b, c=c[:-1].copy(), d=d)

    def evaluate(self, t: float) -> float:
        """Evaluate spline at ``t``, flat-extrapolating outside ``[x[0], x[-1]]``."""
        if t <= float(self.x[0]):
            return float(self.a[0])
        if t >= float(self.x[-1]):
            last = len(self.x) - 2
            dx = float(self.x[-1] - self.x[-2])
            return float(
                self.a[last] + self.b[last] * dx + self.c[last] * dx**2 + self.d[last] * dx**3
            )
        idx = int(np.searchsorted(self.x, t, side="right")) - 1
        idx = max(0, min(idx, len(self.a) - 1))
        dx = t - float(self.x[idx])
        return float(
            self.a[idx] + self.b[idx] * dx + self.c[idx] * dx**2 + self.d[idx] * dx**3
        )


@dataclass(frozen=True)
class NelsonSiegelSvensson:
    """Six-parameter Nelson-Siegel-Svensson zero-rate curve fitted via variable projection."""

    beta0: float
    beta1: float
    beta2: float
    beta3: float
    tau1: float
    tau2: float

    @staticmethod
    def _design_matrix(t: np.ndarray, tau1: float, tau2: float) -> np.ndarray:
        x1 = np.maximum(t, 1e-8) / tau1
        x2 = np.maximum(t, 1e-8) / tau2
        f1 = (1.0 - np.exp(-x1)) / x1
        f2 = f1 - np.exp(-x1)
        f3 = (1.0 - np.exp(-x2)) / x2 - np.exp(-x2)
        return np.column_stack([np.ones_like(t), f1, f2, f3])

    @classmethod
    def fit(cls, t: np.ndarray, z: np.ndarray, seed: int = 42) -> NelsonSiegelSvensson:
        """Fit NSS parameters deterministically to zero rates ``(t, z)``."""
        rng = np.random.default_rng(seed)
        best_sse = float("inf")
        best_params: tuple[float, float, float, float, float, float] | None = None

        tau1_grid = [0.5, 1.0, 2.0, 5.0]
        tau2_grid = [1.5, 4.0, 8.0, 15.0]
        candidates: list[tuple[float, float]] = [
            (t1, t2) for t1 in tau1_grid for t2 in tau2_grid if abs(t1 - t2) > 0.2
        ]
        for _ in range(25):
            t1 = float(rng.uniform(0.25, 6.0))
            t2 = float(rng.uniform(1.0, 20.0))
            candidates.append((t1, t2))

        for tau1, tau2 in candidates:
            mat = cls._design_matrix(t, tau1, tau2)
            beta, *_ = np.linalg.lstsq(mat, z, rcond=None)
            err = z - mat @ beta
            sse = float(np.dot(err, err))
            if sse < best_sse:
                best_sse = sse
                best_params = (
                    float(beta[0]),
                    float(beta[1]),
                    float(beta[2]),
                    float(beta[3]),
                    tau1,
                    tau2,
                )

        assert best_params is not None
        # Local coordinate refinement on (tau1, tau2)
        _, _, _, _, tau1, tau2 = best_params
        for step in (0.4, 0.15, 0.05):
            for d1 in (-step, 0.0, step):
                for d2 in (-step, 0.0, step):
                    c1 = max(0.1, tau1 + d1)
                    c2 = max(0.2, tau2 + d2)
                    mat = cls._design_matrix(t, c1, c2)
                    beta, *_ = np.linalg.lstsq(mat, z, rcond=None)
                    err = z - mat @ beta
                    sse = float(np.dot(err, err))
                    if sse < best_sse:
                        best_sse = sse
                        tau1, tau2 = c1, c2
                        best_params = (
                            float(beta[0]),
                            float(beta[1]),
                            float(beta[2]),
                            float(beta[3]),
                            tau1,
                            tau2,
                        )

        return cls(*best_params)

    def evaluate(self, t: float) -> float:
        """Evaluate NSS zero rate at maturity ``t`` (in years)."""
        t_eff = max(t, 1e-8)
        x1 = t_eff / self.tau1
        x2 = t_eff / self.tau2
        f1 = (1.0 - math.exp(-x1)) / x1
        f2 = f1 - math.exp(-x1)
        f3 = (1.0 - math.exp(-x2)) / x2 - math.exp(-x2)
        return self.beta0 + self.beta1 * f1 + self.beta2 * f2 + self.beta3 * f3


def _par_coupon_times(tenor: float, freq: int) -> list[float]:
    if freq <= 0 or tenor <= (1.0 / freq) + 1e-12:
        return [tenor]
    dt = 1.0 / freq
    times: list[float] = []
    cur = tenor
    while cur > 1e-9:
        times.append(cur)
        cur -= dt
    times.reverse()
    return times


@dataclass(frozen=True)
class DiscountCurve:
    """Zero-rate and discount-factor curve bootstrapped from par instruments.

    Note on time basis:
        Par-instrument tenors are specified in year fractions (e.g. integer years
        ``1.0, 2.0, ...``), whereas ``price_from_curve`` and ``z_spread`` map
        calendar cashflow dates to curve time ``t_k`` using ``ACT/365F``.
    """

    valuation_date: date
    knots_t: tuple[float, ...]
    knots_z: tuple[float, ...]
    par_instruments: tuple[ParInstrument, ...]
    interpolator: InterpolatorType = "cubic_spline"
    zero_shift: float = 0.0
    _spline: NaturalCubicSpline | None = None
    _par_spline: NaturalCubicSpline | None = None
    _nss: NelsonSiegelSvensson | None = None

    def zero_rate(self, t: float) -> float:
        """Return continuously compounded zero rate at maturity ``t`` (years)."""
        if t <= 0.0:
            return float(self.knots_z[0]) + self.zero_shift

        if self.interpolator == "nss" and self._nss is not None:
            base_z = self._nss.evaluate(t)
        elif self.interpolator == "cubic_spline" and self._spline is not None:
            base_z = self._spline.evaluate(t)
        else:
            base_z = float(np.interp(t, self.knots_t, self.knots_z))
        return base_z + self.zero_shift

    def discount_factor(self, t: float) -> Decimal:
        """Return ``exp(-z(t) * t)`` as a ``Decimal``."""
        if t <= 0.0:
            return Decimal("1")
        z = self.zero_rate(t)
        return Decimal(str(math.exp(-z * t)))

    def par_yield(self, t: float) -> Decimal:
        """Interpolated market par yield at maturity ``t`` (years)."""
        if self._par_spline is not None:
            val = self._par_spline.evaluate(t)
        else:
            px = [p.tenor_years for p in self.par_instruments]
            py = [p.par_yield for p in self.par_instruments]
            val = float(np.interp(t, px, py))
        return Decimal(str(val))

    def bump(self, bp: Decimal) -> DiscountCurve:
        """Return a new curve parallel-shifted by ``bp`` basis points."""
        shift = float(bp) * 1e-4
        return DiscountCurve(
            valuation_date=self.valuation_date,
            knots_t=self.knots_t,
            knots_z=self.knots_z,
            par_instruments=self.par_instruments,
            interpolator=self.interpolator,
            zero_shift=self.zero_shift + shift,
            _spline=self._spline,
            _par_spline=self._par_spline,
            _nss=self._nss,
        )

    def reprice_par_instrument(self, inst: ParInstrument) -> float:
        """Compute the par bond price (par = 1.0) of ``inst`` under this curve."""
        times = _par_coupon_times(inst.tenor_years, inst.frequency)
        if len(times) == 1:
            return (1.0 + inst.par_yield * times[0]) * float(self.discount_factor(times[0]))
        cpn = inst.par_yield / inst.frequency
        pv = sum(cpn * float(self.discount_factor(t)) for t in times[:-1])
        pv += (1.0 + cpn) * float(self.discount_factor(times[-1]))
        return pv


def bootstrap_curve(
    valuation_date: date,
    instruments: list[ParInstrument] | None = None,
    *,
    interpolator: InterpolatorType = "cubic_spline",
    seed: int = 42,
    max_polish_iters: int = 25,
) -> DiscountCurve:
    """Bootstrap continuously compounded zero rates from market par instruments."""
    insts = instruments if instruments is not None else load_market_curve_csv()
    for i in range(len(insts) - 1):
        if insts[i].tenor_years >= insts[i + 1].tenor_years:
            raise InvalidTermSheet(
                "Par instruments must have strictly increasing tenor_years "
                f"(got {insts[i].tenor_years} followed by {insts[i + 1].tenor_years})"
            )
    knots_t = np.array([inst.tenor_years for inst in insts], dtype=float)
    knots_z = np.zeros(len(insts), dtype=float)

    # Initial sequential bootstrap using linear interpolation on known zero rates.
    for i, inst in enumerate(insts):
        times = _par_coupon_times(inst.tenor_years, inst.frequency)
        if len(times) == 1:
            df_end = 1.0 / (1.0 + inst.par_yield * times[0])
        else:
            cpn = inst.par_yield / inst.frequency
            pv_prev = 0.0
            for t_j in times[:-1]:
                z_j = float(np.interp(t_j, knots_t[: max(i, 1)], knots_z[: max(i, 1)]))
                pv_prev += cpn * math.exp(-z_j * t_j)
            df_end = (1.0 - pv_prev) / (1.0 + cpn)
        if df_end <= 0.0:
            raise InvalidTermSheet(
                f"Negative discount factor during bootstrap at T={inst.tenor_years}"
            )
        knots_z[i] = -math.log(df_end) / inst.tenor_years

    # Iterative Gauss-Seidel polish so the cubic spline reprices all input par instruments exactly.
    spline = NaturalCubicSpline.fit(knots_t, knots_z)
    converged = False
    max_delta = 0.0
    for _ in range(max_polish_iters):
        max_delta = 0.0
        for i, inst in enumerate(insts):
            times = _par_coupon_times(inst.tenor_years, inst.frequency)
            if len(times) == 1:
                df_end = 1.0 / (1.0 + inst.par_yield * times[0])
            else:
                cpn = inst.par_yield / inst.frequency
                pv_prev = sum(cpn * math.exp(-spline.evaluate(t_j) * t_j) for t_j in times[:-1])
                df_end = (1.0 - pv_prev) / (1.0 + cpn)
            new_z = -math.log(df_end) / inst.tenor_years
            max_delta = max(max_delta, abs(new_z - knots_z[i]))
            knots_z[i] = new_z
        spline = NaturalCubicSpline.fit(knots_t, knots_z)
        if max_delta < 1e-13:
            converged = True
            break

    if not converged:
        raise SolverError(
            f"Curve bootstrap polish did not converge within {max_polish_iters} iterations "
            f"(max_delta={max_delta:.3e})"
        )

    par_y = np.array([inst.par_yield for inst in insts], dtype=float)
    par_spline = NaturalCubicSpline.fit(knots_t, par_y)
    nss = NelsonSiegelSvensson.fit(knots_t, knots_z, seed=seed) if interpolator == "nss" else None

    return DiscountCurve(
        valuation_date=valuation_date,
        knots_t=tuple(float(x) for x in knots_t),
        knots_z=tuple(float(z) for z in knots_z),
        par_instruments=tuple(insts),
        interpolator=interpolator,
        _spline=spline,
        _par_spline=par_spline,
        _nss=nss,
    )


def price_from_curve(
    termsheet: TermSheet,
    settlement_date: date,
    curve: DiscountCurve,
) -> PriceResult:
    """Price a bond by discounting each cashflow at its own curve discount factor.

    Note:
        Curve time ``t_k`` from ``settlement_date`` to each cashflow's ``accrual_end``
        is measured using ``ACT/365F`` (``days / 365``), whereas market par-curve
        tenors are specified in year fractions (e.g. integer years ``1.0, 2.0``).
        Across a leap year, ``ACT/365F`` yields ``366/365`` for a 1-year date span.
    """
    if settlement_date < termsheet.issue_date:
        raise InvalidTermSheet(
            f"settlement_date ({settlement_date}) cannot be before issue_date "
            f"({termsheet.issue_date})"
        )
    if settlement_date >= termsheet.maturity_date:
        raise InvalidTermSheet(
            f"settlement_date ({settlement_date}) must be strictly before maturity_date "
            f"({termsheet.maturity_date})"
        )

    with working_context():
        schedule = generate_schedule(termsheet)
        flows = generate_cashflows(termsheet)
        daycount = get_daycount(termsheet.day_count)
        act365 = get_daycount("ACT/365F")

        cur_idx, cur_period = _find_current_period(schedule, settlement_date)
        accrued, is_ex = _accrued_and_ex_coupon(
            termsheet, settlement_date, cur_period, flows[cur_idx], daycount
        )

        breakdown: list[CashFlowPV] = []
        dirty = Decimal("0")

        for k_idx, cf in enumerate(flows[cur_idx:]):
            coupon = Decimal("0") if (k_idx == 0 and is_ex) else cf.coupon_amount
            total = coupon + cf.principal_amount
            t_years = float(act365.year_fraction(settlement_date, cf.accrual_end))
            df = curve.discount_factor(t_years)
            pv = total * df
            dirty += pv
            breakdown.append(
                CashFlowPV(
                    pay_date=cf.pay_date,
                    accrual_start=cf.accrual_start,
                    accrual_end=cf.accrual_end,
                    coupon_amount=coupon,
                    principal_amount=cf.principal_amount,
                    total_amount=total,
                    discount_factor=df,
                    present_value=pv,
                )
            )

        clean = dirty - accrued

    return PriceResult(
        clean=clean,
        dirty=dirty,
        accrued=accrued,
        yield_=Decimal("0"),
        settlement_date=settlement_date,
        face_value=termsheet.face_value,
        pv_breakdown=tuple(breakdown),
    )


def z_spread(
    termsheet: TermSheet,
    settlement_date: date,
    clean_price: Decimal,
    curve: DiscountCurve,
    *,
    tol: Decimal = DEFAULT_TOL,
) -> YieldResult:
    """Solve for the constant zero-volatility spread (Z-spread) over ``curve``.

    Uses Newton-Raphson with analytic derivative and Brent fallback on a verified bracket.
    """
    clean_dec = Decimal(clean_price)
    if clean_dec <= Decimal("0"):
        raise SolverError(f"clean_price must be strictly positive, got {clean_dec}")

    with working_context():
        base_res = price_from_curve(termsheet, settlement_date, curve)
        target_dirty = clean_dec + base_res.accrued
        if target_dirty <= Decimal("0"):
            raise SolverError(
                f"Target dirty price ({target_dirty}) is non-positive and unreachable"
            )

        act365 = get_daycount("ACT/365F")
        amounts = [pv.total_amount for pv in base_res.pv_breakdown]
        base_dfs = [pv.discount_factor for pv in base_res.pv_breakdown]
        times = [
            act365.year_fraction(settlement_date, pv.accrual_end)
            for pv in base_res.pv_breakdown
        ]

        def eval_f_df(s: Decimal) -> tuple[Decimal, Decimal]:
            pv_sum = Decimal("0")
            dpv = Decimal("0")
            for amt, df0, t_yr in zip(amounts, base_dfs, times, strict=True):
                term = amt * df0 * (-s * t_yr).exp()
                pv_sum += term
                dpv -= term * t_yr
            return pv_sum - target_dirty, dpv

        lo, hi = Decimal("-0.5"), Decimal("0.5")
        f_lo, _ = eval_f_df(lo)
        for _ in range(20):
            if f_lo >= Decimal("0"):
                break
            lo -= Decimal("0.5")
            f_lo, _ = eval_f_df(lo)
        f_hi, _ = eval_f_df(hi)
        for _ in range(20):
            if f_hi <= Decimal("0"):
                break
            hi += Decimal("1.0")
            f_hi, _ = eval_f_df(hi)
        if f_lo < Decimal("0") or f_hi > Decimal("0"):
            raise SolverError("Unable to bracket Z-spread for given clean_price")

        s = Decimal("0")
        for it in range(1, 51):
            fs, dfs = eval_f_df(s)
            if abs(fs) <= tol:
                return YieldResult(yield_=s, iterations=it, method="newton", residual=fs)
            if fs > Decimal("0"):
                lo, f_lo = s, fs
            else:
                hi, f_hi = s, fs
            if dfs == Decimal("0"):
                break
            s_next = s - fs / dfs
            if s_next <= lo or s_next >= hi:
                break
            s = s_next

        # Bisection/Brent fallback on [lo, hi]
        a, b, fa, fb = lo, hi, f_lo, f_hi
        c, fc = a, fa
        for it in range(1, 101):
            if (fb > 0 and fc > 0) or (fb < 0 and fc < 0):
                c, fc = a, fa
            if abs(fc) < abs(fb):
                a, b, c = b, c, b
                fa, fb, fc = fb, fc, fb
            xm = Decimal("0.5") * (c - b)
            if abs(xm) <= tol or abs(fb) <= tol:
                return YieldResult(yield_=b, iterations=it, method="brent", residual=fb)
            a, fa = b, fb
            b = b + xm
            fb, _ = eval_f_df(b)

        raise SolverError("Z-spread solver did not converge")


def spread_to_benchmark(
    termsheet: TermSheet,
    settlement_date: date,
    clean_price: Decimal,
    curve: DiscountCurve,
) -> Decimal:
    """Return ``yield_from_price - interpolated_par_yield(maturity)`` as a ``Decimal``."""
    bond_yield = yield_from_price(termsheet, settlement_date, clean_price).yield_
    act365 = get_daycount("ACT/365F")
    t_mat = float(act365.year_fraction(settlement_date, termsheet.maturity_date))
    bench_yield = curve.par_yield(t_mat)
    return bond_yield - bench_yield
