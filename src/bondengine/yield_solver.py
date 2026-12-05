"""High-precision yield-to-maturity solver (Newton-Raphson with Brent fallback)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Literal

from bondengine.cashflows import generate_cashflows
from bondengine.daycount import get_daycount
from bondengine.errors import InvalidTermSheet, SolverError
from bondengine.models import TermSheet
from bondengine.pricer import (
    MAX_ABS_YIELD,
    VALID_COMPOUNDING,
    _accrued_and_ex_coupon,
    _find_current_period,
    _period_fraction_remaining,
)
from bondengine.rounding import working_context
from bondengine.schedule import generate_schedule

DEFAULT_TOL = Decimal("1e-12")


@dataclass(frozen=True)
class YieldResult:
    """Result from ``yield_from_price``."""

    yield_: Decimal
    iterations: int
    method: Literal["newton", "brent"]
    residual: Decimal


@dataclass(frozen=True)
class _PreparedBond:
    target_dirty: Decimal
    compounding: str
    freq: Decimal
    is_zero: bool
    is_last_simple: bool
    w: Decimal
    amounts: tuple[Decimal, ...]
    exponents: tuple[Decimal, ...]


def _prepare_bond(
    termsheet: TermSheet,
    settlement_date: date,
    clean_price: Decimal,
    compounding: str,
) -> _PreparedBond:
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
    if not clean_price.is_finite() or clean_price <= Decimal("0"):
        raise SolverError(
            f"clean_price must be finite and strictly positive, got {clean_price}"
        )

    comp = compounding.strip().lower()
    if comp not in VALID_COMPOUNDING:
        raise InvalidTermSheet(
            f"Unknown compounding {compounding!r}. Available: {sorted(VALID_COMPOUNDING)}"
        )

    schedule = generate_schedule(termsheet)
    flows = generate_cashflows(termsheet)
    daycount = get_daycount(termsheet.day_count)

    cur_idx, cur_period = _find_current_period(schedule, settlement_date)
    cur_flow = flows[cur_idx]
    accrued, is_ex = _accrued_and_ex_coupon(
        termsheet, settlement_date, cur_period, cur_flow, daycount
    )

    target_dirty = clean_price + accrued
    if target_dirty <= Decimal("0"):
        raise SolverError(
            f"Target dirty price ({target_dirty}) is non-positive and unreachable"
        )

    future_flows = flows[cur_idx:]
    n_future = len(future_flows)
    is_zero = termsheet.frequency == 0
    freq = Decimal(termsheet.frequency if termsheet.frequency > 0 else 2)
    w = (
        _period_fraction_remaining(settlement_date, cur_period, daycount, termsheet)
        if not is_zero
        else Decimal("0")
    )
    is_last_simple = comp == "periodic" and (not is_zero) and n_future == 1

    amounts: list[Decimal] = []
    exponents: list[Decimal] = []

    for k_idx, cf in enumerate(future_flows):
        coupon = Decimal("0") if (k_idx == 0 and is_ex) else cf.coupon_amount
        amounts.append(coupon + cf.principal_amount)

        if comp == "periodic":
            if is_zero:
                t_years = daycount.year_fraction(
                    settlement_date,
                    cf.accrual_end,
                    ref_start=termsheet.issue_date,
                    ref_end=termsheet.maturity_date,
                    frequency=2,
                    end_of_month=termsheet.end_of_month,
                    termination_date=termsheet.maturity_date,
                )
                exponents.append(t_years * freq)
            elif is_last_simple:
                exponents.append(w)
            else:
                exponents.append(Decimal(k_idx) + w)
        else:
            t_years = daycount.year_fraction(
                settlement_date,
                cf.accrual_end,
                ref_start=cur_period.ref_start,
                ref_end=cur_period.ref_end,
                frequency=max(termsheet.frequency, 1),
                end_of_month=termsheet.end_of_month,
                termination_date=termsheet.maturity_date,
            )
            exponents.append(t_years)

    if sum(amounts) <= Decimal("0"):
        raise SolverError("Bond has no positive future cashflows")

    return _PreparedBond(
        target_dirty=target_dirty,
        compounding=comp,
        freq=freq,
        is_zero=is_zero,
        is_last_simple=is_last_simple,
        w=w,
        amounts=tuple(amounts),
        exponents=tuple(exponents),
    )


def _eval_price_and_deriv(prep: _PreparedBond, y: Decimal) -> tuple[Decimal, Decimal]:
    """Return ``(P(y) - target_dirty, dP/dy)``."""
    pv = Decimal("0")
    dp = Decimal("0")

    if prep.compounding == "periodic":
        if prep.is_last_simple:
            denom = Decimal("1") + (y / prep.freq) * prep.w
            if denom <= Decimal("0"):
                raise SolverError(f"Non-positive simple discount denominator at y={y}")
            df = Decimal("1") / denom
            amt = prep.amounts[0]
            pv = amt * df
            dp = -amt * (prep.w / prep.freq) * df * df
        else:
            base = Decimal("1") + (y / prep.freq)
            if base <= Decimal("0"):
                raise SolverError(f"Non-positive compounding base at y={y}")
            denom = prep.freq + y
            for amt, exp in zip(prep.amounts, prep.exponents, strict=True):
                df = base ** (-exp)
                term = amt * df
                pv += term
                dp -= term * (exp / denom)
    elif prep.compounding == "annual":
        base = Decimal("1") + y
        if base <= Decimal("0"):
            raise SolverError(f"Non-positive compounding base at y={y}")
        for amt, t_yr in zip(prep.amounts, prep.exponents, strict=True):
            df = base ** (-t_yr)
            term = amt * df
            pv += term
            dp -= term * (t_yr / base)
    else:
        for amt, t_yr in zip(prep.amounts, prep.exponents, strict=True):
            df = (-y * t_yr).exp()
            term = amt * df
            pv += term
            dp -= term * t_yr

    return pv - prep.target_dirty, dp


def _bracket_root(prep: _PreparedBond, guess: Decimal) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    """Find ``[lo, hi]`` such that ``f(lo) >= 0 >= f(hi)``."""
    if prep.compounding == "periodic":
        min_domain = (
            -(prep.freq / prep.w) * Decimal("0.999")
            if prep.is_last_simple
            else -prep.freq * Decimal("0.999")
        )
    elif prep.compounding == "annual":
        min_domain = Decimal("-0.999")
    else:
        min_domain = Decimal("-10")

    lo = max(min(guess, Decimal("0")), min_domain * Decimal("0.5"))
    hi = max(guess, Decimal("0.10"))

    f_lo, _ = _eval_price_and_deriv(prep, lo)
    for _ in range(40):
        if f_lo >= Decimal("0"):
            break
        lo = (lo + min_domain) / Decimal("2")
        if abs(lo - min_domain) < Decimal("1e-12"):
            break
        f_lo, _ = _eval_price_and_deriv(prep, lo)

    f_hi, _ = _eval_price_and_deriv(prep, hi)
    step = Decimal("0.5")
    for _ in range(40):
        if f_hi <= Decimal("0") or hi >= MAX_ABS_YIELD:
            break
        hi = min(hi + step, MAX_ABS_YIELD)
        step *= Decimal("2")
        f_hi, _ = _eval_price_and_deriv(prep, hi)

    if f_lo < Decimal("0") or f_hi > Decimal("0"):
        raise SolverError(
            f"Unable to bracket yield within [-{MAX_ABS_YIELD}, {MAX_ABS_YIELD}] "
            f"for target dirty price {prep.target_dirty}"
        )

    return lo, hi, f_lo, f_hi


def _brent_solve(
    prep: _PreparedBond,
    a: Decimal,
    b: Decimal,
    fa: Decimal,
    fb: Decimal,
    tol: Decimal,
    max_iter: int = 100,
) -> YieldResult:
    """Pure ``Decimal`` Brent-Dekker root finder on a sign-changing bracket ``[a, b]``."""
    if fa == Decimal("0"):
        return YieldResult(yield_=a, iterations=0, method="brent", residual=fa)
    if fb == Decimal("0"):
        return YieldResult(yield_=b, iterations=0, method="brent", residual=fb)

    c = a
    fc = fa
    d = b - a
    e = d

    for it in range(1, max_iter + 1):
        if (fb > Decimal("0") and fc > Decimal("0")) or (
            fb < Decimal("0") and fc < Decimal("0")
        ):
            c = a
            fc = fa
            d = b - a
            e = d

        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb

        tol1 = Decimal("2") * Decimal("1e-24") * abs(b) + Decimal("0.5") * tol
        xm = Decimal("0.5") * (c - b)

        if abs(xm) <= tol1 or abs(fb) <= tol:
            return YieldResult(yield_=b, iterations=it, method="brent", residual=fb)

        if abs(e) >= tol1 and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:
                p = Decimal("2") * xm * s
                q = Decimal("1") - s
            else:
                q = fa / fc
                r = fb / fc
                p = s * (Decimal("2") * xm * q * (q - r) - (b - a) * (r - Decimal("1")))
                q = (q - Decimal("1")) * (r - Decimal("1")) * (s - Decimal("1"))
            if p > Decimal("0"):
                q = -q
            p = abs(p)
            min1 = Decimal("3") * xm * q - abs(tol1 * q)
            min2 = abs(e * q)
            if Decimal("2") * p < min(min1, min2):
                e = d
                d = p / q
            else:
                d = xm
                e = d
        else:
            d = xm
            e = d

        a = b
        fa = fb
        if abs(d) > tol1:
            b += d
        else:
            b += tol1 if xm >= Decimal("0") else -tol1
        fb, _ = _eval_price_and_deriv(prep, b)

    raise SolverError(f"Brent solver did not converge within {max_iter} iterations")


def yield_from_price(
    termsheet: TermSheet,
    settlement_date: date,
    clean_price: Decimal,
    *,
    compounding: str = "periodic",
    tol: Decimal = DEFAULT_TOL,
    method: Literal["auto", "newton", "brent"] = "auto",
) -> YieldResult:
    """Solve for annualized yield from a bond's clean price.

    Uses Newton-Raphson with analytic derivative as the fast path, automatically
    falling back to Brent's method on a verified bracket if Newton stalls or
    steps outside the bracket.
    """
    clean_dec = Decimal(clean_price)
    with working_context():
        prep = _prepare_bond(termsheet, settlement_date, clean_dec, compounding)
        guess = termsheet.coupon_rate if termsheet.frequency > 0 else Decimal("0.05")
        lo, hi, f_lo, f_hi = _bracket_root(prep, guess)

        if f_lo == Decimal("0"):
            return YieldResult(yield_=lo, iterations=0, method="newton", residual=f_lo)
        if f_hi == Decimal("0"):
            return YieldResult(yield_=hi, iterations=0, method="newton", residual=f_hi)

        if method == "brent":
            return _brent_solve(prep, lo, hi, f_lo, f_hi, tol)

        y = min(max(guess, lo + Decimal("1e-9")), hi - Decimal("1e-9"))
        if y <= lo or y >= hi:
            y = (lo + hi) / Decimal("2")

        for it in range(1, 51):
            fy, dfy = _eval_price_and_deriv(prep, y)
            if abs(fy) <= tol:
                return YieldResult(yield_=y, iterations=it, method="newton", residual=fy)

            if fy > Decimal("0"):
                lo, f_lo = y, fy
            else:
                hi, f_hi = y, fy

            if dfy == Decimal("0"):
                break

            y_next = y - fy / dfy
            if y_next <= lo or y_next >= hi:
                break

            if abs(y_next - y) <= tol:
                fy_next, _ = _eval_price_and_deriv(prep, y_next)
                if abs(fy_next) <= tol:
                    return YieldResult(
                        yield_=y_next, iterations=it, method="newton", residual=fy_next
                    )
            y = y_next

        if method == "newton":
            raise SolverError("Newton-Raphson failed to converge within bracket")

        return _brent_solve(prep, lo, hi, f_lo, f_hi, tol)
