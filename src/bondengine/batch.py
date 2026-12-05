"""Vectorized NumPy batch pricing, yield solving, and risk engine.

Precomputes cash-flow amounts and time exponents from the ``Decimal`` reference
schedule/cashflow modules into padded ``(N, Kmax)`` NumPy arrays with a boolean
mask, then evaluates all bonds in a single vectorized pass.

Memory Cost & Chunking:
    Each ``PreparedBatch`` stores three ``float64`` ``(N, Kmax)`` arrays
    (``cashflow_amounts``, ``exponents``, ``times_years``, 8 bytes each) and one
    ``bool`` ``(N, Kmax)`` array (``mask``, 1 byte), totaling ``25 * N * Kmax``
    bytes plus ``~41 * N`` bytes of 1D metadata. Vectorized pricing, yield
    solving, and risk evaluation allocate temporary ``(N, Kmax)`` ``float64``
    arrays (``df``, ``pv``, ``terms``), adding ``~16–24 * N * Kmax`` bytes of
    working memory.

    For ``N = 50,000`` and ``Kmax = 360`` (e.g. a 30Y monthly bond), the padded
    arrays alone occupy ``450,000,000`` bytes (~429 MiB), and peak working
    memory reaches ~700–850 MiB. To keep memory bounded for large portfolios—
    especially when a few long-dated monthly bonds inflate ``Kmax``—the
    high-level batch functions (``price_batch``, ``yield_batch``, ``risk_batch``,
    ``check_parity``) default to ``chunk_size = 10_000``, bounding peak
    allocation to ``~1/5`` of the unchunked footprint.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any

import numpy as np
from numpy.typing import NDArray

from bondengine.cashflows import generate_cashflows
from bondengine.daycount import get_daycount
from bondengine.errors import InvalidTermSheet, SolverError
from bondengine.models import TermSheet
from bondengine.pricer import (
    VALID_COMPOUNDING,
    _accrued_and_ex_coupon,
    _find_current_period,
    _period_fraction_remaining,
    price_from_yield,
)
from bondengine.rounding import working_context
from bondengine.schedule import generate_schedule
from bondengine.yield_solver import yield_from_price

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]

DEFAULT_CHUNK_SIZE = 10_000


@dataclass(frozen=True)
class PreparedBatch:
    """Precomputed padded ``(N, Kmax)`` cash-flow representation for a bond batch."""

    compounding: str
    cashflow_amounts: FloatArray
    exponents: FloatArray
    times_years: FloatArray
    mask: BoolArray
    accrued: FloatArray
    freqs: FloatArray
    is_last_simple: BoolArray
    n_flows: IntArray
    face_values: FloatArray
    initial_guesses: FloatArray

    @property
    def size(self) -> int:
        """Number of bonds in the batch."""
        return int(self.cashflow_amounts.shape[0])

    @property
    def max_flows(self) -> int:
        """Maximum number of future cash flows ``Kmax`` across the batch."""
        return int(self.cashflow_amounts.shape[1]) if self.cashflow_amounts.ndim == 2 else 0

    @property
    def memory_bytes(self) -> int:
        """Total NumPy buffer bytes held by this ``PreparedBatch``."""
        return (
            self.cashflow_amounts.nbytes
            + self.exponents.nbytes
            + self.times_years.nbytes
            + self.mask.nbytes
            + self.accrued.nbytes
            + self.freqs.nbytes
            + self.is_last_simple.nbytes
            + self.n_flows.nbytes
            + self.face_values.nbytes
            + self.initial_guesses.nbytes
        )


@dataclass(frozen=True)
class BatchPriceResult:
    """Vectorized pricing outputs for a batch of ``N`` bonds."""

    clean: FloatArray
    dirty: FloatArray
    accrued: FloatArray


@dataclass(frozen=True)
class BatchYieldResult:
    """Vectorized yield-to-maturity solver outputs for a batch of ``N`` bonds."""

    yields: FloatArray
    iterations: IntArray
    converged: BoolArray
    residuals: FloatArray


@dataclass(frozen=True)
class BatchRiskResult:
    """Vectorized analytic interest-rate risk metrics for a batch of ``N`` bonds."""

    macaulay_duration: FloatArray
    modified_duration: FloatArray
    convexity: FloatArray
    dv01: FloatArray
    dirty_price: FloatArray


@dataclass(frozen=True)
class ParityReport:
    """Comparison summary between the fast NumPy path and ``Decimal`` reference."""

    count: int
    max_clean_diff: float
    max_dirty_diff: float
    max_accrued_diff: float
    mean_clean_diff: float
    worst_index: int | None
    tolerance: float
    passed: bool


def _validate_compounding(compounding: str) -> str:
    comp = compounding.strip().lower()
    if comp not in VALID_COMPOUNDING:
        raise InvalidTermSheet(
            f"Unknown compounding {compounding!r}. Available: {sorted(VALID_COMPOUNDING)}"
        )
    return comp


def prepare_batch(
    termsheets: Sequence[TermSheet],
    settlement_dates: Sequence[date],
    *,
    compounding: str = "periodic",
) -> PreparedBatch:
    """Precompute padded ``(N, Kmax)`` cash-flow arrays from reference schedules.

    Args:
        termsheets: Sequence of ``N`` validated bond term sheets.
        settlement_dates: Sequence of ``N`` settlement dates matching ``termsheets``.
        compounding: One of ``'periodic'``, ``'annual'``, or ``'continuous'``.

    Returns:
        A ``PreparedBatch`` holding padded ``float64`` arrays and boolean masks.
    """
    comp = _validate_compounding(compounding)
    n = len(termsheets)
    if len(settlement_dates) != n:
        raise InvalidTermSheet(
            f"termsheets length ({n}) does not match settlement_dates length "
            f"({len(settlement_dates)})"
        )

    if n == 0:
        empty_2d = np.empty((0, 0), dtype=np.float64)
        empty_mask = np.empty((0, 0), dtype=np.bool_)
        empty_f = np.empty(0, dtype=np.float64)
        empty_b = np.empty(0, dtype=np.bool_)
        empty_i = np.empty(0, dtype=np.int64)
        return PreparedBatch(
            compounding=comp,
            cashflow_amounts=empty_2d,
            exponents=empty_2d,
            times_years=empty_2d,
            mask=empty_mask,
            accrued=empty_f,
            freqs=empty_f,
            is_last_simple=empty_b,
            n_flows=empty_i,
            face_values=empty_f,
            initial_guesses=empty_f,
        )

    per_bond_amounts: list[list[float]] = []
    per_bond_exponents: list[list[float]] = []
    per_bond_times: list[list[float]] = []
    accrued_list = np.empty(n, dtype=np.float64)
    freqs_list = np.empty(n, dtype=np.float64)
    last_simple_list = np.zeros(n, dtype=np.bool_)
    n_flows_list = np.empty(n, dtype=np.int64)
    face_list = np.empty(n, dtype=np.float64)
    guess_list = np.empty(n, dtype=np.float64)
    k_max = 0

    with working_context():
        for i, (ts, settle) in enumerate(zip(termsheets, settlement_dates, strict=True)):
            if settle < ts.issue_date:
                raise InvalidTermSheet(
                    f"settlement_date ({settle}) cannot be before issue_date ({ts.issue_date})"
                )
            if settle >= ts.maturity_date:
                raise InvalidTermSheet(
                    f"settlement_date ({settle}) must be strictly before maturity_date "
                    f"({ts.maturity_date})"
                )

            schedule = generate_schedule(ts)
            flows = generate_cashflows(ts)
            daycount = get_daycount(ts.day_count)

            cur_idx, cur_period = _find_current_period(schedule, settle)
            cur_flow = flows[cur_idx]
            accrued_dec, is_ex = _accrued_and_ex_coupon(ts, settle, cur_period, cur_flow, daycount)

            future_flows = flows[cur_idx:]
            nf = len(future_flows)
            if nf > k_max:
                k_max = nf

            is_zero = ts.frequency == 0
            freq_int = ts.frequency if ts.frequency > 0 else 2
            freq_dec = Decimal(freq_int)
            w_dec = (
                _period_fraction_remaining(settle, cur_period, daycount, ts)
                if not is_zero
                else Decimal("0")
            )
            is_simple = comp == "periodic" and (not is_zero) and nf == 1

            accrued_list[i] = float(accrued_dec)
            freqs_list[i] = float(freq_int) if comp == "periodic" else 1.0
            last_simple_list[i] = is_simple
            n_flows_list[i] = nf
            face_list[i] = float(ts.face_value)
            guess_list[i] = float(ts.coupon_rate) if ts.frequency > 0 else 0.05

            amts: list[float] = []
            exps: list[float] = []
            times: list[float] = []

            for k_idx, cf in enumerate(future_flows):
                coupon = Decimal("0") if (k_idx == 0 and is_ex) else cf.coupon_amount
                amts.append(float(coupon + cf.principal_amount))

                if comp == "periodic":
                    if is_zero:
                        t_yr = daycount.year_fraction(
                            settle,
                            cf.accrual_end,
                            ref_start=ts.issue_date,
                            ref_end=ts.maturity_date,
                            frequency=2,
                            end_of_month=ts.end_of_month,
                            termination_date=ts.maturity_date,
                        )
                        exp_dec = t_yr * freq_dec
                        exps.append(float(exp_dec))
                        times.append(float(t_yr))
                    elif is_simple:
                        exps.append(float(w_dec))
                        times.append(float(w_dec / freq_dec))
                    else:
                        exp_dec = Decimal(k_idx) + w_dec
                        exps.append(float(exp_dec))
                        times.append(float(exp_dec / freq_dec))
                else:
                    t_yr = daycount.year_fraction(
                        settle,
                        cf.accrual_end,
                        ref_start=cur_period.ref_start,
                        ref_end=cur_period.ref_end,
                        frequency=max(ts.frequency, 1),
                        end_of_month=ts.end_of_month,
                        termination_date=ts.maturity_date,
                    )
                    t_f = float(t_yr)
                    exps.append(t_f)
                    times.append(t_f)

            per_bond_amounts.append(amts)
            per_bond_exponents.append(exps)
            per_bond_times.append(times)

    cashflow_amounts = np.zeros((n, k_max), dtype=np.float64)
    exponents = np.zeros((n, k_max), dtype=np.float64)
    times_years = np.zeros((n, k_max), dtype=np.float64)
    mask = np.zeros((n, k_max), dtype=np.bool_)

    for i in range(n):
        nf = int(n_flows_list[i])
        cashflow_amounts[i, :nf] = per_bond_amounts[i]
        exponents[i, :nf] = per_bond_exponents[i]
        times_years[i, :nf] = per_bond_times[i]
        mask[i, :nf] = True

    return PreparedBatch(
        compounding=comp,
        cashflow_amounts=cashflow_amounts,
        exponents=exponents,
        times_years=times_years,
        mask=mask,
        accrued=accrued_list,
        freqs=freqs_list,
        is_last_simple=last_simple_list,
        n_flows=n_flows_list,
        face_values=face_list,
        initial_guesses=guess_list,
    )


def _coerce_yields(yields: Sequence[float] | FloatArray | float, n: int) -> FloatArray:
    arr = np.asarray(yields, dtype=np.float64)
    if arr.ndim == 0:
        out = np.full(n, float(arr), dtype=np.float64)
    elif arr.shape == (n,):
        out = arr
    else:
        raise ValueError(f"Expected yields of shape ({n},), got {arr.shape}")
    if not np.all(np.isfinite(out)):
        raise InvalidTermSheet("All yields must be finite")
    if np.any(np.abs(out) > 100.0):
        raise InvalidTermSheet("Yield magnitude exceeds maximum supported bound (100.0)")
    return out


def _discount_factors(
    batch: PreparedBatch,
    y: FloatArray,
) -> FloatArray:
    """Compute ``(N, Kmax)`` discount factors for ``batch`` at yields ``y``."""
    comp = batch.compounding
    if comp == "periodic":
        base = 1.0 + y / batch.freqs
        if np.any(base[~batch.is_last_simple] <= 0.0):
            raise InvalidTermSheet("Yield is invalid for periodic compounding (1 + y/f <= 0)")
        df = np.empty_like(batch.exponents)
        std_mask = ~batch.is_last_simple
        if np.any(std_mask):
            df[std_mask] = base[std_mask, None] ** (-batch.exponents[std_mask])
        if np.any(batch.is_last_simple):
            idx = batch.is_last_simple
            denom = 1.0 + (y[idx] / batch.freqs[idx]) * batch.exponents[idx, 0]
            if np.any(denom <= 0.0):
                raise InvalidTermSheet("Yield causes non-positive simple discount denominator")
            df[idx] = 0.0
            df[idx, 0] = 1.0 / denom
        return df

    if comp == "annual":
        base = 1.0 + y
        if np.any(base <= 0.0):
            raise InvalidTermSheet("Yield is invalid for annual compounding (1 + y <= 0)")
        return base[:, None] ** (-batch.exponents)

    return np.exp(-y[:, None] * batch.exponents)


def price_batch_precomputed(
    batch: PreparedBatch,
    yields: Sequence[float] | FloatArray | float,
) -> BatchPriceResult:
    """Price all bonds in a ``PreparedBatch`` in one vectorized pass."""
    n = batch.size
    y = _coerce_yields(yields, n)
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return BatchPriceResult(clean=empty, dirty=empty, accrued=empty)

    df = _discount_factors(batch, y)
    dirty = np.sum(batch.cashflow_amounts * df, axis=1)
    clean = dirty - batch.accrued
    return BatchPriceResult(clean=clean, dirty=dirty, accrued=batch.accrued.copy())


def price_batch(
    termsheets: Sequence[TermSheet],
    settlement_dates: Sequence[date],
    yields: Sequence[float] | FloatArray | float,
    *,
    compounding: str = "periodic",
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
) -> BatchPriceResult:
    """End-to-end batch pricing from term sheets and settlement dates.

    Processes in chunks of ``chunk_size`` (default ``10,000``) so padded
    ``(chunk, Kmax)`` allocations remain bounded. Pass ``chunk_size=None`` to
    process the entire batch in a single allocation.
    """
    n = len(termsheets)
    if chunk_size is None or chunk_size <= 0 or n <= chunk_size:
        batch = prepare_batch(termsheets, settlement_dates, compounding=compounding)
        return price_batch_precomputed(batch, yields)

    y_all = _coerce_yields(yields, n)
    clean_parts: list[FloatArray] = []
    dirty_parts: list[FloatArray] = []
    accrued_parts: list[FloatArray] = []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk_batch = prepare_batch(
            termsheets[start:end],
            settlement_dates[start:end],
            compounding=compounding,
        )
        chunk_res = price_batch_precomputed(chunk_batch, y_all[start:end])
        clean_parts.append(chunk_res.clean)
        dirty_parts.append(chunk_res.dirty)
        accrued_parts.append(chunk_res.accrued)

    return BatchPriceResult(
        clean=np.concatenate(clean_parts),
        dirty=np.concatenate(dirty_parts),
        accrued=np.concatenate(accrued_parts),
    )


def _eval_pv_and_dp_subset(
    amounts: FloatArray,
    exponents: FloatArray,
    freqs: FloatArray,
    is_last_simple: BoolArray,
    compounding: str,
    y: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Evaluate dirty price and ``dP/dy`` for an active subset of bonds."""
    if compounding == "periodic":
        m = y.shape[0]
        pv = np.empty(m, dtype=np.float64)
        dp = np.empty(m, dtype=np.float64)
        std = ~is_last_simple
        if np.any(std):
            y_s = y[std]
            f_s = freqs[std]
            base = 1.0 + y_s / f_s
            denom = f_s + y_s
            exp_s = exponents[std]
            df = base[:, None] ** (-exp_s)
            terms = amounts[std] * df
            pv[std] = np.sum(terms, axis=1)
            dp[std] = -np.sum(terms * (exp_s / denom[:, None]), axis=1)
        if np.any(is_last_simple):
            ls = is_last_simple
            w0 = exponents[ls, 0]
            f_l = freqs[ls]
            denom_l = 1.0 + (y[ls] / f_l) * w0
            df0 = 1.0 / denom_l
            amt0 = amounts[ls, 0]
            pv[ls] = amt0 * df0
            dp[ls] = -amt0 * (w0 / f_l) * df0 * df0
        return pv, dp

    if compounding == "annual":
        base = 1.0 + y
        df = base[:, None] ** (-exponents)
        terms = amounts * df
        pv = np.sum(terms, axis=1)
        dp = -np.sum(terms * (exponents / base[:, None]), axis=1)
        return pv, dp

    df = np.exp(-y[:, None] * exponents)
    terms = amounts * df
    pv = np.sum(terms, axis=1)
    dp = -np.sum(terms * exponents, axis=1)
    return pv, dp


def yield_batch_precomputed(
    batch: PreparedBatch,
    clean_prices: Sequence[float] | FloatArray,
    *,
    tol: float = 1e-12,
    max_iter: int = 60,
) -> BatchYieldResult:
    """Solve yields for a ``PreparedBatch`` using vectorized Newton with masked convergence."""
    n = batch.size
    prices = np.asarray(clean_prices, dtype=np.float64)
    if n == 0:
        if prices.size != 0:
            raise ValueError(f"Expected clean_prices of shape (0,), got {prices.shape}")
        return BatchYieldResult(
            yields=np.empty(0, dtype=np.float64),
            iterations=np.empty(0, dtype=np.int64),
            converged=np.empty(0, dtype=np.bool_),
            residuals=np.empty(0, dtype=np.float64),
        )
    if prices.shape != (n,):
        raise ValueError(f"Expected clean_prices of shape ({n},), got {prices.shape}")
    if not np.all(np.isfinite(prices)) or np.any(prices <= 0.0):
        raise SolverError("All clean_prices must be finite and strictly positive")

    target_dirty = prices + batch.accrued
    if np.any(target_dirty <= 0.0):
        raise SolverError("Target dirty price is non-positive and unreachable")

    y = batch.initial_guesses.copy()
    if batch.compounding == "periodic":
        min_domain = np.where(
            batch.is_last_simple,
            -(batch.freqs / np.maximum(batch.exponents[:, 0], 1e-12)) * 0.999,
            -batch.freqs * 0.999,
        )
    elif batch.compounding == "annual":
        min_domain = np.full(n, -0.999, dtype=np.float64)
    else:
        min_domain = np.full(n, -10.0, dtype=np.float64)

    y = np.maximum(y, min_domain * 0.5)
    active = np.ones(n, dtype=np.bool_)
    iterations = np.zeros(n, dtype=np.int64)
    residuals = np.zeros(n, dtype=np.float64)

    for it in range(1, max_iter + 1):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break

        y_sub = y[idx]
        pv_sub, dp_sub = _eval_pv_and_dp_subset(
            batch.cashflow_amounts[idx],
            batch.exponents[idx],
            batch.freqs[idx],
            batch.is_last_simple[idx],
            batch.compounding,
            y_sub,
        )
        fy = pv_sub - target_dirty[idx]
        conv = np.abs(fy) <= tol
        if np.any(conv):
            conv_idx = idx[conv]
            iterations[conv_idx] = it
            residuals[conv_idx] = fy[conv]
            active[conv_idx] = False

        rem_mask = ~conv
        if not np.any(rem_mask):
            break

        rem_idx = idx[rem_mask]
        fy_rem = fy[rem_mask]
        dp_rem = dp_sub[rem_mask]
        y_rem = y_sub[rem_mask]

        safe_dp = np.where(np.abs(dp_rem) > 1e-18, dp_rem, -1e-18)
        y_next = y_rem - fy_rem / safe_dp

        # Safeguard against stepping outside valid compounding domain or wild jumps.
        lo_bound = min_domain[rem_idx]
        too_low = y_next <= lo_bound
        if np.any(too_low):
            y_next[too_low] = 0.5 * (y_rem[too_low] + lo_bound[too_low])
        too_high = y_next > 100.0
        if np.any(too_high):
            y_next[too_high] = np.minimum(y_rem[too_high] + 1.0, 100.0)

        y[rem_idx] = y_next

    if np.any(active):
        rem_idx = np.flatnonzero(active)
        pv_rem, _ = _eval_pv_and_dp_subset(
            batch.cashflow_amounts[rem_idx],
            batch.exponents[rem_idx],
            batch.freqs[rem_idx],
            batch.is_last_simple[rem_idx],
            batch.compounding,
            y[rem_idx],
        )
        fy_rem = pv_rem - target_dirty[rem_idx]
        final_conv = np.abs(fy_rem) <= tol
        if np.any(final_conv):
            fc_idx = rem_idx[final_conv]
            iterations[fc_idx] = max_iter
            residuals[fc_idx] = fy_rem[final_conv]
            active[fc_idx] = False
        unconv_idx = rem_idx[~final_conv]
        if unconv_idx.size > 0:
            y[unconv_idx] = np.nan
            residuals[unconv_idx] = fy_rem[~final_conv]
            iterations[unconv_idx] = max_iter

    return BatchYieldResult(
        yields=y,
        iterations=iterations,
        converged=~active,
        residuals=residuals,
    )


def _yield_batch_chunk(
    termsheets: Sequence[TermSheet],
    settlement_dates: Sequence[date],
    clean_prices: FloatArray,
    *,
    compounding: str,
    tol: float,
    max_iter: int,
    fallback_to_reference: bool,
) -> BatchYieldResult:
    batch = prepare_batch(termsheets, settlement_dates, compounding=compounding)
    res = yield_batch_precomputed(batch, clean_prices, tol=tol, max_iter=max_iter)
    if fallback_to_reference and not np.all(res.converged):
        yields_out = res.yields.copy()
        conv_out = res.converged.copy()
        resid_out = res.residuals.copy()
        iter_out = res.iterations.copy()
        tol_dec = Decimal(str(tol))
        for i in np.flatnonzero(~conv_out):
            try:
                ref = yield_from_price(
                    termsheets[i],
                    settlement_dates[i],
                    Decimal(str(clean_prices[i])),
                    compounding=compounding,
                    tol=tol_dec,
                )
                yields_out[i] = float(ref.yield_)
                conv_out[i] = True
                resid_out[i] = float(ref.residual)
                iter_out[i] = ref.iterations
            except SolverError:
                yields_out[i] = np.nan
                conv_out[i] = False
        return BatchYieldResult(
            yields=yields_out,
            iterations=iter_out,
            converged=conv_out,
            residuals=resid_out,
        )
    return res


def yield_batch(
    termsheets: Sequence[TermSheet],
    settlement_dates: Sequence[date],
    clean_prices: Sequence[float] | FloatArray,
    *,
    compounding: str = "periodic",
    tol: float = 1e-12,
    max_iter: int = 60,
    fallback_to_reference: bool = False,
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
) -> BatchYieldResult:
    """End-to-end vectorized yield-to-maturity solving from term sheets."""
    n = len(termsheets)
    prices_arr = np.asarray(clean_prices, dtype=np.float64)
    if chunk_size is None or chunk_size <= 0 or n <= chunk_size:
        return _yield_batch_chunk(
            termsheets,
            settlement_dates,
            prices_arr,
            compounding=compounding,
            tol=tol,
            max_iter=max_iter,
            fallback_to_reference=fallback_to_reference,
        )
    if prices_arr.shape != (n,):
        raise ValueError(f"Expected clean_prices of shape ({n},), got {prices_arr.shape}")

    y_parts: list[FloatArray] = []
    it_parts: list[IntArray] = []
    conv_parts: list[BoolArray] = []
    res_parts: list[FloatArray] = []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk_res = _yield_batch_chunk(
            termsheets[start:end],
            settlement_dates[start:end],
            prices_arr[start:end],
            compounding=compounding,
            tol=tol,
            max_iter=max_iter,
            fallback_to_reference=fallback_to_reference,
        )
        y_parts.append(chunk_res.yields)
        it_parts.append(chunk_res.iterations)
        conv_parts.append(chunk_res.converged)
        res_parts.append(chunk_res.residuals)

    return BatchYieldResult(
        yields=np.concatenate(y_parts),
        iterations=np.concatenate(it_parts),
        converged=np.concatenate(conv_parts),
        residuals=np.concatenate(res_parts),
    )


def risk_batch_precomputed(
    batch: PreparedBatch,
    yields: Sequence[float] | FloatArray | float,
) -> BatchRiskResult:
    """Compute vectorized Macaulay duration, modified duration, convexity, and DV01."""
    n = batch.size
    y = _coerce_yields(yields, n)
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return BatchRiskResult(
            macaulay_duration=empty,
            modified_duration=empty,
            convexity=empty,
            dv01=empty,
            dirty_price=empty,
        )

    df = _discount_factors(batch, y)
    pv = batch.cashflow_amounts * df
    dirty = np.sum(pv, axis=1)
    if np.any(dirty <= 0.0):
        raise InvalidTermSheet("Cannot compute duration for non-positive dirty price")

    t = batch.times_years
    single_flow = batch.n_flows == 1
    macaulay = np.where(
        single_flow,
        t[:, 0],
        np.sum(t * pv, axis=1) / dirty,
    )

    comp = batch.compounding
    if comp == "periodic":
        modified = np.empty(n, dtype=np.float64)
        convexity = np.empty(n, dtype=np.float64)
        std = ~batch.is_last_simple
        if np.any(std):
            base = 1.0 + y[std] / batch.freqs[std]
            inv_freq = 1.0 / batch.freqs[std]
            t_s = t[std]
            modified[std] = macaulay[std] / base
            conv_sum = np.sum(t_s * (t_s + inv_freq[:, None]) * pv[std], axis=1)
            convexity[std] = conv_sum / (dirty[std] * base * base)
        if np.any(batch.is_last_simple):
            ls = batch.is_last_simple
            t1 = t[ls, 0]
            denom = 1.0 + y[ls] * t1
            modified[ls] = macaulay[ls] / denom
            convexity[ls] = (2.0 * t1 * t1) / (denom * denom)
    elif comp == "annual":
        base = 1.0 + y
        modified = macaulay / base
        conv_sum = np.sum(t * (t + 1.0) * pv, axis=1)
        convexity = conv_sum / (dirty * base * base)
    else:
        modified = macaulay.copy()
        conv_sum = np.sum(t * t * pv, axis=1)
        convexity = conv_sum / dirty

    dv01 = modified * dirty * 0.0001
    return BatchRiskResult(
        macaulay_duration=macaulay,
        modified_duration=modified,
        convexity=convexity,
        dv01=dv01,
        dirty_price=dirty,
    )


def risk_batch(
    termsheets: Sequence[TermSheet],
    settlement_dates: Sequence[date],
    yields: Sequence[float] | FloatArray | float,
    *,
    compounding: str = "periodic",
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
) -> BatchRiskResult:
    """End-to-end vectorized risk computation from term sheets."""
    n = len(termsheets)
    if chunk_size is None or chunk_size <= 0 or n <= chunk_size:
        batch = prepare_batch(termsheets, settlement_dates, compounding=compounding)
        return risk_batch_precomputed(batch, yields)

    y_all = _coerce_yields(yields, n)
    mac_parts: list[FloatArray] = []
    mod_parts: list[FloatArray] = []
    conv_parts: list[FloatArray] = []
    dv01_parts: list[FloatArray] = []
    dirty_parts: list[FloatArray] = []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk_batch = prepare_batch(
            termsheets[start:end],
            settlement_dates[start:end],
            compounding=compounding,
        )
        chunk_res = risk_batch_precomputed(chunk_batch, y_all[start:end])
        mac_parts.append(chunk_res.macaulay_duration)
        mod_parts.append(chunk_res.modified_duration)
        conv_parts.append(chunk_res.convexity)
        dv01_parts.append(chunk_res.dv01)
        dirty_parts.append(chunk_res.dirty_price)

    return BatchRiskResult(
        macaulay_duration=np.concatenate(mac_parts),
        modified_duration=np.concatenate(mod_parts),
        convexity=np.concatenate(conv_parts),
        dv01=np.concatenate(dv01_parts),
        dirty_price=np.concatenate(dirty_parts),
    )


def check_parity(
    termsheets: Sequence[TermSheet],
    settlement_dates: Sequence[date],
    yields: Sequence[float | Decimal],
    *,
    compounding: str = "periodic",
    tol: float = 1e-9,
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
) -> ParityReport:
    """Compare fast-path batch pricing against the ``Decimal`` reference pricer."""
    n = len(termsheets)
    if n == 0:
        return ParityReport(
            count=0,
            max_clean_diff=0.0,
            max_dirty_diff=0.0,
            max_accrued_diff=0.0,
            mean_clean_diff=0.0,
            worst_index=None,
            tolerance=tol,
            passed=True,
        )

    y_floats = [float(y) for y in yields]
    fast = price_batch(
        termsheets,
        settlement_dates,
        y_floats,
        compounding=compounding,
        chunk_size=chunk_size,
    )

    ref_clean = np.empty(n, dtype=np.float64)
    ref_dirty = np.empty(n, dtype=np.float64)
    ref_accrued = np.empty(n, dtype=np.float64)

    for i, (ts, settle, y_val) in enumerate(zip(termsheets, settlement_dates, yields, strict=True)):
        y_dec = y_val if isinstance(y_val, Decimal) else Decimal(str(y_val))
        res = price_from_yield(ts, settle, y_dec, compounding=compounding)
        ref_clean[i] = float(res.clean)
        ref_dirty[i] = float(res.dirty)
        ref_accrued[i] = float(res.accrued)

    clean_diffs = np.abs(fast.clean - ref_clean)
    dirty_diffs = np.abs(fast.dirty - ref_dirty)
    accrued_diffs = np.abs(fast.accrued - ref_accrued)

    max_clean = float(np.max(clean_diffs))
    worst_idx = int(np.argmax(clean_diffs))

    return ParityReport(
        count=n,
        max_clean_diff=max_clean,
        max_dirty_diff=float(np.max(dirty_diffs)),
        max_accrued_diff=float(np.max(accrued_diffs)),
        mean_clean_diff=float(np.mean(clean_diffs)),
        worst_index=worst_idx,
        tolerance=tol,
        passed=max_clean < tol,
    )


def summarize_parity_dict(report: ParityReport) -> dict[str, Any]:
    """Serialize a ``ParityReport`` into JSON-friendly primitives."""
    return {
        "count": report.count,
        "max_clean_diff": report.max_clean_diff,
        "max_dirty_diff": report.max_dirty_diff,
        "max_accrued_diff": report.max_accrued_diff,
        "mean_clean_diff": report.mean_clean_diff,
        "worst_index": report.worst_index,
        "tolerance": report.tolerance,
        "passed": report.passed,
    }
