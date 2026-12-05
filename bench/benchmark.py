"""Performance benchmark suite for ``bondengine`` reference and batch paths."""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import time
import tracemalloc
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np

from bondengine.batch import (
    DEFAULT_CHUNK_SIZE,
    prepare_batch,
    price_batch_precomputed,
    risk_batch_precomputed,
    yield_batch_precomputed,
)
from bondengine.models import TermSheet
from bondengine.pricer import price_from_yield
from bondengine.rounding import working_context
from bondengine.yield_solver import yield_from_price

DAY_COUNTS = ("30/360 US", "ACT/365F", "ACT/360", "ACT/ACT ICMA")
FREQUENCIES = (0, 1, 2, 4, 12)


def _cpu_model() -> str:
    proc = platform.processor().strip()
    if proc:
        return proc
    if platform.system() == "Windows":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            return str(val).strip()
        except OSError:
            pass
    return platform.machine() or "unknown"


def generate_random_portfolio(
    n: int,
    seed: int = 42,
) -> tuple[list[TermSheet], list[date], np.ndarray]:
    """Generate ``n`` deterministic seeded random bonds, settlement dates, and yields."""
    rng = np.random.default_rng(seed)
    termsheets: list[TermSheet] = []
    settlements: list[date] = []
    yields = np.empty(n, dtype=np.float64)

    base_issue = date(2020, 1, 15)
    freqs = rng.choice(FREQUENCIES, size=n)
    dcs = rng.choice(DAY_COUNTS, size=n)
    tenors = rng.integers(1, 31, size=n)
    issue_offsets = rng.integers(0, 730, size=n)
    coupons = np.round(rng.uniform(0.01, 0.12, size=n), 4)
    y_vals = np.round(rng.uniform(0.005, 0.14, size=n), 5)
    faces = rng.choice((100.0, 1000.0), size=n)

    for i in range(n):
        freq = int(freqs[i])
        dc = str(dcs[i])
        issue = base_issue + timedelta(days=int(issue_offsets[i]))
        maturity = date(
            issue.year + int(tenors[i]),
            issue.month,
            min(issue.day, 28),
        )
        total_days = (maturity - issue).days
        settle_offset = int(rng.integers(0, max(total_days - 30, 1)))
        settle = issue + timedelta(days=settle_offset)
        coupon_str = "0" if freq == 0 else f"{coupons[i]:.4f}"

        ts = TermSheet(
            isin=f"RAND{i:06d}",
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
        yields[i] = float(y_vals[i])

    return termsheets, settlements, yields


def _latency_percentiles_ms(samples_ns: list[int]) -> dict[str, float]:
    arr = np.asarray(samples_ns, dtype=np.float64) / 1e6
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_ms": float(np.mean(arr)),
    }


def _decimal_price_from_precomputed(
    amounts: list[Decimal],
    exponents: list[Decimal],
    accrued: Decimal,
    freq: Decimal,
    is_last_simple: bool,
    y: Decimal,
) -> Decimal:
    with working_context():
        if is_last_simple:
            dirty = amounts[0] / (Decimal("1") + (y / freq) * exponents[0])
        else:
            base = Decimal("1") + y / freq
            dirty = Decimal("0")
            for amt, exp in zip(amounts, exponents, strict=True):
                dirty += amt * (base ** (-exp))
        return dirty - accrued


def run_benchmark(n: int = 50_000, seed: int = 42, reps: int = 1200) -> dict[str, Any]:
    """Run latency, throughput, and end-to-end profiling benchmarks."""
    if reps < 1000:
        raise ValueError("reps must be at least 1000")

    env = {
        "cpu_model": _cpu_model(),
        "cores": os.cpu_count(),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "seed": seed,
        "N": n,
        "single_bond_reps": reps,
    }

    termsheets, settlements, yields = generate_random_portfolio(n, seed=seed)

    # Sample across the portfolio so single-bond latencies reflect the full distribution.
    sample_count = min(n, reps)
    sample_ts = termsheets[:sample_count]
    sample_settle = settlements[:sample_count]
    sample_y = [Decimal(f"{yields[i]:.5f}") for i in range(sample_count)]

    # 1) Single-bond full reference path (TermSheet -> PriceResult, includes schedule & cashflows)
    for i in range(50):
        idx = i % sample_count
        price_from_yield(sample_ts[idx], sample_settle[idx], sample_y[idx])

    full_price_lat_ns: list[int] = []
    for i in range(reps):
        idx = i % sample_count
        t0 = time.perf_counter_ns()
        price_from_yield(sample_ts[idx], sample_settle[idx], sample_y[idx])
        full_price_lat_ns.append(time.perf_counter_ns() - t0)
    single_full_stats = _latency_percentiles_ms(full_price_lat_ns)

    # 2) Single-bond precomputed Decimal reference (discounting already-generated cashflows)
    pre_ref_batch = prepare_batch(sample_ts[:100], sample_settle[:100], compounding="periodic")
    pre_samples: list[tuple[list[Decimal], list[Decimal], Decimal, Decimal, bool]] = []
    for i in range(min(100, sample_count)):
        nf = int(pre_ref_batch.n_flows[i])
        amts = [Decimal(str(x)) for x in pre_ref_batch.cashflow_amounts[i, :nf]]
        exps = [Decimal(str(x)) for x in pre_ref_batch.exponents[i, :nf]]
        acc = Decimal(str(pre_ref_batch.accrued[i]))
        freq = Decimal(str(int(pre_ref_batch.freqs[i])))
        is_ls = bool(pre_ref_batch.is_last_simple[i])
        pre_samples.append((amts, exps, acc, freq, is_ls))

    for i in range(50):
        j = i % len(pre_samples)
        amts, exps, acc, freq, is_ls = pre_samples[j]
        _decimal_price_from_precomputed(amts, exps, acc, freq, is_ls, sample_y[j])

    pre_price_lat_ns: list[int] = []
    for i in range(reps):
        j = i % len(pre_samples)
        amts, exps, acc, freq, is_ls = pre_samples[j]
        t0 = time.perf_counter_ns()
        _decimal_price_from_precomputed(amts, exps, acc, freq, is_ls, sample_y[j])
        pre_price_lat_ns.append(time.perf_counter_ns() - t0)
    single_pre_stats = _latency_percentiles_ms(pre_price_lat_ns)

    # 3) Single-bond reference yield-solve (TermSheet -> YieldResult)
    sample_cleans = [
        price_from_yield(sample_ts[i], sample_settle[i], sample_y[i]).clean
        for i in range(min(200, sample_count))
    ]
    for i in range(50):
        j = i % len(sample_cleans)
        yield_from_price(sample_ts[j], sample_settle[j], sample_cleans[j])

    yield_lat_ns: list[int] = []
    for i in range(reps):
        j = i % len(sample_cleans)
        t0 = time.perf_counter_ns()
        yield_from_price(sample_ts[j], sample_settle[j], sample_cleans[j])
        yield_lat_ns.append(time.perf_counter_ns() - t0)
    single_yield_stats = _latency_percentiles_ms(yield_lat_ns)

    # 4) Profile end-to-end batch path: schedule/cash-flow generation vs NumPy pricing
    t0 = time.perf_counter()
    prepared = prepare_batch(termsheets, settlements)
    prep_sec = time.perf_counter() - t0

    t0 = time.perf_counter()
    e2e_price_res = price_batch_precomputed(prepared, yields)
    e2e_numpy_sec = time.perf_counter() - t0
    e2e_total_sec = prep_sec + e2e_numpy_sec
    e2e_bps = n / e2e_total_sec

    # Warm-up precomputed kernels
    price_batch_precomputed(prepared, yields)
    yield_batch_precomputed(prepared, e2e_price_res.clean)
    risk_batch_precomputed(prepared, yields)

    batch_runs = 10
    t0 = time.perf_counter()
    for _ in range(batch_runs):
        price_batch_precomputed(prepared, yields)
    pre_price_sec = (time.perf_counter() - t0) / batch_runs
    pre_price_bps = n / pre_price_sec

    t0 = time.perf_counter()
    y_res = yield_batch_precomputed(prepared, e2e_price_res.clean)
    batch_yield_sec = time.perf_counter() - t0
    batch_yield_bps = n / batch_yield_sec

    t0 = time.perf_counter()
    for _ in range(batch_runs):
        risk_batch_precomputed(prepared, yields)
    batch_risk_sec = (time.perf_counter() - t0) / batch_runs
    batch_risk_bps = n / batch_risk_sec

    # 5) Memory use before (unchunked N=50k) vs after (chunked at DEFAULT_CHUNK_SIZE)
    gc.collect()
    tracemalloc.start()
    price_batch_precomputed(prepared, yields)
    _, peak_pricing_unchunked = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_unchunked_bytes = prepared.memory_bytes + peak_pricing_unchunked

    chunk_sz = min(DEFAULT_CHUNK_SIZE, n)
    chunk_prepared = prepare_batch(termsheets[:chunk_sz], settlements[:chunk_sz])
    gc.collect()
    tracemalloc.start()
    price_batch_precomputed(chunk_prepared, yields[:chunk_sz])
    _, peak_pricing_chunked = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_chunked_bytes = chunk_prepared.memory_bytes + peak_pricing_chunked

    # 6) Like-for-like speedups (batch per-bond mean vs single-bond reference mean)
    speedups = {
        "batch_precomputed_vs_single_precomputed_x": (
            (single_pre_stats["mean_ms"] / 1e3) / (pre_price_sec / n)
        ),
        "batch_e2e_vs_single_full_reference_x": (
            (single_full_stats["mean_ms"] / 1e3) / (e2e_total_sec / n)
        ),
        "batch_yield_precomputed_vs_single_yield_x": (
            (single_yield_stats["mean_ms"] / 1e3) / (batch_yield_sec / n)
        ),
    }

    return {
        "environment": env,
        "single_bond_reference_precomputed": single_pre_stats,
        "single_bond_reference_full": single_full_stats,
        "single_bond_reference_yield_solve": single_yield_stats,
        "end_to_end_profile": {
            "total_seconds": e2e_total_sec,
            "schedule_and_cashflows_seconds": prep_sec,
            "schedule_and_cashflows_pct": (prep_sec / e2e_total_sec) * 100.0,
            "numpy_pricing_seconds": e2e_numpy_sec,
            "numpy_pricing_pct": (e2e_numpy_sec / e2e_total_sec) * 100.0,
            "k_max": prepared.max_flows,
        },
        "batch_price_precomputed": {
            "seconds": pre_price_sec,
            "bonds_per_sec": pre_price_bps,
        },
        "batch_price_end_to_end": {
            "seconds": e2e_total_sec,
            "bonds_per_sec": e2e_bps,
        },
        "batch_yield_solve_precomputed": {
            "seconds": batch_yield_sec,
            "bonds_per_sec": batch_yield_bps,
            "per_bond_us": (batch_yield_sec / n) * 1e6,
            "converged_count": int(np.sum(y_res.converged)),
        },
        "batch_risk_precomputed": {
            "seconds": batch_risk_sec,
            "bonds_per_sec": batch_risk_bps,
        },
        "memory_profile": {
            "chunk_size": DEFAULT_CHUNK_SIZE,
            "peak_unchunked_mib": peak_unchunked_bytes / (1024.0 * 1024.0),
            "peak_chunked_mib": peak_chunked_bytes / (1024.0 * 1024.0),
            "prepared_batch_mib": prepared.memory_bytes / (1024.0 * 1024.0),
        },
        "speedups": speedups,
    }


def format_markdown_table(results: dict[str, Any]) -> str:
    """Format benchmark results as a GitHub-flavored Markdown table."""
    sp_pre = results["single_bond_reference_precomputed"]
    sp_full = results["single_bond_reference_full"]
    sy = results["single_bond_reference_yield_solve"]
    bp = results["batch_price_precomputed"]
    be = results["batch_price_end_to_end"]
    by = results["batch_yield_solve_precomputed"]
    br = results["batch_risk_precomputed"]
    n = results["environment"]["N"]

    lines = [
        "| Benchmark | Metric | Value |",
        "|---|---|---|",
        f"| Single-bond reference (precomputed CF, Decimal) | p50 / p95 / p99 (ms) | "
        f"{sp_pre['p50_ms']:.4f} / {sp_pre['p95_ms']:.4f} / {sp_pre['p99_ms']:.4f} |",
        f"| Single-bond reference (full TermSheet -> Price) | p50 / p95 / p99 (ms) | "
        f"{sp_full['p50_ms']:.4f} / {sp_full['p95_ms']:.4f} / {sp_full['p99_ms']:.4f} |",
        f"| Single-bond reference yield-solve (TermSheet -> Yield) | p50 / p95 / p99 (ms) | "
        f"{sy['p50_ms']:.4f} / {sy['p95_ms']:.4f} / {sy['p99_ms']:.4f} |",
        f"| Batch price (precomputed, N={n:,}) | Throughput (bonds/sec) | "
        f"{bp['bonds_per_sec']:,.0f} ({bp['seconds'] * 1e3:.2f} ms) |",
        f"| Batch price (end-to-end, N={n:,}) | Throughput (bonds/sec) | "
        f"{be['bonds_per_sec']:,.0f} ({be['seconds']:.3f} s) |",
        f"| Batch yield-solve (precomputed, N={n:,}) | Throughput (bonds/sec) | "
        f"{by['bonds_per_sec']:,.0f} ({by['per_bond_us']:.2f} us/bond) |",
        f"| Batch risk (precomputed, N={n:,}) | Throughput (bonds/sec) | "
        f"{br['bonds_per_sec']:,.0f} ({br['seconds'] * 1e3:.2f} ms) |",
    ]
    return "\n".join(lines)


def main() -> None:
    default_n = int(os.environ.get("BONDENGINE_BENCH_N", "50000"))
    default_seed = int(os.environ.get("BONDENGINE_BENCH_SEED", "42"))
    default_reps = int(os.environ.get("BONDENGINE_BENCH_REPS", "1200"))

    parser = argparse.ArgumentParser(description="Run bondengine performance benchmarks.")
    parser.add_argument("--n", type=int, default=default_n, help="Number of bonds in batch")
    parser.add_argument("--seed", type=int, default=default_seed, help="RNG seed")
    parser.add_argument(
        "--reps", type=int, default=default_reps, help="Single-bond repetitions (>=1000)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("bench/results.json"),
        help="Output JSON path",
    )
    args = parser.parse_args()

    results = run_benchmark(n=args.n, seed=args.seed, reps=args.reps)
    env = results["environment"]
    prof = results["end_to_end_profile"]
    spd = results["speedups"]

    print("=== Environment ===")
    print(f"CPU Model : {env['cpu_model']}")
    print(f"Cores     : {env['cores']}")
    print(f"OS        : {env['os']}")
    print(f"Python    : {env['python_version']}")
    print(f"NumPy     : {env['numpy_version']}")
    print(f"Seed / N  : {env['seed']} / {env['N']}")
    print()
    print("=== Benchmark Results ===")
    print(format_markdown_table(results))
    print()
    print(f"=== End-to-End Batch Profile (N={env['N']:,}, Kmax={prof['k_max']}) ===")
    print(
        f"Schedule & cashflows : {prof['schedule_and_cashflows_seconds']:.3f} s "
        f"({prof['schedule_and_cashflows_pct']:.2f}%)"
    )
    print(
        f"NumPy pricing        : {prof['numpy_pricing_seconds']:.4f} s "
        f"({prof['numpy_pricing_pct']:.2f}%)"
    )
    print(f"Total end-to-end     : {prof['total_seconds']:.3f} s")
    print()
    print("=== Like-for-Like Speedups (Batch vs Single-Bond Reference) ===")
    print(
        f"Precomputed price (batch vs Decimal CF) : "
        f"{spd['batch_precomputed_vs_single_precomputed_x']:,.1f}x"
    )
    print(
        f"End-to-end price (batch vs TermSheet)   : "
        f"{spd['batch_e2e_vs_single_full_reference_x']:,.1f}x"
    )
    print(
        f"Yield-solve (batch precomputed vs ref)  : "
        f"{spd['batch_yield_precomputed_vs_single_yield_x']:,.1f}x"
    )
    mem = results["memory_profile"]
    print()
    print(f"=== Peak Memory (N={env['N']:,}, Kmax={prof['k_max']}) ===")
    print(f"PreparedBatch buffers (unchunked)       : {mem['prepared_batch_mib']:.2f} MiB")
    print(f"Peak traced memory before (unchunked)   : {mem['peak_unchunked_mib']:.2f} MiB")
    print(
        f"Peak traced memory after (chunk={mem['chunk_size']:,}) : "
        f"{mem['peak_chunked_mib']:.2f} MiB"
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
