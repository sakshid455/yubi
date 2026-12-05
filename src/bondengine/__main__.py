"""CLI entry point for ``python -m bondengine`` (offline end-to-end portfolio demo)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import numpy as np

from bondengine.batch import (
    check_parity,
    prepare_batch,
    price_batch_precomputed,
    risk_batch_precomputed,
    yield_batch_precomputed,
)
from bondengine.curve import (
    DiscountCurve,
    bootstrap_curve,
    load_market_curve_csv,
    price_from_curve,
    spread_to_benchmark,
    z_spread,
)
from bondengine.elasticity import analyze_order_book, load_order_book_csv
from bondengine.errors import BondEngineError
from bondengine.models import TermSheet
from bondengine.pricer import PriceResult, price_from_yield
from bondengine.risk import RiskMetrics, compute_risk
from bondengine.yield_solver import YieldResult, yield_from_price

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_PORTFOLIO = _REPO_ROOT / "data" / "sample_portfolio.json"
_DEFAULT_CURVE = _REPO_ROOT / "data" / "market_curve.csv"
_DEFAULT_ORDER_BOOK = _REPO_ROOT / "data" / "sample_order_book.csv"
_DEFAULT_OUT_DIR = Path("out")

_CSV_FIELDNAMES = [
    "isin",
    "name",
    "status",
    "error_type",
    "error_message",
    "face_value",
    "coupon_rate",
    "frequency",
    "day_count",
    "compounding",
    "input_yield",
    "clean_price",
    "dirty_price",
    "accrued_interest",
    "clean_pct",
    "dirty_pct",
    "solved_yield",
    "yield_diff",
    "yield_solver_method",
    "yield_solver_iters",
    "macaulay_duration",
    "modified_duration",
    "convexity",
    "dv01",
    "curve_clean_price",
    "curve_dirty_price",
    "z_spread_bps",
    "spread_to_benchmark_bps",
    "num_cashflows",
]


@dataclass(frozen=True)
class _PortfolioItem:
    raw: dict[str, Any]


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


def _load_portfolio_raw(path: Path) -> tuple[date, list[_PortfolioItem]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    settle = date.fromisoformat(payload["settlement_date"])
    items = [_PortfolioItem(raw=item) for item in payload["bonds"]]
    return settle, items


def _generate_synthetic_portfolio(n: int, seed: int = 42) -> tuple[date, list[_PortfolioItem]]:
    """Generate a deterministic seeded synthetic portfolio of ``n`` bonds."""
    rng = np.random.default_rng(seed)
    settle = date(2026, 6, 15)
    day_counts = ("30/360 US", "ACT/365F", "ACT/360", "ACT/ACT ICMA")
    freqs = (0, 1, 2, 4)
    faces = ("100", "1000")

    f_choices = rng.choice(freqs, size=n)
    dc_choices = rng.choice(day_counts, size=n)
    face_choices = rng.choice(faces, size=n)
    tenors = rng.integers(1, 16, size=n)
    issue_days = rng.integers(30, 730, size=n)
    cpns = np.round(rng.uniform(0.02, 0.09, size=n), 4)
    ylds = np.round(rng.uniform(0.025, 0.095, size=n), 5)

    items: list[_PortfolioItem] = []
    for i in range(n):
        freq = int(f_choices[i])
        issue = settle - timedelta(days=int(issue_days[i]))
        maturity = date(
            settle.year + int(tenors[i]),
            issue.month,
            min(issue.day, 28),
        )
        cpn_str = "0" if freq == 0 else f"{cpns[i]:.4f}"
        items.append(
            _PortfolioItem(
                raw={
                    "yield": f"{ylds[i]:.5f}",
                    "compounding": "periodic",
                    "termsheet": {
                        "isin": f"SYN{i + 1:05d}",
                        "name": f"Synthetic {tenors[i]}Y Bond #{i + 1}",
                        "face_value": str(face_choices[i]),
                        "issue_date": issue.isoformat(),
                        "maturity_date": maturity.isoformat(),
                        "coupon_rate": cpn_str,
                        "frequency": freq,
                        "day_count": str(dc_choices[i]),
                        "business_day_convention": "FOLLOWING",
                        "calendar": "WEEKEND_ONLY",
                    },
                }
            )
        )
    return settle, items


def _print_cashflow_table(pr: PriceResult) -> None:
    header = (
        f"  {'Pay Date':<12} {'Accr Start':<12} {'Accr End':<12} "
        f"{'Coupon':>12} {'Principal':>12} {'Total':>12} {'DF':>10} {'PV':>12}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for cf in pr.pv_breakdown:
        print(
            f"  {cf.pay_date.isoformat():<12} "
            f"{cf.accrual_start.isoformat():<12} "
            f"{cf.accrual_end.isoformat():<12} "
            f"{cf.coupon_amount:>12.4f} "
            f"{cf.principal_amount:>12.4f} "
            f"{cf.total_amount:>12.4f} "
            f"{cf.discount_factor:>10.6f} "
            f"{cf.present_value:>12.4f}"
        )


def _run_portfolio_section(
    settle: date,
    items: list[_PortfolioItem],
    curve: DiscountCurve,
) -> tuple[list[dict[str, Any]], list[tuple[TermSheet, str]], dict[str, Any]]:
    print(
        f"=== 1-3. Portfolio Valuation, Risk, Cashflows & Curve Spreads ({len(items)} bonds) ==="
    )
    print(f"Settlement date: {settle.isoformat()}\n")

    verbose_bonds = len(items) <= 50
    rows: list[dict[str, Any]] = []
    valid_entries: list[tuple[TermSheet, str]] = []
    total_face = Decimal("0")
    total_dirty = Decimal("0")
    total_dv01 = Decimal("0")
    max_yield_diff = Decimal("0")
    mod_durs: list[Decimal] = []
    failed_count = 0

    for idx, item in enumerate(items, start=1):
        raw = item.raw
        raw_ts = raw.get("termsheet", {}) if isinstance(raw, dict) else {}
        raw_isin = str(raw_ts.get("isin") or "") if isinstance(raw_ts, dict) else ""
        raw_name = str(raw_ts.get("name") or "") if isinstance(raw_ts, dict) else ""
        label = raw_isin or raw_name or f"BOND_{idx}"

        try:
            ts = TermSheet.from_dict(raw_ts)
            y = Decimal(str(raw["yield"]))
            comp = str(raw.get("compounding", "periodic"))

            pr: PriceResult = price_from_yield(ts, settle, y, compounding=comp)
            yr: YieldResult = yield_from_price(ts, settle, pr.clean, compounding=comp)
            rk: RiskMetrics = compute_risk(ts, settle, y, compounding=comp)
            curve_pr: PriceResult = price_from_curve(ts, settle, curve)
            zsp: YieldResult = z_spread(ts, settle, pr.clean, curve)
            stb: Decimal = spread_to_benchmark(ts, settle, pr.clean, curve)
        except (BondEngineError, KeyError, TypeError, ValueError, InvalidOperation) as exc:
            failed_count += 1
            err_type = type(exc).__name__
            err_msg = str(exc)
            print(f"[{idx}/{len(items)}] {label} | ERROR ({err_type}): {err_msg}\n")
            rows.append(
                {
                    "isin": raw_isin,
                    "name": raw_name,
                    "status": "error",
                    "error_type": err_type,
                    "error_message": err_msg,
                    "face_value": "",
                    "coupon_rate": "",
                    "frequency": "",
                    "day_count": "",
                    "compounding": "",
                    "input_yield": "",
                    "clean_price": "",
                    "dirty_price": "",
                    "accrued_interest": "",
                    "clean_pct": "",
                    "dirty_pct": "",
                    "solved_yield": "",
                    "yield_diff": "",
                    "yield_solver_method": "",
                    "yield_solver_iters": "",
                    "macaulay_duration": "",
                    "modified_duration": "",
                    "convexity": "",
                    "dv01": "",
                    "curve_clean_price": "",
                    "curve_dirty_price": "",
                    "z_spread_bps": "",
                    "spread_to_benchmark_bps": "",
                    "num_cashflows": "",
                }
            )
            continue

        valid_entries.append((ts, comp))
        yield_diff = abs(yr.yield_ - y)
        max_yield_diff = max(max_yield_diff, yield_diff)
        total_face += ts.face_value
        total_dirty += pr.dirty
        total_dv01 += rk.dv01
        mod_durs.append(rk.modified_duration)

        zsp_bps = zsp.yield_ * Decimal("10000")
        stb_bps = stb * Decimal("10000")

        if verbose_bonds:
            name_part = f" ({ts.name})" if ts.name and ts.isin else ""
            print(
                f"[{idx}/{len(items)}] {label}{name_part} | "
                f"Face={ts.face_value} | Cpn={ts.coupon_rate * 100:.3f}% | "
                f"Freq={ts.frequency} | DC={ts.day_count} | Comp={comp}"
            )
            print(
                f"  Yield->Price : clean={pr.clean:.6f} ({pr.clean_pct:.4f}%), "
                f"dirty={pr.dirty:.6f} ({pr.dirty_pct:.4f}%), accrued={pr.accrued:.6f}"
            )
            print(
                f"  Price->Yield : input={y:.6%}, solved={yr.yield_:.6%}, "
                f"|diff|={yield_diff:.2e} ({yr.method}, {yr.iterations} iters)"
            )
            print(
                f"  Risk         : MacDur={rk.macaulay_duration:.4f}y, "
                f"ModDur={rk.modified_duration:.4f}y, Convexity={rk.convexity:.4f}, "
                f"DV01={rk.dv01:.6f}"
            )
            print(
                f"  Curve        : clean={curve_pr.clean:.6f}, dirty={curve_pr.dirty:.6f}, "
                f"Z-spread={zsp_bps:+.2f} bps, Spread-to-Bench={stb_bps:+.2f} bps"
            )
            _print_cashflow_table(pr)
            print()

        rows.append(
            {
                "isin": ts.isin or "",
                "name": ts.name or "",
                "status": "ok",
                "error_type": "",
                "error_message": "",
                "face_value": f"{ts.face_value}",
                "coupon_rate": f"{ts.coupon_rate}",
                "frequency": ts.frequency,
                "day_count": ts.day_count,
                "compounding": comp,
                "input_yield": f"{y:.10f}",
                "clean_price": f"{pr.clean:.8f}",
                "dirty_price": f"{pr.dirty:.8f}",
                "accrued_interest": f"{pr.accrued:.8f}",
                "clean_pct": f"{pr.clean_pct:.6f}",
                "dirty_pct": f"{pr.dirty_pct:.6f}",
                "solved_yield": f"{yr.yield_:.12f}",
                "yield_diff": f"{yield_diff:.3e}",
                "yield_solver_method": yr.method,
                "yield_solver_iters": yr.iterations,
                "macaulay_duration": f"{rk.macaulay_duration:.6f}",
                "modified_duration": f"{rk.modified_duration:.6f}",
                "convexity": f"{rk.convexity:.6f}",
                "dv01": f"{rk.dv01:.8f}",
                "curve_clean_price": f"{curve_pr.clean:.8f}",
                "curve_dirty_price": f"{curve_pr.dirty:.8f}",
                "z_spread_bps": f"{zsp_bps:.4f}",
                "spread_to_benchmark_bps": f"{stb_bps:.4f}",
                "num_cashflows": len(pr.pv_breakdown),
            }
        )

    if not verbose_bonds:
        print(
            f"Processed {len(items)} bonds in compact mode "
            f"(valid={len(valid_entries)}, failed={failed_count}; full rows in CSV).\n"
        )

    avg_mod_dur = (
        sum(mod_durs, Decimal("0")) / Decimal(len(mod_durs)) if mod_durs else Decimal("0")
    )
    totals = {
        "bond_count": len(items),
        "valid_count": len(valid_entries),
        "failed_count": failed_count,
        "total_face_value": float(total_face),
        "total_dirty_pv": float(total_dirty),
        "total_dv01": float(total_dv01),
        "avg_modified_duration": float(avg_mod_dur),
        "max_yield_round_trip_diff": float(max_yield_diff),
    }
    return rows, valid_entries, totals


def _run_elasticity_section(
    settle: date,
    valid_entries: list[tuple[TermSheet, str]],
    curve: DiscountCurve,
    order_book_path: Path,
) -> dict[str, Any]:
    print("=== 4. Demand Elasticity & Feasibility-Capped Pricing ===")
    orders = load_order_book_csv(order_book_path)
    obs_min = min(o.price for o in orders)
    obs_max = max(o.price for o in orders)

    ref_ts = next(
        (ts for ts, _ in valid_entries if ts.face_value == Decimal("100")),
        valid_entries[0][0],
    )
    rec = analyze_order_book(
        orders,
        unit_cost=95.0,
        termsheet=ref_ts,
        settlement_date=settle,
        curve=curve,
        seed=42,
    )
    cf = rec.constant_fit
    ref_label = ref_ts.isin or ref_ts.name or "REF"
    status_text = "capped at fair value" if rec.cap_binds else rec.status

    min_rmse = min(rec.oos_rmse_constant, rec.oos_rmse_linear)
    rel_rmse_diff = abs(rec.oos_rmse_constant - rec.oos_rmse_linear) / max(min_rmse, 1e-12)
    models_indistinguishable = rel_rmse_diff < 0.02
    model_label = "models indistinguishable" if models_indistinguishable else rec.better_model

    outside_range = False
    if rec.capped_price is not None:
        capped_f = float(rec.capped_price)
        outside_range = capped_f < obs_min or capped_f > obs_max

    print(f"Order book           : {len(orders)} orders ({order_book_path.name})")
    print(f"Observed price range : [{obs_min:.4f}, {obs_max:.4f}]")
    print(f"Reference bond       : {ref_label} (face={ref_ts.face_value})")
    print(f"Status               : {status_text}")
    print(f"Elasticity (95% CI)  : {cf.elasticity:.4f} [{cf.ci_low:.4f}, {cf.ci_high:.4f}]")
    print(
        f"Model comparison     : {model_label} "
        f"(OOS RMSE diff={rel_rmse_diff * 100:.2f}%, "
        f"const={rec.oos_rmse_constant:.2f}, linear={rec.oos_rmse_linear:.2f})"
    )
    print(f"Unconstrained price  : {rec.unconstrained_price:.6f}")
    print(f"Capped price         : {rec.capped_price:.6f}")
    print(f"Feasibility cap binds: {rec.cap_binds}")
    print(f"Recommended price    : {rec.recommended_price:.6f}")
    if rec.recommended_yield is not None:
        print(f"Recommended yield    : {rec.recommended_yield:.6%}")
    if rec.expected_quantity is not None:
        print(f"Expected quantity    : {rec.expected_quantity:.2f}")
    if outside_range:
        print(
            f"WARNING: Capped price ({rec.capped_price:.4f}) is outside observed "
            f"order-book range [{obs_min:.4f}, {obs_max:.4f}]."
        )
    print()

    return {
        "reference_isin": ref_label,
        "orders_count": len(orders),
        "observed_price_min": obs_min,
        "observed_price_max": obs_max,
        "status": status_text,
        "elasticity": cf.elasticity,
        "ci_95_low": cf.ci_low,
        "ci_95_high": cf.ci_high,
        "better_model": model_label,
        "models_indistinguishable": models_indistinguishable,
        "oos_rmse_rel_diff_pct": rel_rmse_diff * 100.0,
        "oos_rmse_constant": rec.oos_rmse_constant,
        "oos_rmse_linear": rec.oos_rmse_linear,
        "unconstrained_price": float(rec.unconstrained_price)
        if rec.unconstrained_price is not None
        else None,
        "capped_price": float(rec.capped_price) if rec.capped_price is not None else None,
        "cap_binds": rec.cap_binds,
        "outside_observed_range": outside_range,
        "recommended_price": float(rec.recommended_price)
        if rec.recommended_price is not None
        else None,
        "recommended_yield": float(rec.recommended_yield)
        if rec.recommended_yield is not None
        else None,
        "expected_quantity": rec.expected_quantity,
    }


def _run_batch_section(
    settle: date,
    valid_entries: list[tuple[TermSheet, str]],
    n_batch: int,
    seed: int = 42,
) -> dict[str, Any]:
    env = {
        "cpu_model": _cpu_model(),
        "cores": os.cpu_count(),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "seed": seed,
        "N": n_batch,
    }

    print(f"=== 5. Small Batch Benchmark (N={n_batch:,}) ===")
    print(
        f"Environment: OS={env['os']}, Python={env['python_version']}, "
        f"NumPy={env['numpy_version']}, CPU={env['cpu_model']} ({env['cores']} cores)"
    )

    periodic_sheets = [ts for ts, comp in valid_entries if comp == "periodic"]
    if not periodic_sheets:
        periodic_sheets = [ts for ts, _ in valid_entries]
    sheets = [periodic_sheets[i % len(periodic_sheets)] for i in range(n_batch)]
    settles = [settle] * n_batch
    rng = np.random.default_rng(seed)
    yields = rng.uniform(0.02, 0.10, size=n_batch)

    t0 = time.perf_counter()
    prep = prepare_batch(sheets, settles)
    prep_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    p_res = price_batch_precomputed(prep, yields)
    price_sec = time.perf_counter() - t1

    t2 = time.perf_counter()
    y_res = yield_batch_precomputed(prep, p_res.clean)
    unconv_vec_idx = np.flatnonzero(~y_res.converged)
    unconv_vec_names = sorted(
        {sheets[int(i)].isin or sheets[int(i)].name or f"BOND_{i}" for i in unconv_vec_idx}
    )

    converged_mask = y_res.converged.copy()
    fallback_resolved_names: list[str] = []
    still_unconv_names: list[str] = []
    for i_np in unconv_vec_idx:
        i = int(i_np)
        b_name = sheets[i].isin or sheets[i].name or f"BOND_{i}"
        try:
            yield_from_price(
                sheets[i],
                settles[i],
                Decimal(str(p_res.clean[i])),
                compounding=prep.compounding,
            )
            converged_mask[i] = True
            if b_name not in fallback_resolved_names:
                fallback_resolved_names.append(b_name)
        except BondEngineError:
            still_unconv_names.append(b_name)
    yield_sec = time.perf_counter() - t2

    t3 = time.perf_counter()
    risk_batch_precomputed(prep, yields)
    risk_sec = time.perf_counter() - t3

    parity_n = min(n_batch, 500)
    parity = check_parity(sheets[:parity_n], settles[:parity_n], yields[:parity_n], tol=1e-9)

    price_bps = n_batch / max(price_sec, 1e-12)
    e2e_sec = prep_sec + price_sec
    e2e_bps = n_batch / max(e2e_sec, 1e-12)
    yield_bps = n_batch / max(yield_sec, 1e-12)
    risk_bps = n_batch / max(risk_sec, 1e-12)
    converged_count = int(np.sum(converged_mask))

    print(f"Prepare (schedules/CFs) : {prep_sec:.4f}s (Kmax={prep.max_flows})")
    print(f"Batch price (precomp)   : {price_sec:.4f}s ({price_bps:,.0f} bonds/s)")
    print(f"Batch price (end-to-end): {e2e_sec:.4f}s ({e2e_bps:,.0f} bonds/s)")
    fallback_note = ""
    if unconv_vec_idx.size > 0:
        fallback_note = (
            f", fallback_resolved={unconv_vec_idx.size - len(still_unconv_names)} "
            f"({', '.join(unconv_vec_names)})"
        )
    if still_unconv_names:
        fallback_note += f", unconverged={', '.join(still_unconv_names)}"
    print(
        f"Batch yield-solve       : {yield_sec:.4f}s ({yield_bps:,.0f} bonds/s, "
        f"converged={converged_count}/{n_batch}{fallback_note})"
    )
    print(f"Batch risk              : {risk_sec:.4f}s ({risk_bps:,.0f} bonds/s)")
    print(
        f"Parity check (N={parity_n})  : passed={parity.passed} "
        f"(max_clean_diff={parity.max_clean_diff:.2e})"
    )
    print()

    return {
        "environment": env,
        "n": n_batch,
        "k_max": prep.max_flows,
        "prepare_seconds": prep_sec,
        "price_seconds": price_sec,
        "price_bonds_per_sec": price_bps,
        "end_to_end_seconds": e2e_sec,
        "end_to_end_bonds_per_sec": e2e_bps,
        "yield_seconds": yield_sec,
        "yield_bonds_per_sec": yield_bps,
        "yield_converged": converged_count,
        "yield_vectorized_unconverged": int(unconv_vec_idx.size),
        "yield_vectorized_unconverged_names": unconv_vec_names,
        "yield_unconverged_names": still_unconv_names,
        "risk_seconds": risk_sec,
        "risk_bonds_per_sec": risk_bps,
        "parity_sample_n": parity_n,
        "parity_passed": parity.passed,
        "parity_max_clean_diff": parity.max_clean_diff,
    }


def _write_outputs(
    out_dir: Path,
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "portfolio_results.csv"
    json_path = out_dir / "summary.json"

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return csv_path, json_path


def main(argv: list[str] | None = None) -> int:
    """Run the offline end-to-end bondengine demo (< 60s)."""
    t_start = time.perf_counter()
    default_n = int(os.environ.get("BONDENGINE_DEMO_N", "2000"))

    parser = argparse.ArgumentParser(description="Run bondengine offline portfolio demo.")
    parser.add_argument("--portfolio", type=Path, default=_DEFAULT_PORTFOLIO)
    parser.add_argument("--curve", type=Path, default=_DEFAULT_CURVE)
    parser.add_argument("--order-book", type=Path, default=_DEFAULT_ORDER_BOOK)
    parser.add_argument(
        "--output-dir",
        "--out-dir",
        dest="output_dir",
        type=Path,
        default=_DEFAULT_OUT_DIR,
    )
    parser.add_argument(
        "--generate",
        type=int,
        default=None,
        help="Generate a seeded synthetic portfolio of N bonds instead of reading --portfolio",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed for synthetic generation/batch")
    parser.add_argument("--n", type=int, default=default_n, help="Batch benchmark size")
    args = parser.parse_args(argv)

    if args.n < 1:
        raise ValueError(f"--n must be >= 1, got {args.n}")
    if args.generate is not None and args.generate < 1:
        raise ValueError(f"--generate must be >= 1, got {args.generate}")

    if args.generate is not None:
        settle, items = _generate_synthetic_portfolio(args.generate, seed=args.seed)
        portfolio_source = f"synthetic(N={args.generate}, seed={args.seed})"
    else:
        settle, items = _load_portfolio_raw(args.portfolio)
        portfolio_source = str(args.portfolio)

    instruments = load_market_curve_csv(args.curve)
    curve = bootstrap_curve(settle, instruments=instruments)
    max_reprice_err = max(abs(curve.reprice_par_instrument(inst) - 1.0) for inst in instruments)

    rows, valid_entries, portfolio_totals = _run_portfolio_section(settle, items, curve)
    if not valid_entries:
        print("ERROR: All portfolio bonds failed validation/pricing.")
        elapsed = time.perf_counter() - t_start
        summary = {
            "settlement_date": settle.isoformat(),
            "portfolio_path": portfolio_source,
            "market_curve_path": str(args.curve),
            "order_book_path": str(args.order_book),
            "portfolio_totals": portfolio_totals,
            "runtime_seconds": elapsed,
        }
        _write_outputs(args.output_dir, rows, summary)
        return 1

    elasticity_summary = _run_elasticity_section(settle, valid_entries, curve, args.order_book)
    batch_summary = _run_batch_section(settle, valid_entries, args.n, seed=args.seed)

    elapsed = time.perf_counter() - t_start
    summary: dict[str, Any] = {
        "settlement_date": settle.isoformat(),
        "portfolio_path": portfolio_source,
        "market_curve_path": str(args.curve),
        "order_book_path": str(args.order_book),
        "portfolio_totals": portfolio_totals,
        "curve_summary": {
            "interpolator": curve.interpolator,
            "instruments_count": len(instruments),
            "tenor_min_years": instruments[0].tenor_years,
            "tenor_max_years": instruments[-1].tenor_years,
            "max_par_reprice_error": max_reprice_err,
        },
        "elasticity_analysis": elasticity_summary,
        "batch_benchmark": batch_summary,
        "runtime_seconds": elapsed,
    }

    csv_path, json_path = _write_outputs(args.output_dir, rows, summary)

    print("=== 6. Final Summary ===")
    print(
        f"Portfolio      : {portfolio_totals['valid_count']}/{portfolio_totals['bond_count']} "
        f"valid ({portfolio_totals['failed_count']} failed), "
        f"max yield round-trip diff={portfolio_totals['max_yield_round_trip_diff']:.2e}"
    )
    print(
        f"Market Curve   : {len(instruments)} par instruments "
        f"({instruments[0].tenor_years}Y..{instruments[-1].tenor_years}Y), "
        f"max par reprice err={max_reprice_err:.2e}"
    )
    print(
        f"Elasticity     : status={elasticity_summary['status']}, "
        f"e={elasticity_summary['elasticity']:.4f} "
        f"[{elasticity_summary['ci_95_low']:.4f}, {elasticity_summary['ci_95_high']:.4f}], "
        f"unconstrained={elasticity_summary['unconstrained_price']:.4f}, "
        f"capped={elasticity_summary['capped_price']:.4f}, "
        f"cap_binds={elasticity_summary['cap_binds']}"
    )
    print(
        f"Batch (N={args.n:,}): e2e={batch_summary['end_to_end_bonds_per_sec']:,.0f} bonds/s, "
        f"precomp={batch_summary['price_bonds_per_sec']:,.0f} bonds/s, "
        f"yield_converged={batch_summary['yield_converged']}/{args.n}, "
        f"parity={batch_summary['parity_passed']}"
    )
    print(f"Outputs written: {csv_path}, {json_path}")
    print(f"Total runtime  : {elapsed:.2f}s")
    return 1 if portfolio_totals["failed_count"] > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
