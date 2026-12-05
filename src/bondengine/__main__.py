"""CLI entry point for ``python -m bondengine`` (fast end-to-end demo)."""

from __future__ import annotations

import os
import sys
import time
from datetime import date
from decimal import Decimal

import numpy as np

from bondengine.batch import check_parity, prepare_batch, price_batch_precomputed, yield_batch
from bondengine.models import TermSheet
from bondengine.pricer import price_from_yield
from bondengine.risk import compute_risk


def main() -> int:
    """Run a fast end-to-end bond pricing, risk, and batch parity demo (< 60s)."""
    t0 = time.perf_counter()
    n_demo = int(os.environ.get("BONDENGINE_DEMO_N", "1000"))

    ts = TermSheet(
        isin="DEMO_2Y_SEMI",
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
    ref = price_from_yield(ts, settle, Decimal("0.08"))
    rsk = compute_risk(ts, settle, Decimal("0.08"))
    print(
        f"Reference 2Y 6% @ 8%: clean={ref.clean:.6f}, "
        f"mod_dur={rsk.modified_duration:.4f}, dv01={rsk.dv01:.6f}"
    )

    rng = np.random.default_rng(42)
    sheets = [ts] * n_demo
    settles = [settle] * n_demo
    yields = rng.uniform(0.02, 0.10, size=n_demo)

    prep = prepare_batch(sheets, settles)
    p_res = price_batch_precomputed(prep, yields)
    y_res = yield_batch(sheets, settles, p_res.clean)
    parity = check_parity(sheets, settles, yields, tol=1e-9)

    elapsed = time.perf_counter() - t0
    print(
        f"Batch demo (N={n_demo}): parity_passed={parity.passed} "
        f"(max_diff={parity.max_clean_diff:.2e}), "
        f"yield_converged={int(np.sum(y_res.converged))}/{n_demo}, "
        f"elapsed={elapsed:.2f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
