"""Explicit script to regenerate ``tests/golden/sample_portfolio_golden.json``."""

from __future__ import annotations

import json
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bondengine.batch import price_batch, risk_batch, yield_batch  # noqa: E402
from bondengine.models import TermSheet  # noqa: E402
from bondengine.pricer import price_from_yield  # noqa: E402
from bondengine.risk import compute_risk  # noqa: E402
from bondengine.yield_solver import yield_from_price  # noqa: E402


def compute_portfolio_outputs(portfolio_path: Path) -> dict[str, object]:
    """Evaluate all bonds in ``portfolio_path`` via Decimal and NumPy batch paths."""
    raw = json.loads(portfolio_path.read_text(encoding="utf-8"))
    settle = date.fromisoformat(raw["settlement_date"])
    results: list[dict[str, object]] = []

    for entry in raw["bonds"]:
        ts = TermSheet.from_dict(entry["termsheet"])
        y = Decimal(entry["yield"])
        comp = entry.get("compounding", "periodic")

        # Decimal reference path
        pr = price_from_yield(ts, settle, y, compounding=comp)
        rk = compute_risk(ts, settle, y, compounding=comp)
        yr = yield_from_price(ts, settle, pr.clean, compounding=comp)

        # NumPy float64 batch path
        bp = price_batch([ts], [settle], [float(y)], compounding=comp)
        br = risk_batch([ts], [settle], [float(y)], compounding=comp)
        by = yield_batch([ts], [settle], [float(bp.clean[0])], compounding=comp)

        results.append(
            {
                "isin": ts.isin or "",
                "compounding": comp,
                "yield": str(y),
                "decimal": {
                    "clean": str(pr.clean),
                    "dirty": str(pr.dirty),
                    "accrued": str(pr.accrued),
                    "clean_pct": str(pr.clean_pct),
                    "dirty_pct": str(pr.dirty_pct),
                    "macaulay_duration": str(rk.macaulay_duration),
                    "modified_duration": str(rk.modified_duration),
                    "convexity": str(rk.convexity),
                    "dv01": str(rk.dv01),
                    "solved_yield": str(yr.yield_),
                },
                "numpy_batch": {
                    "clean": float(bp.clean[0]),
                    "dirty": float(bp.dirty[0]),
                    "accrued": float(bp.accrued[0]),
                    "modified_duration": float(br.modified_duration[0]),
                    "convexity": float(br.convexity[0]),
                    "dv01": float(br.dv01[0]),
                    "solved_yield": float(by.yields[0]),
                },
            }
        )

    return {
        "settlement_date": settle.isoformat(),
        "bonds": results,
    }


def main() -> None:
    portfolio_path = ROOT / "data" / "sample_portfolio.json"
    golden_path = ROOT / "tests" / "golden" / "sample_portfolio_golden.json"
    golden_path.parent.mkdir(parents=True, exist_ok=True)
    output = compute_portfolio_outputs(portfolio_path)
    golden_path.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote golden file with {len(output['bonds'])} bonds to {golden_path}")


if __name__ == "__main__":
    main()
