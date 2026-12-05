"""Tests for the ``python -m bondengine`` end-to-end CLI demo."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from bondengine.__main__ import main

ROOT = Path(__file__).resolve().parents[1]


def test_cli_demo_custom_portfolio_different_bond(tmp_path: Path) -> None:
    custom_portfolio = tmp_path / "custom_portfolio.json"
    custom_portfolio.write_text(
        json.dumps(
            {
                "settlement_date": "2026-06-15",
                "bonds": [
                    {
                        "yield": "0.0550",
                        "compounding": "periodic",
                        "termsheet": {
                            "isin": "CUSTOM_BOND_001",
                            "name": "Custom 3Y Semi Test Bond",
                            "face_value": "100",
                            "issue_date": "2025-01-15",
                            "maturity_date": "2028-01-15",
                            "coupon_rate": "0.050",
                            "frequency": 2,
                            "day_count": "30/360 US",
                            "business_day_convention": "FOLLOWING",
                            "calendar": "WEEKEND_ONLY",
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    rc = main(["--portfolio", str(custom_portfolio), "--output-dir", str(out_dir), "--n", "100"])
    assert rc == 0

    csv_path = out_dir / "portfolio_results.csv"
    json_path = out_dir / "summary.json"
    assert csv_path.is_file()
    assert json_path.is_file()

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["isin"] == "CUSTOM_BOND_001"
    assert rows[0]["status"] == "ok"

    summary = json.loads(json_path.read_text(encoding="utf-8"))
    assert summary["portfolio_totals"]["bond_count"] == 1
    assert summary["portfolio_totals"]["failed_count"] == 0
    assert summary["elasticity_analysis"]["status"] == "capped at fair value"
    assert summary["elasticity_analysis"]["cap_binds"] is True
    assert summary["elasticity_analysis"]["models_indistinguishable"] is True
    assert summary["batch_benchmark"]["n"] == 100
    assert summary["batch_benchmark"]["yield_converged"] == 100
    assert summary["batch_benchmark"]["parity_passed"] is True
    assert summary["runtime_seconds"] < 60.0


def test_cli_demo_invalid_bond_continues_and_returns_nonzero(tmp_path: Path) -> None:
    portfolio = {
        "settlement_date": "2026-06-15",
        "bonds": [
            {
                "yield": "0.0525",
                "termsheet": {
                    "isin": "VALID_001",
                    "face_value": "100",
                    "issue_date": "2024-01-15",
                    "maturity_date": "2029-01-15",
                    "coupon_rate": "0.045",
                    "frequency": 2,
                    "day_count": "30/360 US",
                },
            },
            {
                "yield": "0.0500",
                "termsheet": {
                    "isin": "INVALID_002",
                    "face_value": "100",
                    "issue_date": "2030-01-15",
                    "maturity_date": "2025-01-15",
                    "coupon_rate": "0.050",
                    "frequency": 2,
                    "day_count": "30/360 US",
                },
            },
        ],
    }
    p_path = tmp_path / "bad_portfolio.json"
    p_path.write_text(json.dumps(portfolio), encoding="utf-8")

    out_dir = tmp_path / "out_bad"
    rc = main(["--portfolio", str(p_path), "--output-dir", str(out_dir), "--n", "50"])
    assert rc == 1

    with (out_dir / "portfolio_results.csv").open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert rows[0]["isin"] == "VALID_001"
    assert rows[0]["status"] == "ok"
    assert rows[1]["isin"] == "INVALID_002"
    assert rows[1]["status"] == "error"
    assert rows[1]["error_type"] == "InvalidTermSheet"
    assert rows[1]["error_message"] != ""

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["portfolio_totals"]["valid_count"] == 1
    assert summary["portfolio_totals"]["failed_count"] == 1


def test_cli_demo_generate_5000_stress_run(tmp_path: Path) -> None:
    out_dir = tmp_path / "out_gen"
    rc = main(["--generate", "5000", "--output-dir", str(out_dir), "--n", "200"])
    assert rc == 0

    with (out_dir / "portfolio_results.csv").open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 5000
    assert all(r["status"] == "ok" for r in rows)

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["portfolio_totals"]["bond_count"] == 5000
    assert summary["portfolio_totals"]["failed_count"] == 0
    assert summary["batch_benchmark"]["yield_converged"] == 200
