"""Golden-file regression test over ``data/sample_portfolio.json``."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from bondengine.batch import price_batch, risk_batch, yield_batch
from bondengine.models import TermSheet
from bondengine.pricer import price_from_yield
from bondengine.risk import compute_risk
from bondengine.yield_solver import yield_from_price

ROOT = Path(__file__).resolve().parents[1]
PORTFOLIO_PATH = ROOT / "data" / "sample_portfolio.json"
GOLDEN_PATH = ROOT / "tests" / "golden" / "sample_portfolio_golden.json"
FLOAT_TOL = 1e-9


def test_sample_portfolio_matches_golden_file() -> None:
    assert PORTFOLIO_PATH.is_file(), f"Missing portfolio file: {PORTFOLIO_PATH}"
    assert GOLDEN_PATH.is_file(), (
        f"Missing golden file: {GOLDEN_PATH}. Run scripts/regenerate_golden.py."
    )

    portfolio = json.loads(PORTFOLIO_PATH.read_text(encoding="utf-8"))
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))

    settle = date.fromisoformat(portfolio["settlement_date"])
    assert golden["settlement_date"] == portfolio["settlement_date"]
    assert len(portfolio["bonds"]) >= 20
    assert len(golden["bonds"]) == len(portfolio["bonds"])

    for entry, expected in zip(portfolio["bonds"], golden["bonds"], strict=True):
        ts = TermSheet.from_dict(entry["termsheet"])
        y = Decimal(entry["yield"])
        comp = entry.get("compounding", "periodic")

        # Decimal reference path: exact comparison
        pr = price_from_yield(ts, settle, y, compounding=comp)
        rk = compute_risk(ts, settle, y, compounding=comp)
        yr = yield_from_price(ts, settle, pr.clean, compounding=comp)

        dec_exp = expected["decimal"]
        assert (ts.isin or "") == expected["isin"]
        assert comp == expected["compounding"]
        assert str(y) == expected["yield"]
        assert pr.clean == Decimal(dec_exp["clean"])
        assert pr.dirty == Decimal(dec_exp["dirty"])
        assert pr.accrued == Decimal(dec_exp["accrued"])
        assert pr.clean_pct == Decimal(dec_exp["clean_pct"])
        assert pr.dirty_pct == Decimal(dec_exp["dirty_pct"])
        assert rk.macaulay_duration == Decimal(dec_exp["macaulay_duration"])
        assert rk.modified_duration == Decimal(dec_exp["modified_duration"])
        assert rk.convexity == Decimal(dec_exp["convexity"])
        assert rk.dv01 == Decimal(dec_exp["dv01"])
        assert yr.yield_ == Decimal(dec_exp["solved_yield"])

        # NumPy float64 batch path: cross-platform tolerance (1e-9)
        bp = price_batch([ts], [settle], [float(y)], compounding=comp)
        br = risk_batch([ts], [settle], [float(y)], compounding=comp)
        by = yield_batch([ts], [settle], [float(bp.clean[0])], compounding=comp)

        np_exp = expected["numpy_batch"]
        assert float(bp.clean[0]) == pytest.approx(np_exp["clean"], abs=FLOAT_TOL, rel=FLOAT_TOL)
        assert float(bp.dirty[0]) == pytest.approx(np_exp["dirty"], abs=FLOAT_TOL, rel=FLOAT_TOL)
        assert float(bp.accrued[0]) == pytest.approx(
            np_exp["accrued"], abs=FLOAT_TOL, rel=FLOAT_TOL
        )
        assert float(br.modified_duration[0]) == pytest.approx(
            np_exp["modified_duration"], abs=FLOAT_TOL, rel=FLOAT_TOL
        )
        assert float(br.convexity[0]) == pytest.approx(
            np_exp["convexity"], abs=FLOAT_TOL, rel=FLOAT_TOL
        )
        assert float(br.dv01[0]) == pytest.approx(np_exp["dv01"], abs=FLOAT_TOL, rel=FLOAT_TOL)
        assert float(by.yields[0]) == pytest.approx(
            np_exp["solved_yield"], abs=FLOAT_TOL, rel=FLOAT_TOL
        )


def test_portfolio_benchmark_bonds_independent_of_golden() -> None:
    portfolio = json.loads(PORTFOLIO_PATH.read_text(encoding="utf-8"))
    settle = date.fromisoformat(portfolio["settlement_date"])
    by_isin = {entry["termsheet"]["isin"]: entry for entry in portfolio["bonds"]}

    benchmarks = [
        ("BENCH_2Y_ANN_5", Decimal("98.166607")),
        ("BENCH_3Y_ZERO", Decimal("86.383760")),
        ("BENCH_2Y_SEMI_6", Decimal("96.370105")),
    ]
    for isin, expected_clean in benchmarks:
        assert isin in by_isin, f"Missing benchmark bond {isin} in sample_portfolio.json"
        entry = by_isin[isin]
        ts = TermSheet.from_dict(entry["termsheet"])
        y = Decimal(entry["yield"])
        comp = entry.get("compounding", "periodic")
        pr = price_from_yield(ts, settle, y, compounding=comp)
        assert pr.clean.quantize(Decimal("0.000001")) == expected_clean
