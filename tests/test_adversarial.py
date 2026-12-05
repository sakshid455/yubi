"""Adversarial input, batch-permutation invariance, and canonical JSON hash tests."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from bondengine.batch import price_batch, risk_batch, yield_batch
from bondengine.calendars import get_calendar
from bondengine.curve import NaturalCubicSpline, ParInstrument, bootstrap_curve
from bondengine.daycount import get_daycount
from bondengine.errors import BondEngineError, CalendarError, InvalidTermSheet, SolverError
from bondengine.models import TermSheet
from bondengine.pricer import price_from_yield
from bondengine.risk import compute_risk
from bondengine.yield_solver import yield_from_price


def _base_dict(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "isin": "ADV001",
        "face_value": "100",
        "issue_date": "2024-01-15",
        "maturity_date": "2029-01-15",
        "coupon_rate": "0.05",
        "frequency": 2,
        "day_count": "30/360 US",
        "business_day_convention": "FOLLOWING",
        "calendar": "WEEKEND_ONLY",
    }
    data.update(overrides)
    return data


def _valid_ts() -> TermSheet:
    return TermSheet.from_dict(_base_dict())


@pytest.mark.parametrize(
    "overrides",
    [
        {"issue_date": "2029-01-15", "maturity_date": "2029-01-15"},
        {"issue_date": "2030-01-15", "maturity_date": "2029-01-15"},
        {"coupon_rate": "-0.01"},
        {"frequency": 0, "coupon_rate": "0.05"},
        {"face_value": "0"},
        {"face_value": "-100"},
        {"face_value": "1e30"},
        {"face_value": "1e309"},
        {"face_value": "Infinity"},
        {"face_value": "NaN"},
    ],
)
def test_invalid_termsheets_raise_typed_error(overrides: dict[str, object]) -> None:
    with pytest.raises(InvalidTermSheet) as exc_info:
        TermSheet.from_dict(_base_dict(**overrides))
    assert isinstance(exc_info.value, BondEngineError)


def test_unknown_day_count_and_calendar_raise_typed_error() -> None:
    with pytest.raises(InvalidTermSheet) as dc_exc:
        get_daycount("UNKNOWN_DC")
    assert isinstance(dc_exc.value, BondEngineError)

    with pytest.raises(CalendarError) as cal_exc:
        get_calendar("UNKNOWN_CAL")
    assert isinstance(cal_exc.value, BondEngineError)

    ts_bad_dc = TermSheet.from_dict(_base_dict(day_count="UNKNOWN_DC"))
    with pytest.raises(BondEngineError):
        price_from_yield(ts_bad_dc, date(2025, 1, 15), Decimal("0.05"))

    ts_bad_cal = TermSheet.from_dict(_base_dict(calendar="UNKNOWN_CAL"))
    with pytest.raises(BondEngineError):
        price_from_yield(ts_bad_cal, date(2025, 1, 15), Decimal("0.05"))


@pytest.mark.parametrize(
    "settle",
    [
        date(2023, 12, 15),
        date(2029, 1, 15),
        date(2030, 1, 15),
    ],
)
def test_invalid_settlement_dates_raise_typed_error(settle: date) -> None:
    ts = _valid_ts()
    with pytest.raises(InvalidTermSheet) as exc_info:
        price_from_yield(ts, settle, Decimal("0.05"))
    assert isinstance(exc_info.value, BondEngineError)

    with pytest.raises(InvalidTermSheet) as y_exc:
        yield_from_price(ts, settle, Decimal("100"))
    assert isinstance(y_exc.value, BondEngineError)


@pytest.mark.parametrize("compounding", ["periodic", "annual", "continuous"])
@pytest.mark.parametrize(
    "bad_yield",
    [
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
        Decimal("1e6"),
        Decimal("-1e6"),
    ],
)
def test_non_finite_and_absurd_yields_raise_typed_error(
    compounding: str,
    bad_yield: Decimal,
) -> None:
    ts = _valid_ts()
    settle = date(2025, 1, 15)
    with pytest.raises(InvalidTermSheet) as exc_info:
        price_from_yield(ts, settle, bad_yield, compounding=compounding)
    assert isinstance(exc_info.value, BondEngineError)

    with pytest.raises(InvalidTermSheet) as b_exc:
        price_batch([ts], [settle], [float(bad_yield)], compounding=compounding)
    assert isinstance(b_exc.value, BondEngineError)


@pytest.mark.parametrize(
    "bad_price",
    [
        Decimal("0"),
        Decimal("-0.01"),
        Decimal("-100"),
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ],
)
def test_invalid_prices_raise_solver_error(bad_price: Decimal) -> None:
    ts = _valid_ts()
    settle = date(2025, 1, 15)
    with pytest.raises(SolverError) as exc_info:
        yield_from_price(ts, settle, bad_price)
    assert isinstance(exc_info.value, BondEngineError)

    with pytest.raises(SolverError) as b_exc:
        yield_batch([ts], [settle], [float(bad_price)])
    assert isinstance(b_exc.value, BondEngineError)


def test_extreme_low_price_exceeding_max_abs_yield_raises_solver_error() -> None:
    ts = TermSheet.from_dict(
        _base_dict(
            isin="EXTREME_LOW",
            face_value="100",
            issue_date="2025-01-15",
            maturity_date="2026-01-15",
            coupon_rate="0.05",
            frequency=2,
        )
    )
    settle = date(2025, 1, 15)
    with pytest.raises(SolverError, match="Unable to bracket yield within \\[-100, 100\\]") as exc:
        yield_from_price(ts, settle, Decimal("0.0001"))
    assert isinstance(exc.value, BondEngineError)


def test_large_valid_face_value_is_accurate() -> None:
    ts = TermSheet.from_dict(_base_dict(face_value="1000000000000"))  # 1e12
    settle = date(2025, 1, 15)
    res = price_from_yield(ts, settle, Decimal("0.05"))
    assert res.clean.is_finite()
    assert abs(res.clean - Decimal("1000000000000")) <= Decimal("1e-6")


def test_duplicate_and_unsorted_curve_tenors_raise_typed_error() -> None:
    settle = date(2025, 1, 15)
    dup_insts = [ParInstrument(1.0, 0.04), ParInstrument(1.0, 0.045)]
    with pytest.raises(InvalidTermSheet) as dup_exc:
        bootstrap_curve(settle, dup_insts)
    assert isinstance(dup_exc.value, BondEngineError)

    unsorted_insts = [ParInstrument(2.0, 0.045), ParInstrument(1.0, 0.04)]
    with pytest.raises(InvalidTermSheet) as uns_exc:
        bootstrap_curve(settle, unsorted_insts)
    assert isinstance(uns_exc.value, BondEngineError)

    with pytest.raises(InvalidTermSheet) as spl_exc:
        NaturalCubicSpline.fit(np.array([2.0, 1.0]), np.array([0.04, 0.03]))
    assert isinstance(spl_exc.value, BondEngineError)


def test_shuffled_batch_order_gives_identical_per_bond_answers() -> None:
    bonds = [
        TermSheet.from_dict(_base_dict(isin="B0", coupon_rate="0.04", frequency=2)),
        TermSheet.from_dict(
            _base_dict(isin="B1", coupon_rate="0", frequency=0, day_count="ACT/365F")
        ),
        TermSheet.from_dict(_base_dict(isin="B2", coupon_rate="0.075", frequency=4)),
        TermSheet.from_dict(
            _base_dict(isin="B3", coupon_rate="0.06", frequency=12, day_count="ACT/ACT ICMA")
        ),
        TermSheet.from_dict(
            _base_dict(isin="B4", coupon_rate="0.05", frequency=1, day_count="30E/360")
        ),
    ]
    settles = [
        date(2025, 3, 10),
        date(2025, 6, 15),
        date(2026, 1, 20),
        date(2025, 11, 5),
        date(2027, 4, 1),
    ]
    yields = [0.045, 0.052, 0.068, 0.055, 0.049]

    orig_price = price_batch(bonds, settles, yields)
    orig_risk = risk_batch(bonds, settles, yields)
    orig_yield = yield_batch(bonds, settles, orig_price.clean)

    perm = [3, 0, 4, 1, 2]
    shuf_bonds = [bonds[i] for i in perm]
    shuf_settles = [settles[i] for i in perm]
    shuf_yields = [yields[i] for i in perm]

    shuf_price = price_batch(shuf_bonds, shuf_settles, shuf_yields)
    shuf_risk = risk_batch(shuf_bonds, shuf_settles, shuf_yields)
    shuf_yield = yield_batch(shuf_bonds, shuf_settles, shuf_price.clean)

    for shuf_idx, orig_idx in enumerate(perm):
        assert shuf_price.clean[shuf_idx] == pytest.approx(orig_price.clean[orig_idx], abs=1e-12)
        assert shuf_price.dirty[shuf_idx] == pytest.approx(orig_price.dirty[orig_idx], abs=1e-12)
        assert shuf_price.accrued[shuf_idx] == pytest.approx(
            orig_price.accrued[orig_idx], abs=1e-12
        )
        assert shuf_yield.yields[shuf_idx] == pytest.approx(orig_yield.yields[orig_idx], abs=1e-12)
        assert shuf_risk.modified_duration[shuf_idx] == pytest.approx(
            orig_risk.modified_duration[orig_idx], abs=1e-12
        )
        assert shuf_risk.convexity[shuf_idx] == pytest.approx(
            orig_risk.convexity[orig_idx], abs=1e-12
        )


def test_canonical_json_sha256_hash_identical_across_5_runs() -> None:
    bonds = [
        TermSheet.from_dict(
            _base_dict(
                isin=f"HASH{i:02d}",
                coupon_rate="0" if freq == 0 else f"0.0{3 + i}",
                frequency=freq,
                day_count=dc,
            )
        )
        for i, (freq, dc) in enumerate(
            [(2, "30/360 US"), (4, "ACT/365F"), (1, "ACT/ACT ICMA"), (0, "ACT/360")]
        )
    ]
    settle = date(2025, 4, 15)
    y = Decimal("0.0525")

    hashes: list[str] = []
    for _ in range(5):
        payload = []
        for ts in bonds:
            pr = price_from_yield(ts, settle, y)
            rk = compute_risk(ts, settle, y)
            yr = yield_from_price(ts, settle, pr.clean)
            payload.append(
                {
                    "input": {
                        "termsheet": ts.model_dump(mode="json"),
                        "settlement_date": settle.isoformat(),
                        "yield": str(y),
                    },
                    "output": {
                        "clean": str(pr.clean),
                        "dirty": str(pr.dirty),
                        "accrued": str(pr.accrued),
                        "modified_duration": str(rk.modified_duration),
                        "convexity": str(rk.convexity),
                        "dv01": str(rk.dv01),
                        "solved_yield": str(yr.yield_),
                    },
                }
            )
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        hashes.append(hashlib.sha256(canonical.encode("utf-8")).hexdigest())

    assert len(set(hashes)) == 1
