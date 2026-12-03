# Audit Log

Mistakes, corrections, and root-cause analyses are appended chronologically below.

## 2026-12-03 — Initial Ruff Lint Failures on Scaffold (`models.py`)

- **What went wrong:** The first `ruff check src tests` run failed with 6 lint errors in `src/bondengine/models.py`: five `E501` line-length violations (`> 100` chars) and one `SIM102` nested `if` statement.
- **Why:** Docstring attribute descriptions and validation error messages exceeded the 100-character limit configured in `pyproject.toml`, and `first_coupon_date` validation used two nested `if` blocks instead of a combined `and` condition.
- **How it was diagnosed:** Running `python -m ruff check src tests` immediately flagged lines 21, 35, 76, 97, 103–104, and 124.
- **How it was fixed:** Wrapped the long docstrings and `ValueError` strings across lines within 100 characters and combined the nested `if` condition using `and`, then re-ran `ruff check src tests` to confirm 0 errors.

## 2026-12-03 — Default Calendar Mismatch (`TARGET` vs `WEEKEND_ONLY`)

- **What went wrong:** All 9 tests in `tests/test_cashflows.py` failed with `CalendarError: Unknown calendar 'TARGET'`, and `ruff` flagged 1 `E501` line-length error in `src/bondengine/schedule.py`.
- **Why:** In Step 1, `TermSheet.calendar` defaulted to `"TARGET"`, whereas Step 2 registered `"WEEKEND_ONLY"` and `"IN_SAMPLE"` in `calendars.py`.
- **How it was diagnosed:** Running `pytest` on `tests/test_cashflows.py` immediately raised `CalendarError` inside `adjust_date` -> `get_calendar("TARGET")`.
- **How it was fixed:** Changed `TermSheet.calendar` default in `src/bondengine/models.py` to `"WEEKEND_ONLY"`, wrapped the long signature in `src/bondengine/schedule.py`, and re-ran `pytest` and `ruff`.

## 2026-12-03 — Single-Cashflow Macaulay Duration ULP & Ruff E501 (`risk.py`)

- **What went wrong:** `test_zero_coupon_macaulay_duration_equals_time_to_maturity` failed with `Decimal('4.999999999999999999999999999') != Decimal('5')`, and `ruff` flagged 1 `E501` line-length error in `src/bondengine/risk.py`.
- **Why:** Computing `(t * PV) / PV` in 28-digit `Decimal` arithmetic introduced a 1-ULP rounding difference when `PV` was a non-terminating decimal, and line 112 exceeded 100 characters.
- **How it was diagnosed:** `pytest` reported the 1-ULP mismatch on `macaulay_duration`, and `ruff check` reported `E501` at `risk.py:112`.
- **How it was fixed:** Short-circuited `macaulay = times_years[0]` when `len(times_years) == 1` (analytically exact for any single-cashflow bond) and wrapped the generator expression within 100 characters.

## 2026-12-03 — Curve Bootstrap Polish Iterations & Ruff E501 (`curve.py`)

- **What went wrong:** `test_curve_reprices_its_own_input_par_instruments` failed at the 10Y tenor with repriced error `3.18e-8` (above the `1e-8` threshold), and `ruff` flagged 2 `E501` line-length errors in `src/bondengine/curve.py`.
- **Why:** The Gauss-Seidel polish loop in `bootstrap_curve` was capped at 6 iterations, which left `~3e-8` residual coupling on long tenors (10Y–30Y) under global cubic-spline interpolation.
- **How it was diagnosed:** `pytest tests/test_curve.py` reported `Tenor 10.0 repriced to 1.0000000317736166`, and `ruff check` flagged lines 339 and 468.
- **How it was fixed:** Increased the Gauss-Seidel iteration cap from 6 to 25 (with early exit at `max_delta < 1e-13`) and wrapped the two long lines within 100 characters.

