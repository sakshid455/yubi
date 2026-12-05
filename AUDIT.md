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

## 2026-12-03 — Benchmark Module Invocation Without `PYTHONPATH=src` (`bench/__main__.py`)

- **What went wrong:** Running `.venv\Scripts\python.exe -m bench` directly exited with code 1 (`ModuleNotFoundError: No module named 'bondengine'`).
- **Why:** `bondengine` is laid out under `src/` without an editable install in `.venv`, and `bench/__main__.py` and `bench/benchmark.py` relied on `PYTHONPATH=src` being set externally (as in `Makefile`).
- **How it was diagnosed:** The first benchmark command failed immediately on `from bondengine.batch import ...` in `bench/benchmark.py`.
- **How it was fixed:** Added a `sys.path` fallback in `bench/__main__.py` and `bench/benchmark.py` to prepend `<repo>/src` when not already present, so `python -m bench` and `python bench/benchmark.py` work both with and without `PYTHONPATH=src`.

## 2026-12-03 — Unconverged Newton Step & Boundary Stalling (`batch.py`)

- **What went wrong:** In `yield_batch_precomputed`, a step-size check (`abs(y_next - y_rem) <= tol`) could mark a bond as converged even when `y_next` was clamped near the domain boundary on an unreachable/impossible price, and any remaining unconverged bonds returned the last iterate instead of `NaN`.
- **Why:** Boundary clamping shrank `|y_next - y_rem|` below `tol` without verifying `|f(y)| <= tol`, and the post-loop cleanup did not mask unconverged entries with `np.nan`.
- **How it was diagnosed:** Code review of `yield_batch_precomputed` for impossible-price handling.
- **How it was fixed:** Removed the unverified step-size early exit so convergence requires `|f(y)| <= tol`, set `yields[unconv_idx] = np.nan` for any bond that fails to converge, added optional `fallback_to_reference` in `yield_batch`, and added `test_yield_batch_unconverged_impossible_price_returns_nan`.

## 2026-12-03 — `numba==0.61.0` Dependency Conflict with Pinned `numpy==2.5.1` (`batch.py`, `pyproject.toml`)

- **What was assumed:** Optional `numba==0.61.0` acceleration could be installed in the development environment alongside the project's pinned `numpy==2.5.1` on Python 3.13.
- **How it was detected:** Running `pip install numba==0.61.0` in `.venv` resolved `numpy<2.2,>=1.24` (a hard requirement of `numba==0.61.0`) and uninstalled `numpy==2.5.1`, replacing it with `numpy==2.1.3`.
- **How it was fixed:** Uninstalled `numba` and `llvmlite`, restored `numpy==2.5.1`, and removed the unused Numba code paths from `src/bondengine/batch.py` and `pyproject.toml` so the codebase remains strictly compatible with the pinned `numpy==2.5.1` environment.

## 2026-12-05 — Adversarial Non-Finite & Extreme Input Handling (`models.py`, `pricer.py`, `yield_solver.py`, `batch.py`)

- **What went wrong:** Adversarial testing exposed multiple missing input-domain guards:
  1. `price_from_yield` accepted `Decimal("NaN")` (raising bare `decimal.InvalidOperation` under periodic/annual or returning `NaN` under continuous compounding), `Decimal("Infinity")` (returning `0.000`), `Decimal("-Infinity")` under continuous compounding (returning `Infinity`), and absurd yields like `Decimal("1e6")` without raising `BondEngineError`.
  2. `yield_from_price` raised bare `decimal.InvalidOperation` on `Decimal("NaN")` clean price instead of `SolverError`.
  3. `price_batch` returned `nan` / `0.0` / `inf` on `NaN`/`inf` or `1e6` yields instead of raising `InvalidTermSheet`, and `yield_batch_precomputed` returned `nan` on `NaN`/`inf` prices instead of raising `SolverError`.
  4. `TermSheet.face_value` had no upper bound, allowing `Decimal("1e309")` to overflow `float64` to `inf` in `prepare_batch`.
- **Why:** `Decimal` finiteness (`is_finite()`), `np.isfinite()`, yield magnitude bounds (`MAX_ABS_YIELD = 100`), and `face_value` upper bounds (`<= 1e18`) were not validated at the public entry points.
- **How it was diagnosed:** Running `tests/test_adversarial.py` against `price_from_yield`, `yield_from_price`, `price_batch`, `yield_batch`, and `TermSheet.from_dict`.
- **How it was fixed:** Added `is_finite()` and `MAX_ABS_YIELD = Decimal("100")` checks in `src/bondengine/pricer.py`, `is_finite()` check on `clean_price` in `src/bondengine/yield_solver.py`, `np.isfinite` and `abs <= 100.0` yield checks plus `np.isfinite` price check in `src/bondengine/batch.py`, and `le=Decimal("1e18")` on `TermSheet.face_value` in `src/bondengine/models.py`. Added regression coverage in `tests/test_adversarial.py`.

## 2026-12-05 — Solver Bracket Limit Misaligned with Pricer (`yield_solver.py`)

- **What went wrong:** `_bracket_root` in `src/bondengine/yield_solver.py` searched up to `hi = Decimal("1000")`, whereas `price_from_yield` enforced `MAX_ABS_YIELD = Decimal("100")`. For an extreme low price (e.g., `0.0001` on a 1Y bond), `yield_from_price` could search above `100` and return a yield that `price_from_yield` rejects.
- **Why:** `_bracket_root` used a hardcoded `Decimal("1000")` cap instead of importing `MAX_ABS_YIELD`.
- **How it was diagnosed:** Auditing `MAX_ABS_YIELD` against `_bracket_root` in `src/bondengine/yield_solver.py`.
- **How it was fixed:** Imported `MAX_ABS_YIELD` in `src/bondengine/yield_solver.py`, clamped `_bracket_root` to `MAX_ABS_YIELD`, raised `SolverError("Unable to bracket yield within [-100, 100] for target dirty price ...")` when no sign change exists within the limit, and added `test_extreme_low_price_exceeding_max_abs_yield_raises_solver_error` in `tests/test_adversarial.py`.

## 2026-12-05 — Leftover `+ timedelta(days=1)` Mutation in `_step_from_anchor` (`schedule.py`)

- **What went wrong:** CI (`test-and-docker` on `ubuntu-latest`, Python 3.12) and local `pytest` failed with 16 failures across `test_schedule.py`, `test_cashflows.py`, `test_pricer.py`, `test_properties.py`, `test_batch.py`, `test_golden.py`, and `test_adversarial.py`.
- **Why:** `src/bondengine/schedule.py` still contained `+ timedelta(days=1)` inside `_step_from_anchor` (a leftover from the stronger mutation check), shifting every generated interior coupon date by 1 day and creating a 1-day extra stub period at the start of schedules.
- **How it was diagnosed:** The CI log showed `accrual_end=date(2024, 1, 16)` instead of `2024-07-15` and `len(flows) == 5` instead of `4`; inspecting `src/bondengine/schedule.py` lines 61–70 confirmed `+ timedelta(days=1)` was present, and running `pytest` locally reproduced the exact 16 failures.
- **How it was fixed:** Removed `+ timedelta(days=1)` from `_step_from_anchor` and the unused `timedelta` import in `src/bondengine/schedule.py`, then re-ran `ruff` and `pytest` to confirm all 142 tests pass.

