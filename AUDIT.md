# Audit Log

Mistakes, corrections, and root-cause analyses are appended chronologically below.

## 2026-12-03 — Initial Ruff Lint Failures on Scaffold (`models.py`)

- **What went wrong:** The first `ruff check src tests` run failed with 6 lint errors in `src/bondengine/models.py`: five `E501` line-length violations (`> 100` chars) and one `SIM102` nested `if` statement.
- **Why:** Docstring attribute descriptions and validation error messages exceeded the 100-character limit configured in `pyproject.toml`, and `first_coupon_date` validation used two nested `if` blocks instead of a combined `and` condition.
- **How it was diagnosed:** Running `python -m ruff check src tests` immediately flagged lines 21, 35, 76, 97, 103–104, and 124.
- **How it was fixed:** Wrapped the long docstrings and `ValueError` strings across lines within 100 characters and combined the nested `if` condition using `and`, then re-ran `ruff check src tests` to confirm 0 errors.

