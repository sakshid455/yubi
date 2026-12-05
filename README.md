# High-Precision Bond Pricing Engine

## Overview

## Quick Start

### Linux / macOS (`make`)

- `make run` — Run the end-to-end pricing demo (`PYTHONPATH=src python -m bondengine`).
- `make test` — Run the test suite (`PYTHONPATH=src python -m pytest`).
- `make bench` — Run benchmarks (`PYTHONPATH=src python -m bench`).
- `make lint` — Run linter checks (`python -m ruff check src tests bench`).
- `make docker` — Build and run the offline container (`docker build` + `docker run --rm --network none`).

### Windows (PowerShell)

Use [scripts/run.ps1](scripts/run.ps1) or run the commands directly:

- `make run` -> `.\scripts\run.ps1 run` (or `$env:PYTHONPATH="src"; python -m bondengine`)
- `make test` -> `.\scripts\run.ps1 test` (or `$env:PYTHONPATH="src"; python -m pytest`)
- `make bench` -> `.\scripts\run.ps1 bench` (or `$env:PYTHONPATH="src"; python -m bench`)
- `make lint` -> `.\scripts\run.ps1 lint` (or `python -m ruff check src tests bench`)
- `make docker` -> `.\scripts\run.ps1 docker`

## Architecture

## CLI Options (`python -m bondengine`)

- `--portfolio PATH` — Portfolio JSON path (default: `data/sample_portfolio.json`)
- `--curve PATH` — Market par-curve CSV path (default: `data/market_curve.csv`)
- `--order-book PATH` — Order-book CSV path (default: `data/sample_order_book.csv`)
- `--output-dir PATH` — Output directory for `portfolio_results.csv` and `summary.json` (default: `out`)
- `--generate N` — Generate a seeded synthetic portfolio of `N` bonds instead of reading `--portfolio`
- `--seed INT` — RNG seed for `--generate` and batch benchmark (default: `42`)
- `--n INT` — Batch benchmark size (default: `2000`, or `BONDENGINE_DEMO_N`)

## Portfolio JSON Schema

Each portfolio JSON file contains a top-level `settlement_date` (`YYYY-MM-DD`) and a `bonds` array.
Each entry in `bonds` specifies `yield` (decimal string), optional `compounding` (`"periodic"`, `"annual"`, or `"continuous"`, default `"periodic"`), and `termsheet` (validated by `TermSheet.from_dict`).

Minimal example:

```json
{
  "settlement_date": "2026-06-15",
  "bonds": [
    {
      "yield": "0.0525",
      "compounding": "periodic",
      "termsheet": {
        "isin": "US0000000001",
        "name": "Example 5Y Semi 30/360",
        "face_value": "1000",
        "issue_date": "2024-01-15",
        "maturity_date": "2029-01-15",
        "coupon_rate": "0.045",
        "frequency": 2,
        "day_count": "30/360 US",
        "business_day_convention": "FOLLOWING",
        "calendar": "WEEKEND_ONLY"
      }
    }
  ]
}
```
