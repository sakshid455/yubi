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
