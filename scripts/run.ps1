param(
    [Parameter(Position = 0)]
    [ValidateSet("run", "test", "bench", "lint", "docker")]
    [string]$Target = "run"
)

$ErrorActionPreference = "Stop"
$Python = if (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } else { "python" }
$env:PYTHONPATH = "src"

switch ($Target) {
    "run" {
        & $Python -m bondengine
    }
    "test" {
        & $Python -m pytest
    }
    "bench" {
        & $Python -m bench
    }
    "lint" {
        & $Python -m ruff check src tests bench
    }
    "docker" {
        docker build -t bondengine:latest .
        docker run --rm --network none bondengine:latest
    }
}
