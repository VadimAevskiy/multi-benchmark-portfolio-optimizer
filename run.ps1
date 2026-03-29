# Benchmark-Relative Risk Optimizer - Windows PowerShell Setup & Run
# Usage:  .\run.ps1                      (all defaults)
#         .\run.ps1 --horizon 126        (override parameters)

$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "  ============================================================" -ForegroundColor Cyan
Write-Host "  Benchmark-Relative Risk Optimizer"                            -ForegroundColor Cyan
Write-Host "  Windows PowerShell Setup and Run"                             -ForegroundColor Cyan
Write-Host "  ============================================================" -ForegroundColor Cyan
Write-Host ""

# ── Check Python ─────────────────────────────────────────────────────
$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) {
    Write-Host "  [ERROR] Python not found." -ForegroundColor Red
    Write-Host "  Install Python 3.10+ from https://www.python.org/downloads/"
    Write-Host '  Check "Add Python to PATH" during installation.'
    Read-Host "  Press Enter to exit"
    exit 1
}
$pyver = (python --version 2>&1)
Write-Host "  Found $pyver"

# ── Create venv ──────────────────────────────────────────────────────
if (-not (Test-Path ".venv\Scripts\Activate.ps1")) {
    Write-Host ""
    Write-Host "  [1/3] Creating virtual environment..." -ForegroundColor Yellow
    python -m venv .venv
    Write-Host "        Done."
} else {
    Write-Host "  [1/3] Virtual environment already exists."
}

# ── Install ──────────────────────────────────────────────────────────
Write-Host ""
Write-Host "  [2/3] Installing dependencies..." -ForegroundColor Yellow
& .venv\Scripts\Activate.ps1
pip install --upgrade pip 2>$null | Out-Null
pip install -e ".[dev]"
Write-Host "        Done."

# ── Run ──────────────────────────────────────────────────────────────
Write-Host ""
Write-Host "  [3/3] Running the full pipeline..." -ForegroundColor Yellow
Write-Host ""
python -m bro @args

Write-Host ""
Write-Host "  ============================================================" -ForegroundColor Green
Write-Host "  Complete!  Results are in the 'outputs' folder."             -ForegroundColor Green
Write-Host "  ============================================================" -ForegroundColor Green
Write-Host ""

# Open report if it exists
if (Test-Path "outputs\report.pdf") {
    Start-Process "outputs\report.pdf"
}
