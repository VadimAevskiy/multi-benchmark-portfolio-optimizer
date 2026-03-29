@echo off
setlocal EnableDelayedExpansion

echo.
echo  ============================================================
echo   Benchmark-Relative Risk Optimizer
echo   Windows Setup and Run
echo  ============================================================
echo.

:: ── Check Python ────────────────────────────────────────────────
where python >nul 2>&1
if %errorlevel% neq 0 (
    echo  [ERROR] Python not found on PATH.
    echo  Please install Python 3.10+ from https://www.python.org/downloads/
    echo  Make sure to check "Add Python to PATH" during installation.
    pause
    exit /b 1
)

for /f "tokens=2 delims= " %%v in ('python --version 2^>^&1') do set PYVER=%%v
echo  Found Python %PYVER%

:: ── Create virtual environment ──────────────────────────────────
if not exist ".venv\Scripts\activate.bat" (
    echo.
    echo  [1/3] Creating virtual environment...
    python -m venv .venv
    if %errorlevel% neq 0 (
        echo  [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo        Done.
) else (
    echo  [1/3] Virtual environment already exists.
)

:: ── Install dependencies ────────────────────────────────────────
echo.
echo  [2/3] Installing dependencies (this may take a minute)...
call .venv\Scripts\activate.bat
pip install --upgrade pip >nul 2>&1
pip install -e ".[dev]"
if %errorlevel% neq 0 (
    echo  [ERROR] Failed to install dependencies.
    pause
    exit /b 1
)
echo        Done.

:: ── Run the pipeline ────────────────────────────────────────────
echo.
echo  [3/3] Running the full pipeline...
echo.
python -m bro %*

echo.
echo  ============================================================
echo   Complete!  Results are in the "outputs" folder.
echo  ============================================================
echo.

:: Open the outputs folder in Explorer
if exist "outputs\report.pdf" (
    echo  Opening report...
    start "" "outputs\report.pdf"
)

pause
