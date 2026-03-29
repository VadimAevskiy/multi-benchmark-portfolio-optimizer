# Benchmark-Relative Risk Optimizer (BRO)

Minimise the probability of **simultaneously underperforming every benchmark** in a given set, using PCA decomposition of the excess-return covariance matrix.

---

## Quickstart

### Windows (recommended)

```
1.  Download and unzip this repository
2.  Double-click  run.bat
```

That is it. The script checks for Python, creates a virtual environment, installs all dependencies, runs the full pipeline, and opens the PDF report when done.

**Alternative (PowerShell):**

```powershell
cd benchmark-risk-optimizer
.\run.ps1
```

**Alternative (manual):**

```cmd
cd benchmark-risk-optimizer
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
python -m bro
```

### macOS / Linux

```bash
cd benchmark-risk-optimizer
make run        # creates .venv, installs deps, runs pipeline
```

Or manually:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m bro
```

### Requirements

| Requirement | Notes |
|---|---|
| **Python >= 3.10** | [Download here](https://www.python.org/downloads/). Check "Add to PATH" during install. |
| **pdflatex** (optional) | Needed only for PDF report compilation. Install [MiKTeX](https://miktex.org/download) on Windows. Without it, the LaTeX source is still generated and all CSV/PNG outputs work normally. |

All Python packages are declared in `pyproject.toml` and installed automatically.

### CLI Options

```
python -m bro --help

  --data-start   Price history start date     (default: 2010-01-01)
  --data-end     Price history end date       (default: 2025-03-28)
  --window       Estimation window, days      (default: 252)
  --horizon      Investment horizon, days     (default: 63)
  --starts       Multi-start initialisations  (default: 10)
  --output-dir   Where to write results       (default: outputs)
```

### Programmatic Usage

```python
from bro.config import PipelineConfig
from bro.pipeline import run_pipeline

cfg = PipelineConfig(horizon=126, n_random_starts=20)
result = run_pipeline(cfg)

print(result.optimisation.risk)          # P(dr < 0)
print(result.backtest.metrics)           # Sharpe, drawdown, etc.
```

---

## What This Project Does

An asset manager faces two kinds of risk: losing money in absolute terms, and *underperforming every available alternative*. This project targets the second kind.

Given K benchmark indices (equities, bonds, commodities, cash, currencies), we define risk as the **joint probability** that the portfolio return falls below every benchmark simultaneously over the investment horizon.

The optimizer finds the portfolio weights that **minimise this probability**, subject to full-investment and long-only constraints.

---

## Project Structure

```
benchmark-risk-optimizer/
    run.bat                 # Windows: double-click to setup + run
    run.ps1                 # Windows: PowerShell alternative
    Makefile                # macOS/Linux: make install / run / test / lint
    pyproject.toml          # packaging, dependencies, tool configs
    README.md               # this file
    METHODOLOGY.md          # full mathematical derivation (paper-style)
    LICENSE                 # MIT
    .gitignore
    src/bro/
        __init__.py         # version
        __main__.py         # CLI entry point (python -m bro)
        config.py           # PipelineConfig (frozen dataclass, no global state)
        logger.py           # structured logging
        pipeline.py         # orchestrator (wires all stages together)
        data/
            loader.py       # Yahoo Finance download + return computation
            synthetic.py    # fallback: regime-switching GBM generator
        models/
            covariance.py   # sample cov (Numba JIT), Ledoit-Wolf shrinkage
            risk.py         # P(dr<0) via PCA decomposition, CVaR via MC
            optimizer.py    # multi-start SLSQP over portfolio weights
        backtest/
            engine.py       # rolling-window OOS backtest + metrics
        validation/
            diagnostics.py  # Jarque-Bera, Shapiro-Wilk, ADF, MC cross-check
        reporting/
            plots.py        # 9 publication-quality matplotlib figures
            report.py       # LaTeX/PDF generation + CSV export
    tests/
        test_core.py        # 14 pytest unit tests
    outputs/                # generated at runtime (gitignored)
```

### Design Principles

| Principle | Implementation |
|---|---|
| **Single Responsibility** | Each module does one thing. `risk.py` computes probabilities; `optimizer.py` finds weights; `engine.py` runs the backtest. |
| **No Global State** | Every function receives a `PipelineConfig` instance or explicit arguments. Nothing is imported from a mutable global. |
| **Immutable Config** | `PipelineConfig`, `AssetSpec`, `BenchmarkSpec` are frozen dataclasses. |
| **Fail-safe Data** | When Yahoo Finance is unreachable, the pipeline silently falls back to a synthetic data generator with realistic statistical properties. |
| **Performance** | Inner loops JIT-compiled via Numba (`@njit`). Vectorised NumPy throughout. |
| **Reproducibility** | Every random operation uses `numpy.random.default_rng` with explicit seeds. |
| **Cross-platform** | Works on Windows, macOS, and Linux. No OS-specific dependencies. |

---

## Outputs

After a run, the `outputs/` folder contains:

| File | Description |
|---|---|
| `report.pdf` | 12+ page academic report with derivations, tables, all figures |
| `report.tex` | LaTeX source (editable, compiles even without the pipeline) |
| `raw_prices.csv` | Daily adjusted close prices |
| `daily_returns.csv` | Daily arithmetic returns |
| `optimal_weights.csv` | Latest optimal portfolio allocation |
| `backtest_metrics.csv` | Sharpe, Sortino, max drawdown, VaR, CVaR, etc. |
| `portfolio_returns.csv` | Out-of-sample daily portfolio returns |
| `weight_history.csv` | Allocation at each rebalancing date |
| `risk_history.csv` | P(dr<0) at each rebalancing date |
| `normality_tests.csv` | Jarque-Bera and Shapiro-Wilk results |
| `stationarity_tests.csv` | Augmented Dickey-Fuller results |
| `*.png` | 9 publication-quality plots |

---

## Development

```bash
# Run tests
python -m pytest tests/ -v

# Or via Makefile (macOS/Linux)
make test
make lint       # ruff + mypy
make clean      # remove outputs and caches
```

---

## References

1. Markowitz, H. (1952). "Portfolio Selection." *The Journal of Finance*, 7(1), 77-91.
2. Ledoit, O. and Wolf, M. (2004). "A well-conditioned estimator for large-dimensional covariance matrices." *J. Multivariate Analysis*, 88(2), 365-411.
3. Jorion, P. (2007). *Value at Risk*. McGraw-Hill, 3rd ed.
4. McNeil, A.J. et al. (2015). *Quantitative Risk Management*. Princeton UP.

See [METHODOLOGY.md](METHODOLOGY.md) for the full mathematical derivation.

---

## License

MIT
