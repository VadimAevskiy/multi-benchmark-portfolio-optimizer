"""
Configuration.
==============

All tuneable parameters live here as frozen dataclasses.  Nothing is
hard-coded in the computational modules; every function receives what
it needs through its arguments or through a ``PipelineConfig`` instance.
"""

from __future__ import annotations

import multiprocessing
import os
from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class AssetSpec:
    ticker: str
    name: str
    asset_class: str  # Equity | Bond | Commodity | Cash | Currency
    region: str       # US | Europe | Global


@dataclass(frozen=True)
class BenchmarkSpec:
    ticker: str
    name: str
    category: str


DEFAULT_ASSETS: List[AssetSpec] = [
    AssetSpec("AAPL",   "Apple Inc.",             "Equity",    "US"),
    AssetSpec("MSFT",   "Microsoft Corp.",        "Equity",    "US"),
    AssetSpec("JPM",    "JPMorgan Chase",         "Equity",    "US"),
    AssetSpec("XOM",    "Exxon Mobil",            "Equity",    "US"),
    AssetSpec("SAN.PA", "Sanofi SA",              "Equity",    "Europe"),
    AssetSpec("SIE.DE", "Siemens AG",             "Equity",    "Europe"),
    AssetSpec("SHEL.L", "Shell plc",              "Equity",    "Europe"),
    AssetSpec("AGG",    "iShares US Agg Bond",    "Bond",      "US"),
    AssetSpec("TLT",    "iShares 20+ Yr Treasury","Bond",      "US"),
    AssetSpec("IEAC.L", "iShares EUR Corp Bond",  "Bond",      "Europe"),
    AssetSpec("LQD",    "iShares IG Corp Bond",   "Bond",      "US"),
    AssetSpec("GLD",    "SPDR Gold Shares",       "Commodity", "Global"),
    AssetSpec("BIL",    "SPDR 1-3M T-Bill",       "Cash",      "US"),
    AssetSpec("FXE",    "Invesco Euro ETF",        "Currency",  "Europe"),
    AssetSpec("UUP",    "Invesco USD Index",       "Currency",  "US"),
]

DEFAULT_BENCHMARKS: List[BenchmarkSpec] = [
    BenchmarkSpec("SPY",    "S&P 500 ETF",           "US Equities"),
    BenchmarkSpec("EFA",    "iShares MSCI EAFE",     "Int'l Equities"),
    BenchmarkSpec("AGG",    "iShares US Agg Bond",   "US Bonds"),
    BenchmarkSpec("IEAC.L", "iShares EUR Corp Bond", "EUR Bonds"),
    BenchmarkSpec("GLD",    "SPDR Gold Shares",      "Commodities"),
    BenchmarkSpec("BIL",    "SPDR 1-3M T-Bill",      "Cash/Overnight"),
]


@dataclass(frozen=True)
class PipelineConfig:
    """
    Single source of truth for every tuneable parameter.

    All fields have sensible defaults; override any subset::

        cfg = PipelineConfig(horizon=126, use_student_t=False)
    """

    # ---- Data ----
    data_start: str = "2010-01-01"
    data_end: str = "2025-03-28"

    # ---- Estimation ----
    estimation_window: int = 252
    horizon: int = 63
    annualisation_factor: int = 252

    # ---- Risk model ----
    confidence_level: float = 0.95
    mc_simulations: int = 500_000

    # ---- Model improvements (all tuneable, new defaults ON) ----
    use_student_t: bool = True        # Student-t marginals instead of Gaussian
    student_t_df: float = 5.0         # degrees of freedom (0 = auto-fit from data)
    use_mc_objective: bool = False     # MC estimate as objective (slower but honest)
    mc_objective_samples: int = 50_000 # samples per objective eval when MC mode on
    return_penalty: float = 0.5       # lambda in obj = P(dr<0) - lambda*E[r_p]
    use_ewma_cov: bool = True         # exponentially weighted covariance
    ewma_halflife: int = 63           # EWMA half-life in trading days
    use_ledoit_wolf: bool = True      # Ledoit-Wolf shrinkage on Sigma

    # ---- Optimiser ----
    optimizer_method: str = "SLSQP"
    optimizer_maxiter: int = 500
    optimizer_tol: float = 1e-10
    n_random_starts: int = 10
    backtest_starts: int = 3

    # ---- Backtest ----
    backtest_holding: int = 252
    backtest_warmup: int = 756

    # ---- Parallelism ----
    n_cores: int = field(default_factory=lambda: max(1, multiprocessing.cpu_count() - 1))

    # ---- Universes ----
    assets: List[AssetSpec] = field(default_factory=lambda: list(DEFAULT_ASSETS))
    benchmarks: List[BenchmarkSpec] = field(default_factory=lambda: list(DEFAULT_BENCHMARKS))

    # ---- Paths ----
    output_dir: str = "outputs"

    @property
    def asset_tickers(self) -> List[str]:
        return [a.ticker for a in self.assets]

    @property
    def benchmark_tickers(self) -> List[str]:
        return [b.ticker for b in self.benchmarks]

    @property
    def all_tickers(self) -> List[str]:
        return sorted(set(self.asset_tickers + self.benchmark_tickers))

    def ensure_output_dir(self) -> str:
        os.makedirs(self.output_dir, exist_ok=True)
        return self.output_dir
