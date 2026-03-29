"""
Synthetic Market Data Generator.
=================================

Produces realistic multi-asset prices and returns via correlated
geometric Brownian motion with GARCH-like stochastic volatility and
Markov regime switching (bull/bear).

Properties preserved:
    * Cross-asset correlations (equities correlated, bonds anti-correlated)
    * Fat tails via stochastic volatility
    * Regime shifts (~10 % of days in "crisis" mode)
    * Asset-class-specific return and volatility profiles

Used automatically when Yahoo Finance is unreachable.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from bro.config import PipelineConfig, AssetSpec
from bro.logger import log

# Annualised return / vol by asset class
_CLASS_PARAMS: Dict[str, Dict[str, float]] = {
    "Equity":    {"mu": 0.08, "vol": 0.20, "crisis_mu": -0.15, "crisis_vol": 0.40},
    "Bond":      {"mu": 0.03, "vol": 0.05, "crisis_mu":  0.05, "crisis_vol": 0.08},
    "Commodity": {"mu": 0.04, "vol": 0.18, "crisis_mu": -0.05, "crisis_vol": 0.30},
    "Cash":      {"mu": 0.02, "vol": 0.005,"crisis_mu":  0.015,"crisis_vol": 0.005},
    "Currency":  {"mu": 0.00, "vol": 0.08, "crisis_mu": -0.02, "crisis_vol": 0.12},
}

_BENCH_CLASS: Dict[str, str] = {
    "SPY": "Equity", "EFA": "Equity", "AGG": "Bond",
    "IEAC.L": "Bond", "GLD": "Commodity", "BIL": "Cash",
}


def generate_synthetic_data(
    cfg: PipelineConfig,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate synthetic prices and returns for the full universe.

    Parameters
    ----------
    cfg : PipelineConfig
    seed : int

    Returns
    -------
    prices, returns : tuple of DataFrame
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(cfg.data_start, cfg.data_end)
    T = len(dates)

    tickers = cfg.all_tickers
    N = len(tickers)
    class_map = _build_class_map(cfg)

    # Per-ticker parameters (daily scale)
    mus          = np.array([_CLASS_PARAMS[class_map[t]]["mu"]  / 252 for t in tickers])
    vols         = np.array([_CLASS_PARAMS[class_map[t]]["vol"] / 252**0.5 for t in tickers])
    crisis_mus   = np.array([_CLASS_PARAMS[class_map[t]]["crisis_mu"]  / 252 for t in tickers])
    crisis_vols  = np.array([_CLASS_PARAMS[class_map[t]]["crisis_vol"] / 252**0.5 for t in tickers])

    corr = _build_correlation(tickers, class_map, rng)
    L = np.linalg.cholesky(corr)

    regime = _generate_regimes(T, rng)
    Z = rng.standard_normal((T, N)) @ L.T

    # GARCH(1,1)-like conditional variance
    h = np.ones((T, N))
    for t in range(1, T):
        h[t] = 0.94 * h[t - 1] + 0.05 * Z[t - 1] ** 2 + 0.01

    # Combine regimes
    ret = np.where(
        regime[:, None] == 1,
        crisis_mus + crisis_vols * np.sqrt(h) * Z,
        mus + vols * np.sqrt(h) * Z,
    )
    ret += rng.normal(0, 0.001, (T, N))  # idiosyncratic noise

    prices_arr = 100.0 * np.cumprod(1 + ret, axis=0)
    prices  = pd.DataFrame(prices_arr, index=dates, columns=tickers)
    returns = pd.DataFrame(ret, index=dates, columns=tickers)

    log.info(
        "Synthetic data: %d days x %d assets, %.1f%% crisis days",
        T, N, regime.mean() * 100,
    )
    return prices, returns


# ── Internals ─────────────────────────────────────────────────────────

def _build_class_map(cfg: PipelineConfig) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for a in cfg.assets:
        mapping[a.ticker] = a.asset_class
    for b in cfg.benchmarks:
        mapping[b.ticker] = _BENCH_CLASS.get(b.ticker, "Equity")
    return mapping


def _build_correlation(
    tickers: list[str],
    class_map: Dict[str, str],
    rng: np.random.Generator,
) -> np.ndarray:
    """Block-structured correlation with perturbation, forced PD."""
    N = len(tickers)
    corr = np.eye(N)
    for i in range(N):
        for j in range(i + 1, N):
            ci, cj = class_map[tickers[i]], class_map[tickers[j]]
            if ci == cj:
                rho = 0.65
            elif {ci, cj} == {"Equity", "Bond"}:
                rho = -0.20
            elif "Cash" in (ci, cj):
                rho = 0.05
            else:
                rho = 0.15
            rho += rng.uniform(-0.10, 0.10)
            corr[i, j] = corr[j, i] = np.clip(rho, -0.9, 0.9)

    # Force positive-definite via eigenvalue floor
    vals, vecs = np.linalg.eigh(corr)
    vals = np.maximum(vals, 0.01)
    corr = vecs @ np.diag(vals) @ vecs.T
    d = np.sqrt(np.diag(corr))
    corr = corr / np.outer(d, d)
    np.fill_diagonal(corr, 1.0)
    return corr


def _generate_regimes(T: int, rng: np.random.Generator) -> np.ndarray:
    """Binary regime indicator: 0 = normal, 1 = crisis."""
    regime = np.zeros(T, dtype=np.int32)
    t = 0
    while t < T:
        if rng.random() < 0.001:
            length = rng.integers(40, 200)
            regime[t : t + length] = 1
            t += length
        else:
            t += 1
    return regime
