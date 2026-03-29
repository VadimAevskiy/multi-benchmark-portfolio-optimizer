"""
Model Validation.
==================

Statistical diagnostics that assess how well the multivariate-normal
assumption holds and whether the analytical formula agrees with
brute-force Monte Carlo:

1. **Normality** -- Jarque-Bera and Shapiro-Wilk on each excess-return
   series.
2. **Stationarity** -- Augmented Dickey-Fuller on each series.
3. **Conditioning** -- Condition number of Sigma.
4. **MC cross-check** -- Analytical vs simulated P(dr < 0).
5. **Realised frequency** -- Out-of-sample hit rate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from bro.config import PipelineConfig
from bro.logger import log
from bro.models.risk import underperformance_probability


@dataclass
class ValidationReport:
    """Typed container for all diagnostics."""

    normality_tests: pd.DataFrame
    stationarity_tests: pd.DataFrame
    condition_number: float
    mc_vs_analytical: Dict[str, float]
    realised_frequency: Optional[float]


# ── Public entry point ────────────────────────────────────────────────

def run_validation(
    daily_returns: pd.DataFrame,
    weights: np.ndarray,
    asset_tickers: List[str],
    benchmark_tickers: List[str],
    cfg: PipelineConfig,
) -> ValidationReport:
    """
    Run the full validation suite.

    Parameters
    ----------
    daily_returns : DataFrame
    weights : ndarray (n_assets,)
    asset_tickers, benchmark_tickers : list[str]
    cfg : PipelineConfig

    Returns
    -------
    ValidationReport
    """
    avail_a = [t for t in asset_tickers if t in daily_returns.columns]
    avail_b = [t for t in benchmark_tickers if t in daily_returns.columns]

    w = weights[: len(avail_a)]
    w = w / w.sum()

    asset_arr = daily_returns[avail_a].values
    bench_arr = daily_returns[avail_b].values

    port_ret = asset_arr @ w
    dr = port_ret[:, None] - bench_arr
    dr_w = dr[-cfg.estimation_window :]

    dR = np.mean(dr_w, axis=0) * cfg.horizon
    Sigma = np.cov(dr_w, rowvar=False) * cfg.horizon

    # 1. Normality
    norm_rows = []
    for k, bname in enumerate(avail_b):
        jb_s, jb_p = stats.jarque_bera(dr_w[:, k])
        sw_s, sw_p = stats.shapiro(
            dr_w[:, k] if len(dr_w[:, k]) <= 5000
            else np.random.default_rng(42).choice(dr_w[:, k], 5000, replace=False)
        )
        norm_rows.append({
            "Benchmark": bname,
            "JB Statistic": float(jb_s),
            "JB p-value": float(jb_p),
            "SW Statistic": float(sw_s),
            "SW p-value": float(sw_p),
            "Normal (5%)": "Yes" if jb_p > 0.05 and sw_p > 0.05 else "No",
        })
    normality_df = pd.DataFrame(norm_rows)

    # 2. Stationarity
    stat_rows = []
    try:
        from statsmodels.tsa.stattools import adfuller
        for k, bname in enumerate(avail_b):
            adf_res = adfuller(dr_w[:, k], autolag="AIC")
            stat_rows.append({
                "Series": f"dr({bname})",
                "ADF Statistic": float(adf_res[0]),
                "ADF p-value": float(adf_res[1]),
                "Stationary (5%)": "Yes" if adf_res[1] < 0.05 else "No",
            })
    except ImportError:
        stat_rows.append({
            "Series": "N/A", "ADF Statistic": np.nan,
            "ADF p-value": np.nan, "Stationary (5%)": "statsmodels missing",
        })
    stationarity_df = pd.DataFrame(stat_rows)

    # 3. Conditioning
    cond = float(np.linalg.cond(Sigma))

    # 4. MC cross-check (use same distribution as the optimizer)
    analytical_p = underperformance_probability(
        dR, Sigma, cfg.use_student_t, cfg.student_t_df,
    )
    rng = np.random.default_rng(42)
    if cfg.use_student_t and cfg.student_t_df > 2:
        # Multivariate t: X = mu + Z * sqrt(df / chi2)
        Z = rng.multivariate_normal(np.zeros_like(dR), Sigma, size=cfg.mc_simulations)
        chi2 = rng.chisquare(cfg.student_t_df, size=(cfg.mc_simulations, 1))
        mc_samples = dR + Z * np.sqrt(cfg.student_t_df / chi2)
    else:
        mc_samples = rng.multivariate_normal(dR, Sigma, size=cfg.mc_simulations)
    mc_p = float(np.mean(np.all(mc_samples < 0, axis=1)))
    mc_dict = {
        "Analytical P(dr<0)": analytical_p,
        "Monte Carlo P(dr<0)": mc_p,
        "Absolute Difference": abs(analytical_p - mc_p),
        "MC Sample Size": cfg.mc_simulations,
    }

    # 5. Realised frequency -- NOTE: this is computed from the LATEST
    #    weights applied to the full history, which is in-sample.
    #    The true out-of-sample frequency is in the backtest metrics
    #    ("Simul. Underperformance Freq.").  We report this in-sample
    #    number only as a sanity check.
    n_windows = dr.shape[0] // cfg.horizon
    underperf = sum(
        1 for i in range(n_windows)
        if np.all(dr[i * cfg.horizon : (i + 1) * cfg.horizon].sum(axis=0) < 0)
    )
    realised = underperf / n_windows if n_windows > 0 else None

    log.info(
        "Validation: cond=%.0f, analytical=%.2e, MC=%.2e, in-sample-freq=%.4f",
        cond, analytical_p, mc_p, realised or 0.0,
    )
    log.info(
        "  NOTE: True out-of-sample frequency is in backtest metrics (Simul. Underperformance Freq.)"
    )

    return ValidationReport(
        normality_tests=normality_df,
        stationarity_tests=stationarity_df,
        condition_number=cond,
        mc_vs_analytical=mc_dict,
        realised_frequency=realised,
    )
