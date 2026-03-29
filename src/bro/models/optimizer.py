"""
Portfolio Optimizer.
=====================

Minimises a composite objective:

    obj(alpha) = P(dr < 0; alpha) - lambda * E[r_p(alpha)]

where lambda = return_penalty controls the trade-off between
pure risk minimisation (lambda=0) and return-seeking (lambda>0).

All model improvements (Student-t, EWMA, Ledoit-Wolf) are
wired through PipelineConfig and applied transparently.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from tqdm import tqdm

from bro.config import PipelineConfig
from bro.logger import log
from bro.models.covariance import estimate_covariance
from bro.models.risk import (
    underperformance_probability,
    mc_underperformance_probability,
    conditional_expected_loss,
    _fit_student_t_df,
)


@dataclass
class OptimisationResult:
    weights: np.ndarray
    risk: float                     # P(dr < 0)
    objective: float                # composite objective value
    expected_return: float          # annualised E[r_p]
    expected_excess: np.ndarray     # dR vector
    cov_excess: np.ndarray          # Sigma
    cvar: float
    student_t_df: float             # fitted or fixed df
    converged: bool
    n_iterations: int
    asset_names: List[str]
    benchmark_names: List[str]


def _compute_dr_stats(
    asset_ret: np.ndarray,
    bench_ret: np.ndarray,
    weights: np.ndarray,
    cfg: PipelineConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute dR and Sigma for given weights using configured estimator."""
    T = asset_ret.shape[0]
    port_ret = asset_ret @ weights
    dr = port_ret[:, None] - bench_ret

    start = max(0, T - cfg.estimation_window)
    dr_w = dr[start:]

    dR = np.mean(dr_w, axis=0) * cfg.horizon

    Sigma = estimate_covariance(
        dr_w,
        use_ewma=cfg.use_ewma_cov,
        ewma_halflife=cfg.ewma_halflife,
        use_lw=cfg.use_ledoit_wolf,
    ) * cfg.horizon

    return dR, Sigma


def _objective(
    weights: np.ndarray,
    asset_ret: np.ndarray,
    bench_ret: np.ndarray,
    cfg: PipelineConfig,
    fitted_df: float,
) -> float:
    """
    Composite objective: P(dr<0) - lambda * E[r_p].

    The return penalty incentivises the optimizer to seek returns
    while still minimising benchmark-relative risk.
    """
    dR, Sigma = _compute_dr_stats(asset_ret, bench_ret, weights, cfg)

    if cfg.use_mc_objective:
        prob = mc_underperformance_probability(
            dR, Sigma,
            n_samples=cfg.mc_objective_samples,
            use_student_t=cfg.use_student_t,
            student_t_df=fitted_df,
        )
    else:
        prob = underperformance_probability(
            dR, Sigma,
            use_student_t=cfg.use_student_t,
            student_t_df=fitted_df,
        )

    # Expected portfolio return (annualised)
    T = asset_ret.shape[0]
    start = max(0, T - cfg.estimation_window)
    port_mean = np.mean(asset_ret[start:] @ weights) * cfg.annualisation_factor

    return prob - cfg.return_penalty * port_mean


def _run_single(
    x0: np.ndarray,
    asset_ret: np.ndarray,
    bench_ret: np.ndarray,
    n_assets: int,
    cfg: PipelineConfig,
    fitted_df: float,
) -> tuple[np.ndarray, float, bool, int]:
    res = minimize(
        _objective,
        x0,
        args=(asset_ret, bench_ret, cfg, fitted_df),
        method=cfg.optimizer_method,
        bounds=[(0.0, 1.0)] * n_assets,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
        options={"maxiter": cfg.optimizer_maxiter, "ftol": cfg.optimizer_tol},
    )
    return res.x, res.fun, res.success, res.nit


def optimise_portfolio(
    daily_returns: pd.DataFrame,
    cfg: PipelineConfig,
    *,
    n_starts: int | None = None,
    asset_tickers: List[str] | None = None,
    benchmark_tickers: List[str] | None = None,
    seed: int = 42,
) -> OptimisationResult:
    """Find the portfolio with minimum composite objective."""
    assets = asset_tickers or cfg.asset_tickers
    benchmarks = benchmark_tickers or cfg.benchmark_tickers
    n_starts = n_starts or cfg.n_random_starts

    avail_a = [t for t in assets if t in daily_returns.columns]
    avail_b = [t for t in benchmarks if t in daily_returns.columns]
    n = len(avail_a)

    asset_arr = daily_returns[avail_a].values
    bench_arr = daily_returns[avail_b].values

    # Auto-fit Student-t df if requested
    fitted_df = cfg.student_t_df
    if cfg.use_student_t and fitted_df <= 0:
        # Fit on equal-weight excess returns
        ew = np.ones(n) / n
        port_ret = asset_arr @ ew
        dr = port_ret[:, None] - bench_arr
        dr_w = dr[-cfg.estimation_window:]
        fitted_df = _fit_student_t_df(dr_w)
        log.info("Auto-fitted Student-t df = %.1f", fitted_df)

    # Generate starting points
    rng = np.random.default_rng(seed)
    starts = [np.ones(n) / n]
    vols = asset_arr[-cfg.estimation_window:].std(axis=0)
    inv_vol = 1.0 / (vols + 1e-8)
    starts.append(inv_vol / inv_vol.sum())
    for _ in range(max(0, n_starts - 2)):
        starts.append(rng.dirichlet(np.ones(n)))

    # Multi-start search
    best_w, best_f = starts[0], np.inf
    best_ok, best_nit = False, 0

    for x0 in tqdm(starts, desc="Multi-start optimisation", leave=False):
        w, f, ok, nit = _run_single(x0, asset_arr, bench_arr, n, cfg, fitted_df)
        if f < best_f:
            best_w, best_f, best_ok, best_nit = w, f, ok, nit

    # Final statistics
    dR, Sigma = _compute_dr_stats(asset_arr, bench_arr, best_w, cfg)

    risk = underperformance_probability(
        dR, Sigma,
        use_student_t=cfg.use_student_t,
        student_t_df=fitted_df,
    )

    start_idx = max(0, asset_arr.shape[0] - cfg.estimation_window)
    exp_ret = float(np.mean(asset_arr[start_idx:] @ best_w) * cfg.annualisation_factor)

    cvar = conditional_expected_loss(
        dR, Sigma, cfg.mc_simulations,
        use_student_t=cfg.use_student_t,
        student_t_df=fitted_df,
    )

    return OptimisationResult(
        weights=best_w,
        risk=risk,
        objective=best_f,
        expected_return=exp_ret,
        expected_excess=dR,
        cov_excess=Sigma,
        cvar=cvar,
        student_t_df=fitted_df,
        converged=best_ok,
        n_iterations=best_nit,
        asset_names=avail_a,
        benchmark_names=avail_b,
    )
