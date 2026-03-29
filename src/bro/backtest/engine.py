"""
Backtesting Engine.
====================

Rolling-window out-of-sample backtest with enriched performance metrics
designed to demonstrate the model's purpose: avoiding simultaneous
underperformance against all benchmarks.

Key metrics beyond standard Sharpe/drawdown:
  - Worst-case avoidance rate: how often does the portfolio avoid being
    the single worst performer across all benchmarks
  - Per-benchmark outperformance rate (quarterly)
  - Simultaneous underperformance frequency (the realised version of
    P(dr<0))
  - Omega ratio, Ulcer index, tail ratio
  - Risk-adjusted comparison table vs each benchmark
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd
from tqdm import tqdm

from bro.config import PipelineConfig
from bro.logger import log
from bro.models.optimizer import optimise_portfolio, OptimisationResult


@dataclass
class BacktestResult:
    portfolio_returns: pd.Series
    benchmark_returns: pd.DataFrame
    weight_history: pd.DataFrame
    risk_history: pd.Series
    rebalance_dates: List[pd.Timestamp]
    optimisations: List[OptimisationResult]
    metrics: Dict[str, float] = field(default_factory=dict)
    benchmark_comparison: pd.DataFrame = field(default_factory=pd.DataFrame)


def compute_metrics(
    port_ret: pd.Series,
    bench_ret: pd.DataFrame,
    ann: int = 252,
    confidence: float = 0.95,
    horizon: int = 63,
) -> tuple[Dict[str, float], pd.DataFrame]:
    """
    Compute standard + benchmark-relative metrics.

    Returns
    -------
    metrics : dict
    comparison : DataFrame
        Per-benchmark comparison table.
    """
    mu = port_ret.mean() * ann
    sigma = port_ret.std() * np.sqrt(ann)
    sharpe = mu / sigma if sigma > 0 else 0.0

    cumret = (1 + port_ret).cumprod()
    peak = cumret.cummax()
    dd = (cumret - peak) / peak
    max_dd = dd.min()

    alpha_pct = 1.0 - confidence
    var = np.percentile(port_ret, alpha_pct * 100)
    cvar = port_ret[port_ret <= var].mean() if (port_ret <= var).any() else var

    calmar = mu / abs(max_dd) if max_dd != 0 else 0.0

    downside = port_ret[port_ret < 0]
    down_std = downside.std() * np.sqrt(ann) if len(downside) > 0 else 1e-8
    sortino = mu / down_std

    # Omega ratio (threshold = 0)
    gains = port_ret[port_ret > 0].sum()
    losses = -port_ret[port_ret < 0].sum()
    omega = gains / losses if losses > 0 else float("inf")

    # Tail ratio: 95th percentile / abs(5th percentile)
    p95 = np.percentile(port_ret, 95)
    p5 = np.percentile(port_ret, 5)
    tail_ratio = p95 / abs(p5) if abs(p5) > 1e-10 else float("inf")

    # Ulcer index (root mean squared drawdown)
    ulcer = np.sqrt(np.mean(dd ** 2))

    # ---- Benchmark-relative metrics ----

    # Per-benchmark quarterly outperformance rate
    quarterly_port = port_ret.resample("QE").apply(lambda x: (1 + x).prod() - 1)
    per_bench_outperf = {}
    for col in bench_ret.columns:
        quarterly_bench = bench_ret[col].resample("QE").apply(lambda x: (1 + x).prod() - 1)
        common = quarterly_port.index.intersection(quarterly_bench.index)
        if len(common) > 0:
            rate = float((quarterly_port.loc[common] > quarterly_bench.loc[common]).mean())
            per_bench_outperf[col] = rate

    # Simultaneous underperformance frequency (non-overlapping windows)
    n_windows = len(port_ret) // horizon
    simul_underperf = 0
    for i in range(n_windows):
        s = i * horizon
        e = s + horizon
        port_cum = port_ret.iloc[s:e].sum()
        bench_cum = bench_ret.iloc[s:e].sum()
        if np.all(port_cum < bench_cum.values):
            simul_underperf += 1
    simul_freq = simul_underperf / n_windows if n_windows > 0 else 0.0

    # Worst-case avoidance: how often does the portfolio avoid being
    # the single worst performer
    all_returns = bench_ret.copy()
    all_returns["Portfolio"] = port_ret
    quarterly_all = all_returns.resample("QE").apply(lambda x: (1 + x).prod() - 1)
    worst_per_quarter = quarterly_all.idxmin(axis=1)
    portfolio_is_worst = (worst_per_quarter == "Portfolio").mean()
    worst_avoidance = 1.0 - portfolio_is_worst

    # Information ratio vs SPY
    ir = np.nan
    if "SPY" in bench_ret.columns:
        te = (port_ret - bench_ret["SPY"]).std() * np.sqrt(ann)
        excess = (port_ret.mean() - bench_ret["SPY"].mean()) * ann
        ir = excess / te if te > 0 else 0.0

    avg_bench = bench_ret.mean(axis=1)
    hit_rate = float((port_ret > avg_bench).mean())

    metrics = {
        "Annualised Return": mu,
        "Annualised Volatility": sigma,
        "Sharpe Ratio": sharpe,
        "Sortino Ratio": sortino,
        "Max Drawdown": max_dd,
        "Calmar Ratio": calmar,
        "Omega Ratio": omega,
        "Tail Ratio": tail_ratio,
        "Ulcer Index": ulcer,
        "VaR (95%)": var,
        "CVaR (95%)": cvar,
        "Hit Rate vs Avg Benchmark": hit_rate,
        "Information Ratio vs SPY": ir,
        "Worst-Case Avoidance Rate": worst_avoidance,
        "Simul. Underperformance Freq.": simul_freq,
    }
    # Add per-benchmark outperformance rates
    for b, rate in per_bench_outperf.items():
        metrics[f"Quarterly Outperf. vs {b}"] = rate

    # Build comparison table
    comp_rows = []
    for col in bench_ret.columns:
        b_mu = bench_ret[col].mean() * ann
        b_sigma = bench_ret[col].std() * np.sqrt(ann)
        b_sharpe = b_mu / b_sigma if b_sigma > 0 else 0.0
        b_cum = (1 + bench_ret[col]).cumprod()
        b_dd = ((b_cum - b_cum.cummax()) / b_cum.cummax()).min()
        comp_rows.append({
            "Name": col,
            "Ann. Return": b_mu,
            "Ann. Vol": b_sigma,
            "Sharpe": b_sharpe,
            "Max DD": b_dd,
        })
    comp_rows.append({
        "Name": "PORTFOLIO",
        "Ann. Return": mu,
        "Ann. Vol": sigma,
        "Sharpe": sharpe,
        "Max DD": max_dd,
    })
    comparison = pd.DataFrame(comp_rows).set_index("Name")

    return metrics, comparison


def run_backtest(
    daily_returns: pd.DataFrame,
    cfg: PipelineConfig,
) -> BacktestResult:
    avail_a = [t for t in cfg.asset_tickers if t in daily_returns.columns]
    avail_b = [t for t in cfg.benchmark_tickers if t in daily_returns.columns]
    T = len(daily_returns)
    dates = daily_returns.index
    hp = cfg.backtest_holding

    rebal_indices = list(range(cfg.backtest_warmup, T - hp, hp))
    log.info("Backtest: %d rebalancing periods, holding = %d days", len(rebal_indices), hp)

    weight_records: list[dict] = []
    risk_records: list[float] = []
    rebal_dates: list[pd.Timestamp] = []
    opts: list[OptimisationResult] = []
    ret_pieces: list[pd.Series] = []

    for idx in tqdm(rebal_indices, desc="Backtesting"):
        data_slice = daily_returns.iloc[: idx + 1]
        try:
            result = optimise_portfolio(
                data_slice, cfg,
                n_starts=cfg.backtest_starts,
                asset_tickers=avail_a,
                benchmark_tickers=avail_b,
            )
        except Exception as exc:
            log.warning("Optimisation failed at %s: %s", dates[idx], exc)
            continue

        rebal_dates.append(dates[idx])
        opts.append(result)
        risk_records.append(result.risk)
        w_dict = dict(zip(result.asset_names, result.weights))
        weight_records.append(w_dict)

        oos = daily_returns[avail_a].iloc[idx + 1 : idx + 1 + hp]
        w_vec = np.array([w_dict.get(t, 0.0) for t in avail_a])
        ret_pieces.append(pd.Series(oos.values @ w_vec, index=oos.index))

    if not ret_pieces:
        log.warning("No backtest periods completed.")
        return BacktestResult(
            portfolio_returns=pd.Series(dtype=float, name="Portfolio"),
            benchmark_returns=pd.DataFrame(),
            weight_history=pd.DataFrame(),
            risk_history=pd.Series(dtype=float, name="P(dr<0)"),
            rebalance_dates=[],
            optimisations=[],
            metrics={},
            benchmark_comparison=pd.DataFrame(),
        )

    portfolio_returns = pd.concat(ret_pieces)
    portfolio_returns = portfolio_returns[~portfolio_returns.index.duplicated(keep="first")]
    portfolio_returns.name = "Portfolio"

    bench_oos = daily_returns[avail_b].loc[portfolio_returns.index]
    weight_df = pd.DataFrame(weight_records, index=rebal_dates).fillna(0.0)
    risk_s = pd.Series(risk_records, index=rebal_dates, name="P(dr<0)")

    metrics, comparison = compute_metrics(
        portfolio_returns, bench_oos, cfg.annualisation_factor,
        cfg.confidence_level, cfg.horizon,
    )

    return BacktestResult(
        portfolio_returns=portfolio_returns,
        benchmark_returns=bench_oos,
        weight_history=weight_df,
        risk_history=risk_s,
        rebalance_dates=rebal_dates,
        optimisations=opts,
        metrics=metrics,
        benchmark_comparison=comparison,
    )
