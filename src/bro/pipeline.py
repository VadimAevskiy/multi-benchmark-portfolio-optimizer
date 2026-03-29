"""Pipeline Orchestrator."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd

from bro.backtest.engine import BacktestResult, run_backtest
from bro.config import PipelineConfig
from bro.data.loader import load_market_data
from bro.logger import log
from bro.models.optimizer import OptimisationResult, optimise_portfolio
from bro.reporting.plots import generate_all_plots
from bro.reporting.report import (
    export_csvs,
    generate_report,
    generate_methodology_pdf,
    generate_executive_summary,
)
from bro.validation.diagnostics import ValidationReport, run_validation


@dataclass
class PipelineResult:
    daily_returns: pd.DataFrame
    optimisation: OptimisationResult
    backtest: BacktestResult
    validation: ValidationReport
    plot_paths: Dict[str, str]
    report_path: str
    elapsed_seconds: float


def _banner(step, total, msg):
    log.info("=" * 60)
    log.info("  STEP %d / %d : %s", step, total, msg)
    log.info("=" * 60)


def run_pipeline(cfg: PipelineConfig | None = None) -> PipelineResult:
    cfg = cfg or PipelineConfig()
    out = cfg.ensure_output_dir()
    t0 = time.perf_counter()

    log.info("Model: Student-t=%s (df=%s), EWMA=%s (hl=%d), LW=%s, return_penalty=%.2f",
             cfg.use_student_t, "auto" if cfg.student_t_df <= 0 else f"{cfg.student_t_df:.0f}",
             cfg.use_ewma_cov, cfg.ewma_halflife, cfg.use_ledoit_wolf, cfg.return_penalty)

    _banner(1, 6, "Loading Market Data")
    _, daily_returns = load_market_data(cfg)
    avail_a = [t for t in cfg.asset_tickers if t in daily_returns.columns]
    avail_b = [t for t in cfg.benchmark_tickers if t in daily_returns.columns]
    log.info("Assets: %d | Benchmarks: %d | Days: %d", len(avail_a), len(avail_b), len(daily_returns))

    _banner(2, 6, "Portfolio Optimisation")
    opt = optimise_portfolio(daily_returns, cfg)
    log.info("P(dr<0)=%.2e | CEL=%.4f | E[r]=%.2f%% | t-df=%.1f",
             opt.risk, opt.cvar, opt.expected_return * 100, opt.student_t_df)
    for i in np.argsort(-opt.weights)[:6]:
        if opt.weights[i] < 1e-4: break
        log.info("  %s  %.2f%%", opt.asset_names[i], opt.weights[i] * 100)

    _banner(3, 6, "Rolling-Window Backtest")
    bt = run_backtest(daily_returns, cfg)
    for k, v in bt.metrics.items():
        if any(x in k for x in ["Return", "Volatility", "Drawdown", "Rate", "Freq"]):
            log.info("  %-35s %8.2f%%", k, v * 100)
        else:
            log.info("  %-35s %8.4f", k, v)

    _banner(4, 6, "Model Validation")
    val = run_validation(daily_returns, opt.weights, avail_a, avail_b, cfg)

    _banner(5, 6, "Generating Plots")
    plot_paths = generate_all_plots(bt, opt, daily_returns, out)
    for name, path in plot_paths.items():
        log.info("  %-30s %s", name, os.path.basename(path))

    _banner(6, 6, "Report & CSV Export")
    export_csvs(opt, bt, val, out)
    report_path = generate_report(opt, bt, val, cfg, daily_returns)
    generate_methodology_pdf(cfg)
    generate_executive_summary(opt, bt, val, cfg, daily_returns)

    elapsed = time.perf_counter() - t0
    log.info("PIPELINE COMPLETE -- %.1f s -- Outputs: %s/", elapsed, out)

    return PipelineResult(daily_returns, opt, bt, val, plot_paths, report_path, elapsed)
