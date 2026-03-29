"""
Plotting Module.
=================

Every function: (data, output_dir) -> filepath.
No global state. All figures created, saved, and closed in scope.
"""

from __future__ import annotations

import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns

from bro.backtest.engine import BacktestResult
from bro.models.optimizer import OptimisationResult

_RC = {
    "figure.figsize": (12, 6), "figure.dpi": 150, "font.size": 11,
    "axes.titlesize": 13, "axes.labelsize": 11, "legend.fontsize": 9,
    "lines.linewidth": 1.4, "savefig.bbox": "tight", "savefig.pad_inches": 0.15,
}
PALETTE = sns.color_palette("tab20", 20)


def _save(fig, out, name):
    path = os.path.join(out, name)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_cumulative_returns(pr, br, out):
    plt.rcParams.update(_RC)
    fig, ax = plt.subplots(figsize=(14, 6))
    cum = (1 + pr).cumprod()
    ax.plot(cum.index, cum.values, color="black", lw=2.2, label="Optimised Portfolio")
    for i, col in enumerate(br.columns):
        ax.plot((1 + br[col]).cumprod().index, (1 + br[col]).cumprod().values,
                color=PALETTE[i], alpha=0.75, label=col)
    ax.set_title("Cumulative Returns: Optimised Portfolio vs Benchmarks")
    ax.set_ylabel("Growth of $1")
    ax.legend(loc="upper left", ncol=2, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    return _save(fig, out, "cumulative_returns.png")


def plot_drawdown(pr, br, out):
    """Drawdown comparison: portfolio vs ALL benchmarks on one chart."""
    plt.rcParams.update(_RC)
    fig, ax = plt.subplots(figsize=(14, 5))

    # Portfolio drawdown (thick, prominent)
    cum_p = (1 + pr).cumprod()
    dd_p = (cum_p - cum_p.cummax()) / cum_p.cummax()
    ax.fill_between(dd_p.index, dd_p.values, 0, color="black", alpha=0.15)
    ax.plot(dd_p.index, dd_p.values, color="black", lw=2.2, label=f"Portfolio ({dd_p.min()*100:.1f}%)")

    # Benchmark drawdowns (thinner, coloured)
    for i, col in enumerate(br.columns):
        cum_b = (1 + br[col]).cumprod()
        dd_b = (cum_b - cum_b.cummax()) / cum_b.cummax()
        ax.plot(dd_b.index, dd_b.values, color=PALETTE[i], alpha=0.6, lw=1.0,
                label=f"{col} ({dd_b.min()*100:.1f}%)")

    ax.set_title("Drawdown Comparison: Portfolio vs All Benchmarks")
    ax.set_ylabel("Drawdown")
    ax.legend(loc="lower left", ncol=2, fontsize=8, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    return _save(fig, out, "drawdown.png")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    return _save(fig, out, "drawdown.png")


def plot_weight_history(wdf, out):
    plt.rcParams.update(_RC)
    avg = wdf.mean().sort_values(ascending=False)
    top = avg.head(10).index.tolist()
    plot_df = wdf[top].copy()
    other = wdf.drop(columns=top, errors="ignore").sum(axis=1)
    if other.sum() > 0:
        plot_df["Other"] = other
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.stackplot(plot_df.index, plot_df.values.T, labels=plot_df.columns,
                 colors=PALETTE[:len(plot_df.columns)], alpha=0.85)
    ax.set_title("Portfolio Allocation Over Time")
    ax.set_ylabel("Weight"); ax.set_ylim(0, 1)
    ax.legend(loc="upper right", ncol=3, fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    return _save(fig, out, "weight_history.png")


def plot_risk_history(rs, out):
    plt.rcParams.update(_RC)
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.semilogy(rs.index, rs.values, "o-", ms=4, color="navy", lw=1.5)
    ax.set_title("Estimated P(dr < 0) at Each Rebalancing Date")
    ax.set_ylabel("P(dr < 0)  [log scale]")
    ax.grid(True, alpha=0.3, which="both")
    fig.autofmt_xdate()
    return _save(fig, out, "risk_history.png")


def plot_correlation_heatmap(dr, tickers, out):
    plt.rcParams.update(_RC)
    avail = [t for t in tickers if t in dr.columns]
    corr = dr[avail].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                square=True, linewidths=0.5, ax=ax, annot_kws={"size": 7})
    ax.set_title("Asset Correlation Matrix (Daily Returns)")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    return _save(fig, out, "correlation_heatmap.png")


def plot_eigenvalues(Sigma, out):
    plt.rcParams.update(_RC)
    vals = np.linalg.eigvalsh(Sigma)[::-1]
    expl = vals / vals.sum() * 100
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5))
    a1.bar(range(1, len(vals)+1), vals, color="steelblue")
    a1.set_title("Eigenvalues of Excess-Return Cov"); a1.set_xlabel("PC"); a1.grid(True, alpha=0.3)
    a2.bar(range(1, len(expl)+1), np.cumsum(expl), color="darkorange")
    a2.set_title("Cumulative Variance Explained (%)"); a2.set_ylim(0, 105); a2.grid(True, alpha=0.3)
    fig.tight_layout()
    return _save(fig, out, "eigenvalue_spectrum.png")


def plot_optimal_allocation(w, names, out):
    plt.rcParams.update(_RC)
    mask = w > 0.005
    wp = w[mask]
    np_ = [names[i] for i in range(len(names)) if mask[i]]
    other = w[~mask].sum()
    if other > 0.001:
        wp = np.append(wp, other); np_.append("Other")
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.pie(wp, labels=np_, autopct="%1.1f%%", colors=PALETTE[:len(wp)],
           pctdistance=0.85, textprops={"fontsize": 9})
    ax.set_title("Optimal Portfolio Allocation")
    return _save(fig, out, "optimal_allocation.png")


def plot_rolling_volatility(pr, br, out, window=63):
    plt.rcParams.update(_RC)
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(pr.rolling(window).std() * np.sqrt(252), color="black", lw=2, label="Portfolio")
    for i, col in enumerate(br.columns):
        ax.plot(br[col].rolling(window).std() * np.sqrt(252), color=PALETTE[i], alpha=0.6, label=col)
    ax.set_title(f"Rolling {window}-Day Annualised Volatility")
    ax.set_ylabel("Volatility"); ax.legend(loc="upper right", ncol=2, fontsize=8)
    ax.grid(True, alpha=0.3); fig.autofmt_xdate()
    return _save(fig, out, "rolling_volatility.png")


def plot_qq(excess_returns, labels, out):
    plt.rcParams.update(_RC)
    from scipy.stats import probplot
    n = len(labels); cols = min(3, n); rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
    axes = np.atleast_2d(axes)
    for k, label in enumerate(labels):
        r, c = divmod(k, cols)
        probplot(excess_returns[:, k], dist="norm", plot=axes[r, c])
        axes[r, c].set_title(f"Q-Q: dr({label})", fontsize=10)
        axes[r, c].grid(True, alpha=0.3)
    for k in range(n, rows*cols):
        r, c = divmod(k, cols)
        axes[r, c].set_visible(False)
    fig.tight_layout()
    return _save(fig, out, "qq_plots.png")


# ── NEW: Benchmark comparison bar chart ───────────────────────────────

def plot_benchmark_comparison(comparison_df: pd.DataFrame, out: str) -> str:
    """Side-by-side bar chart: Return, Sharpe, Vol, MaxDD for portfolio vs each benchmark."""
    plt.rcParams.update(_RC)
    df = comparison_df.copy()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    metrics = [("Ann. Return", "Annualised Return (%)", 100),
               ("Sharpe", "Sharpe Ratio", 1),
               ("Ann. Vol", "Annualised Volatility (%)", 100),
               ("Max DD", "Max Drawdown (%)", 100)]

    for ax, (col, title, mult) in zip(axes.flat, metrics):
        vals = df[col] * mult
        colors = ["#2ecc71" if idx == "PORTFOLIO" else "#3498db" for idx in df.index]
        bars = ax.bar(range(len(vals)), vals, color=colors, edgecolor="white", lw=0.5)
        ax.set_title(title, fontsize=12)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(df.index, rotation=45, ha="right", fontsize=8)
        ax.grid(True, alpha=0.3, axis="y")
        # Highlight portfolio bar
        for bar, idx in zip(bars, df.index):
            if idx == "PORTFOLIO":
                bar.set_edgecolor("black")
                bar.set_linewidth(2)

    fig.suptitle("Portfolio vs Benchmarks: Risk-Return Comparison", fontsize=14, y=1.02)
    fig.tight_layout()
    return _save(fig, out, "benchmark_comparison.png")


def plot_rolling_sharpe(pr, br, out, window=126):
    """Rolling Sharpe ratio comparison."""
    plt.rcParams.update(_RC)
    fig, ax = plt.subplots(figsize=(14, 5))
    roll_mu = pr.rolling(window).mean() * 252
    roll_vol = pr.rolling(window).std() * np.sqrt(252)
    roll_sharpe = roll_mu / roll_vol
    ax.plot(roll_sharpe.index, roll_sharpe.values, color="black", lw=2, label="Portfolio")
    for i, col in enumerate(br.columns):
        bmu = br[col].rolling(window).mean() * 252
        bvol = br[col].rolling(window).std() * np.sqrt(252)
        ax.plot((bmu / bvol).index, (bmu / bvol).values, color=PALETTE[i], alpha=0.6, label=col)
    ax.axhline(0, color="gray", ls="--", lw=0.8)
    ax.set_title(f"Rolling {window}-Day Sharpe Ratio")
    ax.set_ylabel("Sharpe Ratio")
    ax.legend(loc="upper right", ncol=2, fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    return _save(fig, out, "rolling_sharpe.png")


def plot_quarterly_heatmap(pr, br, out):
    """Heatmap: quarterly excess return of portfolio vs each benchmark."""
    plt.rcParams.update(_RC)
    qp = pr.resample("QE").apply(lambda x: (1 + x).prod() - 1)
    rows = []
    for col in br.columns:
        qb = br[col].resample("QE").apply(lambda x: (1 + x).prod() - 1)
        common = qp.index.intersection(qb.index)
        excess = (qp.loc[common] - qb.loc[common]) * 100
        rows.append(excess.rename(col))
    df = pd.concat(rows, axis=1).T
    # Limit to last 20 quarters for readability
    df = df.iloc[:, -20:]
    df.columns = [f"{c.year}-Q{(c.month - 1) // 3 + 1}" if hasattr(c, "year") else str(c) for c in df.columns]

    fig, ax = plt.subplots(figsize=(16, 5))
    sns.heatmap(df, annot=True, fmt=".1f", cmap="RdYlGn", center=0,
                linewidths=0.5, ax=ax, annot_kws={"size": 7},
                cbar_kws={"label": "Excess Return (%)"})
    ax.set_title("Quarterly Excess Return: Portfolio minus Benchmark (%)")
    plt.xticks(rotation=45, ha="right", fontsize=7)
    fig.tight_layout()
    return _save(fig, out, "quarterly_heatmap.png")


# ── Orchestrator ──────────────────────────────────────────────────────

def generate_all_plots(
    bt: BacktestResult,
    opt: OptimisationResult,
    daily_returns: pd.DataFrame,
    output_dir: str,
) -> Dict[str, str]:
    paths: Dict[str, str] = {}
    paths["cumulative_returns"] = plot_cumulative_returns(bt.portfolio_returns, bt.benchmark_returns, output_dir)
    paths["drawdown"] = plot_drawdown(bt.portfolio_returns, bt.benchmark_returns, output_dir)
    paths["weight_history"] = plot_weight_history(bt.weight_history, output_dir)
    paths["risk_history"] = plot_risk_history(bt.risk_history, output_dir)
    paths["correlation_heatmap"] = plot_correlation_heatmap(daily_returns, daily_returns.columns.tolist(), output_dir)
    paths["eigenvalue_spectrum"] = plot_eigenvalues(opt.cov_excess, output_dir)
    paths["optimal_allocation"] = plot_optimal_allocation(opt.weights, opt.asset_names, output_dir)
    paths["rolling_volatility"] = plot_rolling_volatility(bt.portfolio_returns, bt.benchmark_returns, output_dir)
    paths["benchmark_comparison"] = plot_benchmark_comparison(bt.benchmark_comparison, output_dir)
    paths["rolling_sharpe"] = plot_rolling_sharpe(bt.portfolio_returns, bt.benchmark_returns, output_dir)
    paths["quarterly_heatmap"] = plot_quarterly_heatmap(bt.portfolio_returns, bt.benchmark_returns, output_dir)
    # Q-Q plots
    asset_arr = daily_returns[opt.asset_names].values
    bench_arr = daily_returns[opt.benchmark_names].values
    dr_w = (asset_arr @ opt.weights)[:, None] - bench_arr
    dr_w = dr_w[-252:]
    paths["qq_plots"] = plot_qq(dr_w, opt.benchmark_names, output_dir)
    return paths
