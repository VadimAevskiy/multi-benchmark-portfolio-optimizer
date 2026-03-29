"""
Market Data Loader.
====================

Downloads adjusted-close prices from Yahoo Finance, aligns dates, and
computes daily arithmetic returns.  Falls back to synthetic data when
the network is unavailable.

This module is a pure function: it takes a config, returns DataFrames,
and writes CSV side-effects only to the configured output directory.
"""

from __future__ import annotations

import os
from typing import List, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
from tqdm import tqdm

from bro.config import PipelineConfig
from bro.logger import log


# ── Public API ────────────────────────────────────────────────────────

def load_market_data(cfg: PipelineConfig) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Download prices and compute returns, with synthetic fallback.

    Parameters
    ----------
    cfg : PipelineConfig
        Pipeline configuration.

    Returns
    -------
    prices : DataFrame
        (T x N) adjusted close prices.
    returns : DataFrame
        (T x N) daily arithmetic returns (first row dropped).
    """
    try:
        prices = _download_prices(cfg.all_tickers, cfg.data_start, cfg.data_end)
        if prices.shape[1] < 5:
            raise ValueError(f"Only {prices.shape[1]} tickers downloaded")
        returns = _compute_returns(prices)
        log.info("Live data: %d days x %d assets", *returns.shape)
    except Exception as exc:
        log.warning("Yahoo Finance unavailable (%s). Using synthetic data.", exc)
        from bro.data.synthetic import generate_synthetic_data
        prices, returns = generate_synthetic_data(cfg)

    # Persist raw artefacts
    out = cfg.ensure_output_dir()
    prices.to_csv(os.path.join(out, "raw_prices.csv"))
    returns.to_csv(os.path.join(out, "daily_returns.csv"))

    return prices, returns


# ── Private helpers ───────────────────────────────────────────────────

def _download_single(ticker: str, start: str, end: str) -> pd.Series:
    """Download adjusted close for one ticker."""
    try:
        df = yf.download(ticker, start=start, end=end, progress=False,
                         auto_adjust=True, timeout=30)
        if df.empty:
            return pd.Series(dtype=float, name=ticker)
        series = df["Close"].squeeze()
        series.name = ticker
        return series
    except Exception as exc:
        log.debug("Failed %s: %s", ticker, exc)
        return pd.Series(dtype=float, name=ticker)


def _download_prices(tickers: List[str], start: str, end: str) -> pd.DataFrame:
    """Download all tickers sequentially with a progress bar."""
    frames = []
    for ticker in tqdm(tickers, desc="Downloading prices", leave=False):
        s = _download_single(ticker, start, end)
        if not s.empty:
            frames.append(s)
    if not frames:
        raise RuntimeError("No data downloaded")
    prices = pd.concat(frames, axis=1).sort_index()
    prices = prices.ffill(limit=5).dropna()
    return prices


def _compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Arithmetic daily returns with the first NaN row dropped."""
    return prices.pct_change().dropna()
