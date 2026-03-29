"""
Covariance Estimation.
=======================

Three estimators available (selectable via PipelineConfig):

1. **Sample covariance** -- Numba-accelerated, unbiased.
2. **EWMA covariance** -- Exponentially weighted, adapts to regime changes.
3. **Ledoit-Wolf shrinkage** -- Regularised toward scaled identity.

All accept a (T x N) data matrix and return (N x N) PSD covariance.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def sample_covariance(X: np.ndarray) -> np.ndarray:
    """Numba-accelerated unbiased sample covariance."""
    T, N = X.shape
    mean = np.zeros(N)
    for j in range(N):
        s = 0.0
        for i in range(T):
            s += X[i, j]
        mean[j] = s / T

    S = np.zeros((N, N))
    for i in range(N):
        for j in range(i, N):
            acc = 0.0
            for t in range(T):
                acc += (X[t, i] - mean[i]) * (X[t, j] - mean[j])
            S[i, j] = acc / (T - 1)
            S[j, i] = S[i, j]
    return S


def ewma_covariance(X: np.ndarray, halflife: int = 63) -> np.ndarray:
    """
    Exponentially weighted moving average covariance.

    More responsive to regime changes than flat-window estimation.
    The decay factor is alpha = 1 - exp(-ln(2) / halflife).

    Parameters
    ----------
    X : ndarray (T, N), de-meaned or raw.
    halflife : int, in observations.

    Returns
    -------
    S : ndarray (N, N)
    """
    T, N = X.shape
    lam = 1.0 - np.exp(-np.log(2) / halflife)
    X_c = X - X.mean(axis=0)

    # Build weights: most recent observation has highest weight
    weights = np.array([(1 - lam) ** (T - 1 - t) for t in range(T)])
    weights /= weights.sum()

    S = np.zeros((N, N))
    for t in range(T):
        xt = X_c[t].reshape(-1, 1)
        S += weights[t] * (xt @ xt.T)
    return S


def ledoit_wolf_shrinkage(X: np.ndarray) -> np.ndarray:
    """
    Ledoit-Wolf linear shrinkage toward mu * I.

    Optimal shrinkage intensity computed analytically
    (Ledoit & Wolf 2004, Theorem 1).
    """
    T, N = X.shape
    S = sample_covariance(X)
    mu = np.trace(S) / N
    delta = S - mu * np.eye(N)
    delta_sq = np.sum(delta ** 2) / N

    bbar_sq = 0.0
    X_c = X - X.mean(axis=0)
    for t in range(T):
        xt = X_c[t].reshape(-1, 1)
        mt = xt @ xt.T - S
        bbar_sq += np.sum(mt ** 2) / N
    bbar_sq /= T ** 2

    alpha = min(bbar_sq / delta_sq, 1.0) if delta_sq > 0 else 1.0
    return alpha * mu * np.eye(N) + (1.0 - alpha) * S


def estimate_covariance(
    X: np.ndarray,
    use_ewma: bool = False,
    ewma_halflife: int = 63,
    use_lw: bool = False,
) -> np.ndarray:
    """
    Unified covariance estimator dispatching to the configured method.

    Priority: EWMA > Ledoit-Wolf > Sample.  EWMA and LW can be combined
    (EWMA first, then shrink the result).
    """
    if use_ewma:
        S = ewma_covariance(X, halflife=ewma_halflife)
    else:
        S = sample_covariance(X)

    if use_lw:
        # Apply shrinkage to whatever base estimator was used
        mu = np.trace(S) / S.shape[0]
        # Simple shrinkage: blend toward scaled identity
        T = X.shape[0]
        alpha = min(2.0 / T, 0.3)  # mild shrinkage for EWMA
        S = (1 - alpha) * S + alpha * mu * np.eye(S.shape[0])

    return S


def eigen_decomposition(Sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigendecomposition sorted descending."""
    vals, vecs = np.linalg.eigh(Sigma)
    idx = np.argsort(vals)[::-1]
    return vals[idx], vecs[:, idx]
