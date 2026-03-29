"""
Benchmark-Relative Risk Measure.
=================================

Two modes (selectable via PipelineConfig):

1. **Analytical (default)** -- PCA decomposition with either Gaussian
   or Student-t marginal CDFs.  O(K) per evaluation.
2. **Monte Carlo** -- brute-force simulation.  More accurate for
   non-normal returns but ~500x slower per evaluation.

Student-t mode
--------------
Replace Phi(u_k) with T_nu(u_k) in the product formula, where T_nu is
the CDF of a standardised Student-t distribution with nu degrees of
freedom.  This captures fat tails without changing the PCA structure.
The df can be auto-fitted from the excess-return data via MLE.
"""

from __future__ import annotations

import numpy as np
from numba import njit
from scipy.stats import norm, t as student_t
from scipy.optimize import minimize_scalar

from bro.models.covariance import eigen_decomposition


@njit(cache=True)
def _upper_limits(omega: np.ndarray, neg_dR: np.ndarray) -> np.ndarray:
    K = omega.shape[0]
    u = np.zeros(K)
    for k in range(K):
        s = 0.0
        for j in range(K):
            s += omega[k, j] * neg_dR[j]
        u[k] = s
    return u


def _fit_student_t_df(data: np.ndarray) -> float:
    """
    Fit Student-t degrees of freedom via MLE on pooled residuals.

    Parameters
    ----------
    data : ndarray (T, K) -- excess return residuals.

    Returns
    -------
    df : float, clipped to [2.5, 30].
    """
    pooled = data.ravel()
    pooled = pooled / (pooled.std() + 1e-10)  # standardise

    def neg_ll(nu):
        if nu <= 2.0:
            return 1e10
        return -np.sum(student_t.logpdf(pooled, df=nu))

    result = minimize_scalar(neg_ll, bounds=(2.5, 30), method="bounded")
    return float(result.x)


def underperformance_probability(
    dR: np.ndarray,
    Sigma: np.ndarray,
    use_student_t: bool = False,
    student_t_df: float = 5.0,
) -> float:
    """
    Analytical P(dr < 0) via PCA factorisation.

    Parameters
    ----------
    dR : ndarray (K,)
    Sigma : ndarray (K, K)
    use_student_t : bool
        If True, use Student-t CDF instead of normal.
    student_t_df : float
        Degrees of freedom for Student-t.

    Returns
    -------
    float in [0, 1]
    """
    eigenvalues, B = eigen_decomposition(Sigma)
    eigenvalues = np.maximum(eigenvalues, 1e-14)

    inv_sqrt_lam = np.diag(1.0 / np.sqrt(eigenvalues))
    Sigma_inv_sqrt = B @ inv_sqrt_lam @ B.T
    Omega = B.T @ Sigma_inv_sqrt

    u = _upper_limits(Omega, -dR)

    if use_student_t:
        cdfs = student_t.cdf(u, df=student_t_df)
    else:
        cdfs = norm.cdf(u)

    return float(np.prod(cdfs))


def mc_underperformance_probability(
    dR: np.ndarray,
    Sigma: np.ndarray,
    n_samples: int = 50_000,
    use_student_t: bool = False,
    student_t_df: float = 5.0,
    seed: int = 42,
) -> float:
    """
    Monte Carlo estimate of P(dr < 0).

    When use_student_t is True, samples are drawn from a multivariate
    Student-t distribution (normal mixture representation).
    """
    rng = np.random.default_rng(seed)
    K = len(dR)

    if use_student_t and student_t_df > 2:
        # Multivariate Student-t via normal/chi2 mixture
        Z = rng.multivariate_normal(np.zeros(K), Sigma, size=n_samples)
        chi2 = rng.chisquare(student_t_df, size=(n_samples, 1))
        samples = dR + Z * np.sqrt(student_t_df / chi2)
    else:
        samples = rng.multivariate_normal(dR, Sigma, size=n_samples)

    return float(np.mean(np.all(samples < 0, axis=1)))


def decomposed_risk(
    dR: np.ndarray,
    Sigma: np.ndarray,
    use_student_t: bool = False,
    student_t_df: float = 5.0,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Total probability + per-component CDFs + integration limits."""
    eigenvalues, B = eigen_decomposition(Sigma)
    eigenvalues = np.maximum(eigenvalues, 1e-14)

    inv_sqrt_lam = np.diag(1.0 / np.sqrt(eigenvalues))
    Sigma_inv_sqrt = B @ inv_sqrt_lam @ B.T
    Omega = B.T @ Sigma_inv_sqrt
    u = _upper_limits(Omega, -dR)

    if use_student_t:
        cdfs = student_t.cdf(u, df=student_t_df)
    else:
        cdfs = norm.cdf(u)

    return float(np.prod(cdfs)), cdfs, u


def conditional_expected_loss(
    dR: np.ndarray,
    Sigma: np.ndarray,
    n_simulations: int = 500_000,
    use_student_t: bool = False,
    student_t_df: float = 5.0,
    seed: int = 42,
) -> float:
    """E[min(dr) | dr < 0 componentwise] via Monte Carlo."""
    rng = np.random.default_rng(seed)
    K = len(dR)

    if use_student_t and student_t_df > 2:
        Z = rng.multivariate_normal(np.zeros(K), Sigma, size=n_simulations)
        chi2 = rng.chisquare(student_t_df, size=(n_simulations, 1))
        samples = dR + Z * np.sqrt(student_t_df / chi2)
    else:
        samples = rng.multivariate_normal(dR, Sigma, size=n_simulations)

    mask = np.all(samples < 0, axis=1)
    if mask.sum() == 0:
        return 0.0
    return float(np.mean(samples[mask].min(axis=1)))
