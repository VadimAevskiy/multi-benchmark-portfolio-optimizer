# Methodology: Benchmark-Relative Risk Optimisation

Complete mathematical derivation of the benchmark-relative portfolio risk measure, with step-by-step formulas, distributional extensions, and performance evaluation framework.

---

## 1. Problem Statement

### 1.1 The Risk of Simultaneous Underperformance

For an asset management company, beyond the risk of asset depreciation, there exists the risk of demonstrating "poor results": generating returns simultaneously worse than every available market alternative -- equities, bonds, currencies, cash, and commodities. If a portfolio underperforms all of these at once, the manager has no favourable comparison to present.

**Objective:** Define a quantitative measure of this risk -- analogous to Value-at-Risk (Jorion, 2007) -- and construct the portfolio that minimises it over a given investment horizon.

### 1.2 Relationship to Classical Portfolio Theory

Classical mean-variance optimisation (Markowitz, 1952) seeks portfolios on the efficient frontier by trading off expected return against variance. Our formulation differs fundamentally:

- **Markowitz:** minimise Var(r_p) for a target E[r_p], or maximise E[r_p] for a target Var(r_p).
- **This methodology:** minimise P(r_p < r_{b_1} AND r_p < r_{b_2} AND ... AND r_p < r_{b_K}).

The risk is defined relative to multiple benchmarks simultaneously, not in absolute terms. This produces portfolios with a defensive character, analogous to the insurance interpretation of VaR (McNeil, Frey, and Embrechts, 2015, Ch. 2).

### 1.3 Why This Model Will Not Beat a Pure Equity Benchmark

The S&P 500 (or any pure equity index) represents a 100% allocation to a single asset class. The optimised portfolio deliberately avoids such concentration because it would expose it to being the worst performer when equities decline. In a prolonged bull market, concentration always wins on absolute return.

**This is not a model failure.** The model is designed to avoid the worst-case relative outcome, not to maximise return. The correct evaluation framework (Section 7) uses risk-adjusted metrics, simultaneous underperformance frequency, and worst-case avoidance rate.

---

## 2. Notation

| Symbol | Definition |
|--------|-----------|
| N | Number of investable assets |
| K | Number of benchmarks |
| H | Investment horizon (trading days, default 63 ~= 3 months) |
| W | Estimation window (trailing trading days, default 252 = 1 year) |
| r_i | Return of asset i over horizon H |
| r_{b_k} | Return of benchmark k over horizon H |
| alpha_i | Portfolio weight in asset i (alpha_i >= 0, sum = 1) |
| r_p = sum_{i=1}^{N} alpha_i r_i | Portfolio return |
| dr_k = r_p - r_{b_k} | Excess return over benchmark k |
| dr = [dr_1, ..., dr_K]^T | Excess-return vector |
| delta = E[dr] | Expected excess-return vector (K x 1) |
| Sigma = Cov(dr) | Covariance matrix of excess returns (K x K) |
| Phi(.) | Standard normal CDF |
| T_nu(.) | Student-t CDF with nu degrees of freedom |
| C | Asset return covariance matrix (N x N) |
| B | Eigenvector matrix of Sigma (K x K, orthogonal) |
| Lambda | Eigenvalue matrix of Sigma (K x K, diagonal) |

---

## 3. The Risk Measure

### 3.1 Definition

The risk measure is defined as the joint probability of simultaneous underperformance:

    R(alpha) = P(dr < 0) = P(dr_1 < 0, dr_2 < 0, ..., dr_K < 0)

This is the probability that the portfolio return falls below every single benchmark over the investment horizon H.

### 3.2 Distributional Assumption

We assume the excess-return vector follows a K-variate normal distribution (extended to Student-t in Section 5.1):

    dr ~ N(delta, Sigma)

where delta = E[dr] and Sigma = Cov(dr). This assumption is standard in risk management (J.P. Morgan, 1996; Alexander, 2008, Ch. 4).

### 3.3 Parameter Estimation

Using a trailing window of W daily return observations:

**Step 1.** Compute daily excess returns. For each day t:

    dr_k(t) = r_p(t) - r_{b_k}(t)

**Step 2.** Compute expected excess returns, scaled to horizon:

    delta_k = (1/W) * sum_{t=1}^{W} dr_k(t) * H

**Step 3.** Compute the covariance matrix, scaled to horizon:

    Sigma_{ij} = Cov(dr_i, dr_j) * H

The linear scaling assumes approximately independent daily returns, which is standard for short horizons (Meucci, 2005, Ch. 3).

### 3.4 Covariance of Excess Returns

The covariance between two excess-return components decomposes as:

    Sigma_{ij} = Var(r_p) - Cov(r_p, r_{b_i}) - Cov(r_p, r_{b_j}) + Cov(r_{b_i}, r_{b_j})

where Var(r_p) = alpha^T C alpha and C is the (N x N) asset covariance matrix. This shows that Sigma depends on the weight vector alpha, making the risk measure a non-linear function of the decision variables.

---

## 4. PCA Decomposition: From K-Dimensional Integral to Product of CDFs

### 4.1 The Integration Problem

Under the normal assumption, P(dr < 0) is a K-dimensional integral of the multivariate normal density:

    P(dr < 0) = integral_{-inf}^{0} ... integral_{-inf}^{0}
                phi_K(x; delta, Sigma) dx_1 ... dx_K

Direct numerical evaluation is computationally infeasible for K > 3. The eigendecomposition of Sigma provides a factorisation.

### 4.2 Eigendecomposition

Compute the spectral decomposition of Sigma:

    Sigma = B Lambda B^T

where:
- B = [v_1, ..., v_K] is the orthogonal eigenvector matrix (B^T B = I)
- Lambda = diag(lambda_1, ..., lambda_K) contains the eigenvalues

This always exists because Sigma is symmetric and positive semi-definite.

### 4.3 Matrix Square Root and Inverse

Define:

    Sigma^{1/2} = B Lambda^{1/2} B^T,     where Lambda^{1/2} = diag(sqrt(lambda_k))
    Sigma^{-1/2} = B Lambda^{-1/2} B^T,    where Lambda^{-1/2} = diag(1/sqrt(lambda_k))

### 4.4 The Transformation Matrix

Define:

    Omega = B^T Sigma^{-1/2}

This is the key transformation matrix. It maps the correlated excess returns into independent principal components.

### 4.5 Change of Variables

Substitute x - delta = Sigma^{1/2} B y in the integral from Section 4.1:

1. The Jacobian is |det(Sigma^{1/2} B)| = prod_k sqrt(lambda_k).
2. The quadratic form simplifies: (x - delta)^T Sigma^{-1} (x - delta) = y^T y = sum y_k^2.
3. The density factorises: phi_K(x; delta, Sigma) = prod_{k=1}^{K} phi_1(y_k).
4. The integration limits transform: x < 0 becomes y_k < u_k for each k.

### 4.6 Upper Integration Limits

The upper limit for each principal component y_k is:

    u_k = sum_{j=1}^{K} omega_{kj} * (-delta_j),     k = 1, ..., K

where omega_{kj} is the (k,j) element of the matrix Omega.

### 4.7 The Factorisation Result

Combining all of the above:

    P(dr < 0) = prod_{k=1}^{K} Phi(u_k)

where Phi is the standard normal CDF. This reduces a K-dimensional integral to K univariate CDF evaluations, each costing O(1). The total cost per weight-vector evaluation is dominated by the O(K^3) eigendecomposition.

---

## 5. Model Extensions

### 5.1 Student-t Marginals

Financial returns exhibit heavier tails than the normal distribution predicts (McNeil, Frey, and Embrechts, 2015, Ch. 3). The normality assumption systematically underestimates P(dr < 0).

**Extension:** Replace Phi(u_k) with T_nu(u_k), the Student-t CDF with nu degrees of freedom:

    P(dr < 0) = prod_{k=1}^{K} T_nu(u_k)

The degrees of freedom nu can be fixed (default: 5, typical for daily financial returns) or auto-fitted via maximum likelihood on the pooled excess-return data.

*Config: `use_student_t`, `student_t_df`*

### 5.2 EWMA Covariance

The flat rolling window treats all observations equally, making the estimator slow to adapt to regime changes. The exponentially weighted moving average (EWMA) covariance (J.P. Morgan, 1996) assigns geometrically decaying weights:

    S_ewma = sum_t w_t (x_t - mu)(x_t - mu)^T

where w_t = lambda^{T-1-t} / sum(lambda^.) and lambda = 1 - ln(2)/tau, with tau the half-life in days.

*Config: `use_ewma_cov`, `ewma_halflife`*

### 5.3 Ledoit-Wolf Shrinkage

When the number of observations W is not much larger than the number of series K, sample covariance matrices are noisy. Ledoit and Wolf (2004) propose shrinking toward a structured target:

    Sigma_shrunk = alpha* mu I + (1 - alpha*) S

where mu = tr(S)/K and alpha* is the analytically optimal shrinkage intensity. This guarantees positive-definiteness and stabilises the eigendecomposition.

*Config: `use_ledoit_wolf`*

### 5.4 Return Penalty

The pure risk-minimisation objective has no incentive to earn returns, which can lead to all-cash allocations. Augmenting the objective with a return term (Meucci, 2005, Ch. 9):

    min_{alpha}  P(dr < 0) - lambda * E[r_p]

where lambda >= 0 controls the risk-return trade-off. Setting lambda = 0 recovers the original formulation.

*Config: `return_penalty`*

### 5.5 Monte Carlo Objective

The analytical formula assumes the factorisation is exact. For a brute-force alternative, replace the analytical objective with a Monte Carlo estimate: draw S samples from the multivariate distribution, count the fraction with all components negative.

*Config: `use_mc_objective`, `mc_objective_samples`*

---

## 6. Optimisation

### 6.1 Formulation

    min_{alpha}  prod_{k=1}^{K} F(u_k(alpha))  [ - lambda * E[r_p(alpha)] ]

    subject to:  sum_{i=1}^{N} alpha_i = 1
                 alpha_i >= 0    for all i

where F = Phi or T_nu depending on configuration.

### 6.2 Non-Convexity

The objective is non-convex because delta(alpha), Sigma(alpha), B(alpha), Omega(alpha) all depend on alpha through the portfolio return. Gradient-based solvers may converge to local minima.

### 6.3 Multi-Start SLSQP

We use Sequential Least-Squares Programming (Kraft, 1988; Nocedal and Wright, 2006, Ch. 18) with M random starting points:

1. Equal-weight portfolio: alpha_i = 1/N
2. Inverse-volatility portfolio: alpha_i proportional to 1/sigma_i
3. M-2 random Dirichlet(1,...,1) draws

The solution with the lowest objective value across all starts is returned.

### 6.4 Conditional Expected Loss (CVaR Analogue)

Following the VaR/CVaR framework (Jorion, 2007, Ch. 5), we also compute:

    CEL = E[min_k(dr_k) | dr < 0]

This is the expected worst excess return conditional on the portfolio underperforming every benchmark. Estimated via Monte Carlo.

---

## 7. Performance Evaluation

### 7.1 Metrics That Demonstrate Model Purpose

The model's objective is minimising simultaneous underperformance, not maximising return. The correct evaluation metrics are:

**Primary metric:** Simultaneous Underperformance Frequency -- over non-overlapping H-day windows, what fraction of periods had the portfolio worse than EVERY benchmark? Should be < 5%.

**Worst-Case Avoidance Rate** -- fraction of periods where the portfolio beat at least one benchmark. Should be > 95%.

**Per-benchmark quarterly outperformance rates** -- the portfolio should beat most benchmarks most of the time, though not necessarily all of them all of the time.

### 7.2 Risk-Adjusted Metrics

Following Sharpe (1966) and Sortino and van der Meer (1991):

- **Sharpe Ratio** = (annualised return) / (annualised volatility)
- **Sortino Ratio** = (annualised return) / (annualised downside deviation)
- **Omega Ratio** (Keating and Shadwick, 2002) = (probability-weighted gains) / (probability-weighted losses)
- **Calmar Ratio** = (annualised return) / |max drawdown|
- **Ulcer Index** = RMS of drawdown series (captures both depth and duration of drawdowns)

### 7.3 Risk Metrics

Following standard practice (Jorion, 2007; Alexander, 2008):

- **VaR (95%)** = 5th percentile of daily returns
- **CVaR (95%)** = mean of returns below VaR
- **Maximum Drawdown** = largest peak-to-trough decline
- **Tail Ratio** = |95th percentile| / |5th percentile| (>1 indicates positive skew)

### 7.4 Metrics That Do NOT Apply

- **Total return vs SPY** -- not the objective; irrelevant for model fitness evaluation
- **Tracking error vs any single benchmark** -- the model is not designed to track any index
- **CAPM alpha** -- the model uses an entirely different risk definition from CAPM

---

## 8. References

1. Markowitz, H. (1952). "Portfolio Selection." *The Journal of Finance*, 7(1), 77-91.
2. Jorion, P. (2007). *Value at Risk: The New Benchmark for Managing Financial Risk*. McGraw-Hill, 3rd edition.
3. McNeil, A.J., Frey, R., and Embrechts, P. (2015). *Quantitative Risk Management: Concepts, Techniques and Tools*. Princeton University Press, revised edition.
4. Ledoit, O. and Wolf, M. (2004). "A well-conditioned estimator for large-dimensional covariance matrices." *Journal of Multivariate Analysis*, 88(2), 365-411.
5. Meucci, A. (2005). *Risk and Asset Allocation*. Springer.
6. Alexander, C. (2008). *Market Risk Analysis, Volume IV: Value at Risk Models*. Wiley.
7. Kraft, D. (1988). "A software package for sequential quadratic programming." Tech. Rep. DFVLR-FB 88-28, DLR German Aerospace Center.
8. Nocedal, J. and Wright, S.J. (2006). *Numerical Optimization*. Springer, 2nd edition.
9. J.P. Morgan (1996). *RiskMetrics -- Technical Document*. 4th edition.
10. Sharpe, W.F. (1966). "Mutual Fund Performance." *The Journal of Business*, 39(1), 119-138.
11. Sortino, F.A. and van der Meer, R. (1991). "Downside risk." *The Journal of Portfolio Management*, 17(4), 27-31.
12. Keating, C. and Shadwick, W.F. (2002). "A Universal Performance Measure." *Journal of Performance Measurement*, 6(3), 59-84.
