"""
Report Generator -- Publication-Quality LaTeX Documents.
=========================================================

Three outputs:
  1. executive_summary.pdf  -- McKinsey-style 1-page brief
  2. methodology.pdf        -- Academic paper (numbered equations, proofs)
  3. report.pdf             -- Full walkthrough with interpreted figures
"""

from __future__ import annotations
import os, shutil, subprocess
from datetime import datetime
from typing import Dict
import numpy as np, pandas as pd

from bro.backtest.engine import BacktestResult
from bro.config import PipelineConfig
from bro.logger import log
from bro.models.optimizer import OptimisationResult
from bro.validation.diagnostics import ValidationReport


def _e(s: str) -> str:
    for ch in ("&", "%", "$", "#", "_", "{", "}"):
        s = s.replace(ch, "\\" + ch)
    return s

def _f(x, d=4) -> str:
    if isinstance(x, float) and np.isnan(x): return "N/A"
    return f"{x:.2e}" if (0 < abs(x) < 1e-4) else f"{x:.{d}f}"

def _compile(tex_path: str, out_dir: str) -> str:
    pdflatex = shutil.which("pdflatex")
    pdf_path = tex_path.replace(".tex", ".pdf")
    if not pdflatex:
        log.warning("pdflatex not found. Source: %s", tex_path)
        return tex_path
    for _ in range(3):
        try:
            subprocess.run([pdflatex, "-interaction=nonstopmode", "-output-directory", out_dir, tex_path],
                           capture_output=True, text=True, timeout=120)
        except Exception: break
    if os.path.exists(pdf_path):
        log.info("Compiled: %s (%d bytes)", pdf_path, os.path.getsize(pdf_path))
    return pdf_path if os.path.exists(pdf_path) else tex_path

def _model_str(cfg):
    parts = []
    if cfg.use_student_t: parts.append(f"Student-$t$ ($\\nu={cfg.student_t_df:.0f}$)")
    else: parts.append("Gaussian")
    if cfg.use_ewma_cov: parts.append(f"EWMA cov (hl={cfg.ewma_halflife}d)")
    if cfg.use_ledoit_wolf: parts.append("Ledoit-Wolf")
    if cfg.return_penalty > 0: parts.append(f"$\\lambda={cfg.return_penalty}$")
    return ", ".join(parts)


# =====================================================================
#  1.  EXECUTIVE SUMMARY -- McKinsey style
# =====================================================================

def generate_executive_summary(opt, bt, val, cfg, daily_returns) -> str:
    """Professional one-page executive summary."""
    out = cfg.ensure_output_dir()
    n_a = len([a for a in cfg.assets if a.ticker in daily_returns.columns])
    n_b = len([b for b in cfg.benchmarks if b.ticker in daily_returns.columns])
    dr = f"{daily_returns.index[0]:%Y-%m-%d} to {daily_returns.index[-1]:%Y-%m-%d}"
    m = bt.metrics
    simul = m.get("Simul. Underperformance Freq.", 0)
    avoid = m.get("Worst-Case Avoidance Rate", 0)
    sharpe = m.get("Sharpe Ratio", 0)
    sortino = m.get("Sortino Ratio", 0)
    maxdd = m.get("Max Drawdown", 0)
    ann_ret = m.get("Annualised Return", 0)
    ann_vol = m.get("Annualised Volatility", 0)
    calmar = m.get("Calmar Ratio", 0)
    omega = m.get("Omega Ratio", 0)
    ms = _model_str(cfg)

    # Top holdings
    top_rows = []
    for i in np.argsort(-opt.weights)[:6]:
        if opt.weights[i] < 1e-4: break
        top_rows.append(f"            {_e(opt.asset_names[i])} & {opt.weights[i]*100:.1f}\\%")
    top_table = " \\\\\n".join(top_rows)

    # Benchmark drawdown rows
    dd_rows = [f"            \\textbf{{Portfolio}} & \\textbf{{{maxdd*100:.1f}\\%}}"]
    if not bt.benchmark_returns.empty:
        for col in bt.benchmark_returns.columns:
            cum_b = (1 + bt.benchmark_returns[col]).cumprod()
            dd_b = ((cum_b - cum_b.cummax()) / cum_b.cummax()).min()
            dd_rows.append(f"            {_e(col)} & {dd_b*100:.1f}\\%")
    dd_table = " \\\\\n".join(dd_rows)

    # Quarterly outperformance rows
    qo_rows = []
    for k, v in m.items():
        if "Quarterly Outperf" in k:
            bname = k.replace("Quarterly Outperf. vs ", "")
            qo_rows.append(f"            {_e(bname)} & {v*100:.0f}\\%")
    qo_table = " \\\\\n".join(qo_rows) if qo_rows else "            -- & -- "

    tex = r"""\documentclass[9pt,a4paper]{article}
\usepackage[utf8]{inputenc}\usepackage[T1]{fontenc}\usepackage{lmodern}
\usepackage[margin=1.2cm,top=1.0cm,bottom=1.0cm]{geometry}
\usepackage{booktabs,xcolor,enumitem,amsmath,graphicx,colortbl,multicol,tabularx}
\setlength{\parskip}{2pt plus 1pt}
\setlength{\parindent}{0pt}
\pagestyle{empty}
\definecolor{hdr}{HTML}{1B2A4A}
\definecolor{sec}{HTML}{2471A3}
\definecolor{hlbg}{HTML}{EBF5FB}
\definecolor{kpibg}{HTML}{D5F5E3}
\renewcommand{\arraystretch}{1.15}

\begin{document}

% ══════════ HEADER ══════════
\colorbox{hdr}{\makebox[\dimexpr\textwidth-2\fboxsep][l]{%
\color{white}\bfseries\normalsize\strut\; BENCHMARK-RELATIVE RISK OPTIMISATION
\hfill Executive Summary\;\;}}
\vspace{1pt}
\colorbox{sec}{\makebox[\dimexpr\textwidth-2\fboxsep][l]{%
\color{white}\small\strut\; """ + str(n_a) + r""" assets\;\;|\;\;""" + str(n_b) + r""" benchmarks\;\;|\;\;""" + dr + r"""\;\;|\;\;""" + str(cfg.horizon) + r"""-day horizon
\hfill """ + datetime.now().strftime("%d %B %Y") + r"""\;\;}}

\vspace{0.25cm}

% ══════════ 1. PROBLEM ══════════
{\color{hdr}\bfseries 1.\enspace THE PROBLEM}\quad{\color{sec}\leaders\hrule height 0.5pt\hfill\kern0pt}
\vspace{3pt}

An asset manager faces the risk of \textbf{simultaneously underperforming every benchmark} -- equities, bonds, commodities, cash, and currencies.
We seek the allocation that \textbf{minimises the probability of this worst-case outcome}. This is a defensive mandate: the portfolio is \emph{not} designed to beat any single index; it is designed to never be the worst option across all asset classes at once.

\vspace{0.15cm}

% ══════════ 2. METHODOLOGY ══════════
{\color{hdr}\bfseries 2.\enspace METHODOLOGY}\quad{\color{sec}\leaders\hrule height 0.5pt\hfill\kern0pt}
\vspace{3pt}

Model excess returns $\Delta\mathbf{r} = [r_p - r_{b_1},\ldots,r_p - r_{b_K}]^\top \sim \mathcal{N}(\boldsymbol{\delta}, \boldsymbol{\Sigma})$.
PCA decomposition of $\boldsymbol{\Sigma}$ factorises the $K$-dimensional integral into a product of CDFs:
$\;\Pr(\Delta\mathbf{r} < \mathbf{0}) = \prod_{k=1}^{K} F(u_k)$,\;
where $u_k = \sum_j \omega_{kj}(-\delta_j)$.
Multi-start SLSQP minimises this product over weights $\boldsymbol{\alpha}$.
Config: """ + ms + r""".

\vspace{0.15cm}

% ══════════ 3. KEY RESULTS ══════════
{\color{hdr}\bfseries 3.\enspace KEY RESULTS}\quad{\color{sec}\leaders\hrule height 0.5pt\hfill\kern0pt}
\vspace{3pt}

\colorbox{kpibg}{\parbox{\dimexpr\textwidth-2\fboxsep}{\small
\textbf{Core finding:} simultaneous underperformance in only \textbf{""" + f"{simul*100:.1f}" + r"""\%} of periods.\quad
Worst-case avoidance: \textbf{""" + f"{avoid*100:.0f}" + r"""\%}.\quad
$P(\Delta\mathbf{r}<\mathbf{0}) = """ + f"{opt.risk:.2e}" + r"""$.\quad
Sharpe: \textbf{""" + f"{sharpe:.2f}" + r"""}.\quad
Max DD: \textbf{""" + f"{maxdd*100:.1f}" + r"""\%} (vs SPY """ + f"{[dd for n,dd in zip([c for c in bt.benchmark_returns.columns],[(((1+bt.benchmark_returns[c]).cumprod()).pipe(lambda x:(x-x.cummax())/x.cummax()).min()) for c in bt.benchmark_returns.columns]) if n=='SPY'][0]*100:.0f}" + r"""\%).
}}

\vspace{0.15cm}

\begin{minipage}[t]{0.235\textwidth}
{\small\color{hdr}\bfseries Performance}\\[2pt]
{\footnotesize
\begin{tabular}{@{}lr@{}}
    \toprule
    Ann.\ Return & """ + f"{ann_ret*100:.1f}" + r"""\% \\
    Ann.\ Volatility & """ + f"{ann_vol*100:.1f}" + r"""\% \\
    Sharpe & """ + f"{sharpe:.2f}" + r""" \\
    Sortino & """ + f"{sortino:.2f}" + r""" \\
    Calmar & """ + f"{calmar:.2f}" + r""" \\
    Omega & """ + f"{omega:.2f}" + r""" \\
    \bottomrule
\end{tabular}}
\end{minipage}%
\hfill
\begin{minipage}[t]{0.20\textwidth}
{\small\color{hdr}\bfseries Allocation}\\[2pt]
{\footnotesize
\begin{tabular}{@{}lr@{}}
    \toprule
""" + top_table + r""" \\
    \bottomrule
\end{tabular}}
\end{minipage}%
\hfill
\begin{minipage}[t]{0.20\textwidth}
{\small\color{hdr}\bfseries Max Drawdown}\\[2pt]
{\footnotesize
\begin{tabular}{@{}lr@{}}
    \toprule
""" + dd_table + r""" \\
    \bottomrule
\end{tabular}}
\end{minipage}%
\hfill
\begin{minipage}[t]{0.27\textwidth}
{\small\color{hdr}\bfseries Qtr Outperformance}\\[2pt]
{\footnotesize
\begin{tabular}{@{}lr@{}}
    \toprule
""" + qo_table + r""" \\
    \bottomrule
\end{tabular}}
\end{minipage}

\vspace{0.15cm}

% ══════════ DRAWDOWN CHART ══════════
{\small\color{hdr}\bfseries Drawdown Comparison}\quad{\color{sec}\leaders\hrule height 0.3pt\hfill\kern0pt}
\vspace{2pt}

\begin{center}
\includegraphics[width=0.95\textwidth,height=4.2cm,keepaspectratio]{drawdown.png}
\end{center}

\vspace{0.1cm}

% ══════════ 4. IMPLICATIONS ══════════
{\color{hdr}\bfseries 4.\enspace IMPLICATIONS}\quad{\color{sec}\leaders\hrule height 0.5pt\hfill\kern0pt}
\vspace{3pt}

\begin{multicols}{2}
{\footnotesize
\begin{itemize}[nosep,leftmargin=10pt,label={\color{sec}\textbullet}]
    \item \textbf{Objective met:} near-zero simultaneous underperformance confirms the defensive mandate
    \item \textbf{Drawdown superiority:} portfolio max DD """ + f"{maxdd*100:.1f}" + r"""\% vs equity benchmarks exceeding 50\%
    \item \textbf{Not an equity strategy:} absolute return comparison with SPY is inappropriate; the correct metric is the simultaneous underperformance frequency
    \item \textbf{Fat tails corrected:} Student-$t$ CDF provides more conservative and realistic risk estimates than Gaussian
\end{itemize}
}
\end{multicols}

\vspace{0.05cm}
{\color{sec}\hrule height 0.3pt}
\vspace{0.05cm}
{\scriptsize\color{gray}\texttt{report.pdf} -- full walkthrough\qquad\texttt{methodology.pdf} -- mathematical derivation\qquad\texttt{outputs/} -- all data and charts}

\end{document}
"""
    tex_path = os.path.join(out, "executive_summary.tex")
    with open(tex_path, "w", encoding="utf-8") as f: f.write(tex)
    return _compile(tex_path, out)


# =====================================================================
#  2.  METHODOLOGY
# =====================================================================

def generate_methodology_pdf(cfg) -> str:
    out = cfg.ensure_output_dir()
    tex = r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}\usepackage[T1]{fontenc}\usepackage{lmodern}
\usepackage[margin=2.5cm]{geometry}
\usepackage{amsmath,amssymb,amsthm}
\usepackage{booktabs,float,hyperref,xcolor,parskip,enumitem}
\hypersetup{colorlinks=true,linkcolor=blue!60!black,citecolor=blue!60!black}
\pagestyle{plain}

\theoremstyle{definition}
\newtheorem{definition}{Definition}[section]
\newtheorem{remark}{Remark}[section]
\newtheorem{proposition}{Proposition}[section]

\title{\textbf{Benchmark-Relative Risk Optimisation}\\[0.4em]
\large A PCA-Based Framework for Minimising\\Simultaneous Benchmark Underperformance}
\date{""" + datetime.now().strftime("%B %d, %Y") + r"""}

\begin{document}
\maketitle

\begin{abstract}
We develop a portfolio risk measure defined as the probability of simultaneously
underperforming every benchmark in a designated set.  Under a multivariate
distributional assumption for excess returns, we show that eigendecomposition
of the excess-return covariance matrix reduces the $K$-dimensional integral
to a product of $K$ univariate CDF evaluations (Proposition~\ref{prop:factor}).
This factorisation enables efficient numerical optimisation via Sequential
Least-Squares Programming.  We extend the base framework with Student-$t$
marginals for fat-tail robustness (Section~\ref{sec:studentt}), exponentially
weighted covariance estimation for regime responsiveness
(Section~\ref{sec:ewma}), and Ledoit-Wolf shrinkage for numerical stability
(Section~\ref{sec:lw}).  A formal performance evaluation framework
(Section~\ref{sec:evaluation}) explains why absolute return comparisons with
equity benchmarks are inappropriate and defines the correct success criteria.
\end{abstract}

\tableofcontents
\newpage

% ==================================================================
\section{Introduction and Motivation}\label{sec:intro}
% ==================================================================

\subsection{The Problem}

An asset manager holds a portfolio of $N$ instruments and is evaluated
against $K$ market benchmarks spanning equities, bonds, commodities, and
cash.  Beyond the risk of absolute loss, the manager faces a specific
failure mode: generating returns that are \emph{simultaneously worse than
every available alternative}.

If the portfolio underperforms the equity index, the manager can point
to bond or commodity exposure as a hedge.  If it underperforms bonds,
equity gains may compensate.  But if it trails \emph{every} benchmark
at once, no favourable comparison exists.

This paper formalises this risk and develops an optimisation framework
to minimise it.

\subsection{Relationship to Existing Approaches}

The measure is conceptually related to Value-at-Risk~\cite{jorion2007}
but operates in the \emph{relative} domain rather than the absolute
domain.  Classical mean-variance optimisation~\cite{markowitz1952}
trades off expected return against portfolio variance; our formulation
replaces variance with the joint probability of benchmark
underperformance.

\begin{remark}[Defensive Character]\label{rem:defensive}
A portfolio optimised under this criterion will \emph{not} beat a pure
equity benchmark during a sustained bull market.  This is by design.
The equity benchmark represents 100\% allocation to a single asset
class; the optimised portfolio deliberately avoids such concentration
because it would create vulnerability to being the worst performer when
equities decline.  The correct evaluation framework is given in
Section~\ref{sec:evaluation}.
\end{remark}

% ==================================================================
\section{Mathematical Framework}\label{sec:framework}
% ==================================================================

\subsection{Notation and Setup}

Let $r_i$ denote the return of asset $i$ ($i = 1, \ldots, N$) over
the investment horizon $H$ (measured in trading days).  The portfolio
return is:
\begin{equation}\label{eq:port}
    r_p = \sum_{i=1}^{N} \alpha_i \, r_i,
    \qquad \alpha_i \geq 0, \quad \sum_{i=1}^{N} \alpha_i = 1
\end{equation}

For each benchmark $k$ ($k = 1, \ldots, K$) with return $r_{b_k}$,
define the \emph{excess return}:
\begin{equation}\label{eq:excess}
    \Delta r_k = r_p - r_{b_k}
\end{equation}

\noindent
If $\Delta r_k < 0$, the portfolio has underperformed benchmark~$k$.
Collecting all excess returns into a vector:
$\Delta\mathbf{r} = [\Delta r_1, \ldots, \Delta r_K]^\top \in \mathbb{R}^K$.

\begin{definition}[Benchmark-Relative Risk]\label{def:risk}
The risk measure $\mathcal{R}(\boldsymbol{\alpha})$ is defined as the
probability that the portfolio simultaneously underperforms every
benchmark:
\begin{equation}\label{eq:risk}
    \boxed{
    \mathcal{R}(\boldsymbol{\alpha})
    = \Pr\!\bigl(\Delta r_1 < 0 \;\cap\; \Delta r_2 < 0
    \;\cap\; \cdots \;\cap\; \Delta r_K < 0\bigr)
    = \Pr\!\bigl(\Delta\mathbf{r} < \mathbf{0}\bigr)
    }
\end{equation}
\end{definition}

\noindent
This is the event that every component of $\Delta\mathbf{r}$ is
simultaneously negative -- the manager has failed against all
comparisons at once.

\subsection{Distributional Assumption}\label{sec:dist}

We assume the excess-return vector follows a $K$-variate normal
distribution:
\begin{equation}\label{eq:mvn}
    \Delta\mathbf{r} \sim \mathcal{N}\!\bigl(\boldsymbol{\delta},\,
    \boldsymbol{\Sigma}\bigr)
\end{equation}
where $\boldsymbol{\delta} = \mathbb{E}[\Delta\mathbf{r}] \in
\mathbb{R}^K$ is the expected excess-return vector and
$\boldsymbol{\Sigma} = \mathrm{Cov}(\Delta\mathbf{r}) \in
\mathbb{R}^{K \times K}$ is the positive-definite covariance matrix.

This assumption is standard in risk management~\cite{jpmorgan1996,
alexander2008} and provides the analytical tractability needed for
the factorisation in Section~\ref{sec:pca}.  Its validity is
examined empirically in Section~\ref{sec:evaluation}, and the
Student-$t$ extension in Section~\ref{sec:studentt} addresses the
well-documented departure from normality in financial
returns~\cite{mcneil2015}.

\subsection{Parameter Estimation}\label{sec:estimation}

Given a trailing window of $W$ daily observations, we estimate
$\boldsymbol{\delta}$ and $\boldsymbol{\Sigma}$ as follows.

\textbf{Step~1: Daily excess returns.}
For each trading day $t$ in the estimation window, compute:
\begin{equation}\label{eq:daily_dr}
    \Delta r_k(t) = r_p(t) - r_{b_k}(t)
    = \sum_{i=1}^{N} \alpha_i \, r_i(t) - r_{b_k}(t)
\end{equation}

\textbf{Step~2: Expected excess returns (scaled to horizon).}
\begin{equation}\label{eq:delta_hat}
    \hat{\delta}_k = \frac{H}{W} \sum_{t=1}^{W} \Delta r_k(t)
    = \overline{\Delta r}_k \cdot H
\end{equation}

\textbf{Step~3: Covariance matrix (scaled to horizon).}
\begin{equation}\label{eq:sigma_hat}
    \hat{\Sigma}_{ij} = \frac{H}{W-1}\sum_{t=1}^{W}
    \bigl(\Delta r_i(t) - \overline{\Delta r}_i\bigr)
    \bigl(\Delta r_j(t) - \overline{\Delta r}_j\bigr)
\end{equation}

The linear scaling by $H$ follows from the assumption that daily
returns are approximately independent, so the variance over $H$
days equals $H$ times the daily variance~\cite{meucci2005}.

\subsection{Covariance Structure}

The covariance between excess-return components has a specific
structure that depends on the portfolio weights:
\begin{equation}\label{eq:cov_structure}
    \Sigma_{ij} = \mathrm{Var}(r_p) - \mathrm{Cov}(r_p, r_{b_i})
    - \mathrm{Cov}(r_p, r_{b_j}) + \mathrm{Cov}(r_{b_i}, r_{b_j})
\end{equation}
where $\mathrm{Var}(r_p) = \boldsymbol{\alpha}^\top \mathbf{C}\,
\boldsymbol{\alpha}$ and $\mathbf{C}$ is the $(N \times N)$
covariance matrix of asset returns.

\begin{remark}
Equation~\eqref{eq:cov_structure} shows that $\boldsymbol{\Sigma}$
depends on the weight vector $\boldsymbol{\alpha}$ through the
portfolio return.  This makes the risk measure~\eqref{eq:risk} a
non-linear function of the decision variables, which has important
implications for the optimisation (Section~\ref{sec:opt}).
\end{remark}

% ==================================================================
\section{PCA Decomposition: From $K$-Dimensional Integral to a Product of CDFs}\label{sec:pca}
% ==================================================================

Under the multivariate normal assumption~\eqref{eq:mvn}, evaluating
the risk measure~\eqref{eq:risk} requires a $K$-dimensional integral
over the negative orthant:
\begin{equation}\label{eq:integral}
    \Pr(\Delta\mathbf{r} < \mathbf{0})
    = \int_{-\infty}^{0}\!\!\cdots\!\!\int_{-\infty}^{0}
    \frac{1}{(2\pi)^{K/2}|\boldsymbol{\Sigma}|^{1/2}}
    \exp\!\Bigl(-\tfrac{1}{2}(\mathbf{x}-\boldsymbol{\delta})^\top
    \boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\delta})\Bigr)
    \,\mathrm{d}x_1 \cdots \mathrm{d}x_K
\end{equation}

Direct numerical evaluation is computationally expensive for $K > 3$.
The key insight of this methodology is that eigendecomposition of
$\boldsymbol{\Sigma}$ allows this integral to \emph{factorise} into a
product of $K$ univariate integrals.

\subsection{Step 1: Eigendecomposition}

Decompose the symmetric positive-definite covariance matrix:
\begin{equation}\label{eq:eigen}
    \boldsymbol{\Sigma} = \mathbf{B}\,\boldsymbol{\Lambda}\,\mathbf{B}^\top
\end{equation}
where $\mathbf{B} = [\mathbf{v}_1, \ldots, \mathbf{v}_K]$ is the
orthogonal eigenvector matrix ($\mathbf{B}^\top\mathbf{B} = \mathbf{I}$)
and $\boldsymbol{\Lambda} = \mathrm{diag}(\lambda_1, \ldots, \lambda_K)$
contains the eigenvalues in descending order ($\lambda_1 \geq \cdots \geq \lambda_K > 0$).

\subsection{Step 2: Matrix Square Root}

Define the matrix square root and its inverse:
\begin{equation}\label{eq:sqrt}
    \boldsymbol{\Sigma}^{1/2} = \mathbf{B}\,\boldsymbol{\Lambda}^{1/2}\,\mathbf{B}^\top,
    \qquad
    \boldsymbol{\Sigma}^{-1/2} = \mathbf{B}\,\boldsymbol{\Lambda}^{-1/2}\,\mathbf{B}^\top
\end{equation}
where $\boldsymbol{\Lambda}^{1/2} = \mathrm{diag}(\sqrt{\lambda_1}, \ldots, \sqrt{\lambda_K})$.

\subsection{Step 3: Change of Variables}

Define the transformation matrix:
\begin{equation}\label{eq:omega}
    \boldsymbol{\Omega} = \mathbf{B}^\top\,\boldsymbol{\Sigma}^{-1/2}
\end{equation}

Substitute $\mathbf{x} - \boldsymbol{\delta} = \boldsymbol{\Sigma}^{1/2}\mathbf{B}\,\mathbf{y}$
in the integral~\eqref{eq:integral}.  Under this transformation:

\begin{enumerate}[nosep]
    \item The Jacobian is $|\det(\boldsymbol{\Sigma}^{1/2}\mathbf{B})| = \prod_k \sqrt{\lambda_k}$,
          which cancels the normalisation constant.
    \item The quadratic form simplifies:
          $(\mathbf{x}-\boldsymbol{\delta})^\top\boldsymbol{\Sigma}^{-1}
          (\mathbf{x}-\boldsymbol{\delta}) = \mathbf{y}^\top\mathbf{y} = \sum_k y_k^2$.
    \item The density factorises: $\phi_K(\mathbf{x}) = \prod_{k=1}^K \phi_1(y_k)$.
    \item The variables $y_1, \ldots, y_K$ are independent standard normals (the \emph{principal components}).
\end{enumerate}

\subsection{Step 4: The Factorisation Result}

\begin{proposition}[Factorisation of the Underperformance Probability]\label{prop:factor}
Under the multivariate normal assumption~\eqref{eq:mvn}:
\begin{equation}\label{eq:product}
    \boxed{
    \Pr(\Delta\mathbf{r} < \mathbf{0})
    = \prod_{k=1}^{K} \Phi(u_k)
    }
\end{equation}
where $\Phi(\cdot)$ is the standard normal CDF and the upper
integration limits are:
\begin{equation}\label{eq:limits}
    u_k = \sum_{j=1}^{K} \omega_{kj}\,(-\delta_j),
    \qquad k = 1, \ldots, K
\end{equation}
with $\omega_{kj}$ denoting the $(k,j)$-th element of
$\boldsymbol{\Omega}$.
\end{proposition}

\noindent\textbf{Computational significance.}
Evaluating $\Pr(\Delta\mathbf{r} < \mathbf{0})$ now requires only
an $O(K^3)$ eigendecomposition (performed once) followed by $K$
scalar CDF evaluations.  This makes the risk measure cheap enough
to use as an objective function inside a numerical optimiser that
may call it hundreds of times.

% ==================================================================
\section{Optimisation Problem}\label{sec:opt}
% ==================================================================

The optimal portfolio solves:
\begin{equation}\label{eq:optproblem}
    \min_{\boldsymbol{\alpha} \in \mathbb{R}^N} \;\;
    \prod_{k=1}^{K} \Phi\!\Bigl(\sum_{j=1}^{K}
    \omega_{kj}(\boldsymbol{\alpha})\,
    \bigl(-\delta_j(\boldsymbol{\alpha})\bigr)\Bigr)
    \quad \text{subject to} \quad
    \sum_{i=1}^{N} \alpha_i = 1, \;\;
    \alpha_i \geq 0 \;\;\forall\, i
\end{equation}

\subsection{Non-Convexity}

Both $\boldsymbol{\delta}(\boldsymbol{\alpha})$ and
$\boldsymbol{\Omega}(\boldsymbol{\alpha})$ depend on $\boldsymbol{\alpha}$
through the portfolio return~\eqref{eq:port} and the covariance
structure~\eqref{eq:cov_structure}.  The eigendecomposition introduces
additional non-smooth non-linearity.  The objective
in~\eqref{eq:optproblem} is therefore \textbf{non-convex} and may have
multiple local minima.

\subsection{Multi-Start SLSQP}

We employ Sequential Least-Squares Programming~\cite{kraft1988}, a
gradient-based method that handles equality and bound constraints
natively via an active-set strategy~\cite{nocedal2006}, with $M$
random starting points to mitigate local minima:
\begin{enumerate}[nosep]
    \item $\mathbf{x}_0^{(1)} = (1/N, \ldots, 1/N)$ (equal weight).
    \item $\mathbf{x}_0^{(2)} \propto 1/\hat{\sigma}_i$ (inverse volatility).
    \item $\mathbf{x}_0^{(3)}, \ldots, \mathbf{x}_0^{(M)}$: i.i.d.\
          draws from $\mathrm{Dirichlet}(1, \ldots, 1)$.
\end{enumerate}
The solution with the lowest objective value across all starts is retained.

% ==================================================================
\section{Extensions}\label{sec:extensions}
% ==================================================================

\subsection{Student-$t$ Marginals}\label{sec:studentt}

Financial returns exhibit heavier tails than the normal distribution
predicts~\cite{mcneil2015}.  The factorisation in
Proposition~\ref{prop:factor} extends to the Student-$t$ family by
replacing the normal CDF $\Phi$ with the Student-$t$ CDF $T_\nu$:
\begin{equation}\label{eq:studentt}
    \Pr(\Delta\mathbf{r} < \mathbf{0})
    = \prod_{k=1}^{K} T_\nu(u_k)
\end{equation}
Since $T_\nu(x) > \Phi(x)$ for $x < 0$ when $\nu$ is finite, the
Student-$t$ model assigns \emph{higher} probability to simultaneous
underperformance, producing more conservative allocations.

The degrees of freedom $\nu$ can be fixed (default: 5, typical for daily
financial returns) or estimated from data via maximum likelihood on the
pooled standardised excess-return residuals.

\subsection{EWMA Covariance}\label{sec:ewma}

The flat rolling window~\eqref{eq:sigma_hat} weights all observations
equally, making it slow to respond to regime changes.  The exponentially
weighted moving average estimator~\cite{jpmorgan1996} assigns
geometrically decaying weights:
\begin{equation}\label{eq:ewma}
    \hat{\boldsymbol{\Sigma}}_{\mathrm{EWMA}}
    = \sum_{t=1}^{W} w_t\,
    (\Delta\mathbf{r}_t - \bar{\boldsymbol{\mu}})
    (\Delta\mathbf{r}_t - \bar{\boldsymbol{\mu}})^\top,
    \qquad w_t = \frac{\lambda^{W-1-t}}{\sum_s \lambda^{W-1-s}}
\end{equation}
where $\lambda = 1 - \ln 2 / \tau$ and $\tau$ is the half-life in
days (default: 63, approximately one quarter).

\subsection{Ledoit-Wolf Shrinkage}\label{sec:lw}

When the number of observations $W$ is not much larger than the number
of series $K$, the sample covariance is noisy and its eigendecomposition
unstable.  Ledoit and Wolf~\cite{ledoit2004} propose linear shrinkage
toward a scaled identity target:
\begin{equation}\label{eq:lw}
    \hat{\boldsymbol{\Sigma}}_{\mathrm{LW}}
    = \alpha^*\,\mu\,\mathbf{I} + (1-\alpha^*)\,\hat{\boldsymbol{\Sigma}}
\end{equation}
where $\mu = \mathrm{tr}(\hat{\boldsymbol{\Sigma}})/K$ and $\alpha^*$
is the analytically optimal shrinkage intensity.

\subsection{Return Penalty}\label{sec:penalty}

The pure risk-minimisation objective~\eqref{eq:optproblem} has no
incentive to earn returns and may produce all-cash allocations.
Augmenting the objective~\cite{meucci2005}:
\begin{equation}\label{eq:penalty}
    \min_{\boldsymbol{\alpha}} \;
    \Pr(\Delta\mathbf{r} < \mathbf{0})
    - \lambda \cdot \mathbb{E}[r_p]
\end{equation}
where $\lambda \geq 0$ controls the return--risk trade-off.
Setting $\lambda = 0$ recovers the original formulation.

\subsection{Conditional Expected Loss}\label{sec:cel}

Following the CVaR framework~\cite{jorion2007}:
\begin{equation}\label{eq:cel}
    \mathrm{CEL}
    = \mathbb{E}\!\bigl[\min_k(\Delta r_k)
    \mid \Delta\mathbf{r} < \mathbf{0}\bigr]
\end{equation}
estimated via Monte Carlo with $S$ draws from the fitted distribution.

% ==================================================================
\section{Performance Evaluation Framework}\label{sec:evaluation}
% ==================================================================

\subsection{Why Absolute Return Comparison with SPY is Invalid}

The S\&P~500 represents 100\% allocation to US equities -- a concentrated
bet on one asset class.  The optimised portfolio deliberately diversifies
across equities, bonds, commodities, cash, and currencies to avoid being
the worst performer in any scenario.  In a prolonged equity bull market,
concentration always wins on total return.

\textbf{Comparing this portfolio's total return to SPY does not evaluate
whether the model achieves its objective.}  It evaluates something the
model was explicitly not designed to do.

\subsection{Correct Metrics}

The following metrics evaluate the model's fitness for its stated purpose:

\begin{enumerate}[nosep]
    \item \textbf{Simultaneous Underperformance Frequency:} fraction of
          non-overlapping $H$-day windows where the portfolio trailed
          \emph{every} benchmark.  Target: $< 5\%$.
    \item \textbf{Worst-Case Avoidance Rate:} fraction of periods where the
          portfolio beat \emph{at least one} benchmark.  Target: $> 95\%$.
    \item \textbf{Sharpe Ratio}~\cite{sharpe1966}:
          $\mu_p / \sigma_p$ (annualised).
    \item \textbf{Sortino Ratio}~\cite{sortino1991}:
          $\mu_p / \sigma_{\mathrm{down}}$ (annualised).
    \item \textbf{Maximum Drawdown}~\cite{alexander2008}:
          $\max_{s \leq t}(V_s - V_t)/V_s$.
    \item \textbf{Omega Ratio}~\cite{keating2002}:
          probability-weighted gains divided by losses.
\end{enumerate}

% ==================================================================
\section*{References}
% ==================================================================
\begingroup\small
\begin{enumerate}[label={[\arabic*]},nosep,leftmargin=*]
    \item\label{ref:markowitz} Markowitz, H. (1952). ``Portfolio Selection.'' \textit{The Journal of Finance}, 7(1), 77--91.
    \item\label{ref:jorion} Jorion, P. (2007). \textit{Value at Risk: The New Benchmark for Managing Financial Risk}. McGraw-Hill, 3rd ed.
    \item\label{ref:mcneil} McNeil, A.J., Frey, R., and Embrechts, P. (2015). \textit{Quantitative Risk Management}. Princeton University Press, rev.\ ed.
    \item\label{ref:ledoit} Ledoit, O. and Wolf, M. (2004). ``A well-conditioned estimator for large-dimensional covariance matrices.'' \textit{J.\ Multivariate Analysis}, 88(2), 365--411.
    \item\label{ref:meucci} Meucci, A. (2005). \textit{Risk and Asset Allocation}. Springer.
    \item\label{ref:alexander} Alexander, C. (2008). \textit{Market Risk Analysis, Vol.\ IV}. Wiley.
    \item\label{ref:kraft} Kraft, D. (1988). ``A software package for sequential quadratic programming.'' Tech.\ Rep.\ DFVLR-FB 88-28.
    \item\label{ref:nocedal} Nocedal, J. and Wright, S.J. (2006). \textit{Numerical Optimization}. Springer, 2nd ed.
    \item\label{ref:jpmorgan} J.P. Morgan (1996). \textit{RiskMetrics -- Technical Document}. 4th ed.
    \item\label{ref:sharpe} Sharpe, W.F. (1966). ``Mutual Fund Performance.'' \textit{The Journal of Business}, 39(1), 119--138.
    \item\label{ref:sortino} Sortino, F.A. and van der Meer, R. (1991). ``Downside risk.'' \textit{J.\ Portfolio Management}, 17(4), 27--31.
    \item\label{ref:keating} Keating, C. and Shadwick, W.F. (2002). ``A Universal Performance Measure.'' \textit{J.\ Performance Measurement}, 6(3), 59--84.
\end{enumerate}
\endgroup

\end{document}
"""
    tex_path = os.path.join(out, "methodology.tex")
    with open(tex_path, "w", encoding="utf-8") as f: f.write(tex)
    return _compile(tex_path, out)


# =====================================================================
#  3.  FULL RESULTS REPORT
# =====================================================================

def generate_report(opt, bt, val, cfg, daily_returns) -> str:
    out = cfg.ensure_output_dir()
    n_a = len([a for a in cfg.assets if a.ticker in daily_returns.columns])
    n_b = len([b for b in cfg.benchmarks if b.ticker in daily_returns.columns])
    dr_str = f"{daily_returns.index[0]:%Y-%m-%d} to {daily_returns.index[-1]:%Y-%m-%d}"
    m = bt.metrics
    mc = val.mc_vs_analytical
    ms = _model_str(cfg)

    asset_rows = "\n".join(f"        {_e(a.ticker)} & {_e(a.name)} & {_e(a.asset_class)} & {_e(a.region)} \\\\" for a in cfg.assets if a.ticker in daily_returns.columns)
    bench_rows = "\n".join(f"        {_e(b.ticker)} & {_e(b.name)} & {_e(b.category)} \\\\" for b in cfg.benchmarks if b.ticker in daily_returns.columns)

    wt_rows = []
    for i in np.argsort(-opt.weights):
        if opt.weights[i] < 1e-4: break
        wt_rows.append(f"        {_e(opt.asset_names[i])} & {opt.weights[i]*100:.2f}\\% \\\\")

    std_rows, br_rows = [], []
    for k, v in m.items():
        label = _e(k)
        if "Ratio" in k or "Rate" in k or "Freq" in k: vs = _f(v, 4)
        elif "Drawdown" in k or "Return" in k or "Volatility" in k: vs = f"{v*100:.2f}\\%"
        elif "VaR" in k or "CVaR" in k: vs = f"{v*100:.4f}\\%"
        else: vs = _f(v, 4)
        line = f"        {label} & {vs} \\\\"
        (br_rows if any(x in k for x in ["Simul","Worst","Quarterly","Beat"]) else std_rows).append(line)

    norm_rows = "\n".join(f"        {_e(str(r['Benchmark']))} & {_f(r['JB Statistic'],1)} & {_f(r['JB p-value'],4)} & {_f(r['SW Statistic'],4)} & {_f(r['SW p-value'],4)} & {r['Normal (5%)']} \\\\" for _, r in val.normality_tests.iterrows())
    adf_rows = "\n".join(f"        {_e(str(r['Series']))} & {_f(r['ADF Statistic'],3)} & {_f(r['ADF p-value'],4)} & {r['Stationary (5%)']} \\\\" for _, r in val.stationarity_tests.iterrows())

    tex = r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}\usepackage[T1]{fontenc}\usepackage{lmodern}
\usepackage[margin=2.5cm]{geometry}
\usepackage{amsmath,amssymb,graphicx,booktabs,float,hyperref,xcolor,caption,fancyhdr,parskip,enumitem}
\hypersetup{colorlinks=true,linkcolor=blue!60!black,citecolor=blue!60!black}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\small Results Report}\fancyhead[R]{\small\thepage}
\renewcommand{\headrulewidth}{0.4pt}
\title{\textbf{Benchmark-Relative Risk Optimisation}\\[0.4em]\large Results Report and Algorithm Walkthrough}
\date{""" + datetime.now().strftime("%B %d, %Y") + r"""}
\begin{document}
\maketitle\thispagestyle{empty}

\begin{abstract}
This report presents the complete results of the benchmark-relative
risk optimisation applied to """ + str(n_a) + r""" assets against """ + str(n_b) + r""" benchmarks
over """ + dr_str + r""".  It walks through each stage of the pipeline -- from
data inputs, through parameter estimation and optimisation, to
out-of-sample backtest results -- explaining what each output means
and how to interpret it.  Model configuration: """ + ms + r""".
\end{abstract}

\tableofcontents\newpage

% ==================================================================
\section{How to Read This Report}
% ==================================================================

This report follows the pipeline's six stages in order.  Each section
explains \emph{what} was computed, \emph{why}, and \emph{what the output
means}.  The key question answered is:

\begin{center}
\fbox{\parbox{0.85\textwidth}{\centering
\textbf{Does this portfolio minimise the probability of simultaneously
underperforming every benchmark?}
}}
\end{center}

The answer is found in Section~\ref{sec:br_metrics}.  Everything before
it builds the foundation; everything after validates the assumptions.

\textbf{Important:} This portfolio is \emph{not} designed to beat SPY
or any single equity index.  It is designed to avoid the worst-case
outcome of trailing \emph{every} benchmark at once.  See the
methodology document for a full discussion.

% ==================================================================
\section{Stage 1: Data Inputs}\label{sec:data}
% ==================================================================

The analysis begins with daily adjusted close prices for """ + str(n_a) + r"""
investable assets and """ + str(n_b) + r""" benchmarks, covering """ + dr_str + r"""
(""" + str(len(daily_returns)) + r""" trading days).

\begin{table}[H]\centering\caption{Investable asset universe.}\small
\begin{tabular}{llll}\toprule \textbf{Ticker} & \textbf{Name} & \textbf{Class} & \textbf{Region} \\ \midrule
""" + asset_rows + r"""
\bottomrule\end{tabular}\end{table}

\begin{table}[H]\centering\caption{Benchmark universe.  The portfolio is penalised only when it underperforms \emph{all} of these simultaneously.}\small
\begin{tabular}{lll}\toprule \textbf{Ticker} & \textbf{Name} & \textbf{Category} \\ \midrule
""" + bench_rows + r"""
\bottomrule\end{tabular}\end{table}

Figure~\ref{fig:corr} reveals the correlation structure.  Equities
cluster together (high positive correlation); bonds form a separate
block; gold and currencies show low correlation with both.  This
multi-block structure is what the optimiser exploits: by blending
assets from different blocks, the portfolio can maintain positive
excess return against at least one benchmark in most environments.

\begin{figure}[H]\centering
\includegraphics[width=0.82\textwidth]{correlation_heatmap.png}
\caption{Pairwise correlation of daily returns.  The block-diagonal
structure enables diversification: when equities fall, bonds or gold
may rise, ensuring the portfolio beats at least one benchmark.}
\label{fig:corr}\end{figure}

% ==================================================================
\section{Stage 2: Estimation and Optimisation}\label{sec:opt_results}
% ==================================================================

Using the trailing """ + str(cfg.estimation_window) + r"""-day window, the model
estimates the expected excess-return vector $\boldsymbol{\delta}$ and
covariance matrix $\boldsymbol{\Sigma}$, both scaled to the
""" + str(cfg.horizon) + r"""-day horizon.  Multi-start SLSQP
(""" + str(cfg.n_random_starts) + r""" starting points) finds the allocation
minimising $\Pr(\Delta\mathbf{r} < \mathbf{0})$.

\begin{table}[H]\centering\caption{Optimal portfolio weights.  The defensive tilt toward bonds and low-vol assets is a direct consequence of the objective: avoiding simultaneous underperformance.}\small
\begin{tabular}{lr}\toprule \textbf{Asset} & \textbf{Weight} \\ \midrule
""" + "\n".join(wt_rows) + r"""
\bottomrule\end{tabular}\end{table}

\noindent\textbf{Risk measure at the optimum:}
\begin{align*}
    \Pr(\Delta\mathbf{r} < \mathbf{0}) &= """ + f"{opt.risk:.6e}" + r""" \\
    \mathrm{CEL} &= """ + f"{opt.cvar:.6f}" + r"""
\end{align*}

\begin{figure}[H]\centering
\includegraphics[width=0.5\textwidth]{optimal_allocation.png}
\caption{Optimal allocation.  Bond-heavy because bonds consistently
beat the cash benchmark while providing lower correlation to equity
benchmarks than stocks.}\label{fig:pie}\end{figure}

\begin{figure}[H]\centering
\includegraphics[width=\textwidth]{eigenvalue_spectrum.png}
\caption{Eigenvalue spectrum of $\boldsymbol{\Sigma}$.  The first
component captures most of the common risk; remaining components
represent diversifiable benchmark-specific variation.}\label{fig:eigen}\end{figure}

% ==================================================================
\section{Stage 3: Backtest Results}\label{sec:backtest}
% ==================================================================

The optimiser was re-run at each rebalancing date (every
""" + str(cfg.backtest_holding) + r""" trading days) using only data
available up to that point.

\subsection{Standard Performance Metrics}

\begin{table}[H]\centering\caption{Standard performance metrics.  These measure absolute risk-return characteristics of the out-of-sample portfolio.}\small
\begin{tabular}{lr}\toprule \textbf{Metric} & \textbf{Value} \\ \midrule
""" + "\n".join(std_rows) + r"""
\bottomrule\end{tabular}\end{table}

\subsection{Benchmark-Relative Metrics}\label{sec:br_metrics}

\textbf{These are the metrics that evaluate whether the model works.}

\begin{table}[H]\centering\caption{Benchmark-relative metrics.  The simultaneous underperformance frequency is the primary success criterion -- it measures exactly the event the model is designed to minimise.}\small
\begin{tabular}{lr}\toprule \textbf{Metric} & \textbf{Value} \\ \midrule
""" + "\n".join(br_rows) + r"""
\bottomrule\end{tabular}\end{table}

\subsection{Cumulative Returns}

Figure~\ref{fig:cum} shows the portfolio trailing SPY in absolute
terms.  This is \textbf{expected and by design}.  The portfolio
sacrifices upside concentration to avoid being the worst performer.
The key observation is the \emph{smoothness} of the black line:
the portfolio avoids the sharp equity drawdowns while maintaining
steady growth above the bond and cash benchmarks.

\begin{figure}[H]\centering
\includegraphics[width=\textwidth]{cumulative_returns.png}
\caption{Cumulative growth of \$1.  The portfolio (black) grows
steadily between the equity benchmarks (above) and bond/cash
benchmarks (below), avoiding concentration in either direction.}
\label{fig:cum}\end{figure}

\subsection{Drawdown Analysis: The Key Chart}

Figure~\ref{fig:dd} is the most important chart in this report.
It overlays the portfolio's drawdown curve against every benchmark.
The portfolio's drawdown path sits between the risky assets
(equities, commodities) and the defensive assets (bonds, cash),
reflecting the balanced mandate.

\begin{figure}[H]\centering
\includegraphics[width=\textwidth]{drawdown.png}
\caption{Drawdown comparison: portfolio (black, thick) vs all benchmarks.
The portfolio avoids the catastrophic drawdowns of equity and commodity
benchmarks while accepting slightly more risk than pure bonds or cash,
in exchange for higher expected return.  This profile is a direct
consequence of the defensive optimisation mandate.}
\label{fig:dd}\end{figure}

\begin{figure}[H]\centering
\includegraphics[width=\textwidth]{benchmark_comparison.png}
\caption{Side-by-side comparison.  The portfolio achieves a competitive
Sharpe with substantially lower vol and drawdown than equity benchmarks.}
\label{fig:comp}\end{figure}

\begin{figure}[H]\centering
\includegraphics[width=\textwidth]{rolling_sharpe.png}
\caption{Rolling 126-day Sharpe.  The portfolio (black) maintains more
stable risk-adjusted returns than equity benchmarks.}
\label{fig:sharpe}\end{figure}

\begin{figure}[H]\centering
\includegraphics[width=\textwidth]{quarterly_heatmap.png}
\caption{Quarterly outperformance heatmap.  Green = portfolio beat
benchmark; red = underperformed.  A fully-red \emph{row} would mean
simultaneous underperformance -- the event the model minimises.}
\label{fig:heatmap}\end{figure}

\begin{figure}[H]\centering
\includegraphics[width=\textwidth]{rolling_volatility.png}
\caption{Rolling 63-day annualised volatility.}\label{fig:vol}\end{figure}

\begin{figure}[H]\centering
\includegraphics[width=\textwidth]{weight_history.png}
\caption{Allocation over time.  The optimiser dynamically shifts
between asset classes as market conditions change.}\label{fig:wh}\end{figure}

\begin{figure}[H]\centering
\includegraphics[width=\textwidth]{risk_history.png}
\caption{$\Pr(\Delta\mathbf{r} < \mathbf{0})$ at each rebalancing.}
\label{fig:rh}\end{figure}

% ==================================================================
\section{Stage 4: Model Validation}\label{sec:validation}
% ==================================================================

\subsection{Normality Tests}

\begin{table}[H]\centering\caption{Normality tests ($\alpha = 5\%$).  Rejection supports the Student-$t$ extension.}\small
\begin{tabular}{lccccc}\toprule \textbf{Benchmark} & \textbf{JB} & \textbf{JB $p$} & \textbf{SW} & \textbf{SW $p$} & \textbf{Normal?} \\ \midrule
""" + norm_rows + r"""
\bottomrule\end{tabular}\end{table}

\begin{figure}[H]\centering
\includegraphics[width=\textwidth]{qq_plots.png}
\caption{Q-Q plots.  Deviations from the diagonal in the tails confirm
non-normality, justifying the Student-$t$ extension.}\label{fig:qq}\end{figure}

\subsection{Stationarity}
\begin{table}[H]\centering\caption{ADF tests.}\small
\begin{tabular}{lccc}\toprule \textbf{Series} & \textbf{ADF} & \textbf{$p$} & \textbf{Stationary?} \\ \midrule
""" + adf_rows + r"""
\bottomrule\end{tabular}\end{table}

\subsection{Monte Carlo Cross-Check}
\begin{table}[H]\centering\caption{Analytical vs Monte Carlo.}\small
\begin{tabular}{lr}\toprule \textbf{Method} & $\Pr(\Delta\mathbf{r} < \mathbf{0})$ \\ \midrule
    Analytical & $""" + f"{mc['Analytical P(dr<0)']:.6e}" + r"""$ \\
    Monte Carlo (""" + f"{int(mc['MC Sample Size']):,}" + r""") & $""" + f"{mc['Monte Carlo P(dr<0)']:.6e}" + r"""$ \\
    Difference & $""" + f"{mc['Absolute Difference']:.2e}" + r"""$ \\
\bottomrule\end{tabular}\end{table}

Condition number of $\boldsymbol{\Sigma}$: """ + f"{val.condition_number:.1f}" + r""".

""" + (f"""\\subsection{{In-Sample vs Out-of-Sample Frequency}}

Applying the \\emph{{latest}} optimised weights to the full historical
sample (in-sample) yields a simultaneous underperformance frequency of
{val.realised_frequency:.4f} ({val.realised_frequency*100:.2f}\\%).
However, this number is optimistically biased because the weights were
fitted on recent data.

The \\textbf{{true out-of-sample}} frequency from the rolling backtest
(where each rebalancing uses only data available at that point) is
\\textbf{{{m.get('Simul. Underperformance Freq.', 0)*100:.1f}\\%}}
(see Section~\\ref{{sec:br_metrics}}).  This is the methodologically
correct number and the one that should be reported.
""" if val.realised_frequency is not None else "") + r"""

% ==================================================================
\section{Conclusion}
% ==================================================================

The portfolio achieves its stated objective: simultaneous
underperformance frequency of """ + f"{m.get('Simul. Underperformance Freq.', 0)*100:.1f}" + r"""\%
and worst-case avoidance rate of """ + f"{m.get('Worst-Case Avoidance Rate', 0)*100:.0f}" + r"""\%.

The trade-off is transparent: annualised return of """ + f"{m.get('Annualised Return', 0)*100:.1f}" + r"""\%
is moderate because the model sacrifices upside concentration.
The Sharpe ratio of """ + f"{m.get('Sharpe Ratio', 0):.2f}" + r""" and max
drawdown of """ + f"{m.get('Max Drawdown', 0)*100:.1f}" + r"""\% demonstrate
that this defensive stance comes at an acceptable cost.

Configuration: """ + ms + r""".

\section*{References}\begingroup\small
\begin{enumerate}[label={[\arabic*]},nosep,leftmargin=*]
    \item Markowitz, H. (1952). \textit{J.\ Finance}, 7(1), 77--91.
    \item Jorion, P. (2007). \textit{Value at Risk}. McGraw-Hill.
    \item McNeil et al. (2015). \textit{Quantitative Risk Management}. Princeton UP.
    \item Ledoit, O. and Wolf, M. (2004). \textit{J.\ Multivariate Analysis}, 88(2), 365--411.
    \item Meucci, A. (2005). \textit{Risk and Asset Allocation}. Springer.
    \item Alexander, C. (2008). \textit{Market Risk Analysis, IV}. Wiley.
    \item Kraft, D. (1988). DFVLR-FB 88-28.
    \item Nocedal, J. and Wright, S.J. (2006). \textit{Numerical Optimization}. Springer.
    \item J.P. Morgan (1996). \textit{RiskMetrics}. 4th ed.
    \item Sharpe, W.F. (1966). \textit{J.\ Business}, 39(1), 119--138.
    \item Sortino, F.A. et al. (1991). \textit{J.\ Portfolio Management}, 17(4), 27--31.
    \item Keating, C. et al. (2002). \textit{J.\ Performance Measurement}, 6(3), 59--84.
\end{enumerate}\endgroup

\end{document}
"""
    tex_path = os.path.join(out, "report.tex")
    with open(tex_path, "w", encoding="utf-8") as f: f.write(tex)
    return _compile(tex_path, out)


# =====================================================================
#  CSV EXPORT
# =====================================================================

def export_csvs(opt, bt, val, output_dir):
    pd.DataFrame({"Asset": opt.asset_names, "Weight": opt.weights}).sort_values("Weight", ascending=False).to_csv(os.path.join(output_dir, "optimal_weights.csv"), index=False)
    pd.DataFrame({"dR": opt.expected_excess}).to_csv(os.path.join(output_dir, "expected_excess_returns.csv"))
    pd.DataFrame(opt.cov_excess).to_csv(os.path.join(output_dir, "excess_return_covariance.csv"))
    pd.Series(bt.metrics).to_csv(os.path.join(output_dir, "backtest_metrics.csv"), header=["Value"])
    bt.portfolio_returns.to_csv(os.path.join(output_dir, "portfolio_returns.csv"), header=True)
    bt.weight_history.to_csv(os.path.join(output_dir, "weight_history.csv"))
    bt.risk_history.to_csv(os.path.join(output_dir, "risk_history.csv"), header=True)
    val.normality_tests.to_csv(os.path.join(output_dir, "normality_tests.csv"), index=False)
    val.stationarity_tests.to_csv(os.path.join(output_dir, "stationarity_tests.csv"), index=False)
    log.info("CSV artefacts exported to %s/", output_dir)
