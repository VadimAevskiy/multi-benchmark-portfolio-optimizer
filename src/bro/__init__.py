"""
Benchmark-Relative Risk Optimizer (BRO)
========================================

Minimise the probability of simultaneous underperformance against
multiple benchmarks via PCA decomposition of the excess-return
covariance matrix.

Quick start::

    from bro.config import PipelineConfig
    from bro.pipeline import run_pipeline

    config = PipelineConfig()
    results = run_pipeline(config)
"""

__version__ = "1.0.0"
