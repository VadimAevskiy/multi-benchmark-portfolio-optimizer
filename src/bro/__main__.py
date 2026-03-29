"""
CLI entry point.
=================

Run the full pipeline::

    python -m bro                              # all defaults (Student-t, EWMA, LW)
    python -m bro --horizon 126                # override horizon
    python -m bro --no-student-t --no-ewma     # revert to original normal/flat model
    python -m bro --return-penalty 0.5         # add return incentive
"""

from __future__ import annotations

import argparse
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="bro",
        description="Benchmark-Relative Risk Optimizer",
    )
    # Data
    p.add_argument("--data-start", default="2010-01-01")
    p.add_argument("--data-end",   default="2025-03-28")
    # Estimation
    p.add_argument("--window",  type=int,   default=252,  help="Estimation window (trading days)")
    p.add_argument("--horizon", type=int,   default=63,   help="Investment horizon (trading days)")
    p.add_argument("--starts",  type=int,   default=10,   help="Multi-start random initialisations")
    # Model improvements
    p.add_argument("--no-student-t",   action="store_true", help="Disable Student-t (use normal)")
    p.add_argument("--student-t-df",   type=float, default=5.0, help="Student-t df (0 = auto-fit)")
    p.add_argument("--mc-objective",   action="store_true", help="Use MC as the optimizer objective")
    p.add_argument("--return-penalty", type=float, default=0.0, help="Return penalty lambda (0 = pure risk)")
    p.add_argument("--no-ewma",        action="store_true", help="Disable EWMA covariance")
    p.add_argument("--ewma-halflife",  type=int,   default=63, help="EWMA half-life in days")
    p.add_argument("--no-ledoit-wolf", action="store_true", help="Disable Ledoit-Wolf shrinkage")
    # Output
    p.add_argument("--output-dir", default="outputs")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    from bro.config import PipelineConfig
    from bro.pipeline import run_pipeline

    cfg = PipelineConfig(
        data_start=args.data_start,
        data_end=args.data_end,
        estimation_window=args.window,
        horizon=args.horizon,
        n_random_starts=args.starts,
        use_student_t=not args.no_student_t,
        student_t_df=args.student_t_df,
        use_mc_objective=args.mc_objective,
        return_penalty=args.return_penalty,
        use_ewma_cov=not args.no_ewma,
        ewma_halflife=args.ewma_halflife,
        use_ledoit_wolf=not args.no_ledoit_wolf,
        output_dir=args.output_dir,
    )
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
