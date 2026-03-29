"""
Logging.
========

Configures a project-wide logger with coloured console output and
optional file logging.  Every module imports ``log`` from here::

    from bro.logger import log
    log.info("Starting optimisation with %d assets", n)
"""

from __future__ import annotations

import logging
import sys
from typing import Optional


_FMT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE = "%H:%M:%S"


def setup_logger(
    name: str = "bro",
    level: int = logging.INFO,
    logfile: Optional[str] = None,
) -> logging.Logger:
    """
    Create (or retrieve) the project logger.

    Parameters
    ----------
    name : str
        Logger name.
    level : int
        Minimum severity (default ``INFO``).
    logfile : str, optional
        If given, also write to this file.

    Returns
    -------
    logging.Logger
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # already configured

    logger.setLevel(level)
    formatter = logging.Formatter(_FMT, datefmt=_DATE)

    # Console handler
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    logger.addHandler(console)

    # Optional file handler
    if logfile:
        fh = logging.FileHandler(logfile, mode="w")
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger


log = setup_logger()
