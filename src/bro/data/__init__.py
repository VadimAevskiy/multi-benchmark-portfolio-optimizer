"""Data acquisition and preprocessing."""

from bro.data.loader import load_market_data
from bro.data.synthetic import generate_synthetic_data

__all__ = ["load_market_data", "generate_synthetic_data"]
