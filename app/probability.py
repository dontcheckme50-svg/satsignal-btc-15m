"""Lightweight standard-normal probability helpers.

Uses only Python's standard library to avoid loading SciPy in the production
web process. The formula is mathematically equivalent to scipy.stats.norm.cdf.
"""
import math


def normal_cdf(value: float) -> float:
    """Return the standard normal cumulative distribution function."""
    value = float(value)
    if math.isnan(value):
        return math.nan
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))
