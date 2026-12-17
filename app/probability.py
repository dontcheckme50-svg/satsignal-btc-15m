"""Lightweight standard-normal probability helpers.

Uses only Python's standard library so the production web process does not
need to load SciPy just to evaluate a normal CDF.
"""
import math


def normal_cdf(value: float) -> float:
    """Return the standard normal cumulative distribution function."""
    value = float(value)
    if math.isnan(value):
        return math.nan
    scaled = value / math.sqrt(2.0)
    # erfc avoids catastrophic cancellation in the negative tail.
    if value < 0.0:
        return 0.5 * math.erfc(-scaled)
    return 1.0 - 0.5 * math.erfc(scaled)
