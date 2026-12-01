"""Strict arithmetic for official CF Benchmarks BRTI settlement windows.

This module is deliberately independent of live prediction decisions. It accepts
only timestamped official BRTI observations and never fills missing samples.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import math
from statistics import median
from typing import Iterable


WINDOW_SECONDS = 60.0
MIN_WINDOW_COVERAGE_SECONDS = 58.0
MAX_SUPPORTED_SAMPLE_INTERVAL_SECONDS = 1.25
MIN_EXPECTED_SAMPLE_COVERAGE = 0.95
MAX_GAP_MULTIPLIER = 2.5
PRICE_QUANTUM = Decimal("0.01")


def _finite_positive(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def round_settlement_price(value: float) -> float:
    """Round a positive settlement average to cents using decimal half-up."""
    number = _finite_positive(value)
    if number is None:
        raise ValueError("settlement average must be a finite positive number")
    try:
        rounded = Decimal(str(number)).quantize(PRICE_QUANTUM, rounding=ROUND_HALF_UP)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError("settlement average cannot be rounded to cents") from exc
    return float(rounded)


def settlement_outcome(closing_average: float, official_opening_target: float) -> str:
    """Apply KXBTC15M's greater-than-or-equal YES/UP settlement comparison."""
    closing = _finite_positive(closing_average)
    target = _finite_positive(official_opening_target)
    if closing is None or target is None:
        raise ValueError("closing average and official opening target must be positive finite prices")
    rounded_closing = round_settlement_price(closing)
    rounded_target = round_settlement_price(target)
    return "UP" if rounded_closing >= rounded_target else "DOWN"


def calculate_closing_window(
    observations: Iterable[tuple[float, float]],
    close_timestamp: float,
) -> dict:
    """Calculate a strict 60-second BRTI sample mean ending at close_timestamp.

    The half-open interval is [close_timestamp - 60, close_timestamp).
    Exactly one official BRTI value is required in each of the 60 one-second
    buckets. The 5Hz transport stream is not averaged as though its five
    updates per second were five settlement seconds. A missing or duplicate
    second makes the result unavailable. No stale-value carry-forward,
    interpolation, spot proxy, or synthetic value is permitted.

    This is a local diagnostic calculation; Kalshi's verified expiration_value
    remains authoritative for official grading.
    """
    close_ts = _finite_positive(close_timestamp)
    if close_ts is None:
        return {"status": "INVALID_CLOSE_TIMESTAMP", "average": None, "rounded_average": None}

    start_ts = close_ts - WINDOW_SECONDS
    parsed = []
    try:
        iterator = iter(observations)
    except TypeError:
        iterator = iter(())

    for item in iterator:
        try:
            ts = float(item[0])
            price = float(item[1])
        except (TypeError, ValueError, IndexError, KeyError, OverflowError):
            continue
        if not math.isfinite(ts) or not math.isfinite(price) or price <= 0:
            continue
        if start_ts <= ts < close_ts:
            parsed.append((ts, price))

    if not parsed:
        return {
            "status": "INSUFFICIENT_COVERAGE", "average": None,
            "rounded_average": None, "sample_count": 0,
            "window_start": start_ts, "window_end": close_ts,
        }

    timestamps = [row[0] for row in parsed]
    if len(set(timestamps)) != len(timestamps):
        return {
            "status": "DUPLICATE_TIMESTAMP", "average": None,
            "rounded_average": None, "sample_count": len(parsed),
            "window_start": start_ts, "window_end": close_ts,
        }
    if any(right < left for left, right in zip(timestamps, timestamps[1:])):
        return {
            "status": "OUT_OF_ORDER_TIMESTAMP", "average": None,
            "rounded_average": None, "sample_count": len(parsed),
            "window_start": start_ts, "window_end": close_ts,
        }

    # KXBTC15M's rule specifies sixty one-second BRTI values. Do not
    # average all 5Hz transport updates: those are a separate, higher-rate
    # stream and are not interchangeable with the 60 one-second samples.
    if abs(close_ts - round(close_ts)) > 1e-6:
        return {
            "status": "NON_WHOLE_SECOND_CLOSE", "average": None,
            "rounded_average": None, "sample_count": len(parsed),
            "window_start": start_ts, "window_end": close_ts,
        }

    # Reject a higher-rate stream before bucketing. A 5Hz feed can contain
    # several distinct timestamps that round into the same one-second bucket;
    # those are not interchangeable with one settlement observation/second.
    if any((right[0] - left[0]) < 0.75 for left, right in zip(parsed, parsed[1:])):
        return {
            "status": "NOT_ONE_SECOND_SAMPLED", "average": None,
            "rounded_average": None, "sample_count": len(parsed),
            "window_start": start_ts, "window_end": close_ts,
        }

    expected_seconds = set(range(int(round(start_ts)), int(round(close_ts))))
    observed_by_second = {}
    for ts, price in parsed:
        second = int(round(ts))
        if abs(ts - second) > 0.25:
            return {
                "status": "NOT_ONE_SECOND_SAMPLED", "average": None,
                "rounded_average": None, "sample_count": len(parsed),
                "window_start": start_ts, "window_end": close_ts,
            }
        if second not in expected_seconds or second in observed_by_second:
            return {
                "status": "DUPLICATE_OR_OUTSIDE_SECOND_BUCKET", "average": None,
                "rounded_average": None, "sample_count": len(parsed),
                "window_start": start_ts, "window_end": close_ts,
            }
        observed_by_second[second] = price

    if set(observed_by_second) != expected_seconds:
        return {
            "status": "INCOMPLETE_OR_GAPPED_WINDOW", "average": None,
            "rounded_average": None, "sample_count": len(parsed),
            "expected_sample_count": 60,
            "missing_seconds": sorted(expected_seconds - set(observed_by_second)),
            "window_start": start_ts, "window_end": close_ts,
        }

    ordered_prices = [observed_by_second[second] for second in sorted(expected_seconds)]
    decimal_average = sum(
        (Decimal(str(price)) for price in ordered_prices), Decimal("0")
    ) / Decimal(len(ordered_prices))
    average = float(decimal_average)
    rounded_average = float(
        decimal_average.quantize(PRICE_QUANTUM, rounding=ROUND_HALF_UP)
    )
    return {
        "status": "READY",
        "average": average,
        "rounded_average": rounded_average,
        "sample_count": len(parsed),
        "expected_sample_count": 60,
        "window_start": start_ts,
        "window_end": close_ts,
    }
