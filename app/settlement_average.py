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

    The half-open interval is [close_timestamp - 60, close_timestamp). The
    feed can provide either its standard ~1Hz channel or its ~5Hz channel, so
    expected sample count is inferred from the observed cadence rather than
    hard-coded to 60. A cadence change, duplicate timestamp, missing sample,
    or inadequate edge coverage makes the result unavailable. No stale-value
    carry-forward, interpolation, spot proxy, or synthetic value is permitted.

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
    if any(right == left for left, right in zip(timestamps, timestamps[1:])):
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

    intervals = [right - left for left, right in zip(timestamps, timestamps[1:])]
    if not intervals:
        return {
            "status": "INSUFFICIENT_COVERAGE", "average": None,
            "rounded_average": None, "sample_count": len(parsed),
            "window_start": start_ts, "window_end": close_ts,
        }

    cadence = median(intervals)
    if (
        not math.isfinite(cadence)
        or cadence <= 0
        or cadence > MAX_SUPPORTED_SAMPLE_INTERVAL_SECONDS
    ):
        return {
            "status": "UNSUPPORTED_OR_MIXED_CADENCE", "average": None,
            "rounded_average": None, "sample_count": len(parsed),
            "median_sample_interval_seconds": cadence,
            "window_start": start_ts, "window_end": close_ts,
        }

    max_gap = max(intervals)
    expected_count = int(round(WINDOW_SECONDS / cadence))
    minimum_count = max(2, int(math.ceil(expected_count * MIN_EXPECTED_SAMPLE_COVERAGE)))
    covered_span = timestamps[-1] - timestamps[0]
    edge_tolerance = max(cadence * 1.5, 0.25)
    if (
        len(parsed) != expected_count
        or len(parsed) < minimum_count
        or covered_span < MIN_WINDOW_COVERAGE_SECONDS
        or timestamps[0] > start_ts + edge_tolerance
        or timestamps[-1] < close_ts - edge_tolerance
        or max_gap > cadence * MAX_GAP_MULTIPLIER
    ):
        return {
            "status": "INCOMPLETE_OR_GAPPED_WINDOW", "average": None,
            "rounded_average": None, "sample_count": len(parsed),
            "expected_sample_count": expected_count,
            "median_sample_interval_seconds": cadence,
            "max_gap_seconds": max_gap,
            "covered_span_seconds": covered_span,
            "window_start": start_ts, "window_end": close_ts,
        }

    decimal_average = sum(
        (Decimal(str(price)) for _, price in parsed), Decimal("0")
    ) / Decimal(len(parsed))
    average = float(decimal_average)
    rounded_average = float(
        decimal_average.quantize(PRICE_QUANTUM, rounding=ROUND_HALF_UP)
    )
    return {
        "status": "READY",
        "average": average,
        "rounded_average": rounded_average,
        "sample_count": len(parsed),
        "expected_sample_count": expected_count,
        "median_sample_interval_seconds": cadence,
        "max_gap_seconds": max_gap,
        "covered_span_seconds": covered_span,
        "window_start": start_ts,
        "window_end": close_ts,
    }
