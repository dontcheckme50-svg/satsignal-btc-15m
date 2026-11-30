"""Shared signal semantics for SATSIGNAL's six coordinated engines.

These helpers define direction, neutrality, and evidence quality consistently.
They intentionally do not assign predictive weights or create a seventh vote.
"""
import math
from typing import Iterable

from app.models import Signal


def clamp_quality(value: float) -> float:
    """Normalize a finite evidence-quality value to the inclusive 0..1 range."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not math.isfinite(number):
        return 0.0
    return max(0.0, min(1.0, number))


def is_directional(signal: Signal) -> bool:
    return signal in (Signal.UP, Signal.DOWN)


def opposes(left: Signal, right: Signal) -> bool:
    """WAIT is neutral, never the opposite of UP or DOWN."""
    return is_directional(left) and is_directional(right) and left != right


def has_opposing_directional_votes(signals: Iterable[Signal]) -> bool:
    directional = {signal for signal in signals if is_directional(signal)}
    return Signal.UP in directional and Signal.DOWN in directional


def direction_from_score(score: float, threshold: float) -> Signal:
    """Convert a signed score to a direction using a symmetric deadband."""
    try:
        value, edge = float(score), abs(float(threshold))
    except (TypeError, ValueError, OverflowError):
        return Signal.WAIT
    if not math.isfinite(value) or not math.isfinite(edge) or edge <= 0.0:
        return Signal.WAIT
    if value >= edge:
        return Signal.UP
    if value <= -edge:
        return Signal.DOWN
    return Signal.WAIT


def direction_from_probability(up_probability: float, edge: float = 0.06) -> Signal:
    """Convert an UP probability to direction with a symmetric neutral band."""
    try:
        probability, margin = float(up_probability), abs(float(edge))
    except (TypeError, ValueError, OverflowError):
        return Signal.WAIT
    if (
        not math.isfinite(probability)
        or not math.isfinite(margin)
        or not 0.0 <= probability <= 1.0
        or not 0.0 < margin < 0.5
    ):
        return Signal.WAIT
    if probability >= 0.5 + margin:
        return Signal.UP
    if probability <= 0.5 - margin:
        return Signal.DOWN
    return Signal.WAIT
