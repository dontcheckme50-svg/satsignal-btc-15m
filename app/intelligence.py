"""Shared signal semantics for SATSIGNAL's six coordinated engines.

These helpers define direction, neutrality, and evidence quality consistently.
They intentionally do not assign predictive weights or create a seventh vote.
"""
import math
from typing import Iterable, Optional

from app.models import EvidenceFamilySnapshot, Signal


def build_evidence_family(
    *,
    contract_ticker: str,
    evaluated_at: float,
    age_seconds: Optional[float] = None,
    horizon_seconds: float,
    score: float,
    quality: float,
    source: str,
    independence_group: str,
    components: Iterable[str],
):
    """Build a bounded, timestamped family observation without creating a new vote."""
    from app.models import EvidenceFamilySnapshot

    try:
        safe_score = float(score)
    except (TypeError, ValueError, OverflowError):
        safe_score = 0.0
    if not math.isfinite(safe_score):
        safe_score = 0.0
    safe_score = max(-1.0, min(1.0, safe_score))
    try:
        safe_time = float(evaluated_at)
    except (TypeError, ValueError, OverflowError):
        safe_time = 0.0
    if not math.isfinite(safe_time):
        safe_time = 0.0
    try:
        candidate_age = float(age_seconds) if age_seconds is not None else None
    except (TypeError, ValueError, OverflowError):
        candidate_age = None
    safe_age = (
        candidate_age
        if candidate_age is not None and math.isfinite(candidate_age) and candidate_age >= 0.0
        else None
    )
    try:
        safe_horizon = float(horizon_seconds)
    except (TypeError, ValueError, OverflowError):
        safe_horizon = 0.0
    if not math.isfinite(safe_horizon):
        safe_horizon = 0.0
    safe_horizon = max(0.0, safe_horizon)
    safe_quality = clamp_quality(quality)
    try:
        safe_components = list(components)
    except TypeError:
        safe_components = []
    return EvidenceFamilySnapshot(
        contract_ticker=str(contract_ticker),
        evaluated_at=safe_time,
        age_seconds=safe_age,
        horizon_seconds=safe_horizon,
        score=round(safe_score, 6),
        signal=direction_from_score(safe_score, 0.12),
        quality=safe_quality,
        source=str(source),
        independence_group=str(independence_group),
        components=safe_components,
    )




def is_usable_evidence_family(
    family: EvidenceFamilySnapshot,
    *,
    contract_ticker: str,
    now: float,
    max_snapshot_age_seconds: float,
    max_source_age_seconds: float,
    min_quality: float = 0.0,
) -> bool:
    """Reject cross-contract, stale, future-dated, or low-quality observations."""
    try:
        evaluated_at = float(family.evaluated_at)
        source_age = float(family.age_seconds)
        current_time = float(now)
        snapshot_limit = float(max_snapshot_age_seconds)
        source_limit = float(max_source_age_seconds)
    except (TypeError, ValueError, OverflowError):
        return False
    if not all(math.isfinite(x) for x in (evaluated_at, source_age, current_time, snapshot_limit, source_limit)):
        return False
    if family.contract_ticker != str(contract_ticker):
        return False
    if snapshot_limit < 0.0 or source_limit < 0.0:
        return False
    snapshot_age = current_time - evaluated_at
    if snapshot_age < 0.0 or snapshot_age > snapshot_limit:
        return False
    if source_age < 0.0 or source_age > source_limit:
        return False
    return clamp_quality(family.quality) >= clamp_quality(min_quality)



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
