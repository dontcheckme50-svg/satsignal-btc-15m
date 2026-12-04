"""Prospective shadow-only checkpoint eligibility filter.

This policy annotates checkpoint observations for later settlement scoring. It
never changes the official checkpoint direction, probability, lock, or trade
actionability.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

POLICY_ID = "CHECKPOINT_SHADOW_GUARD_V1"
CONFIDENCE_FLOOR = 65.0
MAX_OFFICIAL_BRTI_AGE_SECONDS = 5.0
SUPPORTED_CHECKPOINTS = frozenset({"PRIMARY_10M", "CONFIRM_7M", "BACKUP_5M"})


def _enum_value(value: Any) -> str:
    return str(getattr(value, "value", value) or "").strip().upper()


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def build_checkpoint_shadow_candidate(
    checkpoint_type: str,
    signal: Any,
    confidence: Any,
    evidence: Mapping[str, Any] | None,
    radar_leadership: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Return an auditable shadow candidate without modifying the source forecast."""
    checkpoint = str(checkpoint_type or "").strip().upper()
    direction = _enum_value(signal)
    confidence_value = _finite_float(confidence)
    evidence = evidence if isinstance(evidence, Mapping) else {}
    radar_leadership = (
        radar_leadership if isinstance(radar_leadership, Mapping) else {}
    )

    brti_price = _finite_float(evidence.get("official_brti_price"))
    brti_age = _finite_float(evidence.get("official_brti_age_seconds"))
    brti_conflict = evidence.get("brti_conflict")
    kalshi_status = _enum_value(radar_leadership.get("kalshi_market_status"))
    kalshi_signal = _enum_value(radar_leadership.get("kalshi_market_signal"))

    reasons: list[str] = []
    if checkpoint not in SUPPORTED_CHECKPOINTS:
        reasons.append("UNSUPPORTED_CHECKPOINT")
    if direction not in {"UP", "DOWN"}:
        reasons.append("SOURCE_FORECAST_NOT_DIRECTIONAL")
    if brti_price is None or brti_price <= 0:
        reasons.append("OFFICIAL_BRTI_PRICE_UNAVAILABLE")
    if brti_age is None or not 0.0 <= brti_age <= MAX_OFFICIAL_BRTI_AGE_SECONDS:
        reasons.append("OFFICIAL_BRTI_NOT_FRESH")
    if brti_conflict is not False:
        reasons.append("SPOT_BRTI_CONFLICT_OR_UNKNOWN")
    if kalshi_status != "READY":
        reasons.append("KALSHI_MARKET_NOT_READY")
    if kalshi_signal not in {"UP", "DOWN"} or kalshi_signal != direction:
        reasons.append("KALSHI_MARKET_DOES_NOT_CONFIRM")
    if confidence_value is None or confidence_value < CONFIDENCE_FLOOR:
        reasons.append("CONFIDENCE_BELOW_FLOOR")

    eligible = not reasons
    return {
        "policy_id": POLICY_ID,
        "shadow_only": True,
        "eligible": eligible,
        "signal": direction if eligible else "WAIT",
        "source_signal": direction,
        "confidence": confidence_value,
        "confidence_floor": CONFIDENCE_FLOOR,
        "official_brti_price": brti_price,
        "official_brti_age_seconds": brti_age,
        "max_official_brti_age_seconds": MAX_OFFICIAL_BRTI_AGE_SECONDS,
        "brti_conflict": brti_conflict,
        "kalshi_market_status": kalshi_status or "UNKNOWN",
        "kalshi_market_signal": kalshi_signal or "UNKNOWN",
        "reasons": reasons,
    }
