"""Strike-independent, shadow-only market direction research.

This engine deliberately accepts no contract, strike, BRTI, or settlement input.
It consumes validated independent market-evidence families only. Its output is
not wired to forecast locks, final decisions, or execution.
"""
from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple

from app.intelligence import clamp_quality, is_usable_evidence_family
from app.models import Signal


@dataclass(frozen=True)
class MarketDirectionReport:
    status: str
    signal: Signal
    score: float
    strength: float
    evidence_quality: float
    contributing_families: Tuple[str, ...]
    rationale: str


class MarketDirectionEngine:
    """Build a separate market-direction read without settlement-price inputs."""

    FAMILY_WEIGHTS = {
        "aggressive_flow": 0.45,
        "price_response": 0.35,
        "passive_liquidity": 0.20,
    }
    FAMILY_SOURCE_LIMITS = {
        "aggressive_flow": 60.0,
        "price_response": 5.0,
        "passive_liquidity": 5.0,
    }
    MIN_FAMILY_QUALITY = 0.50
    MIN_INDEPENDENT_FAMILIES = 2
    DIRECTION_THRESHOLD = 0.12

    def analyze(
        self,
        evidence_families: Optional[Mapping[str, object]],
        weakness,
        *,
        contract_ticker: str,
        now: float,
    ) -> MarketDirectionReport:
        families = evidence_families if isinstance(evidence_families, Mapping) else {}
        weakness_quality = getattr(weakness, "family_quality", {}) or {}
        contributions = []
        groups = set()
        quality_numerator = 0.0
        quality_denominator = 0.0

        for name, weight in self.FAMILY_WEIGHTS.items():
            family = families.get(name)
            if family is None or not is_usable_evidence_family(
                family,
                contract_ticker=contract_ticker,
                now=now,
                max_snapshot_age_seconds=5.0,
                max_source_age_seconds=self.FAMILY_SOURCE_LIMITS[name],
                min_quality=self.MIN_FAMILY_QUALITY,
            ):
                continue

            group = str(getattr(family, "independence_group", "") or "")
            if not group or group in groups:
                continue
            quality = clamp_quality(weakness_quality.get(name, family.quality))
            # Weakness-adjusted quality is the effective qualification gate;
            # raw family quality alone must not let degraded evidence count.
            if quality < self.MIN_FAMILY_QUALITY:
                continue
            groups.add(group)
            score = max(-1.0, min(1.0, float(family.score)))
            contributions.append((name, weight * score * quality, weight))
            quality_numerator += weight * quality
            quality_denominator += weight

        names = tuple(name for name, _, _ in contributions)
        if len(groups) < self.MIN_INDEPENDENT_FAMILIES:
            return MarketDirectionReport(
                status="INSUFFICIENT_INDEPENDENT_EVIDENCE",
                signal=Signal.WAIT,
                score=0.0,
                strength=0.0,
                evidence_quality=round(
                    quality_numerator / quality_denominator, 3
                ) if quality_denominator else 0.0,
                contributing_families=names,
                rationale=(
                    "WAIT: fewer than two fresh, qualified independent market "
                    "evidence families are available."
                ),
            )

        # Fixed family weights preserve the intended penalty for missing
        # evidence; unavailable families are not silently re-normalized away.
        score = sum(value for _, value, _ in contributions)
        weakness_score = max(
            0.0, min(100.0, float(getattr(weakness, "weakness_score", 0.0) or 0.0))
        )
        score *= 1.0 - min(0.75, weakness_score / 160.0)
        score = max(-1.0, min(1.0, score))
        signal = (
            Signal.UP if score >= self.DIRECTION_THRESHOLD
            else Signal.DOWN if score <= -self.DIRECTION_THRESHOLD
            else Signal.WAIT
        )
        quality = quality_numerator / quality_denominator if quality_denominator else 0.0
        return MarketDirectionReport(
            status="READY",
            signal=signal,
            score=round(score, 6),
            strength=round(abs(score) * 100.0, 1),
            evidence_quality=round(quality, 3),
            contributing_families=names,
            rationale=(
                f"Strike-independent market read: {signal.value}; "
                f"score {score:+.3f}; {len(groups)} independent families; "
                f"quality {quality:.2f}. This is shadow research only."
            ),
        )
