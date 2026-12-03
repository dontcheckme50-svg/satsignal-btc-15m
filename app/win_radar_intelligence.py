"""Shadow-only settlement radar intelligence; never changes production forecasts."""
from __future__ import annotations

import math

from app.models import (
    ContractInfo,
    RadarLeadershipReport,
    RegimeReport,
    SettlementWinRadarIntelligenceReport,
    SettlementWinRadarReport,
    Signal,
    StructureHoldReport,
    WeaknessReport,
)


class SettlementWinRadarIntelligenceEngine:
    """Combine independent evidence families into a transparent research vote.

    This is deliberately not a probability model. Its alignment score is not a
    win probability and it never changes Engine E/F, checkpoint locks, or trade
    actionability. Missing, stale, or low-quality sources do not get votes.
    """

    MIN_BASELINE_EDGE = 0.05
    MIN_LEADERSHIP_QUALITY = 0.45
    MIN_STRUCTURE_QUALITY = 0.55
    MIN_KALSHI_MAX_SPREAD = 0.08
    MIN_CROSS_VENUE_AGREEMENT = 2.0 / 3.0

    def analyze(
        self,
        contract: ContractInfo,
        baseline: SettlementWinRadarReport,
        leadership: RadarLeadershipReport,
        absorption,
        structure: StructureHoldReport,
        weakness: WeaknessReport,
        regime: RegimeReport | None = None,
    ) -> SettlementWinRadarIntelligenceReport:
        if not contract.is_official_kalshi or contract.strike_source != "KALSHI_OFFICIAL":
            return SettlementWinRadarIntelligenceReport(
                status="BLOCKED_NON_OFFICIAL_CONTRACT",
                rationale="Shadow intelligence requires the active official Kalshi contract and strike.",
            )
        if baseline.status != "READY":
            return SettlementWinRadarIntelligenceReport(
                status="WAITING_FOR_BASELINE",
                rationale="Shadow intelligence waits for a valid official-BRTI settlement baseline.",
            )

        # Components are grouped into evidence families before aggregation.
        # This prevents correlated indicators from the same underlying feed
        # (BRTI distance/trend/structure, or trade-flow leadership/venue votes)
        # from being counted as independent full-strength votes.
        components: list[tuple[str, str, Signal, float]] = []
        ignored: list[str] = []
        up_probability = float(baseline.up_probability)
        if math.isfinite(up_probability) and 0.0 <= up_probability <= 1.0:
            if up_probability >= 0.5 + self.MIN_BASELINE_EDGE:
                components.append(("official_brti_probability", "official_brti", Signal.UP, 1.0))
            elif up_probability <= 0.5 - self.MIN_BASELINE_EDGE:
                components.append(("official_brti_probability", "official_brti", Signal.DOWN, 1.0))
            else:
                ignored.append("official_brti_probability:edge_too_small")
        else:
            ignored.append("official_brti_probability:invalid")

        leadership_quality = self._quality(getattr(leadership, "evidence_quality", 0.0))
        control = getattr(leadership, "effective_control", Signal.WAIT)
        if leadership.status == "READY" and leadership_quality >= self.MIN_LEADERSHIP_QUALITY and control in (Signal.UP, Signal.DOWN):
            components.append(("market_leadership", "aggressive_flow", control, 1.0))
        else:
            ignored.append("market_leadership:unconfirmed_or_low_quality")

        if (
            structure.status == "READY"
            and self._quality(structure.quality) >= self.MIN_STRUCTURE_QUALITY
            and structure.signal in (Signal.UP, Signal.DOWN)
        ):
            components.append(("official_brti_structure", "official_brti", structure.signal, 0.8))
        else:
            ignored.append("official_brti_structure:unconfirmed_or_low_quality")

        cross_signal = getattr(leadership, "cross_venue_signal", Signal.WAIT)
        if (
            leadership.cross_venue_status == "READY"
            and int(leadership.cross_venue_venue_count or 0) >= 2
            and self._quality(leadership.cross_venue_agreement_ratio) >= self.MIN_CROSS_VENUE_AGREEMENT
            and cross_signal in (Signal.UP, Signal.DOWN)
        ):
            components.append(("cross_venue_flow", "aggressive_flow", cross_signal, 0.75))
        else:
            ignored.append("cross_venue_flow:insufficient_agreement")

        kalshi_signal = getattr(leadership, "kalshi_market_signal", Signal.WAIT)
        spread = leadership.kalshi_quote_spread
        if (
            leadership.kalshi_market_status == "READY"
            and spread is not None
            and math.isfinite(float(spread))
            and 0.0 <= float(spread) <= self.MIN_KALSHI_MAX_SPREAD
            and kalshi_signal in (Signal.UP, Signal.DOWN)
        ):
            components.append(("kalshi_implied_probability", "kalshi_market", kalshi_signal, 1.0))
        else:
            ignored.append("kalshi_implied_probability:stale_wide_or_neutral")

        absorption_bias = float(getattr(weakness, "absorption_bias_score", 0.0) or 0.0)
        if (
            not weakness.feed_degraded
            and math.isfinite(absorption_bias)
            and abs(absorption_bias) >= 0.20
        ):
            components.append((
                "passive_absorption_response",
                "passive_response",
                Signal.UP if absorption_bias > 0 else Signal.DOWN,
                1.0,
            ))
        else:
            ignored.append("passive_absorption_response:weak_or_degraded")

        trend15 = baseline.trend_15s_bps
        trend60 = baseline.trend_60s_bps
        if (
            trend15 is not None and trend60 is not None
            and math.isfinite(float(trend15)) and math.isfinite(float(trend60))
            and abs(float(trend15)) >= 0.05 and abs(float(trend60)) >= 0.05
            and float(trend15) * float(trend60) > 0
        ):
            components.append((
                "official_brti_trend",
                "official_brti",
                Signal.UP if float(trend15) > 0 else Signal.DOWN,
                0.5,
            ))
        else:
            ignored.append("official_brti_trend:not_aligned")

        family_caps = {
            "official_brti": 0.35,
            "aggressive_flow": 0.30,
            "passive_response": 0.20,
            "kalshi_market": 0.15,
        }
        family_components: dict[str, list[tuple[Signal, float]]] = defaultdict(list)
        for _name, family, side, quality_weight in components:
            family_components[family].append((side, quality_weight))

        family_scores = {}
        family_votes = {}
        for family, entries in family_components.items():
            denominator = sum(weight for _, weight in entries)
            score = sum(
                weight * (1.0 if side == Signal.UP else -1.0)
                for side, weight in entries
            ) / denominator
            family_scores[family] = round(score, 4)
            # Neutralize a family when its own correlated components disagree.
            family_votes[family] = (
                Signal.UP if score >= 0.20
                else Signal.DOWN if score <= -0.20
                else Signal.WAIT
            )

        active_families = [
            (family, side, family_caps[family])
            for family, side in family_votes.items()
            if side in (Signal.UP, Signal.DOWN)
        ]
        total_weight = sum(weight for _, _, weight in active_families)
        signed_score = (
            sum(weight * (1.0 if side == Signal.UP else -1.0)
                for _, side, weight in active_families) / total_weight
            if total_weight > 0 else 0.0
        )
        up_score = (1.0 + signed_score) / 2.0
        down_score = 1.0 - up_score
        up_votes = sum(1 for _, side, _ in active_families if side == Signal.UP)
        down_votes = sum(1 for _, side, _ in active_families if side == Signal.DOWN)
        conflict = up_votes > 0 and down_votes > 0
        component_votes = {
            name: side.value for name, _family, side, _weight in components
        }
        component_votes.update({
            f"family_{family}": side.value
            for family, side in family_votes.items()
        })
        chop_index = self._quality(getattr(regime, "chop_index", 0.0)) if regime else 0.0
        high_chop = chop_index >= 0.70

        absorption_detected = bool(getattr(absorption, "absorption_detected", False))
        reversal_watch = bool(getattr(absorption, "reversal_watch", False))
        reversal_confirmed = bool(
            getattr(absorption, "reversal_confirmed", False)
            and self._quality(getattr(absorption, "trade_sample_quality", 0.0)) >= 0.45
        )
        reversal_risk = bool(
            (absorption_detected and not reversal_confirmed)
            or reversal_watch
            or getattr(leadership, "leadership_state", "") == "ABSORPTION_WARNING"
            or weakness.momentum_fading
            or weakness.volume_divergence
        )

        threshold = 0.25 if high_chop else 0.15
        if len(votes) < 2:
            signal = Signal.WAIT
            status = "INSUFFICIENT_INDEPENDENT_EVIDENCE"
        elif signed_score >= threshold:
            signal = Signal.UP
            status = "SHADOW_DIRECTIONAL"
        elif signed_score <= -threshold:
            signal = Signal.DOWN
            status = "SHADOW_DIRECTIONAL"
        else:
            signal = Signal.WAIT
            status = "SHADOW_CONFLICT_OR_CHOP"

        component_votes = {
            name: side.value for name, side, _ in votes
        }
        rationale = (
            f"Shadow-only alignment: {signal.value}; {len(votes)} qualified evidence "
            f"families, {up_votes} UP and {down_votes} DOWN votes. "
            f"Alignment score {up_score * 100.0:.1f}% UP / {down_score * 100.0:.1f}% DOWN; "
            f"high chop={high_chop}, reversal risk={reversal_risk}. "
            "These scores are evidence alignment, not calibrated settlement probabilities."
        )
        return SettlementWinRadarIntelligenceReport(
            status=status,
            signal=signal,
            up_alignment=round(up_score, 4),
            down_alignment=round(down_score, 4),
            signed_alignment=round(signed_score, 4),
            qualified_sources=len(votes),
            up_votes=up_votes,
            down_votes=down_votes,
            directional_conflict=conflict,
            high_chop=high_chop,
            chop_index=round(chop_index, 4),
            reversal_risk=reversal_risk,
            reversal_confirmed=reversal_confirmed,
            momentum_fading=bool(weakness.momentum_fading),
            volume_divergence=bool(weakness.volume_divergence),
            component_votes=component_votes,
            ignored_sources=ignored,
            rationale=rationale,
        )

    @staticmethod
    def _quality(value) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return 0.0
        return min(1.0, max(0.0, number)) if math.isfinite(number) else 0.0
