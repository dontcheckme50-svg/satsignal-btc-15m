import pytest

from app.models import (
    AbsorptionReversalReport,
    ContractInfo,
    RadarLeadershipReport,
    RegimeReport,
    SettlementWinRadarReport,
    Signal,
    StructureHoldReport,
    WeaknessReport,
    MarketRegime,
)
from app.win_radar_intelligence import SettlementWinRadarIntelligenceEngine


def _contract():
    return ContractInfo(
        ticker="KXBTC15M-SHADOW-TEST",
        strike_price=100000.0,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=900.0,
        close_timestamp=1800.0,
        seconds_remaining=500.0,
        checkpoint_seconds_remaining=50.0,
        is_official_kalshi=True,
    )


def _baseline(**updates):
    values = dict(
        status="READY",
        signal=Signal.UP,
        up_probability=0.70,
        down_probability=0.30,
        trend_15s_bps=0.20,
        trend_60s_bps=0.30,
    )
    values.update(updates)
    return SettlementWinRadarReport(**values)


def _leadership(**updates):
    values = dict(
        status="READY",
        effective_control=Signal.UP,
        evidence_quality=0.80,
        cross_venue_status="READY",
        cross_venue_signal=Signal.UP,
        cross_venue_venue_count=3,
        cross_venue_agreement_ratio=1.0,
        kalshi_market_status="READY",
        kalshi_market_signal=Signal.UP,
        kalshi_quote_spread=0.03,
        leadership_state="CONFIRMED_CONTROL",
    )
    values.update(updates)
    return RadarLeadershipReport(**values)


def _structure(**updates):
    values = dict(status="READY", signal=Signal.UP, quality=0.80, score=0.7)
    values.update(updates)
    return StructureHoldReport(**values)


def _weakness(**updates):
    values = dict(
        weakness_score=10.0,
        absorption_bias_score=0.35,
        momentum_fading=False,
        volume_divergence=False,
        feed_degraded=False,
    )
    values.update(updates)
    return WeaknessReport(**values)


def _regime(**updates):
    values = dict(
        regime=MarketRegime.STABLE,
        volatility_percentile=40.0,
        chop_index=0.20,
        min_confidence_required=54.0,
        explanation="test",
    )
    values.update(updates)
    return RegimeReport(**values)


def test_shadow_engine_combines_qualified_evidence_without_claiming_probability():
    report = SettlementWinRadarIntelligenceEngine().analyze(
        _contract(),
        _baseline(),
        _leadership(),
        AbsorptionReversalReport(status="READY", classification="FLOW_ALIGNED"),
        _structure(),
        _weakness(),
        _regime(),
    )

    assert report.status == "SHADOW_DIRECTIONAL"
    assert report.signal == Signal.UP
    assert report.qualified_sources == 4
    assert report.component_votes["family_official_brti"] == "UP"
    assert report.component_votes["family_aggressive_flow"] == "UP"
    assert report.up_alignment > report.down_alignment
    assert "not calibrated settlement probabilities" in report.rationale
    assert "kalshi_implied_probability" in report.component_votes


def test_unconfirmed_absorption_raises_risk_but_does_not_flip_shadow_side():
    report = SettlementWinRadarIntelligenceEngine().analyze(
        _contract(),
        _baseline(),
        _leadership(leadership_state="ABSORPTION_WARNING"),
        AbsorptionReversalReport(
            status="READY",
            absorption_detected=True,
            reversal_watch=True,
            reversal_confirmed=False,
            trade_sample_quality=0.80,
        ),
        _structure(),
        _weakness(momentum_fading=True),
        _regime(),
    )

    assert report.signal == Signal.UP
    assert report.reversal_risk is True
    assert report.reversal_confirmed is False


def test_conflicting_evidence_in_high_chop_withholds_shadow_direction():
    report = SettlementWinRadarIntelligenceEngine().analyze(
        _contract(),
        _baseline(),
        _leadership(
            effective_control=Signal.DOWN,
            cross_venue_signal=Signal.DOWN,
            kalshi_market_signal=Signal.DOWN,
        ),
        AbsorptionReversalReport(status="INSUFFICIENT_HISTORY"),
        _structure(signal=Signal.UP),
        _weakness(absorption_bias_score=0.0),
        _regime(chop_index=0.90),
    )

    assert report.directional_conflict is True
    assert report.high_chop is True
    assert report.signal == Signal.WAIT
    assert report.status == "SHADOW_CONFLICT_OR_CHOP"


def test_low_quality_or_stale_sources_do_not_vote():
    report = SettlementWinRadarIntelligenceEngine().analyze(
        _contract(),
        _baseline(up_probability=0.52, trend_15s_bps=None, trend_60s_bps=None),
        _leadership(
            status="INSUFFICIENT_HISTORY",
            evidence_quality=0.10,
            cross_venue_status="INSUFFICIENT_VENUES",
            kalshi_market_status="STALE",
        ),
        AbsorptionReversalReport(status="UNAVAILABLE"),
        _structure(status="BUILDING_HISTORY", quality=0.20),
        _weakness(absorption_bias_score=0.05, feed_degraded=True),
        _regime(),
    )

    assert report.signal == Signal.WAIT
    assert report.qualified_sources == 0
    assert report.status == "INSUFFICIENT_INDEPENDENT_EVIDENCE"


def test_shadow_engine_waits_when_official_baseline_is_not_ready():
    report = SettlementWinRadarIntelligenceEngine().analyze(
        _contract(),
        _baseline(status="WAITING_FOR_OFFICIAL_BRTI"),
        _leadership(),
        AbsorptionReversalReport(status="READY"),
        _structure(),
        _weakness(),
        _regime(),
    )

    assert report.status == "WAITING_FOR_BASELINE"
    assert report.signal == Signal.WAIT



def test_correlated_official_brti_components_neutralize_when_they_conflict():
    report = SettlementWinRadarIntelligenceEngine().analyze(
        _contract(),
        _baseline(up_probability=0.70, trend_15s_bps=-0.20, trend_60s_bps=-0.30),
        _leadership(
            effective_control=Signal.UP,
            cross_venue_signal=Signal.UP,
            kalshi_market_signal=Signal.UP,
        ),
        AbsorptionReversalReport(status="INSUFFICIENT_HISTORY"),
        _structure(signal=Signal.DOWN),
        _weakness(absorption_bias_score=0.0),
        _regime(),
    )

    # Baseline probability votes UP, while structure and aligned BRTI trend
    # vote DOWN. They are one family, so the family cannot become a false vote.
    assert report.component_votes["family_official_brti"] == "WAIT"


def test_correlated_aggressive_flow_components_neutralize_when_they_conflict():
    report = SettlementWinRadarIntelligenceEngine().analyze(
        _contract(),
        _baseline(),
        _leadership(
            effective_control=Signal.UP,
            cross_venue_signal=Signal.DOWN,
            cross_venue_venue_count=3,
            cross_venue_agreement_ratio=1.0,
            kalshi_market_signal=Signal.UP,
        ),
        AbsorptionReversalReport(status="INSUFFICIENT_HISTORY"),
        _structure(signal=Signal.UP),
        _weakness(absorption_bias_score=0.0),
        _regime(),
    )

    # Leadership and cross-venue flow are one family, not two independent votes.
    assert report.component_votes["family_aggressive_flow"] == "WAIT"
