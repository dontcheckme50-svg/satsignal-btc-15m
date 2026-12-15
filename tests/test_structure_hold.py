import inspect

from app.engines import EarlyPredictionEngine
from app.models import (
    AbsorptionReversalReport,
    ContractInfo,
    EvidenceFamilySnapshot,
    EvidenceMetrics,
    RadarLeadershipReport,
    Signal,
    StructureHoldReport,
    WeaknessReport,
)
from app.structure_hold import StructureHoldEngine


def _contract(**overrides):
    values = dict(
        ticker="KXBTC15M-STRUCTURE",
        strike_price=100000.0,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=1000.0,
        close_timestamp=1900.0,
        seconds_remaining=600.0,
        checkpoint_seconds_remaining=300.0,
        is_official_kalshi=True,
    )
    values.update(overrides)
    return ContractInfo(**values)


def _path(now=1600.0, base=100000.0, slope=0.8):
    return [(float(ts), base + (ts - 1480.0) * slope) for ts in range(1480, int(now) + 1)]


def test_structure_engine_recognizes_higher_high_higher_low_hold():
    path = _path(slope=0.8)
    report = StructureHoldEngine().analyze(
        now=1600.0, contract=_contract(), brti_observations=path,
        official_brti_price=path[-1][1], official_brti_age_sec=0.2,
    )
    assert report.status == "READY"
    assert report.signal == Signal.UP
    assert report.state == "HOLDING_UP"
    assert report.higher_high and report.higher_low
    assert report.score > 0.30


def test_structure_engine_detects_recent_high_failure_before_strike_crossing():
    path = _path(base=100500.0, slope=0.8)
    path[-1] = (1600.0, path[-4][1] - 60.0)
    report = StructureHoldEngine().analyze(
        now=1600.0, contract=_contract(), brti_observations=path,
        official_brti_price=path[-1][1], official_brti_age_sec=0.2,
    )
    assert path[-1][1] > 100000.0
    assert report.break_down_confirmed
    assert report.state == "LOSING_UP"
    assert report.signal == Signal.DOWN


def test_structure_engine_detects_recent_low_failure_below_strike():
    path = _path(base=99500.0, slope=-0.8)
    path[-1] = (1600.0, path[-4][1] + 60.0)
    report = StructureHoldEngine().analyze(
        now=1600.0, contract=_contract(), brti_observations=path,
        official_brti_price=path[-1][1], official_brti_age_sec=0.2,
    )
    assert path[-1][1] < 100000.0
    assert report.break_up_confirmed
    assert report.state == "LOSING_DOWN"
    assert report.signal == Signal.UP


def test_structure_engine_recognizes_losing_upside_structure():
    path = _path(base=100500.0, slope=-0.8)
    report = StructureHoldEngine().analyze(
        now=1600.0, contract=_contract(), brti_observations=path,
        official_brti_price=path[-1][1], official_brti_age_sec=0.2,
    )
    assert report.status == "READY"
    assert report.signal == Signal.DOWN
    assert report.state == "LOSING_UP"
    assert report.lower_high and report.lower_low
    assert report.score < -0.30


def test_structure_engine_marks_bullish_recovery_below_strike_as_losing_down():
    path = _path(base=99500.0, slope=0.8)
    report = StructureHoldEngine().analyze(
        now=1600.0, contract=_contract(), brti_observations=path,
        official_brti_price=path[-1][1], official_brti_age_sec=0.2,
    )
    assert report.status == "READY"
    assert report.signal == Signal.UP
    assert report.state == "LOSING_DOWN"


def test_structure_engine_never_uses_nonofficial_contract_or_stale_brtI():
    blocked = StructureHoldEngine().analyze(
        now=1600.0, contract=_contract(is_official_kalshi=False),
        brti_observations=_path(), official_brti_price=100096.0,
        official_brti_age_sec=0.2,
    )
    stale = StructureHoldEngine().analyze(
        now=1600.0, contract=_contract(), brti_observations=_path(),
        official_brti_price=100096.0, official_brti_age_sec=8.0,
    )
    assert blocked.status == "BLOCKED_NON_OFFICIAL_CONTRACT"
    assert stale.status == "WAITING_FOR_OFFICIAL_BRTI"
    assert blocked.signal == stale.signal == Signal.WAIT


def test_structure_hold_can_qualify_early_engine_without_late_flow_sample():
    ev = EvidenceMetrics.model_construct(
        trade_delta_60s=0.0, buying_pressure_pct=50.0, selling_pressure_pct=50.0,
        flow_sample_quality=0.0, momentum_score=0.0, structure_bias="NEUTRAL",
        orderbook_imbalance=0.0, momentum_30s_available=False,
        evidence_families={},
    )
    weakness = WeaknessReport.model_construct(
        momentum_fading=False, weakness_score=0.0, feed_degraded=False,
        absorption_bias_score=0.0, family_quality={},
    )
    structure = StructureHoldReport(
        status="READY", state="HOLDING_UP", signal=Signal.UP,
        score=0.9, quality=0.8,
    )
    report = EarlyPredictionEngine().analyze(
        ev, weakness, _contract(), structure_hold=structure
    )
    assert report.active_window
    assert report.signal == Signal.UP
    assert report.confidence > 55.0


def test_family_based_early_engine_uses_qualified_structure_before_flow_is_strong():
    evaluated_at = 1300.0
    family = EvidenceFamilySnapshot(
        contract_ticker="KXBTC15M-STRUCTURE",
        evaluated_at=evaluated_at,
        age_seconds=0.0,
        horizon_seconds=60.0,
        score=0.0,
        signal=Signal.WAIT,
        quality=0.70,
        source="test",
        independence_group="test",
        components=[],
    )
    ev = EvidenceMetrics.model_construct(
        trade_delta_60s=0.0, buying_pressure_pct=50.0, selling_pressure_pct=50.0,
        flow_sample_quality=0.0, momentum_score=0.0, structure_bias="NEUTRAL",
        orderbook_imbalance=0.0, momentum_30s_available=False,
        evidence_families={
            "aggressive_flow": family,
            "passive_liquidity": family,
            "price_response": family,
        },
    )
    weakness = WeaknessReport.model_construct(
        momentum_fading=False, weakness_score=0.0, feed_degraded=False,
        absorption_bias_score=0.0,
        family_quality={"aggressive_flow": 0.70, "passive_liquidity": 0.70, "price_response": 0.70},
    )
    structure = StructureHoldReport(
        status="READY", state="LOSING_UP", signal=Signal.DOWN,
        score=-0.60, quality=0.80,
    )
    report = EarlyPredictionEngine().analyze(
        ev, weakness, _contract(), structure_hold=structure
    )
    assert report.signal == Signal.DOWN
    assert report.confidence > 55.0


def test_early_engine_exposes_structure_hold_input():
    assert "structure_hold" in inspect.signature(EarlyPredictionEngine.analyze).parameters


def test_unqualified_structure_does_not_force_early_direction():
    ev = EvidenceMetrics.model_construct(
        trade_delta_60s=0.0, buying_pressure_pct=50.0, selling_pressure_pct=50.0,
        flow_sample_quality=0.0, momentum_score=0.0, structure_bias="NEUTRAL",
        orderbook_imbalance=0.0, momentum_30s_available=False,
        evidence_families={},
    )
    weakness = WeaknessReport.model_construct(
        momentum_fading=False, weakness_score=0.0, feed_degraded=False,
        absorption_bias_score=0.0, family_quality={},
    )
    # READY alone is insufficient: quality is below the structure gate.
    structure = StructureHoldReport(
        status="READY", state="HOLDING_UP", signal=Signal.UP,
        score=1.0, quality=0.40,
    )
    report = EarlyPredictionEngine().analyze(
        ev, weakness, _contract(), structure_hold=structure
    )
    assert report.signal == Signal.WAIT



def test_structure_hold_does_not_count_same_confirmed_absorption_twice():
    path = _path(slope=0.8)
    absorption = AbsorptionReversalReport(
        status="READY", classification="BEARISH_ABSORPTION",
        directional_bias=Signal.DOWN, reversal_signal=Signal.DOWN,
        absorption_detected=True, reversal_confirmed=True,
        confidence=80.0, strength=80.0, trade_sample_quality=0.90,
    )
    radar = RadarLeadershipReport(
        status="READY", effective_control=Signal.DOWN,
        reversal_confirmed=True, evidence_quality=0.80,
    )
    engine = StructureHoldEngine()
    kwargs = dict(
        now=1600.0, contract=_contract(), brti_observations=path,
        official_brti_price=path[-1][1], official_brti_age_sec=0.2,
    )
    baseline = engine.analyze(**kwargs)
    radar_only = engine.analyze(**kwargs, radar_leadership=radar)
    both = engine.analyze(**kwargs, radar_leadership=radar, absorption=absorption)
    absorption_only = engine.analyze(**kwargs, absorption=absorption)

    # The radar score already includes this same confirmed absorption event.
    assert both.score == radar_only.score
    # The absorption report still contributes when no radar contribution exists.
    assert absorption_only.score < baseline.score


def test_structure_hold_keeps_independent_absorption_when_radar_is_not_confirmed():
    path = _path(slope=0.8)
    absorption = AbsorptionReversalReport(
        status="READY", directional_bias=Signal.DOWN,
        absorption_detected=True, reversal_confirmed=True,
        confidence=80.0,
    )
    radar = RadarLeadershipReport(
        status="READY", effective_control=Signal.DOWN,
        reversal_confirmed=False, evidence_quality=0.80,
    )
    kwargs = dict(
        now=1600.0, contract=_contract(), brti_observations=path,
        official_brti_price=path[-1][1], official_brti_age_sec=0.2,
    )
    engine = StructureHoldEngine()
    absorption_only = engine.analyze(**kwargs, absorption=absorption)
    with_unconfirmed_radar = engine.analyze(
        **kwargs, radar_leadership=radar, absorption=absorption
    )
    assert with_unconfirmed_radar.score == absorption_only.score
