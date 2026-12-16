import pytest

from app.engines import RadarLeadershipEngine
from app.models import (
    AbsorptionReversalReport,
    ContractInfo,
    EvidenceMetrics,
    Signal,
)


def _contract(**overrides):
    values = dict(
        ticker="KXBTC15M-RADAR-TEST",
        strike_price=100000.0,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=900.0,
        close_timestamp=1800.0,
        seconds_remaining=500.0,
        checkpoint_seconds_remaining=50.0,
        is_official_kalshi=True,
    )
    values.update(overrides)
    return ContractInfo(**values)


def _evidence(**overrides):
    values = dict(
        live_price=100010.0,
        distance_from_strike=10.0,
        distance_pct=0.01,
        buying_pressure_pct=80.0,
        selling_pressure_pct=20.0,
        trade_delta_60s=0.8,
        cvd_contract=1.2,
        volume_ratio=1.5,
        momentum_score=80.0,
        volatility_annualized=0.5,
        orderbook_imbalance=0.5,
        large_order_bias=0.4,
        structure_bias="BULLISH_HH_HL",
        raw_score=70.0,
        signal=Signal.UP,
        momentum_30s_available=True,
        flow_sample_quality=0.9,
    )
    values.update(overrides)
    return EvidenceMetrics(**values)


def _absorption(**overrides):
    values = dict(
        status="READY",
        classification="BUYER_ABSORPTION",
        directional_bias=Signal.DOWN,
        absorption_detected=True,
        reversal_watch=True,
        reversal_confirmed=False,
        strength=85.0,
        confidence=80.0,
        trade_sample_quality=0.9,
    )
    values.update(overrides)
    return AbsorptionReversalReport(**values)


def test_aggressive_buying_that_is_absorbed_is_not_mistaken_for_control():
    report = RadarLeadershipEngine().analyze(
        _evidence(), _absorption(), _contract()
    )

    assert report.status == "READY"
    assert report.dominant_aggressor == Signal.UP
    assert report.absorption_state == "BUYER_ABSORPTION"
    assert report.effective_control == Signal.WAIT
    assert "control is unconfirmed" in report.rationale


@pytest.mark.parametrize(
    "evidence_overrides,absorption_overrides,aggressor",
    [
        (
            {
                "buying_pressure_pct": 65.0,
                "selling_pressure_pct": 35.0,
                "trade_delta_60s": 0.3,
                "momentum_score": -80.0,
                "orderbook_imbalance": -0.8,
                "structure_bias": "BEARISH_LH_LL",
                "signal": Signal.DOWN,
            },
            {
                "classification": "BUYER_ABSORPTION",
                "directional_bias": Signal.DOWN,
                "reversal_confirmed": False,
            },
            Signal.UP,
        ),
        (
            {
                "buying_pressure_pct": 35.0,
                "selling_pressure_pct": 65.0,
                "trade_delta_60s": -0.3,
                "momentum_score": 80.0,
                "orderbook_imbalance": 0.8,
                "structure_bias": "BULLISH_HH_HL",
                "signal": Signal.UP,
            },
            {
                "classification": "SELLER_ABSORPTION",
                "directional_bias": Signal.UP,
                "reversal_confirmed": False,
            },
            Signal.DOWN,
        ),
    ],
)
def test_unconfirmed_absorption_never_awards_opposite_side_control(
    evidence_overrides, absorption_overrides, aggressor
):
    report = RadarLeadershipEngine().analyze(
        _evidence(**evidence_overrides),
        _absorption(**absorption_overrides),
        _contract(),
    )

    assert report.dominant_aggressor == aggressor
    assert report.reversal_confirmed is False
    assert report.effective_control == Signal.WAIT


def test_confirmed_bearish_reversal_transfers_control_to_down():
    report = RadarLeadershipEngine().analyze(
        _evidence(),
        _absorption(
            classification="BEARISH_REVERSAL_CONFIRMED",
            reversal_confirmed=True,
        ),
        _contract(),
    )

    assert report.dominant_aggressor == Signal.UP
    assert report.effective_control == Signal.DOWN
    assert report.reversal_confirmed is True


def test_sustained_downward_price_response_can_establish_down_control():
    report = RadarLeadershipEngine().analyze(
        _evidence(
            buying_pressure_pct=20.0,
            selling_pressure_pct=80.0,
            trade_delta_60s=-0.8,
            momentum_score=-80.0,
            orderbook_imbalance=-0.5,
            structure_bias="BEARISH_LH_LL",
            signal=Signal.DOWN,
        ),
        AbsorptionReversalReport(status="READY", classification="FLOW_ALIGNED"),
        _contract(),
    )

    assert report.dominant_aggressor == Signal.DOWN
    assert report.effective_control == Signal.DOWN
    assert report.down_control_score > report.up_control_score


def test_low_quality_sample_never_declares_a_control_side():
    report = RadarLeadershipEngine().analyze(
        _evidence(flow_sample_quality=0.2),
        AbsorptionReversalReport(status="READY"),
        _contract(),
    )

    assert report.status == "INSUFFICIENT_HISTORY"
    assert report.effective_control == Signal.WAIT


def test_nonofficial_contract_blocks_leadership_inference():
    report = RadarLeadershipEngine().analyze(
        _evidence(),
        _absorption(),
        _contract(
            ticker="SYNTH-BTC15M-TEST",
            strike_source="SYNTHETIC_OPEN_PROXY",
            is_official_kalshi=False,
        ),
    )

    assert report.status == "BLOCKED_NON_OFFICIAL_CONTRACT"
    assert report.effective_control == Signal.WAIT



def test_low_quality_confirmed_absorption_cannot_force_reversal_control():
    report = RadarLeadershipEngine().analyze(
        _evidence(),
        _absorption(
            classification="BEARISH_REVERSAL_CONFIRMED",
            reversal_confirmed=True,
            trade_sample_quality=0.20,
        ),
        _contract(),
    )

    assert report.status == "READY"
    assert report.reversal_confirmed is False
    assert report.effective_control == Signal.WAIT
    assert "control is unconfirmed" in report.rationale



def test_early_flow_aligned_sample_shows_developing_leader_before_60s_window():
    early = AbsorptionReversalReport(
        status="READY",
        classification="FLOW_ALIGNED",
        buy_volume_15s=0.08,
        sell_volume_15s=0.01,
        aligned_response_bps=1.2,
        trade_sample_quality=0.62,
    )
    report = RadarLeadershipEngine().analyze(
        _evidence(flow_sample_quality=0.10, momentum_30s_available=False),
        early,
        _contract(),
    )

    assert report.status == "EARLY_READ"
    assert report.provisional_leader == Signal.UP
    assert report.leadership_state == "BUILDING"
    assert report.effective_control == Signal.WAIT


def test_absorption_warning_does_not_call_aggressor_the_leader_without_price_progress():
    early = _absorption(
        aligned_response_bps=0.0,
        trade_sample_quality=0.70,
    )
    report = RadarLeadershipEngine().analyze(
        _evidence(flow_sample_quality=0.10, momentum_30s_available=False),
        early,
        _contract(),
    )

    assert report.provisional_leader == Signal.WAIT
    assert report.leadership_state == "ABSORPTION_WARNING"
    assert report.effective_control == Signal.WAIT


def test_absorption_can_show_passive_side_developing_when_price_moves_against_aggressor():
    early = _absorption(
        aligned_response_bps=-0.35,
        trade_sample_quality=0.70,
        directional_bias=Signal.DOWN,
    )
    report = RadarLeadershipEngine().analyze(
        _evidence(flow_sample_quality=0.10, momentum_30s_available=False),
        early,
        _contract(),
    )

    assert report.provisional_leader == Signal.DOWN
    assert report.leadership_state == "ABSORPTION_WARNING"
    assert report.effective_control == Signal.WAIT


def test_balanced_early_flow_does_not_invent_a_leader():
    early = AbsorptionReversalReport(
        status="READY",
        classification="BALANCED_FLOW",
        trade_sample_quality=0.80,
    )
    report = RadarLeadershipEngine().analyze(
        _evidence(flow_sample_quality=0.10, momentum_30s_available=False),
        early,
        _contract(),
    )

    assert report.provisional_leader == Signal.WAIT
    assert report.leadership_state == "NO_CLEAR_LEADER"



def test_absorption_warning_keeps_aggressor_as_developing_leader_when_price_still_rises():
    early = _absorption(
        aligned_response_bps=0.25,
        trade_sample_quality=0.70,
        buy_volume_15s=0.07,
        sell_volume_15s=0.01,
        directional_bias=Signal.DOWN,
    )
    report = RadarLeadershipEngine().analyze(
        _evidence(flow_sample_quality=0.10, momentum_30s_available=False),
        early,
        _contract(),
    )

    assert report.provisional_leader == Signal.UP
    assert report.leadership_state == "ABSORPTION_WARNING"
    assert report.effective_control == Signal.WAIT


def test_live_radar_holds_stable_control_through_a_single_opposite_tick():
    engine = RadarLeadershipEngine()
    contract = _contract()
    aligned_flow = AbsorptionReversalReport(
        status="READY",
        classification="FLOW_ALIGNED",
        buy_volume_15s=0.08,
        sell_volume_15s=0.01,
        aligned_response_bps=1.2,
        trade_sample_quality=0.90,
    )
    up_evidence = _evidence()
    stable = None
    for second in range(5):
        stable = engine.analyze(
            up_evidence, aligned_flow, contract, now=100.0 + second
        )

    assert stable is not None
    assert stable.effective_control == Signal.UP
    assert stable.raw_effective_control == Signal.UP
    assert stable.control_stability_state == "STABLE_UP"

    down_evidence = _evidence(
        buying_pressure_pct=20.0,
        selling_pressure_pct=80.0,
        trade_delta_60s=-0.8,
        momentum_score=-80.0,
        orderbook_imbalance=-0.5,
        structure_bias="BEARISH_LH_LL",
        signal=Signal.DOWN,
    )
    one_tick = engine.analyze(
        down_evidence, aligned_flow, contract, now=105.0
    )

    assert one_tick.raw_effective_control == Signal.DOWN
    assert one_tick.effective_control == Signal.UP
    assert one_tick.control_stability_state in (
        "STABLE_UP", "HOLDING_UP_THROUGH_NOISE"
    )
    assert one_tick.control_margin >= 0.0
    assert one_tick.raw_control_margin < 0.0


def test_control_report_groups_correlated_inputs_into_three_evidence_families():
    report = RadarLeadershipEngine().analyze(
        _evidence(),
        AbsorptionReversalReport(status="READY", classification="FLOW_ALIGNED"),
        _contract(),
    )

    families = report.evidence_families
    assert set(families) == {
        "aggressive_flow",
        "price_response",
        "passive_liquidity",
    }
    assert families["aggressive_flow"]["components"] == [
        "buy_sell_pressure",
        "trade_delta_60s",
    ]
    assert families["price_response"]["components"] == [
        "momentum_score",
        "price_structure",
    ]
    assert families["passive_liquidity"]["components"] == [
        "orderbook_imbalance",
    ]
    assert sum(item["weight"] for item in families.values()) == pytest.approx(1.0)
    assert sum(item["contribution"] for item in families.values()) == pytest.approx(
        report.raw_control_margin, abs=0.11
    )
    assert report.absorption_adjustment == 0.0


def test_absorption_is_reported_as_an_overlay_not_a_fourth_independent_family():
    report = RadarLeadershipEngine().analyze(
        _evidence(),
        _absorption(),
        _contract(),
    )

    assert set(report.evidence_families) == {
        "aggressive_flow",
        "price_response",
        "passive_liquidity",
    }
    assert report.absorption_adjustment < 0.0
    assert report.evidence_families["aggressive_flow"]["signal"] == "UP"
    assert report.effective_control == Signal.WAIT


def test_family_breakdown_does_not_change_existing_control_score():
    evidence = _evidence()
    report = RadarLeadershipEngine().analyze(
        evidence,
        AbsorptionReversalReport(status="READY", classification="FLOW_ALIGNED"),
        _contract(),
    )

    expected_base_score = (
        0.20 * ((evidence.buying_pressure_pct - evidence.selling_pressure_pct) / 100.0)
        + 0.20 * __import__("math").tanh(
            evidence.trade_delta_60s / max(0.05, abs(evidence.trade_delta_60s) + 0.05)
        )
        + 0.30 * (evidence.momentum_score / 100.0)
        + 0.15
        + 0.15 * evidence.orderbook_imbalance
    ) * 100.0
    assert report.raw_control_margin == pytest.approx(expected_base_score, abs=0.11)
