from app.engines import FinalDecisionEngine
from app.models import (
    ContractInfo, EarlyPredictionReport, EvidenceMetrics, ForecastReport,
    MarketRegime, RadarLeadershipReport, RegimeReport, Signal, WeaknessReport,
)


def _inputs():
    now = 1_800_000_000.0
    contract = ContractInfo(
        ticker="KXBTC15M-RADAR-ARBITRATION",
        strike_price=100000.0,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=now - 100.0,
        close_timestamp=now + 800.0,
        seconds_remaining=800.0,
        checkpoint_seconds_remaining=80.0,
        is_official_kalshi=True,
    )
    evidence = EvidenceMetrics(
        live_price=100020.0, distance_from_strike=20.0, distance_pct=0.02,
        buying_pressure_pct=75.0, selling_pressure_pct=25.0,
        trade_delta_60s=0.8, cvd_contract=1.0, volume_ratio=1.5,
        momentum_score=65.0, volatility_annualized=0.5,
        orderbook_imbalance=0.5, large_order_bias=0.3,
        structure_bias="BULLISH_HH_HL", raw_score=65.0, signal=Signal.UP,
        flow_sample_quality=0.9, official_brti_price=100020.0,
        official_brti_age_seconds=0.5, strike_z_score=2.0,
        volatility_history_sufficient=True,
    )
    weakness = WeaknessReport(weakness_score=0.0)
    regime = RegimeReport(
        regime=MarketRegime.STABLE, volatility_percentile=0.0,
        chop_index=0.0, min_confidence_required=50.0, explanation="test",
    )
    early = EarlyPredictionReport(
        active_window=False, signal=Signal.WAIT, confidence=50.0,
        up_prob=0.5, down_prob=0.5, rationale="inactive",
    )
    forecast = ForecastReport(
        signal=Signal.UP, model_signal=Signal.UP, confidence=80.0,
        up_probability=0.8, down_probability=0.2,
    )
    return evidence, weakness, regime, early, contract, forecast


def _decide(radar=None):
    evidence, weakness, regime, early, contract, forecast = _inputs()
    return FinalDecisionEngine().decide(
        evidence, weakness, regime, early, contract, {"evidence": 1.0},
        forecast=forecast, inputs_fresh=True, radar_leadership=radar,
    )


def test_confirmed_radar_control_opposing_consensus_withholds_direction():
    baseline = _decide()
    opposing = _decide(RadarLeadershipReport(
        status="READY", effective_control=Signal.DOWN, absorption_state="BEARISH_REVERSAL_CONFIRMED",
        evidence_quality=0.90, reversal_confirmed=True,
        rationale="confirmed bearish control",
    ))

    assert baseline.signal == Signal.UP
    assert opposing.signal == Signal.WAIT
    assert opposing.agreement_status == "CONFLICTED"
    assert "Confirmed Radar Control is DOWN" in opposing.rationale


def test_confirmed_radar_control_agreeing_consensus_is_reported():
    aligned = _decide(RadarLeadershipReport(
        status="READY", effective_control=Signal.UP, absorption_state="NONE", evidence_quality=0.90,
    ))

    assert aligned.signal == Signal.UP
    assert any("Radar Control=UP" in item for item in aligned.agreement_details)


def test_provisional_or_low_quality_radar_cannot_veto_or_create_direction():
    provisional = _decide(RadarLeadershipReport(
        status="EARLY_READ", provisional_leader=Signal.DOWN,
        effective_control=Signal.WAIT, evidence_quality=0.10,
        provisional_quality=0.80,
    ))
    low_quality = _decide(RadarLeadershipReport(
        status="READY", effective_control=Signal.DOWN, absorption_state="NONE", evidence_quality=0.20,
    ))

    assert provisional.signal == Signal.UP
    assert low_quality.signal == Signal.UP


def test_radar_cannot_create_direction_when_core_engines_wait():
    evidence, weakness, regime, early, contract, forecast = _inputs()
    evidence = evidence.model_copy(update={"signal": Signal.WAIT})
    forecast = forecast.model_copy(update={"signal": Signal.WAIT})
    radar = RadarLeadershipReport(
        status="READY", effective_control=Signal.UP, absorption_state="NONE", evidence_quality=0.90,
    )

    final = FinalDecisionEngine().decide(
        evidence, weakness, regime, early, contract, {"evidence": 1.0},
        forecast=forecast, inputs_fresh=True, radar_leadership=radar,
    )

    assert final.signal == Signal.WAIT
    assert final.agreement_status == "INSUFFICIENT_EVIDENCE"

def test_unconfirmed_absorption_cannot_become_a_radar_veto():
    report = RadarLeadershipReport(
        status="READY", effective_control=Signal.DOWN,
        absorption_state="BUYER_ABSORPTION", reversal_confirmed=False,
        evidence_quality=0.90,
    )

    assert _decide(report).signal == Signal.UP



def test_orchestrator_supplies_live_radar_report_to_final_engine(monkeypatch):
    from app.database import PredictionLedger
    from app.feeds import MarketDataHub
    from app.models import AbsorptionReversalReport, FinalDecisionReport
    from app.orchestrator import PredictorOrchestrator

    now = 1_800_000_000.0
    contract = ContractInfo(
        ticker="KXBTC15M-RADAR-WIRING",
        strike_price=100000.0,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=now - 100.0,
        close_timestamp=now + 800.0,
        seconds_remaining=800.0,
        checkpoint_seconds_remaining=80.0,
        is_official_kalshi=True,
    )
    hub = MarketDataHub()
    hub.live_price = 100020.0
    hub.last_spot_ts = now
    hub.active_spot_source = "TEST_LIVE"
    hub.bids, hub.asks = [(100019.0, 2.0)], [(100021.0, 2.0)]
    hub.last_book_ts = now
    hub.last_book_source = "TEST_LIVE"
    hub.kalshi_contract = contract
    hub.last_kalshi_ts = now
    hub.brti_status = "LIVE"
    hub.official_brti_price = 100020.0
    hub.last_brti_ts = now

    orchestrator = PredictorOrchestrator(hub, PredictionLedger())
    leadership = RadarLeadershipReport(
        status="READY", effective_control=Signal.UP,
        absorption_state="NONE", evidence_quality=0.90,
    )
    monkeypatch.setattr(
        orchestrator, "_analyze_radar_diagnostics",
        lambda *_args: (AbsorptionReversalReport(status="INSUFFICIENT_HISTORY"), leadership),
    )
    captured = {}

    def capture_decision(*_args, **kwargs):
        captured.update(kwargs)
        return FinalDecisionReport(
            signal=Signal.WAIT, confidence=50.0,
            up_probability=0.5, down_probability=0.5,
            agreement_status="TEST", rationale="test",
        )

    monkeypatch.setattr(orchestrator.final_engine, "decide", capture_decision)
    snapshot = orchestrator.evaluate_once(now=now, record_to_db=False)

    assert snapshot is not None
    assert captured["radar_leadership"] is leadership
