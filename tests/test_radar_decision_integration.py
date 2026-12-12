from app.engines import FinalDecisionEngine
from app.models import (
    ContractInfo, EarlyPredictionReport, EvidenceMetrics, ForecastReport,
    MarketRegime, RadarLeadershipReport, RegimeReport, SettlementWinRadarReport,
    Signal, StructureHoldReport, WeaknessReport,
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


def _decide(radar=None, structure_hold=None):
    evidence, weakness, regime, early, contract, forecast = _inputs()
    return FinalDecisionEngine().decide(
        evidence, weakness, regime, early, contract, {"evidence": 1.0},
        forecast=forecast, inputs_fresh=True, radar_leadership=radar,
        structure_hold=structure_hold,
    )



def test_qualified_radar_control_adjusts_settlement_probability_without_extra_vote():
    evidence, weakness, regime, early, contract, forecast = _inputs()
    # Keep the baseline away from the probability clamp so the small,
    # quality-weighted control adjustment is observable in both directions.
    evidence = evidence.model_copy(update={"strike_z_score": 0.10, "raw_score": 0.0})

    def decide(radar=None):
        return FinalDecisionEngine().decide(
            evidence, weakness, regime, early, contract, {"evidence": 1.0},
            forecast=forecast, inputs_fresh=True, radar_leadership=radar,
        )

    baseline = decide()
    aligned = decide(RadarLeadershipReport(
        status="READY", effective_control=Signal.UP, control_margin=40.0,
        evidence_quality=0.90, reversal_confirmed=False,
    ))
    opposing = decide(RadarLeadershipReport(
        status="READY", effective_control=Signal.DOWN, control_margin=-40.0,
        evidence_quality=0.90, reversal_confirmed=False,
    ))
    confirmed_absorption = decide(RadarLeadershipReport(
        status="READY", effective_control=Signal.UP, control_margin=40.0,
        evidence_quality=0.90, reversal_confirmed=True,
        absorption_state="BULLISH_REVERSAL_CONFIRMED",
    ))

    # Qualified control adjusts settlement probability in its measured
    # direction; a confirmed absorption reversal gets a bounded response
    # premium. Unconfirmed control does not originate/veto a verdict.
    assert aligned.up_probability > baseline.up_probability
    assert opposing.up_probability < baseline.up_probability
    assert confirmed_absorption.up_probability > aligned.up_probability
    assert baseline.signal == Signal.UP
    assert aligned.signal == Signal.UP
    assert opposing.signal == Signal.UP
    assert confirmed_absorption.signal == Signal.UP


def test_structure_failure_opposing_core_withholds_direction():
    structure = StructureHoldReport(
        status="READY", state="LOSING_UP", signal=Signal.DOWN,
        score=-0.95, quality=0.90,
    )
    report = _decide(structure_hold=structure)
    assert report.signal == Signal.WAIT
    assert report.agreement_status == "CONTROL_CONFLICT"
    assert "Structure Hold assessment is LOSING_UP" in report.rationale


def test_structure_and_official_brti_forecast_can_resolve_early_direction():
    evidence, weakness, regime, early, contract, forecast = _inputs()
    evidence = evidence.model_copy(update={
        "signal": Signal.WAIT,
        "strike_z_score": 0.40,
        "raw_score": 10.0,
    })
    forecast = forecast.model_copy(update={
        "signal": Signal.DOWN,
        "model_signal": Signal.DOWN,
        "confidence": 65.0,
        "up_probability": 0.35,
        "down_probability": 0.65,
        "research_eligible": True,
        "research_mode": "OFFICIAL_BRTI",
    })
    structure = StructureHoldReport(
        status="READY", state="LOSING_UP", signal=Signal.DOWN,
        score=-1.0, quality=0.90,
    )
    report = FinalDecisionEngine().decide(
        evidence, weakness, regime, early, contract, {"evidence": 1.0},
        forecast=forecast, inputs_fresh=True, structure_hold=structure,
    )
    assert report.signal == Signal.DOWN
    assert report.directional_signal == Signal.DOWN
    assert report.down_probability >= 0.60
    assert report.confidence == 65.0
    assert report.agreement_status == "STRONG_CONSENSUS"
    assert "Structure Hold=DOWN" in report.agreement_details

def test_confirmed_radar_control_opposing_consensus_withholds_direction():
    baseline = _decide()
    opposing = _decide(RadarLeadershipReport(
        status="READY", effective_control=Signal.DOWN, absorption_state="BEARISH_REVERSAL_CONFIRMED",
        evidence_quality=0.90, reversal_confirmed=True,
        rationale="confirmed bearish control",
    ))

    assert baseline.signal == Signal.UP
    assert opposing.signal == Signal.WAIT
    assert opposing.agreement_status == "CONTROL_CONFLICT"
    assert "Confirmed Radar Control is DOWN" in opposing.rationale


def test_confirmed_radar_control_agreeing_consensus_is_reported():
    aligned = _decide(RadarLeadershipReport(
        status="READY", effective_control=Signal.UP, absorption_state="BULLISH_REVERSAL_CONFIRMED", reversal_confirmed=True, evidence_quality=0.90,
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
        status="READY", effective_control=Signal.UP,
        absorption_state="BULLISH_REVERSAL_CONFIRMED",
        reversal_confirmed=True, evidence_quality=0.90,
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
    captured = {}

    def capture_diagnostics(*_args, **kwargs):
        captured["multi_exchange_snapshot"] = kwargs.get("multi_exchange_snapshot")
        return AbsorptionReversalReport(status="INSUFFICIENT_HISTORY"), leadership

    monkeypatch.setattr(orchestrator, "_analyze_radar_diagnostics", capture_diagnostics)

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
    assert "settlement_win_radar" in captured
    assert captured["multi_exchange_snapshot"]["timestamp"] == now
    assert "venues" in captured["multi_exchange_snapshot"]



def test_kalshi_yes_quote_is_read_as_market_implied_up_probability():
    from app.engines import RadarLeadershipEngine
    from app.models import AbsorptionReversalReport

    evidence, _weakness, _regime, _early, contract, _forecast = _inputs()
    absorption = AbsorptionReversalReport(status="INSUFFICIENT_HISTORY")

    up = RadarLeadershipEngine().analyze(
        evidence, absorption, contract.model_copy(update={
            "yes_bid_dollars": 0.68, "yes_ask_dollars": 0.72,
        }), kalshi_quote_age_sec=0.5,
    )
    down = RadarLeadershipEngine().analyze(
        evidence, absorption, contract.model_copy(update={
            "yes_bid_dollars": 0.28, "yes_ask_dollars": 0.32,
        }), kalshi_quote_age_sec=0.5,
    )
    neutral = RadarLeadershipEngine().analyze(
        evidence, absorption, contract.model_copy(update={
            "yes_bid_dollars": 0.48, "yes_ask_dollars": 0.52,
        }), kalshi_quote_age_sec=0.5,
    )

    assert up.kalshi_market_status == "READY"
    assert up.kalshi_yes_probability == 0.70
    assert up.kalshi_market_signal == Signal.UP
    assert down.kalshi_market_signal == Signal.DOWN
    assert neutral.kalshi_market_signal == Signal.WAIT


def test_wide_or_missing_kalshi_quotes_are_not_used_as_market_direction():
    from app.engines import RadarLeadershipEngine
    from app.models import AbsorptionReversalReport

    evidence, _weakness, _regime, _early, contract, _forecast = _inputs()
    absorption = AbsorptionReversalReport(status="INSUFFICIENT_HISTORY")
    wide = RadarLeadershipEngine().analyze(
        evidence, absorption, contract.model_copy(update={
            "yes_bid_dollars": 0.20, "yes_ask_dollars": 0.29,
        }), kalshi_quote_age_sec=0.5,
    )
    missing = RadarLeadershipEngine().analyze(evidence, absorption, contract)

    assert wide.kalshi_market_status == "WIDE_SPREAD"
    assert wide.kalshi_market_signal == Signal.WAIT
    assert missing.kalshi_market_status == "UNAVAILABLE"
    assert missing.kalshi_market_signal == Signal.WAIT


def test_opposing_kalshi_market_quote_cannot_veto_satsignal_evidence():
    market_opposes = RadarLeadershipReport(
        kalshi_market_status="READY",
        kalshi_market_signal=Signal.DOWN,
        kalshi_yes_probability=0.30,
        kalshi_quote_spread=0.04,
    )

    final = _decide(market_opposes)

    assert final.signal == Signal.UP
    assert final.directional_signal == Signal.UP
    assert final.agreement_status == "STRONG_CONSENSUS"
    assert any(
        "Kalshi market read implies DOWN" in detail
        and "SATSIGNAL's own evidence selects UP" in detail
        and "cannot override" in detail
        for detail in final.agreement_details
    )


def test_kalshi_quote_agreement_is_confirmation_only_and_does_not_change_probability():
    market_agrees = RadarLeadershipReport(
        kalshi_market_status="READY",
        kalshi_market_signal=Signal.UP,
        kalshi_yes_probability=0.70,
        kalshi_quote_spread=0.04,
    )
    market_opposes = RadarLeadershipReport(
        kalshi_market_status="READY",
        kalshi_market_signal=Signal.DOWN,
        kalshi_yes_probability=0.30,
        kalshi_quote_spread=0.04,
    )

    baseline = _decide()
    aligned = _decide(market_agrees)
    opposed = _decide(market_opposes)

    assert baseline.signal == aligned.signal == opposed.signal == Signal.UP
    assert baseline.up_probability == aligned.up_probability == opposed.up_probability
    assert baseline.down_probability == aligned.down_probability == opposed.down_probability
    assert any("confirmation only" in detail for detail in aligned.agreement_details)
    assert any("cannot override" in detail for detail in opposed.agreement_details)



def test_satsignal_down_evidence_is_not_overridden_by_kalshi_up_market_odds():
    evidence, weakness, regime, early, contract, forecast = _inputs()
    evidence = evidence.model_copy(update={
        "signal": Signal.DOWN,
        "raw_score": -65.0,
        "strike_z_score": -2.0,
        "official_brti_price": 99980.0,
        "distance_from_strike": -20.0,
        "brti_distance_from_strike": -20.0,
    })
    forecast = forecast.model_copy(update={
        "signal": Signal.DOWN,
        "model_signal": Signal.DOWN,
        "confidence": 80.0,
        "up_probability": 0.20,
        "down_probability": 0.80,
    })
    kalshi_up = RadarLeadershipReport(
        kalshi_market_status="READY",
        kalshi_market_signal=Signal.UP,
        kalshi_yes_probability=0.70,
        kalshi_quote_spread=0.04,
    )

    baseline = FinalDecisionEngine().decide(
        evidence, weakness, regime, early, contract, {"evidence": 1.0},
        forecast=forecast, inputs_fresh=True,
    )
    opposed = FinalDecisionEngine().decide(
        evidence, weakness, regime, early, contract, {"evidence": 1.0},
        forecast=forecast, inputs_fresh=True, radar_leadership=kalshi_up,
    )

    assert baseline.signal == Signal.DOWN
    assert opposed.signal == Signal.DOWN
    assert opposed.directional_signal == Signal.DOWN
    assert opposed.up_probability == baseline.up_probability
    assert opposed.down_probability == baseline.down_probability
    assert any(
        "Kalshi market read implies UP" in detail
        and "SATSIGNAL's own evidence selects DOWN" in detail
        and "cannot override" in detail
        for detail in opposed.agreement_details
    )



def test_invalid_kalshi_quote_is_rejected():
    from app.engines import RadarLeadershipEngine
    from app.models import AbsorptionReversalReport

    evidence, _weakness, _regime, _early, contract, _forecast = _inputs()
    report = RadarLeadershipEngine().analyze(
        evidence,
        AbsorptionReversalReport(status="INSUFFICIENT_HISTORY"),
        contract.model_copy(update={
            "yes_bid_dollars": 0.80, "yes_ask_dollars": 0.20,
        }), kalshi_quote_age_sec=0.5,
    )

    assert report.kalshi_market_status == "INVALID_QUOTES"
    assert report.kalshi_market_signal == Signal.WAIT



def test_kalshi_market_quote_is_ignored_when_live_inputs_are_stale():
    evidence, weakness, regime, early, contract, forecast = _inputs()
    market_opposes = RadarLeadershipReport(
        kalshi_market_status="READY",
        kalshi_market_signal=Signal.DOWN,
        kalshi_yes_probability=0.30,
        kalshi_quote_spread=0.04,
        cross_venue_status="READY",
        cross_venue_signal=Signal.DOWN,
        cross_venue_venue_count=3,
        cross_venue_agreement_ratio=0.6667,
    )

    final = FinalDecisionEngine().decide(
        evidence, weakness, regime, early, contract, {"evidence": 1.0},
        forecast=forecast, inputs_fresh=False, radar_leadership=market_opposes,
    )

    assert final.signal == Signal.WAIT
    assert final.agreement_status == "BLOCKED_INPUTS"
    assert final.benchmark_override is False
    assert not any("Kalshi Market" in item for item in final.agreement_details)
    assert not any("Cross-Venue Flow" in item for item in final.agreement_details)



def _venue_flow(name, delta_ratio, *, age=1.0, trades=10, classified=1.0):
    return {
        "venue": name,
        "trade_flow": {
            "latest_trade_age_seconds": age,
            "windows": {
                "15": {
                    "trade_count": trades,
                    "classified_trade_count": trades,
                    "classified_volume_btc": classified,
                    "delta_ratio": delta_ratio,
                }
            },
        },
    }


def test_cross_venue_consensus_uses_one_vote_per_venue_not_raw_volume():
    from app.engines import RadarLeadershipEngine
    from app.models import AbsorptionReversalReport

    evidence, _weakness, _regime, _early, contract, _forecast = _inputs()
    snapshot = {
        "venues": [
            _venue_flow("COINBASE", 0.60, classified=0.02),
            _venue_flow("KRAKEN", 0.40, classified=0.03),
            _venue_flow("BINANCE", -1.00, classified=1000.0),
        ],
        # This intentionally extreme aggregate is never used by the radar.
        "trade_flow": {"windows": {"15": {"delta_ratio": -0.99}}},
    }

    report = RadarLeadershipEngine().analyze(
        evidence, AbsorptionReversalReport(status="INSUFFICIENT_HISTORY"),
        contract, multi_exchange_snapshot=snapshot, kalshi_quote_age_sec=0.5,
    )

    assert report.cross_venue_status == "READY"
    assert report.cross_venue_signal == Signal.UP
    assert report.cross_venue_venue_count == 3
    assert report.cross_venue_agreement_ratio == 0.6667
    assert report.cross_venue_sources == ["COINBASE", "KRAKEN", "BINANCE"]


def test_cross_venue_opposition_or_stale_venues_cannot_create_a_direction():
    from app.engines import RadarLeadershipEngine
    from app.models import AbsorptionReversalReport

    evidence, _weakness, _regime, _early, contract, _forecast = _inputs()
    absorption = AbsorptionReversalReport(status="INSUFFICIENT_HISTORY")
    opposing = RadarLeadershipEngine().analyze(
        evidence, absorption, contract, multi_exchange_snapshot={
            "venues": [_venue_flow("COINBASE", 0.60), _venue_flow("KRAKEN", -0.60)],
        },
    )
    one_fresh = RadarLeadershipEngine().analyze(
        evidence, absorption, contract, multi_exchange_snapshot={
            "venues": [_venue_flow("COINBASE", 0.60), _venue_flow("KRAKEN", -0.60, age=9.0)],
        },
    )

    assert opposing.cross_venue_status == "READY"
    assert opposing.cross_venue_signal == Signal.WAIT
    assert one_fresh.cross_venue_status == "INSUFFICIENT_VENUES"
    assert one_fresh.cross_venue_signal == Signal.WAIT


def test_fresh_cross_venue_conflict_withholds_otherwise_directional_verdict():
    cross_venue_opposes = RadarLeadershipReport(
        cross_venue_status="READY",
        cross_venue_signal=Signal.DOWN,
        cross_venue_venue_count=3,
        cross_venue_agreement_ratio=0.6667,
    )

    final = _decide(cross_venue_opposes)

    assert final.signal == Signal.WAIT
    assert final.agreement_status == "CONTROL_CONFLICT"
    assert "Fresh cross-venue 15s flow consensus is DOWN" in final.rationale


def test_aligned_cross_venue_consensus_is_included_in_final_agreement():
    cross_venue_agrees = RadarLeadershipReport(
        cross_venue_status="READY",
        cross_venue_signal=Signal.UP,
        cross_venue_venue_count=3,
        cross_venue_agreement_ratio=1.0,
    )

    final = _decide(cross_venue_agrees)

    assert final.signal == Signal.UP
    assert "cross-venue Flow" in final.agreement_details[0]



def test_stale_kalshi_quote_is_displayed_but_not_used_as_a_veto():
    from app.engines import RadarLeadershipEngine
    from app.models import AbsorptionReversalReport

    evidence, _weakness, _regime, _early, contract, _forecast = _inputs()
    report = RadarLeadershipEngine().analyze(
        evidence,
        AbsorptionReversalReport(status="INSUFFICIENT_HISTORY"),
        contract.model_copy(update={
            "yes_bid_dollars": 0.20, "yes_ask_dollars": 0.22,
        }),
        kalshi_quote_age_sec=8.0,
    )

    assert report.kalshi_market_status == "STALE"
    assert report.kalshi_market_signal == Signal.WAIT



def test_kalshi_no_quotes_can_supply_the_complementary_yes_probability():
    from app.engines import RadarLeadershipEngine
    from app.models import AbsorptionReversalReport

    evidence, _weakness, _regime, _early, contract, _forecast = _inputs()
    report = RadarLeadershipEngine().analyze(
        evidence,
        AbsorptionReversalReport(status="INSUFFICIENT_HISTORY"),
        contract.model_copy(update={
            "no_bid_dollars": 0.28, "no_ask_dollars": 0.32,
        }),
        kalshi_quote_age_sec=0.5,
    )

    assert report.kalshi_market_status == "READY"
    assert report.kalshi_yes_probability == 0.70
    assert report.kalshi_market_signal == Signal.UP


def test_official_brti_consensus_can_arbitrate_spot_conflict():
    evidence, weakness, regime, early, contract, forecast = _inputs()
    evidence = evidence.model_copy(update={
        "signal": Signal.UP,
        "brti_conflict": True,
        "live_price": 100020.0,
        "distance_from_strike": 20.0,
        "official_brti_price": 99980.0,
        "brti_distance_from_strike": -20.0,
        "strike_z_score": -2.0,
    })
    weakness = WeaknessReport(weakness_score=20.0)
    forecast = forecast.model_copy(update={
        "signal": Signal.DOWN,
        "model_signal": Signal.DOWN,
        "research_mode": "OFFICIAL_BRTI",
        "research_eligible": True,
        "confidence": 80.0,
        "up_probability": 0.20,
        "down_probability": 0.80,
    })
    settlement_radar = SettlementWinRadarReport(
        status="READY",
        signal=Signal.DOWN,
        up_probability=0.25,
        down_probability=0.75,
        confidence=90.0,
        brti_price=99980.0,
        strike_price=100000.0,
        evidence_quality=0.90,
    )

    final = FinalDecisionEngine().decide(
        evidence, weakness, regime, early, contract, {"evidence": 1.0},
        forecast=forecast,
        inputs_fresh=True,
        settlement_win_radar=settlement_radar,
    )

    assert final.signal == Signal.DOWN
    assert final.agreement_status == "STRONG_CONSENSUS"
    assert final.benchmark_override is True
    assert any("Official BRTI Settlement Radar=DOWN" in item for item in final.agreement_details)
    assert "spot/tape divergence is disclosed" in final.rationale


def test_spot_conflict_without_official_brti_model_and_radar_agreement_still_waits():
    evidence, weakness, regime, early, contract, forecast = _inputs()
    evidence = evidence.model_copy(update={
        "signal": Signal.UP,
        "brti_conflict": True,
        "strike_z_score": -2.0,
    })
    forecast = forecast.model_copy(update={
        "signal": Signal.DOWN,
        "model_signal": Signal.DOWN,
        "research_mode": "OFFICIAL_BRTI",
        "research_eligible": True,
        "confidence": 80.0,
        "up_probability": 0.20,
        "down_probability": 0.80,
    })

    final = FinalDecisionEngine().decide(
        evidence, weakness, regime, early, contract, {"evidence": 1.0},
        forecast=forecast,
        inputs_fresh=True,
    )

    assert final.signal == Signal.WAIT
    assert final.agreement_status == "CONFLICTED"
    assert final.benchmark_override is False
    assert final.agreement_status != "BLOCKED_BENCHMARK_CONFLICT"


def test_official_brti_conflict_override_does_not_bypass_stale_input_guard():
    evidence, weakness, regime, early, contract, forecast = _inputs()
    evidence = evidence.model_copy(update={
        "signal": Signal.UP,
        "brti_conflict": True,
        "strike_z_score": -2.0,
    })
    forecast = forecast.model_copy(update={
        "signal": Signal.DOWN,
        "model_signal": Signal.DOWN,
        "research_mode": "OFFICIAL_BRTI",
        "up_probability": 0.20,
        "down_probability": 0.80,
    })
    settlement_radar = SettlementWinRadarReport(
        status="READY", signal=Signal.DOWN,
        up_probability=0.25, down_probability=0.75,
        brti_price=99980.0, strike_price=100000.0,
        evidence_quality=0.90,
    )

    final = FinalDecisionEngine().decide(
        evidence, weakness, regime, early, contract, {"evidence": 1.0},
        forecast=forecast,
        inputs_fresh=False,
        settlement_win_radar=settlement_radar,
    )

    assert final.signal == Signal.WAIT
    assert final.agreement_status == "BLOCKED_INPUTS"


def test_final_decision_keeps_directional_analysis_active_inside_final_entry_lockout():
    evidence, weakness, regime, early, contract, forecast = _inputs()
    late_contract = contract.model_copy(update={"seconds_remaining": 30.0})

    final = FinalDecisionEngine().decide(
        evidence, weakness, regime, early, late_contract, {"evidence": 1.0},
        forecast=forecast,
        inputs_fresh=True,
    )

    assert final.signal == Signal.UP
    assert final.agreement_status == "STRONG_CONSENSUS"



def test_wait_is_neutral_when_cross_venue_has_a_direction():
    evidence, weakness, regime, early, contract, forecast = _inputs()
    evidence = evidence.model_copy(update={"signal": Signal.WAIT})
    forecast = forecast.model_copy(update={
        "signal": Signal.WAIT, "model_signal": Signal.WAIT,
        "confidence": 52.0, "up_probability": 0.52, "down_probability": 0.48,
    })
    cross_venue = RadarLeadershipReport(
        cross_venue_status="READY", cross_venue_signal=Signal.UP,
        cross_venue_venue_count=2, cross_venue_agreement_ratio=1.0,
    )

    final = FinalDecisionEngine().decide(
        evidence, weakness, regime, early, contract, {},
        forecast=forecast, inputs_fresh=True, radar_leadership=cross_venue,
    )

    assert final.signal == Signal.WAIT
    assert final.agreement_status == "INSUFFICIENT_EVIDENCE"
    assert not any("opposing the Evidence direction WAIT" in item for item in final.agreement_details)
    assert "one or more required engines lack" in final.rationale.lower()


def test_wait_is_neutral_when_kalshi_market_has_a_direction():
    evidence, weakness, regime, early, contract, forecast = _inputs()
    evidence = evidence.model_copy(update={"signal": Signal.WAIT})
    forecast = forecast.model_copy(update={
        "signal": Signal.WAIT, "model_signal": Signal.WAIT,
        "confidence": 52.0, "up_probability": 0.52, "down_probability": 0.48,
    })
    market = RadarLeadershipReport(
        kalshi_market_status="READY", kalshi_market_signal=Signal.DOWN,
        kalshi_yes_probability=0.30, kalshi_quote_spread=0.03,
    )

    final = FinalDecisionEngine().decide(
        evidence, weakness, regime, early, contract, {},
        forecast=forecast, inputs_fresh=True, radar_leadership=market,
    )

    assert final.signal == Signal.WAIT
    assert final.agreement_status == "INSUFFICIENT_EVIDENCE"
    assert "opposing the Evidence direction WAIT" not in final.rationale


def test_opposition_requires_two_actual_directional_sides():
    from app.intelligence import has_opposing_directional_votes, opposes

    assert not opposes(Signal.UP, Signal.WAIT)
    assert not opposes(Signal.WAIT, Signal.DOWN)
    assert not has_opposing_directional_votes([Signal.WAIT, Signal.UP])
    assert has_opposing_directional_votes([Signal.UP, Signal.WAIT, Signal.DOWN])


def test_early_window_wait_remains_a_required_checkpoint_not_an_opposing_vote():
    evidence, weakness, regime, _early, contract, forecast = _inputs()
    early = EarlyPredictionReport(
        active_window=True, signal=Signal.WAIT, confidence=50.0,
        up_prob=0.5, down_prob=0.5, rationale="early sample is neutral",
    )

    final = FinalDecisionEngine().decide(
        evidence, weakness, regime, early, contract, {},
        forecast=forecast, inputs_fresh=True,
    )

    assert final.signal == Signal.WAIT
    assert final.agreement_status == "INSUFFICIENT_EARLY_EVIDENCE"
    assert not any("opposing" in item.lower() for item in final.agreement_details)
