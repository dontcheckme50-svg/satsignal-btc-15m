from app.engines import EarlyPredictionEngine, EvidenceEngine, ForecastEngine
from app.orchestrator import PredictorOrchestrator
import uuid
from threading import RLock
from types import SimpleNamespace

import pytest

from app.database import PredictionLedger
from app.models import (
    ContractInfo, EarlyPredictionReport, EvidenceMetrics, ForecastReport, Signal, WeaknessReport,
)


def contract() -> ContractInfo:
    return ContractInfo(
        ticker="TEST-BTC-15M",
        strike_price=100000.0,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=0.0,
        close_timestamp=900.0,
        seconds_remaining=600.0,
        checkpoint_seconds_remaining=60.0,
        is_official_kalshi=True,
    )


def evidence(**overrides) -> EvidenceMetrics:
    values = dict(
        live_price=100010.0,
        distance_from_strike=10.0,
        distance_pct=0.01,
        buying_pressure_pct=50.0,
        selling_pressure_pct=50.0,
        trade_delta_60s=0.0,
        cvd_contract=0.0,
        volume_ratio=1.0,
        momentum_score=0.0,
        rsi_14=50.0,
        volatility_annualized=0.5,
        orderbook_imbalance=0.0,
        large_order_bias=0.0,
        structure_bias="COMPRESSION",
        raw_score=0.0,
        signal=Signal.WAIT,
        trade_count_60s=10,
        trade_volume_60s=1.0,
        flow_sample_quality=1.0,
        rsi_history_sufficient=True,
        volatility_history_sufficient=True,
        volatility_observed_bars=120,
        momentum_30s_available=True,
        momentum_120s_available=True,
        strike_z_score=0.0,
        official_brti_price=100010.0,
        official_brti_age_seconds=0.2,
    )
    values.update(overrides)
    return EvidenceMetrics(**values)


def weakness(**overrides) -> WeaknessReport:
    values = dict(
        weakness_score=0.0,
        flags=[],
        absorption_detected=False,
        volume_divergence=False,
        momentum_fading=False,
        feed_degraded=False,
    )
    values.update(overrides)
    return WeaknessReport(**values)


def test_early_probability_does_not_double_count_strike_distance():
    engine = EarlyPredictionEngine()
    first = engine.analyze(evidence(strike_z_score=2.5), weakness(), contract())
    second = engine.analyze(evidence(strike_z_score=-2.5), weakness(), contract())

    assert first.up_prob == second.up_prob
    assert first.down_prob == second.down_prob


def test_neutral_early_evidence_is_symmetric_and_waits():
    report = EarlyPredictionEngine().analyze(evidence(), weakness(), contract())

    assert report.up_prob == 0.5
    assert report.down_prob == 0.5
    assert report.signal == Signal.WAIT


def test_early_engine_responds_to_directional_tape_and_structure():
    engine = EarlyPredictionEngine()
    up = engine.analyze(
        evidence(
            buying_pressure_pct=75.0,
            selling_pressure_pct=25.0,
            trade_delta_60s=3.0,
            momentum_score=45.0,
            orderbook_imbalance=0.55,
            structure_bias="BULLISH_HH_HL",
        ),
        weakness(),
        contract(),
    )
    down = engine.analyze(
        evidence(
            buying_pressure_pct=25.0,
            selling_pressure_pct=75.0,
            trade_delta_60s=-3.0,
            momentum_score=-45.0,
            orderbook_imbalance=-0.55,
            structure_bias="BEARISH_LH_LL",
        ),
        weakness(),
        contract(),
    )

    assert up.up_prob > 0.5
    assert down.up_prob < 0.5
    assert up.signal == Signal.UP
    assert down.signal == Signal.DOWN


def test_degraded_feed_forces_early_wait():
    report = EarlyPredictionEngine().analyze(
        evidence(
            buying_pressure_pct=80.0,
            selling_pressure_pct=20.0,
            trade_delta_60s=5.0,
            momentum_score=70.0,
            orderbook_imbalance=0.8,
        ),
        weakness(feed_degraded=True, weakness_score=100.0),
        contract(),
    )

    assert report.signal == Signal.WAIT



def test_engine_f_forecast_is_independent_directional_and_symmetric():
    engine = ForecastEngine()
    up = engine.forecast(
        evidence(strike_z_score=1.8, raw_score=35.0),
        weakness(),
        contract(),
        inputs_fresh=True,
    )
    down = engine.forecast(
        evidence(strike_z_score=-1.8, raw_score=-35.0),
        weakness(),
        contract(),
        inputs_fresh=True,
    )

    assert up.signal == Signal.UP
    assert down.signal == Signal.DOWN
    assert up.up_probability > down.up_probability
    assert up.up_probability + up.down_probability == pytest.approx(1.0)
    assert up.research_mode == "OFFICIAL_BRTI"
    assert up.research_eligible is True


def test_engine_f_structure_hold_can_turn_an_early_upside_read_into_downside():
    engine = ForecastEngine()
    inputs = evidence(strike_z_score=0.50, raw_score=20.0)
    baseline = engine.forecast(inputs, weakness(), contract(), inputs_fresh=True)
    structure_failure = engine.forecast(
        inputs, weakness(), contract(), inputs_fresh=True,
        structure_score=-1.0, structure_quality=1.0,
        calibration={"calibration_slope": 2.5, "calibration_intercept": 1.0, "calibration_samples": 500},
    )
    assert baseline.signal == Signal.UP
    assert structure_failure.signal == Signal.DOWN
    assert structure_failure.research_eligible is True
    assert structure_failure.calibration_samples == 0
    assert "structure-aware" in structure_failure.rationale


def test_engine_f_uses_tape_only_research_when_brti_is_live_but_volatility_history_is_short():
    ev = evidence(
        strike_z_score=None,
        raw_score=65.0,
        momentum_score=40.0,
        trade_delta_60s=2.0,
        flow_sample_quality=1.0,
        official_brti_price=100010.0,
        official_brti_age_seconds=0.5,
        volatility_history_sufficient=False,
    )
    report = ForecastEngine().forecast(
        ev,
        weakness(),
        contract(),
        inputs_fresh=False,
        research_inputs_fresh=True,
    )

    assert report.model_signal == Signal.UP
    assert report.research_eligible is True
    assert report.research_mode == "TAPE_ONLY"
    assert "insufficient volatility history" in report.rationale


def test_engine_f_waits_when_forecast_inputs_are_degraded():
    report = ForecastEngine().forecast(
        evidence(strike_z_score=2.5, raw_score=80.0),
        weakness(feed_degraded=True, weakness_score=100.0),
        contract(),
        inputs_fresh=True,
        research_inputs_fresh=False,
    )

    assert report.signal == Signal.WAIT


def test_engine_f_research_vote_survives_book_degradation_when_spot_and_contract_are_valid():
    report = ForecastEngine().forecast(
        evidence(strike_z_score=2.5, raw_score=65.0),
        weakness(feed_degraded=True, weakness_score=25.0),
        contract(),
        inputs_fresh=False,
        research_inputs_fresh=True,
    )

    assert report.model_signal == Signal.UP
    assert report.up_probability > 0.56
    assert report.rationale.startswith("Engine F model vote UP")


def test_absorption_proxy_has_signed_direction_only_with_adequate_sample():
    from app.engines import WeaknessEngine

    bearish_absorption = evidence(
        buying_pressure_pct=75.0,
        selling_pressure_pct=25.0,
        momentum_score=-20.0,
        flow_sample_quality=0.8,
        momentum_30s_available=True,
        trade_count_60s=20,
        trade_volume_60s=0.5,
    )
    bullish_absorption = evidence(
        buying_pressure_pct=25.0,
        selling_pressure_pct=75.0,
        momentum_score=20.0,
        flow_sample_quality=0.8,
        momentum_30s_available=True,
        trade_count_60s=20,
        trade_volume_60s=0.5,
    )
    weak = WeaknessEngine()
    bear = weak.analyze(bearish_absorption, spot_age_sec=0.2, book_age_sec=0.2)
    bull = weak.analyze(bullish_absorption, spot_age_sec=0.2, book_age_sec=0.2)

    assert bear.absorption_detected is True
    assert bear.absorption_bias_score == -1.0
    assert bull.absorption_detected is True
    assert bull.absorption_bias_score == 1.0


def test_signed_absorption_changes_early_forecast_directional_probability():
    ev = evidence(
        buying_pressure_pct=50.0,
        selling_pressure_pct=50.0,
        trade_delta_60s=0.0,
        momentum_score=0.0,
        flow_sample_quality=0.8,
        momentum_30s_available=True,
    )
    bearish = weakness(absorption_detected=True, absorption_bias_score=-1.0, weakness_score=25.0)
    bullish = weakness(absorption_detected=True, absorption_bias_score=1.0, weakness_score=25.0)

    bear_report = EarlyPredictionEngine().analyze(ev, bearish, contract())
    bull_report = EarlyPredictionEngine().analyze(ev, bullish, contract())

    assert bull_report.up_prob > bear_report.up_prob
    assert bull_report.down_prob < bear_report.down_prob


def test_absorption_proxy_does_not_trigger_on_unverified_low_quality_flow():
    from app.engines import WeaknessEngine

    ev = evidence(
        buying_pressure_pct=90.0,
        selling_pressure_pct=10.0,
        momentum_score=-40.0,
        flow_sample_quality=0.2,
        momentum_30s_available=True,
        trade_count_60s=3,
        trade_volume_60s=0.02,
    )
    report = WeaknessEngine().analyze(ev, spot_age_sec=0.2, book_age_sec=0.2)

    assert report.absorption_detected is False
    assert report.absorption_bias_score == 0.0


def test_engine_f_lock_is_persisted_and_immutable_in_supabase():
    ledger = PredictionLedger()
    ticker = "KXBTC15M-ENGINEF-" + uuid.uuid4().hex[:12]
    original = {
        "contract_ticker": ticker,
        "timestamp_iso": "2026-11-24 12:05:00 UTC",
        "epoch_ts": 1795541100.0,
        "signal": "UP",
        "confidence": 72.0,
        "up_prob": 0.72,
        "down_prob": 0.28,
        "strike_price": 100000.0,
        "btc_price_at_lock": 100010.0,
    }

    first = ledger.record_forecast_lock(original)
    second = ledger.record_forecast_lock({
        **original,
        "signal": "DOWN",
        "confidence": 81.0,
        "up_prob": 0.19,
        "down_prob": 0.81,
    })

    assert first["signal"] == "UP"
    assert second["signal"] == "UP"
    assert second["confidence"] == 72.0
    assert ledger.get_forecast_lock(ticker)["signal"] == "UP"


def test_tape_only_research_locks_do_not_contaminate_official_brti_calibration():
    ledger = PredictionLedger()
    for index in range(30):
        slot = index % 96
        hour, quarter = divmod(slot, 4)
        minute = quarter * 15
        ticker = f"KXBTC15M-26NOV28{hour:02d}{minute:02d}-{minute:02d}"
        outcome = "UP" if index % 2 == 0 else "DOWN"
        up_prob = 0.70 if outcome == "UP" else 0.30
        ledger.record_forecast_lock({
            "contract_ticker": ticker,
            "timestamp_iso": "2026-11-28 12:00:00 UTC",
            "epoch_ts": 1795867200.0 + index,
            "signal": outcome,
            "forecast_mode": "TAPE_ONLY",
            "confidence": 70.0,
            "up_prob": up_prob,
            "down_prob": 1.0 - up_prob,
            "strike_price": 100000.0,
            "btc_price_at_lock": 100010.0,
        })
        ledger.settle_contract(
            ticker, settlement_price=None, official_result=outcome,
            settlement_source="KALSHI_VERIFIED",
        )

    assert ledger.get_forecast_calibration()["calibration_samples"] == 0
    scoreboard = ledger.get_scoreboard()
    assert scoreboard.forecast_tape_scored >= 30
    assert scoreboard.forecast_tape_wins + scoreboard.forecast_tape_losses == scoreboard.forecast_tape_scored


def test_forecast_scoreboard_compares_engine_f_to_fresh_kalshi_market():
    ledger = PredictionLedger()
    for index, outcome, market_probability in (
        (1, "UP", 0.80),
        (2, "DOWN", 0.20),
    ):
        minute = index * 15
        ticker = f"KXBTC15M-26NOV2900{minute:02d}-{minute:02d}"
        up_prob = 0.80 if outcome == "UP" else 0.20
        ledger.record_forecast_lock({
            "contract_ticker": ticker,
            "timestamp_iso": "2026-11-28 12:00:00 UTC",
            "epoch_ts": 1795867300.0 + index,
            "signal": outcome,
            "forecast_mode": "OFFICIAL_BRTI",
            "kalshi_yes_probability": market_probability,
            "confidence": 80.0,
            "up_prob": up_prob,
            "down_prob": 1.0 - up_prob,
            "strike_price": 100000.0,
            "btc_price_at_lock": 100010.0,
        })
        ledger.settle_contract(
            ticker, settlement_price=None, official_result=outcome,
            settlement_source="KALSHI_VERIFIED",
        )

    scoreboard = ledger.get_scoreboard()
    assert scoreboard.kalshi_market_scored >= 2
    assert scoreboard.kalshi_market_wins >= 2
    assert scoreboard.kalshi_market_accuracy_pct == 100.0


def test_engine_f_rejects_wait_locks():
    ledger = PredictionLedger()
    with pytest.raises(ValueError, match="Only directional"):
        ledger.record_forecast_lock({
            "contract_ticker": "KXBTC15M-ENGINEF-WAIT-" + uuid.uuid4().hex[:8],
            "timestamp_iso": "2026-11-24 12:05:00 UTC",
            "epoch_ts": 1795541100.0,
            "signal": "WAIT",
            "confidence": 50.0,
            "up_prob": 0.5,
            "down_prob": 0.5,
            "strike_price": 100000.0,
            "btc_price_at_lock": 100000.0,
        })

class _ForecastLockLedger:
    def __init__(self):
        self.locks = {}
        self.write_count = 0

    def get_forecast_lock(self, ticker):
        return self.locks.get(ticker)

    def record_forecast_lock(self, row):
        self.write_count += 1
        return self.locks.setdefault(row["contract_ticker"], dict(row))


def _auto_lock_orchestrator(ledger):
    orchestrator = object.__new__(PredictorOrchestrator)
    orchestrator.ledger = ledger
    orchestrator.hub = SimpleNamespace(last_kalshi_ts=None, kalshi_contract=None)
    orchestrator._engine_f_lock_candidate_ticker = None
    orchestrator._engine_f_lock_candidate = Signal.WAIT
    orchestrator._engine_f_lock_candidate_count = 0
    return orchestrator


def test_engine_f_auto_locks_after_three_qualified_evaluations_and_persists_immutably():
    ledger = _ForecastLockLedger()
    orchestrator = _auto_lock_orchestrator(ledger)
    ev = evidence(signal=Signal.UP)
    report = ForecastReport(
        signal=Signal.WAIT, model_signal=Signal.UP, research_eligible=True,
        confidence=64.0, up_probability=0.64, down_probability=0.36,
    )

    assert orchestrator._maybe_auto_lock_engine_f(
        contract(), report, ev, weakness(), True, 1_800_000_000.0, True
    ) is None
    assert orchestrator._maybe_auto_lock_engine_f(
        contract(), report, ev, weakness(), True, 1_800_000_001.0, True
    ) is None
    locked = orchestrator._maybe_auto_lock_engine_f(
        contract(), report, ev, weakness(), True, 1_800_000_002.0, True
    )

    assert locked["signal"] == "UP"
    assert ledger.write_count == 1
    later = orchestrator._maybe_auto_lock_engine_f(
        contract(), ForecastReport(
            signal=Signal.WAIT, model_signal=Signal.DOWN, research_eligible=True,
            confidence=80.0, up_probability=0.2, down_probability=0.8,
        ), evidence(signal=Signal.DOWN), weakness(), True, 1_800_000_003.0, True
    )
    assert later["signal"] == "UP"
    assert ledger.write_count == 1


@pytest.mark.parametrize("forecast,ev,weak,remaining,fresh", [
    (ForecastReport(signal=Signal.WAIT, model_signal=Signal.UP, research_eligible=True, confidence=59.9, up_probability=0.599, down_probability=0.401), Signal.UP, 0.0, 600.0, True),
    (ForecastReport(signal=Signal.WAIT, model_signal=Signal.WAIT, research_eligible=False, confidence=70.0, up_probability=0.7, down_probability=0.3), Signal.UP, 0.0, 600.0, True),
    (ForecastReport(signal=Signal.WAIT, model_signal=Signal.UP, research_eligible=False, confidence=70.0, up_probability=0.7, down_probability=0.3), Signal.UP, 0.0, 600.0, True),
    (ForecastReport(signal=Signal.WAIT, model_signal=Signal.UP, research_eligible=True, confidence=70.0, up_probability=0.7, down_probability=0.3), Signal.UP, 0.0, 120.0, True),
    (ForecastReport(signal=Signal.WAIT, model_signal=Signal.UP, research_eligible=True, confidence=70.0, up_probability=0.7, down_probability=0.3), Signal.UP, 0.0, 600.0, False),
])
def test_engine_f_auto_lock_rejects_unqualified_or_late_forecast(forecast, ev, weak, remaining, fresh):
    ledger = _ForecastLockLedger()
    orchestrator = _auto_lock_orchestrator(ledger)
    c = contract().model_copy(update={"seconds_remaining": remaining})

    for n in range(4):
        assert orchestrator._maybe_auto_lock_engine_f(
            c, forecast, evidence(signal=ev), weakness(weakness_score=weak),
            fresh, 1_800_000_000.0 + n, True
        ) is None
    assert ledger.write_count == 0


def test_engine_f_research_lock_uses_raw_model_vote_even_when_arbiter_waits_or_evidence_disagrees():
    ledger = _ForecastLockLedger()
    orchestrator = _auto_lock_orchestrator(ledger)
    report = ForecastReport(
        signal=Signal.WAIT,
        model_signal=Signal.UP,
        research_eligible=True,
        confidence=70.0,
        up_probability=0.70,
        down_probability=0.30,
    )

    assert orchestrator._maybe_auto_lock_engine_f(
        contract(), report, evidence(signal=Signal.DOWN), weakness(), True, 1_800_000_000.0, True
    ) is None
    assert orchestrator._maybe_auto_lock_engine_f(
        contract(), report, evidence(signal=Signal.DOWN), weakness(), True, 1_800_000_001.0, True
    ) is None
    locked = orchestrator._maybe_auto_lock_engine_f(
        contract(), report, evidence(signal=Signal.DOWN), weakness(), True, 1_800_000_002.0, True
    )

    assert locked["signal"] == "UP"
    assert ledger.write_count == 1

def test_engine_f_auto_lock_does_not_persist_during_observation_only_evaluation():
    ledger = _ForecastLockLedger()
    orchestrator = _auto_lock_orchestrator(ledger)
    report = ForecastReport(
        signal=Signal.WAIT, model_signal=Signal.UP, research_eligible=True,
        confidence=70.0, up_probability=0.7, down_probability=0.3,
    )

    for n in range(5):
        assert orchestrator._maybe_auto_lock_engine_f(
            contract(), report, evidence(signal=Signal.UP), weakness(),
            True, 1_800_000_000.0 + n, False
        ) is None
    assert ledger.write_count == 0

def test_kalshi_market_midpoint_is_saved_only_from_fresh_valid_two_sided_quotes():
    now = 1_800_000_000.0
    orchestrator = object.__new__(PredictorOrchestrator)
    base_contract = contract()
    orchestrator.hub = SimpleNamespace(last_kalshi_ts=now, kalshi_contract=base_contract)
    yes_contract = base_contract.model_copy(update={
        "yes_bid_dollars": 0.60, "yes_ask_dollars": 0.80,
    })
    no_contract = base_contract.model_copy(update={
        "no_bid_dollars": 0.20, "no_ask_dollars": 0.40,
    })

    assert orchestrator._fresh_kalshi_yes_probability(yes_contract, now) == 0.70
    assert orchestrator._fresh_kalshi_yes_probability(no_contract, now) == 0.70

    orchestrator.hub.last_kalshi_ts = now - 30.0
    assert orchestrator._fresh_kalshi_yes_probability(yes_contract, now) is None


def test_manual_engine_f_research_lock_does_not_require_final_engine_consensus():
    from types import SimpleNamespace

    class ManualLockLedger:
        def __init__(self):
            self.row = None

        def record_forecast_lock(self, row):
            self.row = dict(row)
            return self.row

    c = contract()
    ledger = ManualLockLedger()
    orchestrator = object.__new__(PredictorOrchestrator)
    orchestrator._state_lock = RLock()
    orchestrator.ledger = ledger
    orchestrator.hub = SimpleNamespace(kalshi_contract=c, last_kalshi_ts=None)
    snapshot = SimpleNamespace(
        contract=c,
        engines=SimpleNamespace(engine_f_forecast={"input_health": {"research_fresh": True}}),
        forecast=ForecastReport(
            signal=Signal.WAIT,
            model_signal=Signal.DOWN,
            research_eligible=True,
            research_mode="OFFICIAL_BRTI",
            confidence=72.0,
            up_probability=0.28,
            down_probability=0.72,
        ),
        evidence=SimpleNamespace(live_price=89990.0),
    )
    snapshot.model_copy = lambda update: SimpleNamespace(**{**snapshot.__dict__, **update})
    orchestrator.latest_snapshot = snapshot

    row = orchestrator.lock_forecast()

    assert row["signal"] == "DOWN"
    assert row["forecast_mode"] == "OFFICIAL_BRTI"
    assert orchestrator.latest_snapshot.forecast.locked is True
    assert orchestrator.latest_snapshot.forecast.locked_signal == Signal.DOWN


def test_engine_f_lock_is_in_settlement_queue_and_graded_by_verified_outcome():
    ledger = PredictionLedger()
    ticker = "KXBTC15M-ENGINEF-SETTLE-" + uuid.uuid4().hex[:10]
    ledger.record_forecast_lock({
        "contract_ticker": ticker,
        "timestamp_iso": "2026-11-24 12:05:00 UTC",
        "epoch_ts": 1795541100.0,
        "signal": "UP",
        "confidence": 72.0,
        "up_prob": 0.72,
        "down_prob": 0.28,
        "strike_price": 100000.0,
        "btc_price_at_lock": 100010.0,
    })

    assert ticker in ledger.get_unsettled_contract_tickers()
    # Verified Kalshi outcome is authoritative; no settlement price is required.
    ledger.settle_contract(
        ticker,
        settlement_price=None,
        official_result="UP",
        settlement_source="KALSHI_VERIFIED",
    )

    lock = ledger.get_forecast_lock(ticker)
    assert lock["settled"] == 1
    assert lock["actual_outcome"] == "UP"
    assert lock["won"] == 1
    assert lock["settlement_source"] == "KALSHI_VERIFIED"



def test_arbiter_withholds_direction_when_evidence_and_forecast_disagree():
    from app.engines import FinalDecisionEngine
    from app.models import MarketRegime, RegimeReport

    c = contract()
    ev = evidence(signal=Signal.UP, strike_z_score=1.8, raw_score=35.0)
    early = EarlyPredictionReport(
        active_window=False, signal=Signal.WAIT, confidence=50.0,
        up_prob=0.5, down_prob=0.5, rationale="outside early window",
    )
    forecast = ForecastReport(signal=Signal.DOWN, confidence=70.0,
                              up_probability=0.30, down_probability=0.70)
    regime = RegimeReport(
        regime=MarketRegime.STABLE, volatility_percentile=20.0,
        chop_index=0.2, min_confidence_required=54.0, explanation="test",
    )

    final = FinalDecisionEngine().decide(
        ev, weakness(), regime, early, c, {}, forecast=forecast, inputs_fresh=True
    )

    assert final.signal == Signal.WAIT
    assert final.agreement_status == "CONFLICTED"
    assert "arbiter withheld" in final.rationale.lower()


def test_arbiter_never_turns_two_wait_votes_into_a_direction():
    from app.engines import FinalDecisionEngine
    from app.models import MarketRegime, RegimeReport

    c = contract()
    ev = evidence(signal=Signal.WAIT, strike_z_score=2.5, raw_score=0.0)
    early = EarlyPredictionReport(
        active_window=False, signal=Signal.WAIT, confidence=50.0,
        up_prob=0.5, down_prob=0.5, rationale="neutral",
    )
    forecast = ForecastReport(
        signal=Signal.UP, confidence=90.0,
        up_probability=0.90, down_probability=0.10,
    )
    regime = RegimeReport(
        regime=MarketRegime.STABLE, volatility_percentile=20.0,
        chop_index=0.2, min_confidence_required=54.0, explanation="test",
    )

    final = FinalDecisionEngine().decide(
        ev, weakness(), regime, early, c, {}, forecast=forecast, inputs_fresh=True
    )

    assert final.signal == Signal.WAIT
    assert final.agreement_status == "INSUFFICIENT_EVIDENCE"


def test_early_window_neutral_vote_blocks_actionable_direction():
    from app.engines import FinalDecisionEngine
    from app.models import MarketRegime, RegimeReport

    c = contract()
    ev = evidence(signal=Signal.UP, strike_z_score=1.8, raw_score=35.0)
    early = EarlyPredictionReport(
        active_window=True, signal=Signal.WAIT, confidence=50.0,
        up_prob=0.5, down_prob=0.5, rationale="no early edge",
    )
    forecast = ForecastReport(
        signal=Signal.UP, confidence=90.0,
        up_probability=0.90, down_probability=0.10,
    )
    regime = RegimeReport(
        regime=MarketRegime.STABLE, volatility_percentile=20.0,
        chop_index=0.2, min_confidence_required=54.0, explanation="test",
    )

    final = FinalDecisionEngine().decide(
        ev, weakness(), regime, early, c, {}, forecast=forecast, inputs_fresh=True
    )

    assert final.signal == Signal.WAIT
    assert final.agreement_status == "INSUFFICIENT_EARLY_EVIDENCE"


def test_early_family_mismatch_vetoes_consensus_without_counting_as_independent_vote():
    from app.engines import FinalDecisionEngine
    from app.models import MarketRegime, RegimeReport

    c = contract()
    ev = evidence(signal=Signal.UP, strike_z_score=1.8, raw_score=35.0)
    early = EarlyPredictionReport(
        active_window=True, signal=Signal.DOWN, confidence=62.0,
        up_prob=0.38, down_prob=0.62, rationale="opposing early evidence",
    )
    forecast = ForecastReport(
        signal=Signal.UP, confidence=90.0,
        up_probability=0.90, down_probability=0.10,
    )
    regime = RegimeReport(
        regime=MarketRegime.STABLE, volatility_percentile=20.0,
        chop_index=0.2, min_confidence_required=54.0, explanation="test",
    )

    final = FinalDecisionEngine().decide(
        ev, weakness(), regime, early, c, {}, forecast=forecast, inputs_fresh=True
    )

    assert final.signal == Signal.WAIT
    assert final.agreement_status == "EARLY_FAMILY_MISMATCH"
    assert "not an independent opposing vote" in final.agreement_details[0]


def test_arbiter_releases_one_direction_only_when_all_active_engines_align():
    from app.engines import FinalDecisionEngine
    from app.models import MarketRegime, RegimeReport

    c = contract()
    ev = evidence(signal=Signal.UP, strike_z_score=1.8, raw_score=35.0)
    early = EarlyPredictionReport(
        active_window=True, signal=Signal.UP, confidence=70.0,
        up_prob=0.7, down_prob=0.3, rationale="early engine agrees",
    )
    forecast = ForecastReport(
        signal=Signal.UP, confidence=90.0,
        up_probability=0.90, down_probability=0.10,
    )
    regime = RegimeReport(
        regime=MarketRegime.STABLE, volatility_percentile=20.0,
        chop_index=0.2, min_confidence_required=54.0, explanation="test",
    )

    final = FinalDecisionEngine().decide(
        ev, weakness(), regime, early, c, {}, forecast=forecast, inputs_fresh=True
    )

    assert final.signal == Signal.UP
    assert final.agreement_status == "STRONG_CONSENSUS"


def test_missing_official_brti_produces_no_authoritative_strike_z():
    c = contract()
    ev = EvidenceEngine().analyze(
        100.0, 100010.0, c, [], [], [], [],
    )

    assert ev.official_brti_price is None
    assert ev.strike_z_score is None



def test_engine_f_keeps_tape_only_research_vote_when_official_brti_is_missing():
    ev = evidence(
        strike_z_score=None,
        official_brti_price=None,
        official_brti_age_seconds=None,
        raw_score=80.0,
        momentum_score=65.0,
        trade_delta_60s=2.0,
    )
    report = ForecastEngine().forecast(
        ev,
        weakness(feed_degraded=True, weakness_score=50.0,
                 flags=["Official CF Benchmarks BRTI is stale or unavailable"]),
        contract(),
        inputs_fresh=False,
        research_inputs_fresh=True,
        calibration={"calibration_samples": 99, "calibration_slope": 2.0},
    )

    assert report.model_signal == Signal.UP
    assert report.signal == Signal.UP
    assert "NOT ACTIONABLE" in report.rationale
    assert report.calibration_samples == 0


def test_engine_f_tape_only_uses_each_validated_family_once():
    from app.intelligence import build_evidence_family

    c = contract()
    evaluated_at = c.close_timestamp - c.seconds_remaining
    families = {
        "aggressive_flow": build_evidence_family(
            contract_ticker=c.ticker, evaluated_at=evaluated_at,
            age_seconds=0.2, horizon_seconds=60.0, score=0.8,
            quality=0.9, source="spot_trade_tape",
            independence_group="AGGRESSOR_FLOW",
            components=["buy_sell_pressure_60s", "trade_delta_60s"],
        ),
        "price_response": build_evidence_family(
            contract_ticker=c.ticker, evaluated_at=evaluated_at,
            age_seconds=0.2, horizon_seconds=120.0, score=0.7,
            quality=0.9, source="active_contract_trade_bars",
            independence_group="PRICE_RESPONSE",
            components=["momentum_30s", "price_structure"],
        ),
        "passive_liquidity": build_evidence_family(
            contract_ticker=c.ticker, evaluated_at=evaluated_at,
            age_seconds=0.2, horizon_seconds=0.0, score=0.5,
            quality=0.9, source="spot_order_book",
            independence_group="RESTING_LIQUIDITY",
            components=["orderbook_imbalance", "large_order_bias"],
        ),
    }
    family_quality = {name: 0.9 for name in families}
    common = dict(
        strike_z_score=None,
        official_brti_price=None,
        official_brti_age_seconds=None,
        volatility_history_sufficient=False,
        evidence_families=families,
    )
    positive_raw = evidence(
        **common, raw_score=80.0, momentum_score=90.0, trade_delta_60s=2.0
    )
    misleading_opposite_raw = evidence(
        **common, raw_score=-80.0, momentum_score=-90.0, trade_delta_60s=-2.0
    )
    weak = weakness(family_quality=family_quality)

    first = ForecastEngine().forecast(
        positive_raw, weak, c, inputs_fresh=False, research_inputs_fresh=True
    )
    second = ForecastEngine().forecast(
        misleading_opposite_raw, weak, c,
        inputs_fresh=False, research_inputs_fresh=True,
    )

    assert first.research_mode == "TAPE_ONLY"
    assert first.model_signal == Signal.UP
    assert second.model_signal == Signal.UP
    assert first.up_probability == pytest.approx(second.up_probability)


def test_engine_f_does_not_create_research_vote_from_stale_market_inputs():
    ev = evidence(
        strike_z_score=None,
        official_brti_price=None,
        official_brti_age_seconds=None,
        raw_score=80.0,
        momentum_score=65.0,
        trade_delta_60s=2.0,
    )
    report = ForecastEngine().forecast(
        ev,
        weakness(feed_degraded=True, weakness_score=50.0),
        contract(),
        inputs_fresh=False,
        research_inputs_fresh=False,
    )

    assert report.model_signal == Signal.WAIT
    assert report.signal == Signal.WAIT



def test_tape_only_engine_f_vote_cannot_pass_official_arbiter_without_brti():
    from app.engines import FinalDecisionEngine
    from app.models import MarketRegime, RegimeReport

    ev = evidence(
        signal=Signal.UP,
        strike_z_score=None,
        official_brti_price=None,
        official_brti_age_seconds=None,
        raw_score=80.0,
        momentum_score=65.0,
        trade_delta_60s=2.0,
    )
    weak = weakness(
        feed_degraded=True,
        weakness_score=50.0,
        flags=["Official CF Benchmarks BRTI is stale or unavailable"],
    )
    early = EarlyPredictionReport(
        active_window=False, signal=Signal.WAIT, confidence=50.0,
        up_prob=0.5, down_prob=0.5, rationale="outside early window",
    )
    forecast = ForecastEngine().forecast(
        ev, weak, contract(), inputs_fresh=False, research_inputs_fresh=True
    )
    regime = RegimeReport(
        regime=MarketRegime.SHAKY, volatility_percentile=40.0,
        chop_index=0.5, min_confidence_required=59.0,
        explanation="BRTI unavailable; research only",
    )

    assert forecast.model_signal == Signal.UP
    final = FinalDecisionEngine().decide(
        ev, weak, regime, early, contract(), {},
        forecast=forecast, inputs_fresh=False,
    )

    assert final.signal == Signal.WAIT
    assert "stale or degraded" in final.rationale.lower()



def test_dashboard_agreement_is_blocked_when_official_brti_is_missing():
    from app.engines import FinalDecisionEngine
    from app.models import MarketRegime, RegimeReport

    ev = evidence(
        signal=Signal.UP,
        strike_z_score=None,
        official_brti_price=None,
        official_brti_age_seconds=None,
        raw_score=80.0,
    )
    weak = weakness(feed_degraded=True, weakness_score=50.0)
    early = EarlyPredictionReport(
        active_window=False, signal=Signal.WAIT, confidence=50.0,
        up_prob=0.5, down_prob=0.5, rationale="outside early window",
    )
    forecast = ForecastReport(
        signal=Signal.UP, model_signal=Signal.UP, confidence=70.0,
        up_probability=0.70, down_probability=0.30,
    )
    regime = RegimeReport(
        regime=MarketRegime.SHAKY, volatility_percentile=40.0,
        chop_index=0.5, min_confidence_required=59.0,
        explanation="BRTI unavailable",
    )

    final = FinalDecisionEngine().decide(
        ev, weak, regime, early, contract(), {},
        forecast=forecast, inputs_fresh=False,
    )

    assert final.signal == Signal.WAIT
    assert final.agreement_status == "BLOCKED_INPUTS"
    assert "diagnostic only" in final.agreement_details[0].lower()


def test_early_engine_waits_when_short_horizon_history_is_not_observed():
    report = EarlyPredictionEngine().analyze(
        evidence(
            buying_pressure_pct=80.0,
            selling_pressure_pct=20.0,
            trade_delta_60s=5.0,
            momentum_score=70.0,
            orderbook_imbalance=0.8,
            momentum_30s_available=False,
        ),
        weakness(),
        contract(),
    )
    assert report.signal == Signal.WAIT


def test_early_engine_waits_when_trade_flow_sample_is_too_small():
    report = EarlyPredictionEngine().analyze(
        evidence(
            buying_pressure_pct=100.0,
            selling_pressure_pct=0.0,
            trade_delta_60s=0.01,
            momentum_score=70.0,
            orderbook_imbalance=0.8,
            flow_sample_quality=0.1,
        ),
        weakness(),
        contract(),
    )
    assert report.signal == Signal.WAIT


def test_forecast_engine_uses_tape_only_research_when_brti_volatility_history_is_insufficient():
    report = ForecastEngine().forecast(
        evidence(
            strike_z_score=None,
            volatility_history_sufficient=False,
            official_brti_price=100010.0,
            official_brti_age_seconds=0.2,
            raw_score=80.0,
            momentum_score=90.0,
        ),
        weakness(),
        contract(),
        inputs_fresh=True,
        research_inputs_fresh=True,
    )
    assert report.signal == Signal.UP
    assert report.model_signal == Signal.UP
    assert report.research_mode == "TAPE_ONLY"
    assert report.research_eligible is True
    assert "insufficient volatility history" in report.rationale.lower()


def test_final_decision_blocks_fresh_brti_without_measured_volatility_history():
    from app.engines import FinalDecisionEngine
    from app.models import MarketRegime, RegimeReport

    ev = evidence(
        strike_z_score=None,
        volatility_history_sufficient=False,
        official_brti_price=100010.0,
        official_brti_age_seconds=0.2,
        signal=Signal.UP,
        raw_score=80.0,
    )
    weak = weakness()
    early = EarlyPredictionReport(
        active_window=False, signal=Signal.WAIT, confidence=50.0,
        up_prob=0.5, down_prob=0.5, rationale="outside early window",
    )
    forecast = ForecastEngine().forecast(
        ev, weak, contract(), inputs_fresh=True, research_inputs_fresh=True
    )
    regime = RegimeReport(
        regime=MarketRegime.SHAKY, volatility_percentile=40.0,
        chop_index=0.5, min_confidence_required=55.0,
        explanation="History not ready",
    )
    final = FinalDecisionEngine().decide(
        ev, weak, regime, early, contract(), {},
        forecast=forecast, inputs_fresh=True,
    )

    assert final.signal == Signal.WAIT
    assert final.agreement_status == "BLOCKED_VOLATILITY_HISTORY"
    assert "volatility history is insufficient" in final.rationale.lower()


def test_scoreboard_refresh_preserves_concurrent_manual_forecast_lock():
    orchestrator = object.__new__(PredictorOrchestrator)
    orchestrator._state_lock = RLock()
    contract = SimpleNamespace(ticker="KXBTC15M-TEST")

    def make_snapshot(**values):
        values.setdefault("contract", contract)
        snapshot = SimpleNamespace(**values)
        def model_copy(update):
            copied = dict(snapshot.__dict__)
            copied.update(update)
            return make_snapshot(**copied)
        snapshot.model_copy = model_copy
        return snapshot

    evaluated_snapshot = make_snapshot(
        forecast=SimpleNamespace(locked=False),
        scoreboard="old",
        recent_predictions=[],
        recent_trades=[],
    )
    # Simulate a manual lock publishing after evaluation but before the
    # asynchronous scoreboard queries finish.
    locked_snapshot = make_snapshot(
        forecast=SimpleNamespace(locked=True),
        scoreboard="old",
        recent_predictions=[],
        recent_trades=[],
    )
    orchestrator.latest_snapshot = locked_snapshot

    published = orchestrator._publish_scoreboard_snapshot(
        evaluated_snapshot, "fresh-scoreboard", ["prediction"], ["trade"]
    )

    assert published.forecast.locked is True
    assert published.scoreboard == "fresh-scoreboard"
    assert published.recent_predictions == ["prediction"]
    assert published.recent_trades == ["trade"]
    assert orchestrator.latest_snapshot is published


def test_scoreboard_refresh_does_not_restore_an_older_contract_snapshot():
    orchestrator = object.__new__(PredictorOrchestrator)
    orchestrator._state_lock = RLock()

    def make_snapshot(ticker):
        snapshot = SimpleNamespace(contract=SimpleNamespace(ticker=ticker))
        snapshot.model_copy = lambda update: SimpleNamespace(
            contract=snapshot.contract, **update
        )
        return snapshot

    older = make_snapshot("KXBTC15M-OLD")
    newer = make_snapshot("KXBTC15M-NEW")
    orchestrator.latest_snapshot = newer

    published = orchestrator._publish_scoreboard_snapshot(
        older, "scoreboard", [], []
    )

    assert published is newer
    assert orchestrator.latest_snapshot is newer


def test_engine_f_keeps_research_forecast_active_inside_final_entry_lockout():
    late_contract = contract().model_copy(update={"seconds_remaining": 30.0})
    report = ForecastEngine().forecast(
        evidence(strike_z_score=1.8, raw_score=35.0),
        weakness(),
        late_contract,
        inputs_fresh=True,
        research_inputs_fresh=True,
    )

    assert report.model_signal == Signal.UP
    assert report.research_mode == "OFFICIAL_BRTI"
    assert report.research_eligible is True


def test_weakness_engine_exports_family_reliability_without_directional_votes():
    from app.engines import WeaknessEngine
    from app.intelligence import build_evidence_family

    def family(name, quality):
        return build_evidence_family(
            contract_ticker="TEST-BTC-15M",
            evaluated_at=1000.0,
            age_seconds=0.2,
            horizon_seconds=60.0,
            score=0.4,
            quality=quality,
            source=name,
            independence_group=name.upper(),
            components=[name],
        )

    families = {
        "aggressive_flow": family("aggressive_flow", 0.8),
        "passive_liquidity": family("passive_liquidity", 0.9),
        "price_response": family("price_response", 0.7),
        "official_settlement_location": family("official_settlement_location", 0.95),
    }
    ev = evidence(evidence_families=families)
    engine = WeaknessEngine()

    fresh = engine.analyze(
        ev, spot_age_sec=0.2, book_age_sec=0.2,
        book_source_matches=True, require_official_brti=True,
    )
    assert fresh.family_quality == {
        "aggressive_flow": 0.8,
        "passive_liquidity": 0.9,
        "price_response": 0.7,
        "official_settlement_location": 0.95,
    }

    mismatched_book = engine.analyze(
        ev, spot_age_sec=0.2, book_age_sec=0.2,
        book_source_matches=False, require_official_brti=True,
    )
    assert mismatched_book.family_quality["passive_liquidity"] == 0.0

    stale_brti = engine.analyze(
        evidence(
            official_brti_age_seconds=99.0,
            evidence_families=families,
        ),
        spot_age_sec=0.2, book_age_sec=0.2,
        book_source_matches=True, require_official_brti=True,
    )
    assert stale_brti.family_quality["official_settlement_location"] == 0.0
    # Engine B reports reliability only; it does not manufacture a direction.
    assert not hasattr(fresh, "signal")


def test_early_engine_groups_correlated_inputs_into_shared_families():
    from app.intelligence import build_evidence_family

    c = contract()
    families = {
        "aggressive_flow": build_evidence_family(
            contract_ticker=c.ticker, evaluated_at=300.0, age_seconds=0.2,
            horizon_seconds=60.0, score=0.7, quality=0.8,
            source="spot_trade_tape", independence_group="AGGRESSOR_FLOW",
            components=["buy_sell_pressure_60s", "trade_delta_60s"],
        ),
        "passive_liquidity": build_evidence_family(
            contract_ticker=c.ticker, evaluated_at=300.0, age_seconds=0.2,
            horizon_seconds=0.0, score=-0.2, quality=0.9,
            source="spot_order_book", independence_group="RESTING_LIQUIDITY",
            components=["orderbook_imbalance", "large_order_bias"],
        ),
        "price_response": build_evidence_family(
            contract_ticker=c.ticker, evaluated_at=300.0, age_seconds=0.2,
            horizon_seconds=120.0, score=0.5, quality=0.8,
            source="active_contract_trade_bars", independence_group="PRICE_RESPONSE",
            components=["momentum_30s", "price_structure"],
        ),
    }
    shared_quality = {
        "aggressive_flow": 0.8,
        "passive_liquidity": 0.9,
        "price_response": 0.8,
    }
    w = weakness(family_quality=shared_quality)
    bullish_raw = evidence(
        evidence_families=families,
        trade_delta_60s=10.0,
        buying_pressure_pct=90.0,
        selling_pressure_pct=10.0,
        momentum_score=60.0,
        structure_bias="BULLISH_HH_HL",
        orderbook_imbalance=0.9,
    )
    bearish_raw = evidence(
        evidence_families=families,
        trade_delta_60s=-10.0,
        buying_pressure_pct=10.0,
        selling_pressure_pct=90.0,
        momentum_score=-60.0,
        structure_bias="BEARISH_LH_LL",
        orderbook_imbalance=-0.9,
    )

    first = EarlyPredictionEngine().analyze(bullish_raw, w, c)
    second = EarlyPredictionEngine().analyze(bearish_raw, w, c)

    # Once family snapshots exist, raw correlated sub-signals cannot each
    # amplify the same evidence a second time.
    assert first.up_prob == second.up_prob
    assert first.down_prob == second.down_prob
    assert first.signal == second.signal


def test_evidence_and_early_use_matching_family_weights_before_safety_modifiers():
    from app.engines import EvidenceEngine, EarlyPredictionEngine, WeaknessEngine
    from app.models import ContractInfo

    now = 1000.0
    c = ContractInfo(
        ticker="KXBTC15M-FAMILY-ALIGN",
        strike_price=100.0,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=700.0,
        close_timestamp=1600.0,
        seconds_remaining=600.0,
        checkpoint_seconds_remaining=300.0,
        is_official_kalshi=True,
    )
    trades = [
        (999.0 + i * 0.1, 100.60, 0.02, False)
        for i in range(10)
    ]
    bars = [(940 + i, 100.0 + i * 0.01, 0.01) for i in range(61)]
    bids = [(100.59, 3.0), (100.58, 2.0)]
    asks = [(100.61, 1.0), (100.62, 1.0)]

    ev = EvidenceEngine().analyze(
        now, 100.60, c, trades, bars, bids, asks,
        book_age_sec=0.1, book_source_matches=True,
    )
    weak = WeaknessEngine().analyze(
        ev, spot_age_sec=0.1, book_age_sec=0.1,
        book_source_matches=True, require_official_brti=False,
    )
    early = EarlyPredictionEngine().analyze(ev, weak, c)

    assert ev.signal == Signal.UP
    assert early.signal == ev.signal


def test_confirmed_radar_control_is_a_safety_veto_not_an_independent_core_vote():
    from app.engines import FinalDecisionEngine
    from app.models import MarketRegime, RadarLeadershipReport, RegimeReport

    c = contract()
    ev = evidence(signal=Signal.UP, strike_z_score=1.8, raw_score=35.0)
    early = EarlyPredictionReport(
        active_window=False, signal=Signal.WAIT, confidence=50.0,
        up_prob=0.5, down_prob=0.5, rationale="outside early window",
    )
    forecast = ForecastReport(
        signal=Signal.UP, confidence=90.0,
        up_probability=0.90, down_probability=0.10,
    )
    regime = RegimeReport(
        regime=MarketRegime.STABLE, volatility_percentile=20.0,
        chop_index=0.2, min_confidence_required=54.0, explanation="test",
    )
    radar = RadarLeadershipReport(
        status="READY",
        effective_control=Signal.DOWN,
        reversal_confirmed=True,
        evidence_quality=0.9,
        rationale="confirmed downside control",
    )

    final = FinalDecisionEngine().decide(
        ev, weakness(), regime, early, c, {}, forecast=forecast,
        inputs_fresh=True, radar_leadership=radar,
    )

    assert final.signal == Signal.WAIT
    assert final.agreement_status == "CONTROL_CONFLICT"
    assert any("Confirmed Radar Control" in item for item in final.agreement_details)


def test_engine_f_calibration_uses_only_verified_real_kalshi_contracts():
    ledger = PredictionLedger()

    def ticker_for(index):
        hour, quarter = divmod(index, 4)
        minute = quarter * 15
        return f"KXBTC15M-26NOV28{hour:02d}{minute:02d}-{index % 60:02d}"

    timestamp_iso = "2026-11-28 12:00:00 UTC"
    epoch_ts = 1795867200.0

    # Thirty valid official-BRTI forecasts establish the calibration minimum.
    for index in range(30):
        ticker = ticker_for(index)
        outcome = "UP" if index % 2 == 0 else "DOWN"
        up_prob = 0.80 if outcome == "UP" else 0.20
        ledger.record_forecast_lock({
            "contract_ticker": ticker,
            "timestamp_iso": timestamp_iso,
            "epoch_ts": epoch_ts,
            "signal": outcome,
            "forecast_mode": "OFFICIAL_BRTI",
            "confidence": 80.0,
            "up_prob": up_prob,
            "down_prob": 1.0 - up_prob,
            "strike_price": 100000.0,
            "btc_price_at_lock": 100010.0,
        })
        ledger.settle_contract(
            ticker, settlement_price=None, official_result=outcome,
            settlement_source="KALSHI_VERIFIED",
        )

    # A malformed ticker carrying the verified label is not a real exchange
    # contract and must not inflate Engine F's sample count.
    malformed_ticker = "KXBTC15M-TEST-FORECAST"
    ledger.record_forecast_lock({
        "contract_ticker": malformed_ticker,
        "timestamp_iso": timestamp_iso,
        "epoch_ts": epoch_ts,
        "signal": "UP",
        "forecast_mode": "OFFICIAL_BRTI",
        "confidence": 80.0,
        "up_prob": 0.80,
        "down_prob": 0.20,
        "strike_price": 100000.0,
        "btc_price_at_lock": 100010.0,
    })
    ledger.settle_contract(
        malformed_ticker, settlement_price=None, official_result="UP",
        settlement_source="KALSHI_VERIFIED",
    )

    # Valid-format contracts graded from a spot proxy are also ineligible.
    for index in range(2):
        ticker = ticker_for(40 + index)
        ledger.record_forecast_lock({
            "contract_ticker": ticker,
            "timestamp_iso": timestamp_iso,
            "epoch_ts": epoch_ts,
            "signal": "UP",
            "forecast_mode": "OFFICIAL_BRTI",
            "confidence": 80.0,
            "up_prob": 0.80,
            "down_prob": 0.20,
            "strike_price": 100000.0,
            "btc_price_at_lock": 100010.0,
        })
        ledger.settle_contract(
            ticker, settlement_price=100020.0, official_result=None,
            settlement_source="SPOT_CLOSE_PROXY",
        )

    assert ledger.get_forecast_calibration()["calibration_samples"] == 30
