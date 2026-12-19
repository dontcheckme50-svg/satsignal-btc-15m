import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import pytest
from pathlib import Path

from app.config import settings
from app.database import PredictionLedger
from app.execution import ExecutionManager
from app.engines import EarlyPredictionEngine, EvidenceEngine, ForecastEngine, RegimeEngine, WeaknessEngine
from app.feeds import MarketDataHub
from fastapi.testclient import TestClient
from app.main import app


def _kalshi_test_ticker():
    import uuid
    value = uuid.uuid4().int
    day = value % 28 + 1
    slot = (value >> 8) % 96
    hour, quarter = divmod(slot, 4)
    minute = quarter * 15
    return f"KXBTC15M-26NOV{day:02d}{hour:02d}{minute:02d}-{minute:02d}"
from app.models import (
    ContractInfo, FinalDecisionReport, MarketRegime, PredictionRecord,
    RegimeReport, Signal, TradeRecord,
)





def _observed_price_bars(now, base_price=90000.0):
    # Deterministic observed history with non-zero return variance.
    import math
    return [
        (int(now - 60 + i), base_price + math.sin(i / 3.0) * 3.0 + i * 0.04, 1.0)
        for i in range(60)
    ]

def _contract(**overrides):
    values = dict(
        ticker="KXBTC15M-TEST",
        strike_price=90000.0,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=time.time() - 100,
        close_timestamp=time.time() + 800,
        seconds_remaining=800.0,
        checkpoint_seconds_remaining=80.0,
        is_official_kalshi=True,
        yes_ask_dollars=0.20,
        no_ask_dollars=0.80,
    )
    values.update(overrides)
    return ContractInfo(**values)


def _decision(signal=Signal.UP, up=0.95, down=0.05):
    return FinalDecisionReport(
        signal=signal,
        confidence=95.0,
        up_probability=up,
        down_probability=down,
        agreement_status="STRONG_CONSENSUS",
        agreement_details=[],
        rationale="test",
    )


def _fresh_execution_hub(contract):
    hub = MarketDataHub()
    now = time.time()
    hub.live_price = 90010.0
    hub.last_spot_ts = now
    hub.active_spot_source = "TEST_LIVE"
    hub.ingest_book(now, [(90009.0, 2.0)], [(90011.0, 2.0)], source="TEST_LIVE")
    hub.last_kalshi_ts = now
    hub.kalshi_contract = contract
    hub.brti_status = "LIVE"
    hub.official_brti_price = 90010.0
    hub.last_brti_ts = now
    return hub


def test_paper_mode_is_forced():
    assert settings.trading_mode == "paper"


def test_database_round_trip_and_scoreboard(tmp_path):
    ledger = PredictionLedger()
    rec = PredictionRecord(
        contract_ticker="KXBTC15M-TEST",
        timestamp_iso="2026-11-17 00:00:00 UTC",
        epoch_ts=1794873600.0,
        strike_price=90000.0,
        btc_price_at_pred=90010.0,
        seconds_remaining=500.0,
        main_signal=Signal.UP,
        early_signal=Signal.UP,
        final_signal=Signal.UP,
        confidence=70.0,
        up_prob=0.70,
        down_prob=0.30,
        regime=MarketRegime.STABLE,
    )
    ledger.record_prediction(rec)
    saved = ledger.get_recent_predictions()[0]
    assert len(ledger.get_recent_predictions()) == 1
    assert saved.timestamp_iso == rec.timestamp_iso
    assert saved.epoch_ts == rec.epoch_ts
    assert abs(saved.epoch_ts - datetime.strptime(
        saved.timestamp_iso, "%Y-%m-%d %H:%M:%S UTC"
    ).replace(tzinfo=timezone.utc).timestamp()) < 1.0
    assert ledger.get_scoreboard().waits_issued == 0


def test_execution_refuses_synthetic_contract(tmp_path):
    ledger = PredictionLedger()
    hub = MarketDataHub()
    manager = ExecutionManager(hub, ledger)
    synthetic = _contract(
        ticker="SYNTH-BTC15M-TEST",
        strike_source="SYNTHETIC_OPEN_PROXY",
        is_official_kalshi=False,
    )
    import asyncio
    result = asyncio.run(manager.evaluate_and_execute(time.time(), synthetic, _decision()))
    assert result is None
    assert ledger.get_recent_trades() == []


def test_execution_requires_real_kalshi_ask(tmp_path):
    ledger = PredictionLedger()
    no_quote = _contract(yes_ask_dollars=None)
    hub = _fresh_execution_hub(no_quote)
    manager = ExecutionManager(hub, ledger)
    import asyncio
    result = asyncio.run(manager.evaluate_and_execute(time.time(), no_quote, _decision()))
    assert result is None
    assert ledger.get_recent_trades() == []


def test_execution_places_at_most_one_paper_trade_per_contract(tmp_path):
    ledger = PredictionLedger()
    contract = _contract()
    hub = _fresh_execution_hub(contract)
    manager = ExecutionManager(hub, ledger)
    import asyncio
    first = asyncio.run(manager.evaluate_and_execute(time.time(), contract, _decision()))
    second = asyncio.run(manager.evaluate_and_execute(time.time(), contract, _decision()))
    assert first is not None
    assert first.mode == "paper"
    assert first.quote_source == "KALSHI_LIVE_BOOK"
    assert second is None
    assert len(ledger.get_recent_trades()) == 1


def test_kalshi_market_time_and_quote_helpers():
    assert MarketDataHub._quote_dollars("0.42") == 0.42
    assert MarketDataHub._quote_dollars("42") is None
    assert MarketDataHub._quote_dollars(None) is None
    assert MarketDataHub._parse_kalshi_time("2026-11-17T00:00:00Z") > 0


def test_http_dashboard_and_health_endpoints():
    client = TestClient(app)
    assert client.get("/").status_code == 200
    dashboard = client.get("/").text
    assert "SATSIGNAL BTC 15M" in dashboard
    assert 'id="radar-who-winning"' in dashboard
    # Evidence quality is an uncalibrated diagnostic score, not a probability.
    assert "Evidence quality" not in dashboard
    assert 'id="win-radar-quality"' not in dashboard
    assert 'id="radar-price-position"' in dashboard
    assert 'id="radar-brti-position"' in dashboard
    assert 'id="radar-flow-evidence"' in dashboard
    assert 'id="radar-price-response-evidence"' in dashboard
    assert 'id="radar-venue-evidence"' in dashboard
    assert "Display-only explanation" in dashboard
    assert 'id="system-health"' in dashboard
    assert 'id="market-health"' in dashboard
    assert 'fetchOrchestratorHealth' in dashboard
    assert 'STATE_POLL_INTERVAL_MS = 3000' in dashboard
    assert 'scheduleStatePoll(0)' in dashboard
    assert 'POLLING FALLBACK' in dashboard
    assert 'socket.onclose' in dashboard
    assert 'socket.onopen' in dashboard
    assert 'dashboardSocket.readyState !== WebSocket.OPEN' in dashboard
    assert 'FORECAST_STALE_AFTER_MS = 12000' in dashboard
    assert 'function markForecastStale(reason)' in dashboard
    assert 'if (!badge || !rationale) return;' in dashboard
    assert 'lastSnapshotServerEpochMs' in dashboard
    assert 'serverSnapshotAgeMs' in dashboard
    assert 'currentSnapshotAgeMs() > 6000' in dashboard
    assert 'An OPEN WebSocket can still be silent' in dashboard
    assert 'Previous probabilities are hidden until a fresh state snapshot arrives.' in dashboard
    assert 'Health check failed · ' in dashboard
    assert 'Health endpoint returned HTTP ' in dashboard
    assert 'lastStateReceivedPerfMs = performance.now()' in dashboard
    assert client.get("/docs").status_code == 200
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["trading_mode"] == "paper"
    ar_stats = client.get("/api/absorption-reversal/stats")
    assert ar_stats.status_code == 200
    assert "confirmed_reversal_accuracy_pct" in ar_stats.json()
    ar_history = client.get("/api/absorption-reversal/history?limit=5")
    assert ar_history.status_code == 200
    assert "observations" in ar_history.json()


def test_synthetic_contracts_are_not_scored(tmp_path):
    from app.orchestrator import PredictorOrchestrator

    ledger = PredictionLedger()
    hub = MarketDataHub()
    now = time.time()
    for i in range(40):
        hub.ingest_trade(now - 39 + i, 90000.0 + i, 0.2, False, "BINANCE_SPOT")
    hub.ingest_book(now, [(90040.0, 4.0)], [(90041.0, 3.0)])
    orchestrator = PredictorOrchestrator(hub, ledger)
    snapshot = orchestrator.evaluate_once(now=now, record_to_db=True)
    assert snapshot is not None
    assert snapshot.contract.is_official_kalshi is False
    assert snapshot.absorption_reversal.status == "BLOCKED_NON_OFFICIAL_CONTRACT"
    assert snapshot.final.signal == Signal.WAIT
    assert "official Kalshi contract" in snapshot.final.rationale
    assert ledger.get_recent_predictions() == []
    shadow_rows = ledger.get_multi_exchange_reference_history(limit=5)
    assert len(shadow_rows) == 1
    assert shadow_rows[0]["contract_ticker"] == snapshot.contract.ticker
    assert shadow_rows[0]["reference_status"] == "UNAVAILABLE"


def test_trade_table_has_settlement_timestamp_column(tmp_path):
    ledger = PredictionLedger()
    with ledger._connection() as conn:
        columns = {row["name"] for row in conn.execute("SELECT column_name AS name FROM information_schema.columns WHERE table_schema = current_schema() AND table_name = ?", ("trades",)).fetchall()}
    assert "settled_at" in columns


def _prediction_record(ticker, final=Signal.UP, main=Signal.UP, early=Signal.DOWN, ts=1794873600.0):
    return PredictionRecord(
        contract_ticker=ticker,
        timestamp_iso=datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        epoch_ts=ts,
        strike_price=90000.0,
        btc_price_at_pred=90010.0,
        seconds_remaining=500.0,
        main_signal=main,
        early_signal=early,
        final_signal=final,
        confidence=70.0,
        up_prob=0.70,
        down_prob=0.30,
        regime=MarketRegime.STABLE,
    )


def test_scoreboard_tracks_pending_and_each_engine_accuracy(tmp_path):
    ledger = PredictionLedger()
    ledger.record_prediction(_prediction_record("KXBTC15M-26NOV170000-00", final=Signal.UP, main=Signal.UP, early=Signal.DOWN))
    ledger.record_prediction(_prediction_record("KXBTC15M-26NOV170015-15", final=Signal.UP, main=Signal.WAIT, early=Signal.DOWN, ts=1794873630.0))
    ledger.record_prediction(_prediction_record("KXBTC15M-26NOV170030-30", final=Signal.WAIT, main=Signal.UP, early=Signal.UP, ts=1794873660.0))

    # Verified settlement: outcome UP. WAIT signals are excluded from directional accuracy.
    ledger.settle_contract("KXBTC15M-26NOV170000-00", 90020.0, official_result="UP", settlement_source="KALSHI_VERIFIED")
    ledger.settle_contract("KXBTC15M-26NOV170015-15", 89980.0, official_result="DOWN", settlement_source="KALSHI_VERIFIED")

    sb = ledger.get_scoreboard()
    assert sb.total_predictions == 3
    assert sb.pending_predictions == 1
    assert sb.final_scored == 2
    assert sb.final_wins == 1
    assert sb.final_losses == 1
    assert sb.final_accuracy_pct == 50.0
    assert sb.main_scored == 1  # WAIT is not scored
    assert sb.main_wins == 1
    assert sb.early_scored == 2
    assert sb.early_wins == 1
    assert sb.early_losses == 1
    assert sb.waits_issued == 1


def test_synthetic_contract_window_is_exactly_15_minutes():
    from app.orchestrator import PredictorOrchestrator

    ledger = PredictionLedger()
    hub = MarketDataHub()
    orchestrator = PredictorOrchestrator(hub, ledger)
    now = 1794873675.25
    contract = orchestrator._resolve_active_contract(now, 90000.0)
    assert contract.close_timestamp - contract.open_timestamp == 900.0
    assert contract.seconds_remaining == contract.close_timestamp - now
    assert 0.0 < contract.seconds_remaining <= 900.0


def test_dashboard_countdown_uses_monotonic_server_clock_sync():
    from app.main import DASHBOARD_HTML

    assert 'contractCloseEpochMs = Number(d.contract.close_timestamp) * 1000' in DASHBOARD_HTML
    assert 'setInterval(tickTimers, 250)' in DASHBOARD_HTML
    assert 'serverClockAnchorEpochMs + (performance.now() - serverClockAnchorPerfMs)' in DASHBOARD_HTML
    assert 'fetch("/api/time", {cache:"no-store"})' in DASHBOARD_HTML
    assert "serverClockOffsetMs" not in DASHBOARD_HTML
    assert 'document.getElementById("forecast-badge")' in DASHBOARD_HTML
    assert 'Lock Engine F Forecast' in DASHBOARD_HTML
    assert 'id="kalshi-up-prob"' in DASHBOARD_HTML
    assert 'id="kalshi-vs-forecast"' in DASHBOARD_HTML
    assert 'id="forecast-research-status"' in DASHBOARD_HTML
    assert 'id="absorption-response"' in DASHBOARD_HTML
    assert 'id="absorption-reversal-intelligence"' in DASHBOARD_HTML
    assert 'id="ar-confirmation"' in DASHBOARD_HTML
    assert 'id="ar-scored"' in DASHBOARD_HTML
    assert '/api/absorption-reversal/stats' in DASHBOARD_HTML
    assert 'fetchAbsorptionReversalStats' in DASHBOARD_HTML
    assert 'id="cvd-bias-score"' in DASHBOARD_HTML
    assert 'id="large-order-bias"' in DASHBOARD_HTML
    assert 'id="structure-bias"' in DASHBOARD_HTML
    assert 'id="sb-forecast"' in DASHBOARD_HTML
    assert 'id="sb-forecast-brti"' in DASHBOARD_HTML
    assert 'id="sb-forecast-tape"' in DASHBOARD_HTML
    assert 'id="sb-kalshi-market"' in DASHBOARD_HTML
    assert 'Independent research vote (not an actionable trade)' in DASHBOARD_HTML
    assert 'STALE / UNAVAILABLE' in DASHBOARD_HTML


@pytest.mark.asyncio
async def test_orchestrator_survives_prediction_cycle_exception(monkeypatch, tmp_path):
    from app.orchestrator import PredictorOrchestrator

    ledger = PredictionLedger()
    orchestrator = PredictorOrchestrator(MarketDataHub(), ledger)
    calls = {"evaluate": 0, "thread_id": None}
    event_loop_thread_id = __import__("threading").get_ident()

    def broken_evaluate_once(now=None, record_to_db=True):
        calls["evaluate"] += 1
        calls["thread_id"] = __import__("threading").get_ident()
        raise RuntimeError("injected cycle failure")

    async def stop_after_cycle(_seconds):
        orchestrator.stop()

    orchestrator.evaluate_once = broken_evaluate_once
    monkeypatch.setattr("app.orchestrator.asyncio.sleep", stop_after_cycle)
    await orchestrator.run()

    health = orchestrator.get_runtime_health()
    assert calls["evaluate"] == 1
    assert calls["thread_id"] != event_loop_thread_id
    assert health["running"] is False
    assert health["total_cycle_errors"] == 1
    assert health["consecutive_cycle_errors"] == 1
    assert "injected cycle failure" in health["last_cycle_error"]
    assert health["health"] == "STOPPED"



def test_partial_trade_window_retains_capped_observed_pressure_weight():
    now = 1_000_000.0
    contract = _contract(open_timestamp=now - 100.0)
    trades = [
        (now - 59.0 + i, 90000.0 + i * 0.1, 0.02, False)
        for i in range(60)
    ]
    evidence = EvidenceEngine().analyze(
        now, 90006.0, contract, trades, [], [], [],
        trade_flow_history_complete=False,
    )

    assert evidence.trade_count_60s == 60
    assert evidence.buying_pressure_pct == 100.0
    assert evidence.trade_flow_history_complete is False
    assert 0.0 < evidence.flow_sample_quality <= 0.5
    assert evidence.raw_score > 0.0


def test_stale_kalshi_refresh_keeps_active_official_contract_for_research_only():
    from app.orchestrator import PredictorOrchestrator

    now = time.time()
    hub = MarketDataHub()
    hub.ingest_trade(now - 1.0, 90010.0, 0.02, False, "BINANCE_SPOT")
    hub.kalshi_contract = _contract(
        open_timestamp=now - 100.0,
        close_timestamp=now + 800.0,
        seconds_remaining=800.0,
    )
    hub.last_kalshi_ts = now - 29.0
    orchestrator = PredictorOrchestrator(hub, PredictionLedger())

    snapshot = orchestrator.evaluate_once(now=now, record_to_db=False)

    assert snapshot is not None
    assert snapshot.contract.is_official_kalshi is True
    assert snapshot.contract.strike_source == "KALSHI_OFFICIAL"
    assert snapshot.engines.engine_f_forecast["input_health"]["fresh"] is False
    assert snapshot.engines.engine_f_forecast["status"] != "BLOCKED_STALE_INPUT"
    assert snapshot.final.signal == Signal.WAIT


def test_full_contract_cvd_contributes_directional_weight_only_when_verified():
    now = 1_000_000.0
    contract = _contract(open_timestamp=now - 60.0)
    trades = [
        (now - 59.0 + i * 5.0, 90000.0 + i, 0.1, False)
        for i in range(10)
    ]
    verified = EvidenceEngine().analyze(
        now, 90010.0, contract, trades, [], [], [],
        cvd_history_complete=True,
        trade_flow_history_complete=True,
    )
    partial = EvidenceEngine().analyze(
        now, 90010.0, contract, trades, [], [], [],
        cvd_history_complete=False,
        trade_flow_history_complete=True,
    )

    assert verified.cvd_contract == partial.cvd_contract
    assert verified.cvd_bias_score > 0.0
    assert partial.cvd_bias_score == 0.0
    assert verified.raw_score > partial.raw_score


def test_live_brti_stale_kalshi_and_missing_book_still_allow_f_research_but_not_trade():
    from app.orchestrator import PredictorOrchestrator

    now = time.time()
    hub = MarketDataHub()
    for index in range(60):
        hub.ingest_trade(
            now - 59.0 + index,
            90000.0 + index * 10.0,
            0.05,
            False,
            "BINANCE_SPOT",
        )
    # 40 seconds of real bars: enough for short-horizon momentum, but not
    # enough observed span for annualized volatility / official strike z-score.
    hub.bars_1s.clear()
    hub.bars_1s.extend([
        (int(now - 39.0 + index), 90000.0 + index * 15.0, 1.0)
        for index in range(40)
    ])
    hub.kalshi_contract = _contract(
        ticker="KXBTC15M-F-RESEARCH-DEGRADED",
        open_timestamp=now - 100.0,
        close_timestamp=now + 800.0,
        seconds_remaining=800.0,
    )
    hub.last_kalshi_ts = now - 29.0
    hub.brti_status = "LIVE"
    hub.official_brti_price = 90010.0
    hub.last_brti_ts = now

    snapshot = PredictorOrchestrator(
        hub, PredictionLedger()
    ).evaluate_once(now=now, record_to_db=False)

    assert snapshot is not None
    assert snapshot.contract.is_official_kalshi is True
    assert snapshot.evidence.volatility_history_sufficient is False
    assert snapshot.forecast.research_mode == "TAPE_ONLY"
    assert snapshot.forecast.model_signal in (Signal.UP, Signal.DOWN)
    assert snapshot.engines.engine_f_forecast["input_health"]["research_fresh"] is True
    assert snapshot.engines.engine_f_forecast["input_health"]["fresh"] is False
    assert snapshot.final.signal == Signal.WAIT


def test_fresh_official_brti_contributes_independent_strike_evidence():
    now = 1_000_000.0
    contract = _contract(open_timestamp=now - 100.0, seconds_remaining=800.0)
    evidence = EvidenceEngine().analyze(
        now, 90010.0, contract, [], [], [], [],
        official_brti_price=90020.0, official_brti_age_sec=0.5,
    )

    assert evidence.official_brti_price == 90020.0
    assert evidence.official_brti_age_seconds == 0.5
    assert evidence.brti_distance_from_strike == 20.0
    assert evidence.brti_spot_spread_bps is not None
    assert evidence.brti_conflict is False


@pytest.mark.parametrize("brti_mode", ["fresh", "stale", "unavailable"])
def test_orchestrator_only_passes_fresh_official_brti_to_evidence(monkeypatch, tmp_path, brti_mode):
    from app.orchestrator import PredictorOrchestrator

    now = time.time()
    hub = MarketDataHub()
    hub.ingest_trade(now, 90010.0, 0.2, False, "BINANCE_SPOT")
    hub.ingest_book(now, [(90009.0, 2.0)], [(90011.0, 2.0)])
    hub.kalshi_contract = _contract(
        open_timestamp=now - 10.0, close_timestamp=now + 800.0,
        seconds_remaining=800.0,
    )
    hub.last_kalshi_ts = now
    if brti_mode != "unavailable":
        hub.brti_status = "LIVE"
        hub.official_brti_price = 90020.0
        hub.last_brti_ts = (
            now if brti_mode == "fresh"
            else now - settings.stale_feed_threshold_sec - 1.0
        )

    orchestrator = PredictorOrchestrator(
        hub, PredictionLedger()
    )
    captured = {}
    original_analyze = orchestrator.evidence_engine.analyze

    def capture_brti(*args, **kwargs):
        captured["price"] = kwargs.get("official_brti_price")
        captured["age"] = kwargs.get("official_brti_age_sec")
        return original_analyze(*args, **kwargs)

    monkeypatch.setattr(orchestrator.evidence_engine, "analyze", capture_brti)
    snapshot = orchestrator.evaluate_once(now=now, record_to_db=False)

    assert snapshot is not None
    if brti_mode == "fresh":
        assert captured["price"] == 90020.0
        assert captured["age"] == pytest.approx(0.0)
        assert snapshot.evidence.official_brti_price == 90020.0
    else:
        assert captured["price"] is None
        assert captured["age"] is None
        assert snapshot.evidence.official_brti_price is None


def test_final_decision_uses_blended_official_brti_strike_evidence():
    from app.probability import normal_cdf
    from app.engines import FinalDecisionEngine
    from app.models import EarlyPredictionReport, RadarLeadershipReport, StructureHoldReport, WeaknessReport

    now = 1_000_000.0
    contract = _contract(open_timestamp=now - 100.0, seconds_remaining=800.0)
    evidence = EvidenceEngine().analyze(
        now, 90010.0, contract, [], _observed_price_bars(now, 90010.0), [], [],
        official_brti_price=90030.0, official_brti_age_sec=0.5,
    )
    spot_z = EvidenceEngine._strike_z_score(
        90010.0, contract.strike_price,
        contract.seconds_remaining, evidence.volatility_annualized,
    )
    brti_z = EvidenceEngine._strike_z_score(
        90030.0, contract.strike_price,
        contract.seconds_remaining, evidence.volatility_annualized,
    )
    # The EvidenceMetrics contract stores the benchmark z-score rounded
    # to six decimals; final arbitration must use that exact stored value.
    expected_official_z = round(brti_z, 6)
    assert evidence.strike_z_score == pytest.approx(expected_official_z, abs=1e-6)

    weakness = WeaknessReport(weakness_score=0.0)
    regime = RegimeReport(
        regime=MarketRegime.STABLE,
        volatility_percentile=0.0,
        chop_index=0.0,
        min_confidence_required=0.0,
        explanation="test",
    )
    early = EarlyPredictionReport(
        active_window=False, signal=Signal.WAIT, confidence=50.0,
        up_prob=0.5, down_prob=0.5, rationale="test",
    )
    forecast = ForecastEngine().forecast(
        evidence, weakness, contract, inputs_fresh=True
    )
    final = FinalDecisionEngine().decide(
        evidence, weakness, regime, early, contract,
        {"evidence": 1.0, "early": 1.0},
        forecast=forecast,
        inputs_fresh=True,
    )
    micro_drift_z = (evidence.raw_score / 100.0) * 0.40
    expected_probability = round(float(normal_cdf(expected_official_z + micro_drift_z)), 4)
    expected_direction = Signal.UP if expected_probability > 0.5 else Signal.DOWN

    # A fast structure control may withhold actionability, but it must not
    # rewrite the independently calculated BRTI/evidence forecast probability.
    opposing_structure = StructureHoldReport(
        status="READY",
        signal=Signal.DOWN if expected_direction == Signal.UP else Signal.UP,
        score=-1.0 if expected_direction == Signal.UP else 1.0,
        quality=1.0,
    )
    final_with_structure = FinalDecisionEngine().decide(
        evidence, weakness, regime, early, contract,
        {"evidence": 1.0, "early": 1.0},
        forecast=forecast,
        inputs_fresh=True,
        structure_hold=opposing_structure,
    )

    # Kalshi's market quote is a separate actionability control, not a
    # directional probability input.
    opposing_market = RadarLeadershipReport(
        status="READY",
        kalshi_market_status="READY",
        kalshi_market_signal=Signal.DOWN if expected_direction == Signal.UP else Signal.UP,
    )
    final_with_market = FinalDecisionEngine().decide(
        evidence, weakness, regime, early, contract,
        {"evidence": 1.0, "early": 1.0},
        forecast=forecast,
        inputs_fresh=True,
        radar_leadership=opposing_market,
    )

    assert final.up_probability == expected_probability
    assert final.directional_signal == expected_direction
    assert final_with_structure.up_probability == final.up_probability
    assert final_with_structure.directional_signal == expected_direction
    assert final_with_market.up_probability == final.up_probability
    assert final_with_market.directional_signal == expected_direction


def test_early_prediction_is_independent_of_blended_brti_strike_probability():
    from app.models import WeaknessReport

    now = 1_000_000.0
    contract = _contract(open_timestamp=now - 100.0, seconds_remaining=800.0)
    evidence = EvidenceEngine().analyze(
        now, 90010.0, contract, [], [], [], [],
        official_brti_price=89980.0, official_brti_age_sec=0.5,
    )
    weakness = WeaknessReport(weakness_score=0.0)
    bullish_strike = evidence.model_copy(update={"strike_z_score": 2.5})
    bearish_strike = evidence.model_copy(update={"strike_z_score": -2.5})

    early_bullish = EarlyPredictionEngine().analyze(bullish_strike, weakness, contract)
    early_bearish = EarlyPredictionEngine().analyze(bearish_strike, weakness, contract)

    # Strike/BRTI location belongs to the final probability model; it must not
    # be counted again by the independent early tape/flow model.
    assert early_bullish.up_prob == early_bearish.up_prob
    assert early_bullish.down_prob == early_bearish.down_prob


def test_brti_spot_strike_conflict_is_flagged_as_weakness():
    now = 1_000_000.0
    contract = _contract(open_timestamp=now - 100.0, seconds_remaining=800.0)
    evidence = EvidenceEngine().analyze(
        now, 90020.0, contract, [], [], [], [],
        official_brti_price=89980.0, official_brti_age_sec=0.5,
    )
    weakness = WeaknessEngine().analyze(evidence, spot_age_sec=0.0, book_age_sec=0.0)

    assert evidence.brti_conflict is True
    assert weakness.weakness_score >= 20.0
    assert any("BRTI and spot" in flag for flag in weakness.flags)


def test_stale_official_brti_is_excluded_without_becoming_a_spot_fallback():
    now = 1_000_000.0
    contract = _contract(open_timestamp=now - 100.0, seconds_remaining=800.0)
    without_brti = EvidenceEngine().analyze(now, 90020.0, contract, [], [], [], [])
    with_stale_brti = EvidenceEngine().analyze(
        now, 90020.0, contract, [], [], [], [],
        official_brti_price=89980.0, official_brti_age_sec=10.0,
    )

    assert with_stale_brti.official_brti_price is None
    assert with_stale_brti.brti_distance_from_strike is None
    assert with_stale_brti.raw_score == without_brti.raw_score


def test_evidence_engine_excludes_stale_bars_from_short_horizon_signals():
    now = 1_000_000.0
    contract = _contract(open_timestamp=now - 100.0, seconds_remaining=800.0)
    stale_bars = [
        (int(now - 900 + i), 80000.0 + i * 100.0, 1.0)
        for i in range(120)
    ]
    baseline = EvidenceEngine().analyze(now, 90010.0, contract, [], [], [], [])
    with_stale_history = EvidenceEngine().analyze(
        now, 90010.0, contract, [], stale_bars, [], []
    )

    assert with_stale_history.momentum_score == baseline.momentum_score
    assert with_stale_history.rsi_14 == baseline.rsi_14
    assert with_stale_history.volatility_annualized == baseline.volatility_annualized
    assert with_stale_history.structure_bias == baseline.structure_bias


def test_sparse_trade_bars_are_resampled_by_elapsed_time_not_observation_count():
    now = 1_000_000.0
    contract = _contract(open_timestamp=now - 150.0, seconds_remaining=750.0)

    def price_at(second):
        step = int((second - (now - 120.0)) // 10)
        return 90000.0 + step * 2.0

    sparse_bars = [
        (int(second), price_at(second), 1.0)
        for second in range(int(now - 120), int(now), 10)
    ]
    dense_bars = [
        (int(second), price_at(second), 1.0)
        for second in range(int(now - 120), int(now))
    ]

    engine = EvidenceEngine()
    sparse = engine.analyze(now, 90024.0, contract, [], sparse_bars, [], [])
    dense = engine.analyze(now, 90024.0, contract, [], dense_bars, [], [])

    # Six isolated observations across a minute do not justify 30s
    # momentum, RSI, volatility, or structure claims. Dense observed history
    # may calculate them; sparse history must be explicitly unavailable.
    assert sparse.momentum_30s_available is False
    assert sparse.rsi_history_sufficient is False
    assert sparse.volatility_history_sufficient is False
    assert sparse.structure_history_sufficient is False
    assert sparse.rsi_14 is None
    assert sparse.volatility_annualized == 0.0
    assert sparse.structure_bias == "INSUFFICIENT_HISTORY"

    assert dense.momentum_30s_available is True
    assert dense.rsi_history_sufficient is True
    assert dense.volatility_history_sufficient is True
    assert dense.structure_history_sufficient is True


def test_evidence_engine_excludes_future_and_pre_contract_trades_and_bars():
    now = 1_000_000.0
    contract = _contract(open_timestamp=now - 100.0, seconds_remaining=800.0)
    trades = [
        (now - 5.0, 90010.0, 0.3, False),  # buy within contract
        (now - 3.0, 90009.0, 0.1, True),   # sell within contract
        (now - 150.0, 89990.0, 4.0, False), # before this contract opened
        (now + 1.0, 90020.0, 99.0, False), # future timestamp
    ]
    bars = [
        (int(now - 20), 90000.0, 0.1),
        (int(now + 20), 999999.0, 100.0),  # future bar must be ignored
    ]

    evidence = EvidenceEngine().analyze(
        now, 90010.0, contract, trades, bars, [], []
    )

    assert evidence.trade_delta_60s == 0.2
    assert evidence.cvd_contract == 0.2
    assert evidence.buying_pressure_pct == 75.0



def test_feed_status_marks_future_timestamps_invalid():
    hub = MarketDataHub()
    future = time.time() + 5.0
    hub.last_spot_ts = future
    hub.active_spot_source = "BINANCE_SPOT"
    hub.last_book_ts = future
    hub.last_brti_ts = future
    hub.brti_status = "LIVE"
    hub.official_brti_price = 90000.0

    statuses = {item.name: item.status for item in hub.get_feed_statuses()}

    assert statuses["Primary Spot Feed"] == "FUTURE_TIMESTAMP"
    assert statuses["Order Book Depth"] == "FUTURE_TIMESTAMP"
    assert statuses["CF Benchmarks BRTI"] == "FUTURE_TIMESTAMP"


def test_brti_without_source_timestamp_never_displays_as_live():
    hub = MarketDataHub()
    hub.brti_status = "LIVE"
    hub.official_brti_price = 90000.0
    hub.last_brti_ts = 0.0

    statuses = {item.name: item.status for item in hub.get_feed_statuses()}

    assert statuses["CF Benchmarks BRTI"] == "UNAVAILABLE"


def test_ingest_trade_rejects_invalid_and_future_market_data():
    hub = MarketDataHub()
    now = time.time()
    hub.ingest_trade(now, 90000.0, 0.25, False, "TEST")
    baseline = (hub.live_price, hub.last_spot_ts, len(hub.trades), hub._current_sec_vol)

    hub.ingest_trade(now + 5.0, 999999.0, 10.0, False, "TEST")
    hub.ingest_trade(now + 0.1, float("nan"), 1.0, False, "TEST")
    hub.ingest_trade(now + 0.1, 90001.0, float("inf"), False, "TEST")
    hub.ingest_trade(now + 0.1, 90001.0, -1.0, False, "TEST")
    hub.ingest_trade(now + 0.1, 90001.0, 1.0, "not-bool", "TEST")
    hub.ingest_trade(now - 1.0, 80000.0, 1.0, False, "TEST")

    assert (hub.live_price, hub.last_spot_ts, len(hub.trades), hub._current_sec_vol) == baseline


def test_ingest_book_rejects_crossed_invalid_and_future_books():
    hub = MarketDataHub()
    now = time.time()
    hub.ingest_book(now, [(89999.0, 2.0)], [(90001.0, 3.0)])
    baseline = (list(hub.bids), list(hub.asks), hub.last_book_ts)

    hub.ingest_book(now + 5.0, [(90010.0, 1.0)], [(90011.0, 1.0)])
    hub.ingest_book(now + 0.1, [(90002.0, 1.0)], [(90001.0, 1.0)])
    hub.ingest_book(now + 0.1, [(float("nan"), 1.0)], [(90001.0, 1.0)])
    hub.ingest_book(now - 1.0, [(90002.0, 1.0)], [(90003.0, 1.0)])

    assert (hub.bids, hub.asks, hub.last_book_ts) == baseline


@pytest.mark.asyncio
async def test_synthetic_contracts_are_not_settled_with_later_fallback_price(tmp_path):
    from app.orchestrator import PredictorOrchestrator
    ledger = PredictionLedger()
    ledger.record_prediction(_prediction_record("SYNTH-BTC15M-OLD"))
    orchestrator = PredictorOrchestrator(MarketDataHub(), ledger)

    await orchestrator.reconcile_unsettled_contracts("SYNTH-BTC15M-NEW", fallback_price=99999.0)

    pending = ledger.get_recent_predictions(limit=10)
    assert pending[0].settled is False
    assert pending[0].settlement_source is None
    assert ledger.get_scoreboard().pending_predictions == 1



def test_one_second_bars_use_previous_second_last_trade_price():
    hub = MarketDataHub()
    sec = int(time.time()) - 3
    hub.ingest_trade(sec + 0.1, 90000.0, 0.2, False, "TEST")
    hub.ingest_trade(sec + 0.4, 90005.0, 0.3, False, "TEST")
    hub.ingest_trade(sec + 1.1, 90010.0, 0.1, False, "TEST")

    assert hub.bars_1s[-1][0] == sec
    assert hub.bars_1s[-1][1] == 90005.0
    assert hub.bars_1s[-1][2] == pytest.approx(0.5)



def test_volume_ratio_is_neutral_when_history_is_shorter_than_one_minute():
    now = time.time()
    contract = _contract(open_timestamp=now - 20.0, seconds_remaining=800.0)
    trades = [
        (now - 5.0, 90010.0, 0.3, False),
        (now - 3.0, 90009.0, 0.1, True),
    ]
    evidence = EvidenceEngine().analyze(now, 90010.0, contract, trades, [], [], [])

    assert evidence.volume_ratio == 1.0



def test_primary_binance_feed_is_not_mirrored_into_independent_shadow_venue():
    hub = MarketDataHub()
    now = time.time()
    hub.ingest_trade(now, 90000.0, 0.2, False, "BINANCE_SPOT")
    hub.ingest_book(now, [(89999.0, 2.0)], [(90001.0, 2.0)])

    snapshot = hub.get_multi_exchange_snapshot()
    shadow_binance = next(v for v in snapshot["venues"] if v["venue"] == "BINANCE")

    assert shadow_binance["status"] == "UNAVAILABLE"
    assert shadow_binance["mid"] is None



def test_coinbase_fallback_ticker_never_invents_liquidity_sizes():
    hub = MarketDataHub()

    assert hub._coinbase_ticker_book({"best_bid": "90000", "best_ask": "90001"}) is None
    assert hub._coinbase_ticker_book({
        "best_bid": "90000", "best_ask": "90001",
        "best_bid_size": "2", "best_ask_size": "3",
    }) == ([(90000.0, 2.0)], [(90001.0, 3.0)])
    assert hub._coinbase_ticker_book({
        "best_bid": "90002", "best_ask": "90001",
        "best_bid_size": "2", "best_ask_size": "3",
    }) is None


def test_kalshi_feed_future_timestamp_is_not_live():
    hub = MarketDataHub()
    hub.last_kalshi_ts = time.time() + 5.0
    hub.kalshi_contract = _contract(open_timestamp=time.time() - 10.0, close_timestamp=time.time() + 500.0)

    statuses = {item.name: item.status for item in hub.get_feed_statuses()}

    assert statuses["Kalshi KXBTC15M"] == "FUTURE_TIMESTAMP"



def test_brti_parser_rejects_nonfinite_and_nonpositive_values():
    hub = MarketDataHub()

    assert hub._parse_brti_value("90000.25") == 90000.25
    assert hub._parse_brti_value(float("nan")) is None
    assert hub._parse_brti_value(float("inf")) is None
    assert hub._parse_brti_value("-1") is None
    assert hub._parse_brti_value("invalid") is None


def test_brti_payload_parses_documented_array_and_uses_source_timestamp():
    hub = MarketDataHub()
    now = 1_800_000_000.0
    parsed = hub._parse_brti_payload({
        "serverTime": "2027-01-15T08:00:00Z",
        "payload": [
            {"value": "89999.50", "time": int((now - 2.0) * 1000)},
            {"value": "90001.25", "time": int((now - 0.5) * 1000)},
        ],
    }, now=now)

    assert parsed == (90001.25, now - 0.5)


def test_brti_payload_accepts_direct_pass_through_envelope():
    now = 1_800_000_000.0
    parsed = MarketDataHub._parse_brti_payload({
        "data": {"payload": [{"value": "90000.5", "time": int(now * 1000)}]}
    }, now=now)

    assert parsed == (90000.5, now)


def test_brti_latest_values_payload_reads_latest_brtI_with_source_timestamp():
    now = 1_800_000_000.0
    parsed = MarketDataHub._parse_brti_latest_values_payload({
        "data": {
            "serverTime": "2027-01-15T08:00:00Z",
            "payload": {
                "latest_values": {
                    "BRTI": {
                        "value": "90021.75",
                        "time": int((now - 0.4) * 1000),
                    }
                }
            },
        }
    }, now=now)

    assert parsed is not None
    assert parsed[0] == 90021.75
    assert parsed[1] == pytest.approx(now - 0.4)


@pytest.mark.parametrize("item", [
    {"value": "90000", "time": 1_799_999_000_000},
    {"value": "90000", "time": 1_800_000_010_000},
    {"value": "90000", "time": 1_800_000_000_000, "repeatOfPreviousValue": True},
    {"value": "nan", "time": 1_800_000_000_000},
    {"value": "90000", "time": None},
])
def test_brti_latest_values_payload_rejects_stale_future_repeated_or_invalid_values(item):
    payload = {"data": {"payload": {"latest_values": {"BRTI": item}}}}
    assert MarketDataHub._parse_brti_latest_values_payload(
        payload, now=1_800_000_000.0
    ) is None


def test_official_brti_rest_fallback_uses_latest_values_endpoint_and_signed_path(monkeypatch):
    hub = MarketDataHub()
    signature_calls = []
    monkeypatch.setattr(
        hub,
        "sign_kalshi",
        lambda ts_ms, method, path: (
            signature_calls.append((method, path)) or "test-signature"
        ),
    )

    class FakeResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def json(self):
            source_ts = int(time.time() * 1000)
            return {
                "data": {
                    "serverTime": datetime.now(timezone.utc).isoformat(),
                    "payload": {
                        "latest_values": {
                            "BRTI": {"value": "90012.5", "time": source_ts}
                        }
                    },
                }
            }

    class FakeSession:
        def __init__(self):
            self.calls = []

        def get(self, url, **kwargs):
            self.calls.append((url, kwargs))
            return FakeResponse()

    session = FakeSession()
    parsed = asyncio.run(hub._poll_official_brti_rest(session))

    assert parsed[0] == 90012.5
    assert parsed[1] <= time.time()
    assert parsed[2] == "external-api.kalshi.com"
    assert signature_calls == [
        ("GET", "/trade-api/v2/cfbenchmarks/latest_values")
    ]
    assert session.calls[0][0].endswith("/cfbenchmarks/latest_values")
    assert session.calls[0][1]["params"] == {"id": "BRTI"}
    assert session.calls[0][1]["headers"]["KALSHI-ACCESS-SIGNATURE"] == "test-signature"


def test_official_brti_rest_fallback_rejects_stale_latest_value(monkeypatch):
    hub = MarketDataHub()
    monkeypatch.setattr(hub, "sign_kalshi", lambda *args: "test-signature")

    class FakeResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def json(self):
            return {
                "data": {
                    "payload": {
                        "latest_values": {
                            "BRTI": {
                                "value": "90012.5",
                                "time": int((time.time() - 8.0) * 1000),
                            }
                        }
                    }
                }
            }

    class FakeSession:
        def get(self, url, **kwargs):
            return FakeResponse()

    parsed = asyncio.run(hub._poll_official_brti_rest(FakeSession()))

    assert parsed[0] is None
    assert parsed[1] is None
    assert parsed[2] is None
    assert any("not fresh" in item for item in parsed[3])


def test_brti_rest_worker_refreshes_official_value_when_websocket_is_stale(monkeypatch):
    import app.feeds as feeds_module

    hub = MarketDataHub()
    hub._running = True
    monkeypatch.setattr(feeds_module.aiohttp, "ClientSession", lambda: _AsyncContextManager())
    calls = []

    async def fake_poll(_session):
        source_ts = time.time()
        calls.append(source_ts)
        return 90033.5, source_ts, "external-api.kalshi.com", []

    async def stop_after_one_poll(_delay):
        hub._running = False

    monkeypatch.setattr(hub, "_poll_official_brti_rest", fake_poll)
    monkeypatch.setattr(feeds_module.asyncio, "sleep", stop_after_one_poll)

    class _AsyncContextManager:
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            return None

    asyncio.run(hub._brti_rest_fallback_loop())

    assert len(calls) == 1
    assert hub.official_brti_price == 90033.5
    assert hub.last_brti_ts == pytest.approx(calls[0])
    assert hub.brti_status == "LIVE"
    assert "LIVE via external-api.kalshi.com" in hub.brti_rest_detail


def test_brti_rest_worker_stays_on_standby_while_websocket_ticks_are_fresh(monkeypatch):
    import app.feeds as feeds_module

    hub = MarketDataHub()
    hub._running = True
    hub.brti_status = "LIVE"
    hub.official_brti_price = 90000.0
    hub.last_brti_ts = time.time()
    monkeypatch.setattr(feeds_module.aiohttp, "ClientSession", lambda: _AsyncContextManager())
    calls = []

    async def fake_poll(_session):
        calls.append(True)
        return None, None, None, []

    async def stop_after_one_poll_interval(_delay):
        hub._running = False

    monkeypatch.setattr(hub, "_poll_official_brti_rest", fake_poll)
    monkeypatch.setattr(feeds_module.asyncio, "sleep", stop_after_one_poll_interval)

    class _AsyncContextManager:
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            return None

    asyncio.run(hub._brti_rest_fallback_loop())

    assert calls == []
    assert hub.brti_rest_detail.startswith("standby;")


@pytest.mark.parametrize("item", [
    {"value": "90000", "time": 1_799_999_000_000},
    {"value": "90000", "time": 1_800_000_010_000},
    {"value": "90000", "time": 1_800_000_000_000, "repeatOfPreviousValue": True},
    {"value": "nan", "time": 1_800_000_000_000},
    {"value": "90000", "time": None},
])
def test_brti_payload_rejects_stale_future_repeated_or_invalid_values(item):
    assert MarketDataHub._parse_brti_payload({"payload": [item]}, now=1_800_000_000.0) is None



def test_orchestrator_filters_future_bars_before_regime_engine(monkeypatch, tmp_path):
    from app.orchestrator import PredictorOrchestrator

    hub = MarketDataHub()
    now = time.time()
    hub.ingest_trade(now, 90000.0, 0.2, False, "TEST")
    hub.kalshi_contract = _contract(
        open_timestamp=now - 10.0,
        close_timestamp=now + 800.0,
        seconds_remaining=800.0,
    )
    hub.last_kalshi_ts = now
    hub.bars_1s.extend([
        (int(now - 5), 89999.0, 0.1),
        (int(now + 100), 999999.0, 100.0),
    ])
    orchestrator = PredictorOrchestrator(hub, PredictionLedger())
    captured = {}
    original = orchestrator.regime_engine.analyze

    def spy(evidence, weakness, bars):
        captured["bars"] = list(bars)
        return original(evidence, weakness, bars)

    monkeypatch.setattr(orchestrator.regime_engine, "analyze", spy)
    orchestrator.evaluate_once(now=now, record_to_db=False)

    assert captured["bars"]
    assert all(bar[0] <= now for bar in captured["bars"])



def test_future_kalshi_timestamp_cannot_authorize_official_contract():
    from app.orchestrator import PredictorOrchestrator

    hub = MarketDataHub()
    now = time.time()
    hub.kalshi_contract = _contract(open_timestamp=now - 100.0, close_timestamp=now + 800.0)
    hub.last_kalshi_ts = now + 5.0
    orchestrator = PredictorOrchestrator(hub, PredictionLedger())

    resolved = orchestrator._resolve_active_contract(now, 90000.0)

    assert resolved.is_official_kalshi is False
    assert resolved.ticker.startswith("SYNTH-BTC15M-")



@pytest.mark.asyncio
async def test_primary_spot_stream_clean_close_is_backed_off(monkeypatch):
    hub = MarketDataHub()
    hub._running = True
    calls = {"worker": 0, "sleep": 0}

    async def clean_close():
        calls["worker"] += 1

    async def stop_after_backoff(_seconds):
        calls["sleep"] += 1
        hub._running = False

    monkeypatch.setattr(hub, "_run_binance_ws", clean_close)
    monkeypatch.setattr(hub, "_run_coinbase_ws", clean_close)
    monkeypatch.setattr("app.feeds.asyncio.sleep", stop_after_backoff)

    await hub._spot_stream_loop()

    assert calls == {"worker": 1, "sleep": 1}



def test_unsettled_settlement_queue_contains_only_official_contracts_and_is_ordered(tmp_path):
    ledger = PredictionLedger()
    old_ticker = _kalshi_test_ticker()
    new_ticker = _kalshi_test_ticker()
    ledger.record_prediction(_prediction_record("SYNTH-BTC15M-A", ts=0.5))
    ledger.record_prediction(_prediction_record(new_ticker, ts=2.0))
    ledger.record_prediction(_prediction_record(old_ticker, ts=1.0))
    # A KXBTC15M prefix alone is not enough: malformed/test suffixes are excluded.
    ledger.record_prediction(_prediction_record("KXBTC15M-ROTATE-1", ts=0.25))

    assert ledger.get_unsettled_contract_tickers() == [old_ticker, new_ticker]


@pytest.mark.asyncio
async def test_settlement_database_calls_run_off_event_loop(tmp_path, monkeypatch):
    import threading
    from app.orchestrator import PredictorOrchestrator

    ledger = PredictionLedger()
    ticker = "KXBTC15M-26NOV301902-00"
    ledger.record_prediction(_prediction_record(ticker, final=Signal.UP))
    hub = MarketDataHub()
    orchestrator = PredictorOrchestrator(hub, ledger)
    event_loop_thread = threading.get_ident()
    observed_threads = {}

    original_get_unsettled = ledger.get_unsettled_contract_tickers
    original_settle = ledger.settle_contract

    def tracked_get_unsettled():
        observed_threads["get_unsettled"] = threading.get_ident()
        return original_get_unsettled()

    def tracked_settle(*args, **kwargs):
        observed_threads["settle"] = threading.get_ident()
        return original_settle(*args, **kwargs)

    async def verified(_ticker):
        return ("UP", None)

    monkeypatch.setattr(ledger, "get_unsettled_contract_tickers", tracked_get_unsettled)
    monkeypatch.setattr(ledger, "settle_contract", tracked_settle)
    monkeypatch.setattr(hub, "fetch_verified_kalshi_settlement", verified)

    await orchestrator.reconcile_unsettled_contracts("KXBTC15M-CURRENT")

    assert observed_threads["get_unsettled"] != event_loop_thread
    assert observed_threads["settle"] != event_loop_thread
    settled = next(
        row for row in ledger.get_recent_predictions(limit=10)
        if row.contract_ticker == ticker
    )
    assert settled.settled is True
    assert settled.actual_outcome == "UP"


@pytest.mark.asyncio
async def test_settlement_reconciliation_is_bounded_to_ten_and_five_concurrent(tmp_path, monkeypatch):
    from app.orchestrator import PredictorOrchestrator

    ledger = PredictionLedger()
    for i in range(7):
        ledger.record_prediction(_prediction_record(f"KXBTC15M-26NOV30{1900 + i:04d}-00", ts=1794873600.0 + i))

    hub = MarketDataHub()
    orchestrator = PredictorOrchestrator(hub, ledger)
    calls = []
    active = 0
    max_active = 0

    async def fake_verify(ticker):
        nonlocal active, max_active
        calls.append(ticker)
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0)
        active -= 1
        return None

    monkeypatch.setattr(hub, "fetch_verified_kalshi_settlement", fake_verify)
    await orchestrator.reconcile_unsettled_contracts("KXBTC15M-CURRENT", fallback_price=90000.0)

    assert len(calls) == 7
    assert max_active <= 5


@pytest.mark.asyncio
async def test_settlement_reconciliation_rotates_past_unsettled_oldest_batch(tmp_path, monkeypatch):
    from app.orchestrator import PredictorOrchestrator

    ledger = PredictionLedger()
    tickers = [f"KXBTC15M-26NOV30{1900 + i:04d}-00" for i in range(12)]
    for i, ticker in enumerate(tickers):
        ledger.record_prediction(_prediction_record(ticker, ts=1794873600.0 + i))

    hub = MarketDataHub()
    orchestrator = PredictorOrchestrator(hub, ledger)
    calls = []

    async def fake_verify(ticker):
        calls.append(ticker)
        # First ten are checked; the last two have official outcomes.
        return ("UP", None) if ticker in tickers[10:] else None

    monkeypatch.setattr(hub, "fetch_verified_kalshi_settlement", fake_verify)

    await orchestrator.reconcile_unsettled_contracts("KXBTC15M-CURRENT")
    assert calls == tickers[:10]
    assert set(tickers).issubset(set(ledger.get_unsettled_contract_tickers()))

    calls.clear()
    await orchestrator.reconcile_unsettled_contracts("KXBTC15M-CURRENT")

    assert calls == tickers[10:] + tickers[:8]
    assert set(ledger.get_unsettled_contract_tickers()) == set(tickers[:10])


@pytest.mark.asyncio
async def test_finalized_kalshi_market_reconciles_end_to_end_to_verified_settlement(tmp_path, monkeypatch):
    import app.feeds as feeds_module
    from app.orchestrator import PredictorOrchestrator

    ticker = "KXBTC15M-26NOV301900-00"
    ledger = PredictionLedger()
    ledger.record_prediction(_prediction_record(ticker, final=Signal.UP))
    hub = MarketDataHub()
    orchestrator = PredictorOrchestrator(hub, ledger)

    market = {
        "ticker": ticker,
        "status": "finalized",
        "result": "no",
        "expiration_value": None,
    }

    class FakeResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def json(self):
            return {"market": market}

    class FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        def get(self, _url, timeout):
            assert timeout == 6
            return FakeResponse()

    monkeypatch.setattr(feeds_module.aiohttp, "ClientSession", lambda: FakeSession())

    await orchestrator.reconcile_unsettled_contracts("KXBTC15M-CURRENT")

    prediction = next(
        row for row in ledger.get_recent_predictions(limit=10)
        if row.contract_ticker == ticker
    )
    assert prediction.settled is True
    assert prediction.actual_outcome == "DOWN"
    assert prediction.final_won is False
    assert ticker not in ledger.get_unsettled_contract_tickers()

    with ledger._connection() as conn:
        settlement = conn.execute(
            "SELECT actual_outcome, settlement_source FROM verified_contract_settlements WHERE contract_ticker = ?",
            (ticker,),
        ).fetchone()
    assert settlement is not None
    assert settlement["actual_outcome"] == "DOWN"
    assert settlement["settlement_source"] == "KALSHI_VERIFIED"


@pytest.mark.asyncio
async def test_settlement_reconciliation_checks_ten_with_at_most_five_concurrent(tmp_path, monkeypatch):
    from app.orchestrator import PredictorOrchestrator

    ledger = PredictionLedger()
    for i in range(12):
        ledger.record_prediction(_prediction_record(f"KXBTC15M-26NOV30{1900 + i:04d}-00", ts=1794873600.0 + i))

    hub = MarketDataHub()
    orchestrator = PredictorOrchestrator(hub, ledger)
    calls = []
    active = 0
    max_active = 0

    async def fake_verify(ticker):
        nonlocal active, max_active
        calls.append(ticker)
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0)
        active -= 1
        return None

    monkeypatch.setattr(hub, "fetch_verified_kalshi_settlement", fake_verify)
    await orchestrator.reconcile_unsettled_contracts("KXBTC15M-CURRENT", fallback_price=90000.0)

    assert len(calls) == 10
    assert max_active <= 5
    assert orchestrator._last_settlement_batch["pending_count"] == 12
    assert orchestrator._last_settlement_batch["attempted_count"] == 10
    assert orchestrator._last_settlement_batch["verified_count"] == 0
    assert orchestrator._last_settlement_batch["unresolved_count"] == 10


@pytest.mark.asyncio
async def test_settlement_reconciliation_rotates_through_large_unsettled_backlog(tmp_path, monkeypatch):
    from app.orchestrator import PredictorOrchestrator

    ledger = PredictionLedger()
    tickers = [f"KXBTC15M-26NOV30{1900 + i:04d}-00" for i in range(25)]
    for i, ticker in enumerate(tickers):
        ledger.record_prediction(_prediction_record(ticker, ts=1794873600.0 + i))

    hub = MarketDataHub()
    orchestrator = PredictorOrchestrator(hub, ledger)
    calls = []

    async def fake_verify(ticker):
        calls.append(ticker)
        return None

    monkeypatch.setattr(hub, "fetch_verified_kalshi_settlement", fake_verify)

    await orchestrator.reconcile_unsettled_contracts("KXBTC15M-CURRENT")
    assert calls == tickers[:10]

    calls.clear()
    await orchestrator.reconcile_unsettled_contracts("KXBTC15M-CURRENT")
    assert calls == tickers[10:20]
    assert set(tickers).issubset(set(ledger.get_unsettled_contract_tickers()))


@pytest.mark.asyncio
async def test_settlement_scheduler_runs_even_without_prediction_snapshots(tmp_path, monkeypatch):
    from app.orchestrator import PredictorOrchestrator

    orchestrator = PredictorOrchestrator(
        MarketDataHub(), PredictionLedger()
    )
    scheduled = []

    async def fake_worker(current_ticker, fallback_price):
        scheduled.append((current_ticker, fallback_price))

    monkeypatch.setattr(orchestrator, "_settlement_worker", fake_worker)

    for _ in range(9):
        orchestrator._schedule_settlement_reconciliation("")
    assert orchestrator._settlement_task is None

    # The tenth loop schedules reconciliation even though there was no
    # market snapshot and therefore no prediction/execution cycle.
    orchestrator._schedule_settlement_reconciliation("")
    await orchestrator._settlement_task

    assert scheduled == [("", 0.0)]


def test_exchange_timestamp_parser_handles_milliseconds_and_iso():
    hub = MarketDataHub()
    epoch = 1_800_000_000.0

    assert hub._parse_exchange_timestamp(epoch * 1000) == epoch
    assert hub._parse_exchange_timestamp("2027-01-15T08:00:00Z") == datetime(
        2027, 1, 15, 8, 0, 0, tzinfo=timezone.utc
    ).timestamp()
    assert hub._parse_exchange_timestamp("bad-time", fallback=123.0) == 123.0



@pytest.mark.asyncio
async def test_spot_stream_retries_binance_after_coinbase_fallback(monkeypatch):
    hub = MarketDataHub()
    hub._running = True
    clock = 0.0
    attempts = []

    async def fake_binance():
        attempts.append("binance")
        if attempts.count("binance") == 1:
            raise RuntimeError("temporary primary feed outage")
        hub._running = False

    async def fake_coinbase():
        attempts.append("coinbase")

    async def fake_sleep(seconds):
        nonlocal clock
        clock += seconds

    monkeypatch.setattr(time, "monotonic", lambda: clock)
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(hub, "_run_binance_ws", fake_binance)
    monkeypatch.setattr(hub, "_run_coinbase_ws", fake_coinbase)

    await hub._spot_stream_loop()

    assert attempts[0] == "binance"
    assert "coinbase" in attempts
    assert attempts[-1] == "binance"
    assert attempts.count("binance") == 2


def test_fallback_source_can_recover_when_exchange_clock_is_behind():
    hub = MarketDataHub()
    now = time.time()
    hub.ingest_trade(now, 90000.0, 0.2, False, "BINANCE_SPOT")
    hub.ingest_trade(now - 0.2, 90001.0, 0.1, False, "COINBASE_FALLBACK")

    assert hub.active_spot_source == "COINBASE_FALLBACK"
    assert hub.live_price == 90001.0
    assert hub.last_spot_ts == pytest.approx(now - 0.2)
    assert hub.get_feed_statuses()[0].age_seconds >= 0.0


def test_order_book_source_switch_allows_timestamp_offset():
    hub = MarketDataHub()
    now = time.time()
    hub.ingest_book(now, [(89999.0, 2.0)], [(90001.0, 2.0)], source="BINANCE_SPOT")
    hub.ingest_book(now - 0.2, [(90000.0, 2.0)], [(90002.0, 2.0)], source="COINBASE_FALLBACK")

    assert hub.bids[0][0] == 90000.0
    assert hub.last_book_source == "COINBASE_FALLBACK"
    assert hub.last_book_ts == pytest.approx(now - 0.2)



def test_execution_rechecks_actual_contract_expiration_not_snapshot_countdown(tmp_path):
    ledger = PredictionLedger()
    now = time.time()
    stale_countdown = _contract(
        open_timestamp=now - 100.0,
        close_timestamp=now + 20.0,
        seconds_remaining=800.0,
    )
    hub = _fresh_execution_hub(stale_countdown)
    manager = ExecutionManager(hub, ledger)

    import asyncio
    result = asyncio.run(manager.evaluate_and_execute(now, stale_countdown, _decision()))

    assert result is None
    assert ledger.get_recent_trades() == []


def test_execution_rejects_nonfinite_model_probability(tmp_path):
    ledger = PredictionLedger()
    contract = _contract()
    manager = ExecutionManager(_fresh_execution_hub(contract), ledger)
    bad_probability = _decision(up=float("nan"), down=0.05)

    import asyncio
    result = asyncio.run(manager.evaluate_and_execute(time.time(), _contract(), bad_probability))

    assert result is None
    assert ledger.get_recent_trades() == []



def test_execution_does_not_reenter_contract_after_paper_trade_settlement(tmp_path):
    ledger = PredictionLedger()
    contract = _contract()
    manager = ExecutionManager(_fresh_execution_hub(contract), ledger)

    import asyncio
    first = asyncio.run(manager.evaluate_and_execute(time.time(), contract, _decision()))
    assert first is not None
    ledger.settle_contract(contract.ticker, settlement_price=90020.0, official_result="UP")

    second = asyncio.run(manager.evaluate_and_execute(time.time(), contract, _decision()))

    assert second is None
    assert len(ledger.get_recent_trades()) == 1
    assert ledger.get_recent_trades()[0].status == "SETTLED"



@pytest.mark.parametrize("stale_feed", ["spot", "kalshi", "brti"])
def test_execution_refuses_stale_feed_independent_of_prediction(tmp_path, stale_feed):
    ledger = PredictionLedger()
    contract = _contract()
    hub = _fresh_execution_hub(contract)
    if stale_feed == "spot":
        hub.last_spot_ts = time.time() - 30.0
    elif stale_feed == "kalshi":
        hub.last_kalshi_ts = time.time() - 20.0
    else:
        hub.last_brti_ts = time.time() - settings.stale_feed_threshold_sec - 1.0
    manager = ExecutionManager(hub, ledger)

    import asyncio
    result = asyncio.run(manager.evaluate_and_execute(time.time(), contract, _decision()))

    assert result is None
    assert ledger.get_recent_trades() == []



@pytest.mark.asyncio
async def test_prediction_loop_does_not_wait_for_settlement_worker(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from app.orchestrator import PredictorOrchestrator

    ledger = PredictionLedger()
    orchestrator = PredictorOrchestrator(MarketDataHub(), ledger)
    original_sleep = asyncio.sleep
    cycles = {"count": 0}
    settlement = {"started": False, "completed": False}

    fake_snapshot = SimpleNamespace(
        contract=SimpleNamespace(ticker="KXBTC15M-CURRENT"),
        evidence=SimpleNamespace(live_price=90000.0),
        final=SimpleNamespace(signal=Signal.WAIT),
        scoreboard=None,
        recent_predictions=[],
        recent_trades=[],
    )

    def fake_evaluate_once(now=None, record_to_db=True):
        cycles["count"] += 1
        return fake_snapshot

    async def fake_execute(*args, **kwargs):
        return None

    async def slow_reconcile(*args, **kwargs):
        settlement["started"] = True
        await original_sleep(0.2)
        settlement["completed"] = True

    async def run_loop_sleep(_seconds):
        await original_sleep(0)
        if cycles["count"] >= 10:
            orchestrator.stop()

    orchestrator.evaluate_once = fake_evaluate_once
    orchestrator.reconcile_unsettled_contracts = slow_reconcile
    monkeypatch.setattr(orchestrator.executor, "evaluate_and_execute", fake_execute)
    monkeypatch.setattr("app.orchestrator.asyncio.sleep", run_loop_sleep)

    await orchestrator.run()

    assert cycles["count"] >= 10
    assert settlement["started"] is True
    assert settlement["completed"] is False
    await orchestrator.shutdown_background_tasks()



def test_stale_spot_feed_degrades_prediction_and_recovers_on_fresh_trade(tmp_path):
    from app.orchestrator import PredictorOrchestrator

    now = time.time()
    hub = MarketDataHub()
    hub.ingest_trade(now - settings.stale_feed_threshold_sec - 2.0, 90010.0, 0.2, False, "BINANCE_SPOT")
    hub.ingest_book(now, [(90009.0, 2.0)], [(90011.0, 2.0)])
    hub.kalshi_contract = _contract(
        open_timestamp=now - 10.0, close_timestamp=now + 800.0,
        seconds_remaining=800.0,
    )
    hub.last_kalshi_ts = now
    hub.brti_status = "LIVE"
    hub.official_brti_price = 90010.0
    hub.last_brti_ts = now
    orchestrator = PredictorOrchestrator(
        hub, PredictionLedger()
    )

    degraded = orchestrator.evaluate_once(now=now, record_to_db=False)
    assert degraded is not None
    assert degraded.weakness.feed_degraded is True
    assert any("spot feed" in flag.lower() for flag in degraded.weakness.flags)
    assert degraded.final.signal == Signal.WAIT

    recovered_at = time.time()
    hub.ingest_trade(recovered_at, 90012.0, 0.2, False, "BINANCE_SPOT")
    hub.last_brti_ts = recovered_at
    hub.brti_status = "LIVE"
    hub.official_brti_price = 90012.0
    recovered = orchestrator.evaluate_once(now=recovered_at, record_to_db=False)

    assert recovered is not None
    assert recovered.weakness.feed_degraded is False
    assert not any("spot feed" in flag.lower() for flag in recovered.weakness.flags)


def test_stale_order_book_is_excluded_and_degrades_prediction(tmp_path):
    from app.orchestrator import PredictorOrchestrator

    hub = MarketDataHub()
    now = time.time()
    hub.ingest_trade(now, 90010.0, 0.2, False, "BINANCE_SPOT")
    hub.bids = [(90009.0, 100.0)]
    hub.asks = [(90011.0, 1.0)]
    hub.last_book_source = "BINANCE_SPOT"
    hub.last_book_ts = now - 30.0
    orchestrator = PredictorOrchestrator(hub, PredictionLedger())

    snapshot = orchestrator.evaluate_once(now=now, record_to_db=False)

    assert snapshot.weakness.feed_degraded is True
    assert any("order-book feed" in flag for flag in snapshot.weakness.flags)
    assert snapshot.evidence.orderbook_imbalance == 0.0
    assert snapshot.final.signal == Signal.WAIT



def test_coinbase_primary_trade_side_flag_is_not_coerced():
    hub = MarketDataHub()

    assert hub._coinbase_is_buyer_maker("buy") is True
    assert hub._coinbase_is_buyer_maker("sell") is False
    assert hub._coinbase_is_buyer_maker(None) is None
    assert hub._coinbase_is_buyer_maker("unknown") is None

def test_official_prediction_lock_is_idempotent_per_contract(tmp_path):
    ledger = PredictionLedger()
    first = ledger.record_prediction(_prediction_record("KXBTC15M-LOCK-ONCE", final=Signal.UP))
    duplicate = ledger.record_prediction(_prediction_record("KXBTC15M-LOCK-ONCE", final=Signal.DOWN, ts=1794873660.0))

    assert first > 0
    assert duplicate == first
    rows = ledger.get_recent_predictions(limit=10)
    assert len(rows) == 1
    assert rows[0].final_signal == Signal.UP
    assert ledger.has_official_prediction_lock("KXBTC15M-LOCK-ONCE")


def test_official_settlement_is_idempotent_and_does_not_regrade_lock(tmp_path):
    ledger = PredictionLedger()
    ledger.record_prediction(_prediction_record("KXBTC15M-SETTLE-ONCE", final=Signal.UP))

    first_update = ledger.settle_contract(
        "KXBTC15M-SETTLE-ONCE",
        settlement_price=90020.0,
        official_result="UP",
        settlement_source="KALSHI_VERIFIED",
    )
    duplicate_update = ledger.settle_contract(
        "KXBTC15M-SETTLE-ONCE",
        settlement_price=89980.0,
        official_result="DOWN",
        settlement_source="LATE_CONFLICTING_RETRY",
    )

    assert first_update == 1
    assert duplicate_update == 0
    row = ledger.get_recent_predictions(limit=1)[0]
    assert row.settled is True
    assert row.actual_outcome == "UP"
    assert row.final_won is True
    assert row.settlement_source == "KALSHI_VERIFIED"

def test_contract_rollover_clears_previous_directional_confirmation_candidate(tmp_path):
    from app.orchestrator import PredictorOrchestrator

    now = time.time()
    hub = MarketDataHub()
    hub.ingest_trade(now, 90010.0, 0.2, False, "BINANCE_SPOT")
    hub.ingest_book(now, [(90009.0, 2.0)], [(90011.0, 2.0)])
    new_contract = _contract(
        ticker="KXBTC15M-ROLLOVER-NEW",
        open_timestamp=now - 10.0,
        close_timestamp=now + 800.0,
    )
    hub.kalshi_contract = new_contract
    hub.last_kalshi_ts = now
    hub.brti_status = "LIVE"
    hub.official_brti_price = 90010.0
    hub.last_brti_ts = now

    orchestrator = PredictorOrchestrator(
        hub, PredictionLedger()
    )
    orchestrator.active_contract = _contract(
        ticker="KXBTC15M-ROLLOVER-OLD",
        open_timestamp=now - 910.0,
        close_timestamp=now - 10.0,
    )
    orchestrator._directional_lock_candidate_ticker = "KXBTC15M-ROLLOVER-OLD"
    orchestrator._directional_lock_candidate = Signal.UP
    orchestrator._directional_lock_candidate_count = 1
    orchestrator._engine_f_lock_candidate_ticker = "KXBTC15M-ROLLOVER-OLD"
    orchestrator._engine_f_lock_candidate = Signal.UP
    orchestrator._engine_f_lock_candidate_count = 2
    orchestrator.last_logged_ts = now - 5.0
    orchestrator.last_multi_exchange_logged_ts = now - 3.0

    snapshot = orchestrator.evaluate_once(now=now, record_to_db=False)

    assert snapshot is not None
    assert snapshot.contract.ticker == "KXBTC15M-ROLLOVER-NEW"
    assert orchestrator._directional_lock_candidate_ticker is None
    assert orchestrator._directional_lock_candidate == Signal.WAIT
    assert orchestrator._directional_lock_candidate_count == 0
    assert orchestrator._engine_f_lock_candidate_ticker is None
    assert orchestrator._engine_f_lock_candidate == Signal.WAIT
    assert orchestrator._engine_f_lock_candidate_count == 0
    assert orchestrator.last_logged_ts == 0.0
    assert orchestrator.last_multi_exchange_logged_ts == 0.0

def test_directional_lock_requires_two_consecutive_matching_votes(monkeypatch, tmp_path):
    from app.orchestrator import PredictorOrchestrator

    now = time.time()
    contract = _contract(open_timestamp=now - 10.0, close_timestamp=now + 800.0)
    hub = MarketDataHub()
    hub.ingest_trade(now, 90010.0, 0.2, False, "BINANCE_SPOT")
    hub.ingest_book(now, [(90009.0, 2.0)], [(90011.0, 2.0)])
    hub.kalshi_contract = contract
    hub.last_kalshi_ts = now
    hub.brti_status = "LIVE"
    hub.official_brti_price = 90010.0
    hub.last_brti_ts = now
    ledger = PredictionLedger()
    orchestrator = PredictorOrchestrator(hub, ledger)
    monkeypatch.setattr(orchestrator.final_engine, "decide", lambda *a, **k: _decision(Signal.UP))

    first = orchestrator.evaluate_once(now=now, record_to_db=True)
    assert first is not None
    assert ledger.get_recent_predictions() == []
    assert orchestrator._directional_lock_candidate_count == 1

    second = orchestrator.evaluate_once(now=now + 1.0, record_to_db=True)
    assert second is not None
    rows = ledger.get_recent_predictions()
    assert len(rows) == 1
    assert rows[0].contract_ticker == contract.ticker
    assert rows[0].final_signal == Signal.UP
    assert ledger.has_official_prediction_lock(contract.ticker)


@pytest.mark.parametrize(
    "votes",
    [
        [Signal.UP, Signal.WAIT, Signal.UP],
        [Signal.UP, Signal.DOWN, Signal.UP],
    ],
)
def test_wait_or_reversal_resets_directional_confirmation(monkeypatch, tmp_path, votes):
    from app.orchestrator import PredictorOrchestrator

    now = time.time()
    contract = _contract(open_timestamp=now - 10.0, close_timestamp=now + 800.0)
    hub = MarketDataHub()
    hub.ingest_trade(now, 90010.0, 0.2, False, "BINANCE_SPOT")
    hub.ingest_book(now, [(90009.0, 2.0)], [(90011.0, 2.0)])
    hub.kalshi_contract = contract
    hub.last_kalshi_ts = now
    hub.brti_status = "LIVE"
    hub.official_brti_price = 90010.0
    hub.last_brti_ts = now
    ledger = PredictionLedger()
    orchestrator = PredictorOrchestrator(hub, ledger)
    sequence = iter(votes)
    monkeypatch.setattr(
        orchestrator.final_engine, "decide",
        lambda *a, **k: _decision(next(sequence), 0.95 if votes[0] != Signal.DOWN else 0.05,
                                  0.05 if votes[0] != Signal.DOWN else 0.95),
    )

    for offset in range(len(votes)):
        orchestrator.evaluate_once(now=now + offset, record_to_db=True)

    assert ledger.get_recent_predictions() == []
    assert orchestrator._directional_lock_candidate == Signal.UP
    assert orchestrator._directional_lock_candidate_count == 1

def test_brti_cohort_is_preserved_and_performance_uses_settled_directional_locks(tmp_path):
    ledger = PredictionLedger()
    base = dict(
        timestamp_iso="2026-11-19 00:00:00 UTC",
        epoch_ts=1795046400.0,
        strike_price=90000.0,
        btc_price_at_pred=90010.0,
        seconds_remaining=500.0,
        main_signal=Signal.UP,
        early_signal=Signal.UP,
        final_signal=Signal.UP,
        confidence=75.0,
        up_prob=0.75,
        down_prob=0.25,
        regime=MarketRegime.STABLE,
    )
    records = [
        PredictionRecord(contract_ticker="KXBTC15M-26NOV190000-00", brti_cohort="AGREE_UP",
                         brti_side_at_lock="UP", spot_side_at_lock="UP", **base),
        PredictionRecord(contract_ticker="KXBTC15M-26NOV190015-15", brti_cohort="DISAGREE",
                         brti_side_at_lock="DOWN", spot_side_at_lock="UP", **base),
        PredictionRecord(contract_ticker="KXBTC15M-26NOV190030-30", brti_cohort="BRTI_UNAVAILABLE",
                         brti_side_at_lock=None, spot_side_at_lock="UP", **base),
    ]
    for record in records:
        ledger.record_prediction(record)
    ledger.settle_contract("KXBTC15M-26NOV190000-00", 90020.0, "UP", "KALSHI_VERIFIED")
    ledger.settle_contract("KXBTC15M-26NOV190015-15", 89980.0, "DOWN", "KALSHI_VERIFIED")
    # Leave the third contract pending: pending predictions must not affect accuracy.
    saved = {p.contract_ticker: p for p in ledger.get_recent_predictions()}
    assert saved["KXBTC15M-26NOV190000-00"].brti_cohort == "AGREE_UP"
    assert saved["KXBTC15M-26NOV190015-15"].brti_side_at_lock == "DOWN"
    assert saved["KXBTC15M-26NOV190030-30"].settled is False
    stats = {row["cohort"]: row for row in ledger.get_brti_cohort_performance()}
    assert stats["AGREE_UP"] == {
        "cohort": "AGREE_UP", "settled": 1, "wins": 1, "losses": 0, "accuracy_pct": 100.0
    }
    assert stats["DISAGREE"] == {
        "cohort": "DISAGREE", "settled": 1, "wins": 0, "losses": 1, "accuracy_pct": 0.0
    }
    assert "BRTI_UNAVAILABLE" not in stats
    report = ledger.get_brti_cohort_report()
    assert report["baseline"] == {
        "settled": 2, "wins": 1, "losses": 1, "accuracy_pct": 50.0
    }
    report_rows = {row["cohort"]: row for row in report["cohorts"]}
    assert report_rows["AGREE_UP"]["vs_baseline_pct_points"] == 50.0
    assert report_rows["DISAGREE"]["vs_baseline_pct_points"] == -50.0
    assert report_rows["AGREE_UP"]["sample_status"] == "LIMITED_SAMPLE"
    assert report_rows["DISAGREE"]["minimum_descriptive_sample"] == 30
    assert report["brti_vs_spot"]["sample_status"] == "LIMITED_SAMPLE"
    assert report["brti_vs_spot"]["minimum_descriptive_sample"] == 30
    assert report["brti_vs_spot"] == {
        "sample_size": 2,
        "sample_status": "LIMITED_SAMPLE",
        "minimum_descriptive_sample": 30,
        "brti": {"correct": 2, "incorrect": 0, "accuracy_pct": 100.0},
        "spot": {"correct": 1, "incorrect": 1, "accuracy_pct": 50.0},
        "brti_minus_spot_pct_points": 50.0,
        "note": "Paired settled locks only; descriptive comparison, not proof of predictive lift.",
    }
    assert "not statistical significance or proof of predictive lift" in report["interpretation"]

@pytest.mark.parametrize(
    "brti_mode,expected_cohort",
    [
        ("agree", "AGREE_UP"),
        ("disagree", "DISAGREE"),
        ("unavailable", "BRTI_UNAVAILABLE"),
    ],
)
def test_official_lock_freezes_brtI_alignment_at_prediction_time(
    monkeypatch, tmp_path, brti_mode, expected_cohort
):
    from app.orchestrator import PredictorOrchestrator

    now = time.time()
    contract = _contract(open_timestamp=now - 10.0, close_timestamp=now + 800.0)
    hub = MarketDataHub()
    hub.ingest_trade(now, 90010.0, 0.2, False, "BINANCE_SPOT")
    hub.ingest_book(now, [(90009.0, 2.0)], [(90011.0, 2.0)])
    hub.kalshi_contract = contract
    hub.last_kalshi_ts = now
    if brti_mode != "unavailable":
        hub.brti_status = "LIVE"
        hub.official_brti_price = 90020.0 if brti_mode == "agree" else 89980.0
        hub.last_brti_ts = now
    ledger = PredictionLedger()
    orchestrator = PredictorOrchestrator(hub, ledger)
    monkeypatch.setattr(
        orchestrator.final_engine, "decide",
        lambda *a, **k: _decision(Signal.UP),
    )

    orchestrator.evaluate_once(now=now, record_to_db=True)
    snapshot = orchestrator.evaluate_once(now=now + 1.0, record_to_db=True)

    rows = ledger.get_recent_predictions()
    if brti_mode in ("unavailable", "disagree"):
        # Missing or contradictory official benchmark data cannot authorize
        # an official directional lock, even if a downstream test double says UP.
        assert rows == []
        assert snapshot is not None
        if brti_mode == "disagree":
            assert snapshot.evidence.brti_conflict is True
            assert snapshot.final.signal == Signal.WAIT
        return
    assert len(rows) == 1
    assert rows[0].brti_cohort == expected_cohort
    assert rows[0].spot_side_at_lock == "UP"
    assert rows[0].brti_side_at_lock == (
        "UP" if brti_mode == "agree"
        else "DOWN" if brti_mode == "disagree"
        else None
    )


def test_brti_cohort_api_returns_settled_performance(monkeypatch):
    import app.main as main_module

    expected = [
        {"cohort": "AGREE_UP", "settled": 8, "wins": 6, "losses": 2, "accuracy_pct": 75.0}
    ]
    expected_report = {
        "baseline": {"settled": 20, "wins": 12, "losses": 8, "accuracy_pct": 60.0},
        "cohorts": expected,
        "brti_vs_spot": {
            "sample_size": 0,
            "brti": {"correct": 0, "incorrect": 0, "accuracy_pct": None},
            "spot": {"correct": 0, "incorrect": 0, "accuracy_pct": None},
            "brti_minus_spot_pct_points": None,
            "note": "Paired settled locks only; descriptive comparison, not proof of predictive lift.",
        },
        "interpretation": "Descriptive only; cohort differences are not proof of predictive lift.",
    }
    monkeypatch.setattr(
        main_module.ledger, "get_brti_cohort_report", lambda: expected_report
    )
    response = TestClient(main_module.app).get("/api/brti-cohorts")
    assert response.status_code == 200
    assert response.json() == expected_report


@pytest.mark.asyncio
async def test_official_settlement_without_expiration_value_never_uses_current_spot(tmp_path, monkeypatch):
    from app.orchestrator import PredictorOrchestrator

    ledger = PredictionLedger()
    ledger.record_prediction(_prediction_record("KXBTC15M-26NOV301916-00", final=Signal.UP))
    hub = MarketDataHub()
    async def verified_without_price(_ticker):
        return "UP", None

    monkeypatch.setattr(hub, "fetch_verified_kalshi_settlement", verified_without_price)
    orchestrator = PredictorOrchestrator(hub, ledger)

    await orchestrator.reconcile_unsettled_contracts(
        "KXBTC15M-CURRENT", fallback_price=99999.0
    )

    row = ledger.get_recent_predictions(limit=1)[0]
    assert row.settled is True
    assert row.actual_outcome == "UP"
    assert row.final_won is True
    assert row.settlement_price is None
    assert row.settlement_source == "KALSHI_VERIFIED"


def test_settlement_without_official_result_requires_a_valid_contract_price(tmp_path):
    ledger = PredictionLedger()
    ledger.record_prediction(_prediction_record("KXBTC15M-UNVERIFIED-SETTLEMENT"))

    assert ledger.settle_contract(
        "KXBTC15M-UNVERIFIED-SETTLEMENT",
        settlement_price=None,
        official_result=None,
        settlement_source="SPOT_CLOSE_PROXY",
    ) == 0

    row = ledger.get_recent_predictions(limit=1)[0]
    assert row.settled is False
    assert row.actual_outcome is None


@pytest.mark.parametrize("side,expected_pnl", [("YES", 0.79), ("NO", -0.21)])
def test_verified_outcome_settles_paper_trade_without_prediction_lock(
    tmp_path, side, expected_pnl
):
    ledger = PredictionLedger()
    ledger.record_trade(TradeRecord(
        mode="paper",
        contract_ticker="KXBTC15M-TRADE-WITHOUT-LOCK",
        timestamp_iso="2026-11-18 00:00:00 UTC",
        side=side,
        contracts=1,
        entry_price=0.20,
        quote_source="KALSHI_LIVE_BOOK",
        fee_paid=0.01,
        fair_prob_at_entry=0.70,
        net_edge=0.49,
        status="OPEN",
        notes="Trade may be opened before the two-vote official forecast lock.",
    ))

    # The official Kalshi result remains authoritative even when expiration_value
    # is missing and no scored prediction row exists for this contract.
    ledger.settle_contract(
        "KXBTC15M-TRADE-WITHOUT-LOCK",
        settlement_price=None,
        official_result="UP",
        settlement_source="KALSHI_VERIFIED",
    )

    trades = ledger.get_recent_trades(limit=1)
    assert len(trades) == 1
    assert trades[0].status == "SETTLED"
    assert trades[0].pnl_usd == pytest.approx(expected_pnl)

@pytest.mark.asyncio
async def test_settlement_reconciler_discovers_open_trade_without_prediction_lock(tmp_path, monkeypatch):
    from app.orchestrator import PredictorOrchestrator

    ticker = "KXBTC15M-26NOV301903-00"
    ledger = PredictionLedger()
    ledger.record_trade(TradeRecord(
        mode="paper",
        contract_ticker=ticker,
        timestamp_iso="2026-11-18 00:00:00 UTC",
        side="YES",
        contracts=1,
        entry_price=0.20,
        quote_source="KALSHI_LIVE_BOOK",
        fee_paid=0.01,
        fair_prob_at_entry=0.70,
        net_edge=0.49,
        status="OPEN",
        notes="No forecast lock exists yet.",
    ))
    hub = MarketDataHub()

    async def verified_outcome(_ticker):
        assert _ticker == ticker
        return "UP", None

    monkeypatch.setattr(hub, "fetch_verified_kalshi_settlement", verified_outcome)
    orchestrator = PredictorOrchestrator(hub, ledger)

    assert ledger.get_unsettled_contract_tickers() == [ticker]
    await orchestrator.reconcile_unsettled_contracts("KXBTC15M-CURRENT")

    trade = ledger.get_recent_trades(limit=1)[0]
    assert trade.status == "SETTLED"
    assert trade.pnl_usd == pytest.approx(0.79)

def test_order_book_source_mismatch_degrades_and_recovers_prediction(tmp_path):
    from app.orchestrator import PredictorOrchestrator

    now = time.time()
    hub = MarketDataHub()
    hub.ingest_trade(now, 90010.0, 0.2, False, "BINANCE_SPOT")
    hub.ingest_book(
        now, [(90009.0, 2.0)], [(90011.0, 2.0)], source="BINANCE_SPOT"
    )
    hub.kalshi_contract = _contract(
        open_timestamp=now - 10.0,
        close_timestamp=now + 800.0,
        seconds_remaining=800.0,
    )
    hub.last_kalshi_ts = now
    hub.brti_status = "LIVE"
    hub.official_brti_price = 90010.0
    hub.last_brti_ts = now

    # Spot switches to Coinbase while the last fresh book still belongs to Binance.
    # The old book is cleared, so it is unavailable until Coinbase supplies its own.
    hub.ingest_trade(now, 90012.0, 0.2, False, "COINBASE_FALLBACK")
    statuses = {item.name: item.status for item in hub.get_feed_statuses()}
    assert statuses["Order Book Depth"] == "UNAVAILABLE"

    orchestrator = PredictorOrchestrator(
        hub, PredictionLedger()
    )
    degraded = orchestrator.evaluate_once(now=now, record_to_db=False)
    assert degraded.weakness.feed_degraded is True
    assert degraded.final.signal == Signal.WAIT

    # A fresh book from the active Coinbase source restores usable evidence.
    hub.ingest_book(
        now, [(90011.0, 2.0)], [(90013.0, 2.0)], source="COINBASE_FALLBACK"
    )
    recovered = orchestrator.evaluate_once(now=now, record_to_db=False)
    statuses = {item.name: item.status for item in hub.get_feed_statuses()}
    assert statuses["Order Book Depth"] == "LIVE"
    assert recovered.weakness.feed_degraded is False


@pytest.mark.asyncio
async def test_supervised_feed_worker_restarts_after_unexpected_crash(monkeypatch):
    hub = MarketDataHub()
    hub._running = True
    attempts = []

    async def flaky_worker():
        attempts.append(len(attempts) + 1)
        if len(attempts) == 1:
            raise RuntimeError("simulated websocket task crash")
        hub._running = False

    async def no_wait(_seconds):
        return None

    monkeypatch.setattr(asyncio, "sleep", no_wait)

    await hub._run_supervised_feed("Spot Feed Worker", flaky_worker, retry_delay=0.01)

    runtime = hub._feed_runtime["Spot Feed Worker"]
    assert attempts == [1, 2]
    assert runtime["restart_count"] == 1
    assert runtime["last_error"] == "RuntimeError: simulated websocket task crash"
    assert runtime["state"] == "STOPPED"


def test_feed_statuses_expose_supervisor_restart_diagnostics():
    hub = MarketDataHub()
    runtime = hub._feed_runtime["Kalshi Feed Worker"]
    runtime.update(
        state="RESTARTING",
        restart_count=2,
        last_error="TimeoutError: simulated timeout",
        started_ts=time.time() - 1.0,
    )

    statuses = {status.name: status for status in hub.get_feed_statuses()}

    assert statuses["Kalshi Feed Worker"].status == "RESTARTING"
    assert "restarts=2" in statuses["Kalshi Feed Worker"].detail
    assert "simulated timeout" in statuses["Kalshi Feed Worker"].detail


def test_all_prediction_engines_disclose_stale_cached_spot_and_recover(tmp_path):
    from app.orchestrator import PredictorOrchestrator

    now = time.time()
    hub = MarketDataHub()
    hub.ingest_trade(now, 90010.0, 0.2, False, "BINANCE_SPOT")
    hub.ingest_book(now, [(90009.0, 2.0)], [(90011.0, 2.0)], source="BINANCE_SPOT")
    hub.kalshi_contract = _contract(
        open_timestamp=now - 10.0,
        close_timestamp=now + 800.0,
        seconds_remaining=800.0,
    )
    hub.last_kalshi_ts = now
    hub.brti_status = "LIVE"
    hub.official_brti_price = 90010.0
    hub.last_brti_ts = now
    # The cached price remains populated, but its source timestamp is stale.
    hub.last_spot_ts = now - settings.stale_feed_threshold_sec - 1.0

    ledger = PredictionLedger()
    orchestrator = PredictorOrchestrator(hub, ledger)
    stale = orchestrator.evaluate_once(now=now, record_to_db=True)

    assert stale is not None
    assert stale.final.signal == Signal.WAIT
    assert "stale or degraded" in stale.final.rationale.lower()
    assert stale.engines.engine_a_evidence["status"] == "BLOCKED_STALE_INPUT"
    assert stale.engines.engine_b_weakness["status"] == "DEGRADED_FEED"
    assert stale.engines.engine_c_regime["status"] == "BLOCKED_STALE_INPUT"
    assert stale.engines.engine_d_early["status"] == "BLOCKED_STALE_INPUT"
    assert stale.engines.engine_e_final["status"] == "BLOCKED_STALE_INPUT"
    assert stale.engines.engine_a_evidence["input_health"]["fresh"] is False
    assert stale.engines.engine_a_evidence["input_health"]["contract_ticker"] == stale.contract.ticker
    assert ledger.has_official_prediction_lock(stale.contract.ticker) is False

    # Once both live spot and its matching book recover, engine health recovers
    # on the next evaluation without restarting the orchestrator or engines.
    recovered_at = time.time()
    hub.ingest_trade(recovered_at, 90012.0, 0.15, False, "BINANCE_SPOT")
    hub.ingest_book(
        recovered_at, [(90011.0, 2.0)], [(90013.0, 2.0)],
        source="BINANCE_SPOT",
    )
    hub.last_kalshi_ts = recovered_at
    hub.last_brti_ts = recovered_at
    hub.brti_status = "LIVE"
    hub.official_brti_price = 90012.0
    recovered = orchestrator.evaluate_once(now=recovered_at, record_to_db=False)

    assert recovered is not None
    assert recovered.engines.engine_a_evidence["status"] == "ACTIVE"
    assert recovered.engines.engine_c_regime["status"] == "ACTIVE"
    assert recovered.engines.engine_d_early["status"] in {"ACTIVE_WINDOW", "MONITORING"}
    assert recovered.engines.engine_e_final["status"] == "ACTIVE"
    assert recovered.engines.engine_a_evidence["input_health"]["fresh"] is True


def test_evidence_engine_excludes_pre_contract_trades_and_bars_from_flow():
    now = time.time()
    contract = _contract(
        open_timestamp=now - 2.0,
        close_timestamp=now + 800.0,
        seconds_remaining=800.0,
    )
    previous_contract_sell = (now - 5.0, 89900.0, 50.0, True)
    current_contract_buy = (now - 1.0, 90010.0, 0.2, False)
    old_bar = (int(now - 5.0), 80000.0, 100.0)
    current_bar = (int(now - 1.0), 90010.0, 0.1)

    engine = EvidenceEngine()
    with_previous_contract_data = engine.analyze(
        now, 90010.0, contract,
        [previous_contract_sell, current_contract_buy],
        [old_bar, current_bar], [], [],
    )
    current_contract_only = engine.analyze(
        now, 90010.0, contract,
        [current_contract_buy], [current_bar], [], [],
    )

    assert with_previous_contract_data.buying_pressure_pct == 100.0
    assert with_previous_contract_data.selling_pressure_pct == 0.0
    assert with_previous_contract_data.trade_delta_60s == pytest.approx(0.2)
    assert with_previous_contract_data.cvd_contract == pytest.approx(0.2)
    assert with_previous_contract_data.momentum_score == current_contract_only.momentum_score
    assert with_previous_contract_data.rsi_14 == current_contract_only.rsi_14
    assert with_previous_contract_data.volatility_annualized == current_contract_only.volatility_annualized


def test_regime_engine_receives_only_active_contract_bars(monkeypatch, tmp_path):
    from app.orchestrator import PredictorOrchestrator

    now = time.time()
    contract = _contract(
        open_timestamp=now - 10.0,
        close_timestamp=now + 800.0,
        seconds_remaining=800.0,
    )
    hub = MarketDataHub()
    hub.ingest_trade(now, 90010.0, 0.2, False, "BINANCE_SPOT")
    hub.ingest_book(now, [(90009.0, 2.0)], [(90011.0, 2.0)], source="BINANCE_SPOT")
    hub.kalshi_contract = contract
    hub.last_kalshi_ts = now
    hub.bars_1s.extend([
        (int(now - 20.0), 80000.0, 100.0),  # prior contract
        (int(now - 5.0), 90005.0, 0.1),    # active contract
    ])

    orchestrator = PredictorOrchestrator(
        hub, PredictionLedger()
    )
    captured = {}
    original = orchestrator.regime_engine.analyze

    def capture_bars(evidence, weakness, bars):
        captured["bars"] = list(bars)
        return original(evidence, weakness, bars)

    monkeypatch.setattr(orchestrator.regime_engine, "analyze", capture_bars)
    snapshot = orchestrator.evaluate_once(now=now, record_to_db=False)

    assert snapshot is not None
    assert captured["bars"]
    assert all(bar[0] >= contract.open_timestamp for bar in captured["bars"])


@pytest.mark.parametrize("book_failure", ["missing", "stale", "source_mismatch"])
def test_execution_refuses_missing_stale_or_misaligned_spot_book(tmp_path, book_failure):
    ledger = PredictionLedger()
    contract = _contract()
    hub = _fresh_execution_hub(contract)
    if book_failure == "missing":
        hub.bids, hub.asks = [], []
        hub.last_book_ts = 0.0
    elif book_failure == "stale":
        hub.last_book_ts = time.time() - settings.stale_feed_threshold_sec - 1.0
    else:
        hub.last_book_source = "OLD_SPOT_SOURCE"
    manager = ExecutionManager(hub, ledger)

    result = asyncio.run(manager.evaluate_and_execute(time.time(), contract, _decision()))

    assert result is None
    assert ledger.get_recent_trades() == []



def test_execution_rejects_delayed_snapshot_after_contract_rollover(tmp_path):
    ledger = PredictionLedger()
    old_contract = _contract(ticker="KXBTC15M-OLD")
    new_contract = _contract(
        ticker="KXBTC15M-NEW",
        open_timestamp=time.time() - 5.0,
        close_timestamp=time.time() + 895.0,
    )
    hub = _fresh_execution_hub(new_contract)
    manager = ExecutionManager(hub, ledger)

    result = asyncio.run(
        manager.evaluate_and_execute(time.time(), old_contract, _decision())
    )

    assert result is None
    assert ledger.get_recent_trades() == []


def test_execution_uses_latest_live_kalshi_ask_not_snapshot_quote(tmp_path):
    ledger = PredictionLedger()
    snapshot_contract = _contract(yes_ask_dollars=0.80)
    live_contract = _contract(
        yes_ask_dollars=0.20,
        open_timestamp=snapshot_contract.open_timestamp,
        close_timestamp=snapshot_contract.close_timestamp,
    )
    hub = _fresh_execution_hub(live_contract)
    manager = ExecutionManager(hub, ledger)

    result = asyncio.run(
        manager.evaluate_and_execute(time.time(), snapshot_contract, _decision())
    )

    assert result is not None
    assert result.entry_price == pytest.approx(0.20)
    assert result.quote_source == "KALSHI_LIVE_BOOK"


def test_database_reopen_preserves_predictions_trades_and_scoreboard(tmp_path):
    db_path = str(tmp_path / "restart-persistence.db")
    first = PredictionLedger()
    ticker = "KXBTC15M-26NOV181015-15"
    first.record_prediction(_prediction_record(ticker, final=Signal.UP))
    first.record_trade(TradeRecord(
        mode="paper", contract_ticker=ticker,
        timestamp_iso="2026-11-18 00:00:00 UTC", side="YES",
        contracts=2, entry_price=0.20, quote_source="KALSHI_LIVE_BOOK",
        fee_paid=0.02, fair_prob_at_entry=0.70, net_edge=0.49,
        status="OPEN", notes="Restart persistence verification",
    ))
    first.settle_contract(
        ticker, settlement_price=90020.0,
        official_result="UP", settlement_source="KALSHI_VERIFIED",
    )

    reopened = PredictionLedger()
    scoreboard = reopened.get_scoreboard()
    predictions = reopened.get_recent_predictions(limit=5)
    trades = reopened.get_recent_trades(limit=5)

    assert scoreboard.total_predictions == 1
    assert scoreboard.total_settled == 1
    assert scoreboard.final_wins == 1
    assert scoreboard.final_accuracy_pct == 100.0
    assert len(predictions) == 1
    assert predictions[0].contract_ticker == ticker
    assert predictions[0].settled is True
    assert len(trades) == 1
    assert trades[0].status == "SETTLED"
    assert trades[0].pnl_usd == pytest.approx(1.58)


def test_concurrent_prediction_writes_keep_one_official_lock(tmp_path):
    db_path = str(tmp_path / "concurrent-locks.db")
    ledger = PredictionLedger()
    record = _prediction_record("KXBTC15M-CONCURRENT-LOCK")

    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(lambda _index: ledger.record_prediction(record), range(24)))

    assert len(set(ids)) == 1
    assert len(ledger.get_recent_predictions(limit=10)) == 1
    assert ledger.get_scoreboard().total_predictions == 1


def test_concurrent_settlement_is_idempotent_and_does_not_double_pnl(tmp_path):
    db_path = str(tmp_path / "concurrent-settlement.db")
    ticker = "KXBTC15M-26NOV181030-30"
    ledger = PredictionLedger()
    ledger.record_prediction(_prediction_record(ticker, final=Signal.UP))
    ledger.record_trade(TradeRecord(
        mode="paper", contract_ticker=ticker,
        timestamp_iso="2026-11-18 00:00:00 UTC", side="YES",
        contracts=1, entry_price=0.20, quote_source="KALSHI_LIVE_BOOK",
        fee_paid=0.01, fair_prob_at_entry=0.70, net_edge=0.49,
        status="OPEN", notes="Concurrent settlement verification",
    ))

    def settle(_index):
        return ledger.settle_contract(
            ticker, settlement_price=None, official_result="UP",
            settlement_source="KALSHI_VERIFIED",
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(settle, range(12)))

    reopened = PredictionLedger()
    assert reopened.get_scoreboard().total_settled == 1
    trades = reopened.get_recent_trades(limit=5)
    assert len(trades) == 1
    assert trades[0].status == "SETTLED"
    assert trades[0].pnl_usd == pytest.approx(0.79)


def test_postgres_schema_initialization_is_idempotent_and_preserves_records():
    ledger = PredictionLedger()
    ticker = "KXBTC15M-SCHEMA-IDEMPOTENT"
    ledger.record_prediction(_prediction_record(ticker))
    before = ledger.get_recent_predictions(limit=5)

    ledger._init_db()

    after = ledger.get_recent_predictions(limit=5)
    assert len(before) == len(after) == 1
    assert after[0].contract_ticker == ticker


def test_database_storage_is_supabase_postgres_only():
    ledger = PredictionLedger()
    health = ledger.get_storage_health()

    assert ledger.database_url
    assert not hasattr(ledger, "db_path")
    assert health["status"] == "HEALTHY"
    assert health["storage_type"] == "POSTGRESQL"
    assert health["provider"] == "SUPABASE"


def test_storage_health_reports_saved_postgres_record_counts():
    ledger = PredictionLedger()
    ledger.record_prediction(_prediction_record("KXBTC15M-STORAGE-HEALTH"))

    health = ledger.get_storage_health()

    assert health["status"] == "HEALTHY"
    assert health["storage_type"] == "POSTGRESQL"
    assert health["connection_check"] == "ok"
    assert health["integrity_check"] == "not_applicable"
    assert health["record_counts"]["predictions"] >= 0
    assert health["record_counts"]["trades"] >= 0
    assert health["record_counts_estimated"] is True
    assert health["database_size_quota_bytes"] == 500 * 1024 * 1024
    assert health["database_size_quota_source"] == "DEFAULT_SUPABASE_FREE_PLAN"
    assert health["storage_metrics_cache_ttl_seconds"] == 60


def test_storage_health_reports_unavailable_postgres_without_crashing():
    ledger = PredictionLedger()
    ledger.database_url = "postgresql://invalid.invalid:1/no_such_database?connect_timeout=1&sslmode=require"

    health = ledger.get_storage_health()

    assert health["status"] == "UNAVAILABLE"
    assert health["storage_type"] == "POSTGRESQL"
    assert health["integrity_check"] == "ERROR"
    assert health["connection_check"] == "failed"
    assert health["error_type"] == "OperationalError"


@pytest.mark.parametrize(
    ("storage_status", "integrity", "error_type"),
    [
        ("HEALTHY", "not_applicable", None),
        ("UNAVAILABLE", "ERROR", "OperationalError"),
    ],
)
def test_process_health_exposes_storage_diagnostics_without_failing_liveness(
    monkeypatch, storage_status, integrity, error_type
):
    import importlib

    main_module = importlib.import_module("app.main")
    storage = {
        "status": storage_status,
        "storage_type": "POSTGRESQL",
        "integrity_check": integrity,
    }
    if error_type:
        storage["error_type"] = error_type
    monkeypatch.setattr(main_module.ledger, "get_storage_health", lambda: storage)

    health = asyncio.run(main_module.get_health())

    assert health["status"] == "ok"
    assert health["storage_status"] == storage_status
    assert health["storage_integrity_check"] == integrity
    assert health["storage"] == storage


def test_feed_status_reports_worker_uptime_and_cached_brti_age():
    now = time.time()
    hub = MarketDataHub()
    hub._feed_runtime["BRTI Feed Worker"].update({
        "state": "RESTARTING",
        "restart_count": 2,
        "started_ts": now - 45.0,
        "last_error": "test disconnect",
    })
    hub.brti_status = "LIVE"
    hub.official_brti_price = 90123.45
    hub.last_brti_ts = now - 37.0
    hub.brti_detail = "BRTI stream reconnecting: test disconnect"

    statuses = {item.name: item for item in hub.get_feed_statuses()}
    worker = statuses["BRTI Feed Worker"]
    brti = statuses["CF Benchmarks BRTI"]

    assert worker.last_updated_iso is None
    assert worker.age_seconds is None
    assert "worker uptime=45." in worker.detail
    assert "cached official BRTI value=90123.45" in brti.detail
    assert "last tick age=37." in brti.detail
    assert "(not a new tick)" in brti.detail


def test_arbitrated_engine_f_never_displays_a_conflicting_actionable_verdict():
    from app.orchestrator import PredictorOrchestrator

    now = time.time()
    hub = MarketDataHub()
    hub.ingest_trade(now, 90010.0, 0.2, False, "BINANCE_SPOT")
    hub.ingest_trade(now, 90010.0, 0.2, True, "BINANCE_SPOT")
    hub.ingest_book(
        now, [(90009.0, 2.0)], [(90011.0, 2.0)], source="BINANCE_SPOT"
    )
    hub.kalshi_contract = _contract(
        ticker="KXBTC15M-ARBITRATION",
        open_timestamp=now - 100.0,
        close_timestamp=now + 800.0,
        seconds_remaining=800.0,
    )
    # This fixture represents one full minute of real observed trade bars,
    # so Engine F can estimate volatility and produce a research vote.
    hub.bars_1s.extend(_observed_price_bars(now, 90010.0))
    hub.last_kalshi_ts = now
    hub.brti_status = "LIVE"
    hub.official_brti_price = 90200.0
    hub.last_brti_ts = now

    snapshot = PredictorOrchestrator(
        hub, PredictionLedger()
    ).evaluate_once(now=now, record_to_db=False)

    assert snapshot is not None
    assert snapshot.evidence.signal == Signal.WAIT
    assert snapshot.forecast.model_signal == Signal.UP
    assert snapshot.final.signal == Signal.WAIT
    assert snapshot.forecast.signal == Signal.WAIT
    assert snapshot.engines.engine_f_forecast["signal"] == "WAIT"
    assert snapshot.engines.engine_f_forecast["model_signal"] == "UP"
    assert snapshot.engines.engine_f_forecast["status"] == "RESEARCH_READY"
    assert snapshot.forecast.research_eligible is True


def test_single_small_trade_cannot_create_a_strong_buy_pressure_signal():
    now = time.time()
    contract = _contract(
        open_timestamp=now - 5.0,
        close_timestamp=now + 895.0,
        seconds_remaining=895.0,
    )
    evidence = EvidenceEngine().analyze(
        now,
        90010.0,
        contract,
        [(now, 90010.0, 0.001, False)],
        [],
        [],
        [],
    )

    assert evidence.buying_pressure_pct == 100.0
    assert evidence.trade_count_60s == 1
    assert evidence.trade_volume_60s == pytest.approx(0.001)
    assert evidence.flow_sample_quality < 0.01
    assert evidence.raw_score < 18.0
    assert evidence.signal == Signal.WAIT


def test_repeated_meaningful_trade_flow_can_support_a_direction():
    now = time.time()
    contract = _contract(
        open_timestamp=now - 10.0,
        close_timestamp=now + 890.0,
        seconds_remaining=890.0,
    )
    trades = [(now - offset, 90010.0, 0.01, False) for offset in range(5)]
    evidence = EvidenceEngine().analyze(
        now, 90010.0, contract, trades, [], [], []
    )

    assert evidence.trade_count_60s == 5
    assert evidence.trade_volume_60s == pytest.approx(0.05)
    assert evidence.flow_sample_quality == 1.0
    assert evidence.signal == Signal.UP


def test_regime_engine_does_not_call_short_price_history_stable():
    now = time.time()
    contract = _contract(
        open_timestamp=now - 3.0,
        close_timestamp=now + 897.0,
        seconds_remaining=897.0,
    )
    evidence = EvidenceEngine().analyze(
        now, 90010.0, contract, [], [], [], []
    )
    weakness = WeaknessEngine().analyze(
        evidence, spot_age_sec=0.0, book_age_sec=0.0,
        require_official_brti=True,
    )
    regime = RegimeEngine().analyze(evidence, weakness, [])

    assert regime.regime == MarketRegime.SHAKY
    assert regime.min_confidence_required == 59.0
    assert "insufficient" in regime.explanation.lower()



def test_coinbase_match_parser_rejects_unknown_side_and_preserves_maker_side():
    hub = MarketDataHub()
    now = time.time()
    base = {"type": "match", "price": "90000", "size": "0.01", "time": datetime.now(timezone.utc).isoformat()}

    buy_maker = hub._parse_coinbase_match({**base, "side": "buy"}, now=now)
    sell_maker = hub._parse_coinbase_match({**base, "side": "sell"}, now=now)

    assert buy_maker is not None and buy_maker[3] is True
    assert sell_maker is not None and sell_maker[3] is False
    assert hub._parse_coinbase_match({**base, "side": "unknown"}, now=now) is None
    assert hub._parse_coinbase_match(base, now=now) is None


def test_coinbase_last_match_and_heartbeat_trade_ids_are_parsed_strictly():
    hub = MarketDataHub()

    # Coinbase sends one last_match baseline before live match messages.
    assert hub._coinbase_trade_id({
        "type": "last_match", "trade_id": 215050272,
    }) == 215050272
    assert hub._coinbase_trade_id({
        "type": "match", "trade_id": "215050273",
    }) == 215050273
    assert hub._coinbase_trade_id({
        "type": "match", "trade_id": True,
    }) is None
    assert hub._coinbase_trade_id({
        "type": "ticker", "trade_id": 215050273,
    }) is None

    assert hub._coinbase_heartbeat_state({
        "type": "heartbeat",
        "sequence": 90,
        "last_trade_id": 215050273,
        "product_id": "BTC-USD",
    }) == (90, 215050273)
    assert hub._coinbase_heartbeat_state({
        "type": "heartbeat",
        "sequence": True,
        "last_trade_id": 215050273,
    }) is None
    assert hub._coinbase_heartbeat_state({
        "type": "heartbeat",
        "sequence": 90,
        "last_trade_id": None,
    }) is None


    assert hub._coinbase_trade_id_status(None, 10) == "BASELINE"
    assert hub._coinbase_trade_id_status(10, 11) == "NEXT"
    assert hub._coinbase_trade_id_status(10, 10) == "DUPLICATE"
    assert hub._coinbase_trade_id_status(10, 9) == "DUPLICATE"
    assert hub._coinbase_trade_id_status(10, 12) == "GAP"

    # A single heartbeat can lead a match message across channels. Confirm
    # the gap only if the next heartbeat still reports an unmatched trade.
    assert hub._coinbase_heartbeat_gap_state(10, 11, None) == (11, False)
    assert hub._coinbase_heartbeat_gap_state(10, 11, 11) == (11, True)
    # A delayed heartbeat behind the match stream is channel reordering, not a gap.
    assert hub._coinbase_heartbeat_gap_state(11, 10, None) == (None, False)
    # Once matches catch up to a pending heartbeat, the next heartbeat gets a fresh grace window.
    assert hub._coinbase_heartbeat_gap_state(11, 12, 11) == (12, False)
    # If the previous heartbeat's trade is still missing, the next heartbeat confirms the gap.
    assert hub._coinbase_heartbeat_gap_state(10, 12, 11) == (11, True)
    assert hub._coinbase_heartbeat_gap_state(10, 10, 11) == (None, False)


def test_binance_agg_trade_parser_requires_boolean_buyer_maker_flag():
    hub = MarketDataHub()
    now = time.time()
    base = {"a": 100, "p": "90000", "q": "0.01", "T": int(now * 1000)}

    assert hub._parse_binance_agg_trade({**base, "m": True}, now=now)[3] is True
    assert hub._parse_binance_agg_trade({**base, "m": False}, now=now)[3] is False
    assert hub._parse_binance_agg_trade(base, now=now) is None
    assert hub._parse_binance_agg_trade({**base, "m": "false"}, now=now) is None
    assert hub._parse_binance_agg_trade({k: v for k, v in base.items() if k != "T"}, now=now) is None
    assert hub._parse_binance_agg_trade(
        {**{k: v for k, v in base.items() if k != "T"}, "E": int(now * 1000), "m": True},
        now=now,
    ) is None
    assert hub._parse_binance_agg_trade({k: v for k, v in base.items() if k != "a"}, now=now) is None



def test_structure_detector_requires_progressive_higher_highs_and_higher_lows():
    p1 = [100, 105, 110, 102, 90, 95, 98, 104, 108, 106]
    p2 = [100, 110, 120, 105, 95, 100, 104, 115, 118, 116]
    p3 = [105, 120, 130, 110, 92, 98, 105, 125, 128, 126]
    assert EvidenceEngine._detect_structure(p1 + p2 + p3) == "COMPRESSION"

    valid_bullish = [100, 105, 110, 102, 90, 95, 98, 104, 108, 106] + [
        105, 110, 120, 108, 95, 100, 104, 115, 118, 116
    ] + [115, 120, 130, 118, 100, 105, 110, 125, 128, 126]
    assert EvidenceEngine._detect_structure(valid_bullish) == "BULLISH_HH_HL"


def test_structure_detector_requires_progressive_lower_highs_and_lower_lows():
    p1 = [110, 115, 120, 112, 100, 105, 108, 114, 118, 116]
    p2 = [105, 110, 115, 107, 95, 100, 104, 112, 113, 111]
    p3 = [108, 112, 118, 109, 90, 95, 100, 110, 115, 113]
    assert EvidenceEngine._detect_structure(p1 + p2 + p3) == "COMPRESSION"

    valid_bearish = [110, 115, 120, 112, 100, 105, 108, 114, 118, 116] + [
        105, 110, 115, 107, 95, 100, 104, 112, 113, 111
    ] + [100, 105, 110, 102, 90, 95, 98, 104, 108, 106]
    assert EvidenceEngine._detect_structure(valid_bearish) == "BEARISH_LH_LL"



def test_verified_kalshi_outcome_survives_missing_or_malformed_expiration_value():
    ticker = "KXBTC15M-SETTLEMENT-PARSER"
    base = {"market": {"ticker": ticker, "status": "settled", "result": "yes"}}

    assert MarketDataHub._parse_verified_kalshi_settlement(base, ticker) == ("UP", None)
    assert MarketDataHub._parse_verified_kalshi_settlement(
        {"market": {**base["market"], "expiration_value": "not-a-number"}}, ticker
    ) == ("UP", None)
    assert MarketDataHub._parse_verified_kalshi_settlement(
        {"market": {**base["market"], "expiration_value": "NaN"}}, ticker
    ) == ("UP", None)
    assert MarketDataHub._parse_verified_kalshi_settlement(
        {"market": {**base["market"], "expiration_value": "90000"}}, ticker
    ) == ("UP", 90000.0)
    assert MarketDataHub._parse_verified_kalshi_settlement(
        {"market": {**base["market"], "ticker": "KXBTC15M-WRONG"}}, ticker
    ) is None



def test_contract_cvd_history_is_complete_only_for_continuous_stream_from_contract_open():
    hub = MarketDataHub()
    now = time.time()
    opened = now - 120.0

    hub.mark_trade_stream_connected("BINANCE_SPOT", now=opened - 5.0)
    assert hub.observe_binance_aggregate_trade_id(100, opened - 1.0) is True
    hub.ingest_trade(opened - 1.0, 90000.0, 0.01, False, "BINANCE_SPOT")
    assert hub.observe_binance_aggregate_trade_id(101, now - 1.0) is True
    hub.ingest_trade(now - 1.0, 90001.0, 0.01, False, "BINANCE_SPOT")
    assert hub.is_contract_cvd_history_complete(opened, now=now) is True

    hub.mark_trade_stream_disconnected("BINANCE_SPOT")
    assert hub.is_contract_cvd_history_complete(opened, now=now) is False

    hub.mark_trade_stream_connected("BINANCE_SPOT", now=now - 10.0)
    assert hub.is_contract_cvd_history_complete(opened, now=now) is False


def test_contract_cvd_history_rejects_source_mismatch_stale_feed_and_evicted_contract_history():
    from collections import deque

    hub = MarketDataHub()
    now = time.time()
    opened = now - 120.0
    hub.mark_trade_stream_connected("BINANCE_SPOT", now=opened - 5.0)
    hub.observe_binance_aggregate_trade_id(100, opened - 1.0)
    hub.ingest_trade(opened - 1.0, 90000.0, 0.01, False, "BINANCE_SPOT")
    hub.observe_binance_aggregate_trade_id(101, now - 1.0)
    hub.ingest_trade(now - 1.0, 90001.0, 0.01, False, "BINANCE_SPOT")

    hub.active_spot_source = "COINBASE_FALLBACK"
    assert hub.is_contract_cvd_history_complete(opened, now=now) is False

    hub.active_spot_source = "BINANCE_SPOT"
    hub.last_spot_ts = now - settings.stale_feed_threshold_sec - 1.0
    assert hub.is_contract_cvd_history_complete(opened, now=now) is False

    hub.last_spot_ts = now - 1.0
    hub.trades = deque(
        [(opened + 1.0, 90000.0, 0.01, False)] * 3,
        maxlen=3,
    )
    assert hub.is_contract_cvd_history_complete(opened, now=now) is False


def test_evidence_engine_does_not_claim_cvd_history_complete_by_default():
    now = time.time()
    contract = _contract(open_timestamp=now - 60.0, close_timestamp=now + 840.0)
    hub = MarketDataHub()
    hub.ingest_trade(now - 1.0, 90000.0, 0.01, False, "BINANCE_SPOT")
    ev = EvidenceEngine().analyze(
        now, 90000.0, contract, list(hub.trades), [], [(89999.0, 1.0)],
        [(90001.0, 1.0)],
    )
    assert ev.cvd_contract_complete is False



def test_cvd_completeness_requires_contiguous_binance_aggregate_trade_ids():
    hub = MarketDataHub()
    now = time.time()
    opened = now - 120.0
    hub.mark_trade_stream_connected("BINANCE_SPOT", now=opened - 5.0)

    assert hub.observe_binance_aggregate_trade_id(100, opened - 1.0) is True
    hub.ingest_trade(opened - 1.0, 89999.0, 0.01, False, "BINANCE_SPOT")
    assert hub.observe_binance_aggregate_trade_id(101, now - 1.0) is True
    hub.ingest_trade(now - 1.0, 90000.0, 0.01, False, "BINANCE_SPOT")
    assert hub.is_contract_cvd_history_complete(opened, now=now) is True

    # A missing aggregate-trade ID proves that this tape is no longer complete.
    assert hub.observe_binance_aggregate_trade_id(103) is False
    assert hub.is_contract_cvd_history_complete(opened, now=now) is False


def test_coinbase_cvd_requires_pre_open_sequence_baseline_and_continuous_source():
    now = time.time()
    opened = now - 120.0

    # A connected socket without its initial Coinbase sequence baseline is not verified.
    hub = MarketDataHub()
    hub.mark_trade_stream_connected("COINBASE_FALLBACK", now=opened - 5.0)
    hub.active_spot_source = "COINBASE_FALLBACK"
    hub.active_spot_source_since_ts = opened - 5.0
    hub.last_spot_ts = now - 1.0
    assert hub.is_contract_cvd_history_complete(opened, now=now) is False

    # A valid pre-open last_match/heartbeat baseline permits full-contract CVD.
    assert hub.mark_trade_stream_baseline_verified(
        "COINBASE_FALLBACK", baseline_ts=opened - 1.0
    ) is True
    assert hub.is_contract_cvd_history_complete(opened, now=now) is True

    # A baseline received after contract open cannot certify missing earlier trades.
    late = MarketDataHub()
    late.mark_trade_stream_connected("COINBASE_FALLBACK", now=opened - 5.0)
    late.active_spot_source = "COINBASE_FALLBACK"
    late.active_spot_source_since_ts = opened - 5.0
    late.last_spot_ts = now - 1.0
    assert late.mark_trade_stream_baseline_verified(
        "COINBASE_FALLBACK", baseline_ts=opened + 1.0
    ) is True
    assert late.is_contract_cvd_history_complete(opened, now=now) is False



def test_weakness_engine_marks_future_dated_spot_and_book_data_degraded():
    from app.engines import WeaknessEngine
    ev = EvidenceEngine().analyze(
        time.time(), 90000.0, _contract(),
        [], [], [(89999.0, 1.0)], [(90001.0, 1.0)],
    )
    report = WeaknessEngine().analyze(
        ev, spot_age_sec=-1.0, book_age_sec=-0.5, book_source_matches=True
    )
    assert report.feed_degraded is True
    assert any("future-dated" in flag for flag in report.flags)


def test_weakness_engine_discloses_partial_contract_cvd_history():
    from app.engines import WeaknessEngine
    ev = EvidenceEngine().analyze(
        time.time(), 90000.0, _contract(),
        [], [], [(89999.0, 1.0)], [(90001.0, 1.0)],
    )
    report = WeaknessEngine().analyze(
        ev, spot_age_sec=0.1, book_age_sec=0.1, book_source_matches=True
    )
    assert any("CVD history is partial" in flag for flag in report.flags)



def test_coinbase_trade_parser_rejects_missing_exchange_timestamp():
    hub = MarketDataHub()
    now = time.time()
    msg = {"type": "match", "side": "buy", "price": "90000", "size": "0.01"}
    assert hub._parse_coinbase_match(msg, now=now) is None


def test_binance_depth_parser_accepts_partial_book_payload_without_exchange_timestamp():
    now = time.time()
    partial = {
        "lastUpdateId": 160,
        "bids": [["89999", "1"]],
        "asks": [["90001", "1"]],
    }

    # Binance partial depth snapshots have no E/T event timestamp; timestamp
    # their freshness at local receipt while requiring the snapshot update ID.
    parsed = MarketDataHub._parse_binance_depth(partial, received_at=now)
    assert parsed is not None
    assert parsed[0] == pytest.approx(now)
    assert parsed[1] == [(89999.0, 1.0)]
    assert parsed[2] == [(90001.0, 1.0)]

    hub = MarketDataHub()
    assert hub.ingest_book(parsed[0], parsed[1], parsed[2], source="BINANCE_SPOT") is True
    assert hub.last_book_source == "BINANCE_SPOT"
    assert hub.bids == [(89999.0, 1.0)]
    assert hub.asks == [(90001.0, 1.0)]

    # A payload without exchange time or a verified receipt time is not fresh.
    assert MarketDataHub._parse_binance_depth(partial) is None
    assert MarketDataHub._parse_binance_depth(
        {**partial, "lastUpdateId": True}, received_at=now
    ) is None


def test_binance_depth_parser_rejects_malformed_or_crossed_books():
    now = time.time()
    ts = int(now * 1000)
    good = {
        "E": ts,
        "lastUpdateId": 160,
        "bids": [["89999", "1"]],
        "asks": [["90001", "1"]],
    }
    assert MarketDataHub._parse_binance_depth(good) is not None
    assert MarketDataHub._parse_binance_depth({**good, "bids": [["bad", "1"]]}) is None
    assert MarketDataHub._parse_binance_depth({**good, "asks": [["89998", "1"]]}) is None
    assert MarketDataHub._parse_binance_depth(
        {**good, "E": "bad"}, received_at=now
    ) is None


def test_binance_depth_only_stream_switches_to_fallback_when_trade_price_stales(monkeypatch):
    from types import SimpleNamespace
    import json
    import app.feeds as feeds_module

    hub = MarketDataHub()
    hub._running = True
    monkeypatch.setattr(
        feeds_module,
        "settings",
        SimpleNamespace(
            binance_ws_url="wss://test.invalid/stream",
            stale_feed_threshold_sec=0.02,
        ),
    )

    class FakeWebSocket:
        def __init__(self):
            self.recv_count = 0
            self.sent = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def send(self, value):
            request = json.loads(value)
            self.sent.append(request)
            if len(self.sent) == 1:
                assert request == MarketDataHub._binance_subscription_request()
            elif len(self.sent) == 2:
                assert request == {"method": "LIST_SUBSCRIPTIONS", "id": 2}
            else:
                pytest.fail(f"Unexpected Binance WebSocket request: {request}")

        async def recv(self):
            self.recv_count += 1
            if self.recv_count == 1:
                return json.dumps({"result": None, "id": 1})
            if self.recv_count == 2:
                return json.dumps({
                    "result": ["btcusdt@aggTrade", "btcusdt@depth20@100ms"],
                    "id": 2,
                })
            await asyncio.sleep(0.005)
            return json.dumps({
                "stream": "btcusdt@depth20@100ms",
                "data": {
                    "lastUpdateId": 160,
                    "bids": [["89999", "1"]],
                    "asks": [["90001", "1"]],
                },
            })

    monkeypatch.setattr(
        feeds_module.websockets,
        "connect",
        lambda *args, **kwargs: FakeWebSocket(),
    )

    with pytest.raises(RuntimeError, match="aggregate-trade stream is silent/stale"):
        asyncio.run(hub._run_binance_ws())

    assert hub.last_book_source == "BINANCE_SPOT"
    assert hub.bids == [(89999.0, 1.0)]
    assert hub.asks == [(90001.0, 1.0)]
    assert hub.last_spot_ts == 0.0
    assert hub.trade_stream_source == "NONE"


def test_short_price_history_does_not_create_rsi_volatility_or_momentum():
    now = 1_000_000.0
    contract = _contract(open_timestamp=now - 100.0, close_timestamp=now + 800.0)
    sparse_bars = [
        (int(now - 60 + i * 10), 90000.0 + i, 1.0)
        for i in range(6)
    ]
    ev = EvidenceEngine().analyze(
        now, 90005.0, contract, [], sparse_bars, [], [],
        official_brti_price=90010.0, official_brti_age_sec=0.5,
    )

    assert ev.rsi_14 is None
    assert ev.rsi_history_sufficient is False
    assert ev.volatility_history_sufficient is False
    assert ev.volatility_annualized == 0.0
    assert ev.strike_z_score is None
    assert ev.momentum_30s_available is False
    assert ev.structure_history_sufficient is False
    assert ev.structure_bias == "INSUFFICIENT_HISTORY"


def test_constant_price_history_does_not_receive_an_artificial_volatility_floor():
    assert EvidenceEngine._compute_annualized_vol([90000.0] * 120) == 0.0


def test_coinbase_ticker_book_parser_rejects_malformed_or_crossed_book_without_crashing():
    good = {
        "best_bid": "89999",
        "best_ask": "90001",
        "best_bid_size": "1.5",
        "best_ask_size": "2.0",
    }
    assert MarketDataHub._coinbase_ticker_book(good) == (
        [(89999.0, 1.5)], [(90001.0, 2.0)]
    )
    assert MarketDataHub._coinbase_ticker_book({**good, "best_bid": "bad"}) is None
    assert MarketDataHub._coinbase_ticker_book({**good, "best_ask": "89998"}) is None
    assert MarketDataHub._coinbase_ticker_book({k: v for k, v in good.items() if k != "best_bid"}) is None


def test_clustered_recent_observations_do_not_masquerade_as_full_minute_volatility():
    now = 1_000_000.0
    contract = _contract(open_timestamp=now - 150.0, close_timestamp=now + 750.0)
    # Thirty distinct one-second observations, but all concentrated in the
    # final thirty seconds of the nominal 60-second volatility window.
    clustered = [
        (int(now - 30 + i), 90000.0 + ((i % 4) * 0.5) + i * 0.02, 1.0)
        for i in range(30)
    ]
    ev = EvidenceEngine().analyze(
        now, 90001.0, contract, [], clustered, [], [],
        official_brti_price=90005.0, official_brti_age_sec=0.5,
    )

    assert ev.volatility_observed_bars == 30
    assert ev.volatility_observed_span_seconds == 29.0
    assert ev.volatility_history_sufficient is False
    assert ev.strike_z_score is None
    assert ev.momentum_30s_available is True


def test_observed_history_windows_require_recent_timestamp_coverage():
    now = 1_000_000.0
    contract = _contract(open_timestamp=now - 180.0, close_timestamp=now + 720.0)
    # Older history has enough points and span, but no current trade-bar
    # observation in the final feed-freshness interval.
    old = [
        (int(now - 90 + i * 2), 90000.0 + i * 0.1, 1.0)
        for i in range(30)
    ]
    ev = EvidenceEngine().analyze(
        now, 90005.0, contract, [], old, [], [],
        official_brti_price=90010.0, official_brti_age_sec=0.5,
    )
    assert ev.volatility_history_sufficient is False
    assert ev.momentum_30s_available is False


def test_trade_flow_window_requires_continuous_fresh_binance_source_for_full_window():
    hub = MarketDataHub()
    now = 1_000_000.0
    hub.mark_trade_stream_connected("BINANCE_SPOT", now=now - 90.0)
    hub.trade_stream_integrity_ok = True
    hub._first_binance_aggregate_trade_ts = now - 90.0
    hub._last_binance_aggregate_trade_id = 500
    hub.active_spot_source = "BINANCE_SPOT"
    hub.active_spot_source_since_ts = now - 90.0
    hub.last_spot_ts = now - 1.0

    assert hub.is_trade_flow_window_complete(60.0, now=now) is True

    hub.mark_trade_stream_incomplete("BINANCE_SPOT")
    assert hub.is_trade_flow_window_complete(60.0, now=now) is False

    hub.mark_trade_stream_connected("BINANCE_SPOT", now=now - 15.0)
    hub.active_spot_source_since_ts = now - 15.0
    hub.last_spot_ts = now - 1.0
    assert hub.is_trade_flow_window_complete(60.0, now=now) is False


def test_trade_flow_window_is_not_verified_on_coinbase_fallback_or_stale_spot():
    hub = MarketDataHub()
    now = 1_000_000.0
    hub.mark_trade_stream_connected("COINBASE_FALLBACK", now=now - 90.0)
    hub.active_spot_source = "COINBASE_FALLBACK"
    hub.active_spot_source_since_ts = now - 90.0
    hub.last_spot_ts = now - 1.0
    assert hub.is_trade_flow_window_complete(60.0, now=now) is False

    hub.mark_trade_stream_connected("BINANCE_SPOT", now=now - 90.0)
    hub.trade_stream_integrity_ok = True
    hub.active_spot_source = "BINANCE_SPOT"
    hub.active_spot_source_since_ts = now - 90.0
    hub.last_spot_ts = now - settings.stale_feed_threshold_sec - 1.0
    assert hub.is_trade_flow_window_complete(60.0, now=now) is False


def test_unverified_trade_flow_remains_visible_with_capped_partial_directional_weight():
    now = 1_000_000.0
    contract = _contract(open_timestamp=now - 120.0, close_timestamp=now + 780.0)
    trades = [(now - offset, 90010.0, 0.02, False) for offset in range(5)]
    ev = EvidenceEngine().analyze(
        now, 90010.0, contract, trades, [], [], [],
        trade_flow_history_complete=False,
    )
    assert ev.trade_count_60s == 5
    assert ev.buying_pressure_pct == 100.0
    assert ev.trade_flow_history_complete is False
    assert 0.0 < ev.flow_sample_quality <= 0.5
    assert ev.signal == Signal.WAIT


def test_settlement_win_radar_stats_aggregate_by_source_contract_and_checkpoint(tmp_path):
    ledger = PredictionLedger()
    rows = [
        # Official contract A: repeated observations must be averaged within contract.
        ("KXBTC15M-26NOV170000-00", 100.0, 600.0, "UP", 0.10, 1, "KALSHI_VERIFIED", 1, "UP"),
        ("KXBTC15M-26NOV170000-00", 200.0, 300.0, "DOWN", 0.30, 0, "KALSHI_VERIFIED", 1, "UP"),
        # Official contract B: WAIT still contributes to Brier, not directional accuracy.
        ("KXBTC15M-26NOV170015-15", 300.0, 60.0, "WAIT", 0.50, None, "KALSHI_VERIFIED", 1, "DOWN"),
        ("KXBTC15M-26NOV170015-15", 310.0, 60.0, "UP", 0.70, 1, "KALSHI_VERIFIED", 1, "DOWN"),
        # NULL source must remain in the proxy bucket, matching the previous Python semantics.
        ("KXBTC15M-26NOV170030-30", 400.0, 600.0, "UP", 0.20, 1, None, 1, "UP"),
        ("KXBTC15M-26NOV170030-30", 410.0, 550.0, "WAIT", 0.40, None, None, 1, "UP"),
        # Pending observations count in observations_total, but not in settled metrics.
        ("KXBTC15M-PENDING", 500.0, 500.0, "UP", None, None, None, 0, None),
    ]
    with ledger._connection() as conn:
        for ticker, epoch, remaining, signal, brier, correct, source, settled, outcome in rows:
            conn.execute(
                """INSERT INTO settlement_win_radar_observations (
                    contract_ticker, observation_bucket, epoch_ts, seconds_remaining,
                    strike_price, brti_price, up_probability, down_probability,
                    signal, evidence_quality, status, settled, settlement_source,
                    actual_outcome, direction_correct, brier_score, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (ticker, int(epoch), epoch, remaining, 90000.0, 90001.0, 0.6, 0.4,
                 signal, 0.8, "SETTLED" if settled else "PENDING", settled, source,
                 outcome, correct, brier, "{}"),
            )

    stats = ledger.get_settlement_win_radar_stats()
    official = stats["official_verified"]
    proxy = stats["price_proxy_separate"]

    assert stats["observations_total"] == 7
    assert official["settled_observations"] == 4
    assert official["directional_calls"] == 3
    assert official["directional_correct"] == 2
    assert official["directional_incorrect"] == 1
    assert official["brier_samples"] == 4
    assert official["contract_level"]["settled_contracts"] == 2
    assert official["contract_level"]["contracts_with_brier"] == 2
    assert official["contract_level"]["contract_mean_brier_score"] == 0.4
    assert official["contract_level"]["contracts_with_directional_call"] == 2
    assert official["contract_level"]["latest_directional_accuracy_pct"] == 50.0
    assert official["checkpoint_contract_level"]["10m"]["contract_mean_brier_score"] == 0.1
    assert official["checkpoint_contract_level"]["5m"]["contract_mean_brier_score"] == 0.3
    assert official["checkpoint_contract_level"]["1m"]["contract_mean_brier_score"] == 0.6

    assert proxy["settled_observations"] == 2
    assert proxy["directional_calls"] == 1
    assert proxy["directional_accuracy_pct"] == 100.0
    assert proxy["contract_level"]["settled_contracts"] == 1
    assert proxy["contract_level"]["contract_mean_brier_score"] == 0.3
    assert proxy["checkpoint_contract_level"]["10m"]["contract_mean_brier_score"] == 0.3

    empty = ledger.get_settlement_win_radar_stats([])
    assert empty["observations_total"] == 0
    assert empty["official_verified"]["settled_observations"] == 0
    assert empty["price_proxy_separate"]["settled_observations"] == 0


def test_paper_execution_still_refuses_entries_inside_final_lockout(tmp_path):
    ledger = PredictionLedger()
    now = time.time()
    late_contract = _contract(
        open_timestamp=now - 870.0,
        close_timestamp=now + 30.0,
        seconds_remaining=30.0,
    )
    manager = ExecutionManager(_fresh_execution_hub(late_contract), ledger)

    result = asyncio.run(
        manager.evaluate_and_execute(now, late_contract, _decision())
    )

    assert result is None
    assert ledger.get_recent_trades() == []

@pytest.mark.asyncio
async def test_settlement_lookup_diagnostics_explain_non_final_market(monkeypatch):
    import app.feeds as feeds_module

    ticker = "KXBTC15M-26NOV301900-00"
    hub = MarketDataHub()
    market = {"ticker": ticker, "status": "determined", "result": "yes"}

    class FakeResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def json(self):
            return {"market": market}

    class FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        def get(self, _url, timeout):
            assert timeout == 6
            return FakeResponse()

    monkeypatch.setattr(feeds_module.aiohttp, "ClientSession", lambda: FakeSession())

    assert await hub.fetch_verified_kalshi_settlement(ticker) is None
    diagnostics = hub.get_settlement_diagnostics()
    assert diagnostics["attempts"] == 1
    assert diagnostics["verified"] == 0
    assert diagnostics["unresolved"] == 1
    assert diagnostics["last_ticker"] == ticker
    assert diagnostics["last_http_status"] == 200
    assert diagnostics["last_market_status"] == "determined"
    assert diagnostics["last_market_result"] == "yes"
    assert diagnostics["last_reason"] == "MARKET_NOT_FINAL"


def test_dashboard_exposes_checkpoint_shadow_guard_panel():
    from app.main import DASHBOARD_HTML

    assert 'id="checkpoint-shadow-guard"' in DASHBOARD_HTML
    assert 'SHADOW GUARD' in DASHBOARD_HTML
    assert 'id="shadow-guard-status"' in DASHBOARD_HTML
    assert 'id="shadow-guard-breakdown"' in DASHBOARD_HTML
    assert "renderCheckpointShadowPanel(predictions, scoreboard)" in DASHBOARD_HTML
    assert "shadow_accuracy_pct" in DASHBOARD_HTML
    assert "shadow_pending" in DASHBOARD_HTML
    assert "canonical Kalshi contracts" in DASHBOARD_HTML

def test_dashboard_exposes_verified_checkpoint_comparison_panel():
    from app.main import DASHBOARD_HTML

    assert "Verified Kalshi Outcome Comparison" in DASHBOARD_HTML
    assert 'id="checkpoint-comparison-summary"' in DASHBOARD_HTML
    assert 'id="checkpoint-comparison-status"' in DASHBOARD_HTML
    assert 'id="checkpoint-comparison-body"' in DASHBOARD_HTML
    assert 'id="checkpoint-comparison-transitions"' in DASHBOARD_HTML
    assert 'href="/api/checkpoints/backtest"' in DASHBOARD_HTML
    assert 'fetch("/api/checkpoints/backtest", {cache:"no-store"})' in DASHBOARD_HTML
    assert "scheduleNoOverlap(fetchCheckpointComparison, 60000)" in DASHBOARD_HTML
    assert "checkpointComparisonInFlight" in DASHBOARD_HTML
    assert "matched_core_on_time_2m_cohort" in DASHBOARD_HTML
    assert "matched_conditional_backup_cohort" in DASHBOARD_HTML
    assert "flips_corrected_earlier_wrong_to_later_right" in DASHBOARD_HTML
    assert "flips_harmed_earlier_right_to_later_wrong" in DASHBOARD_HTML
    assert "proxy or unverified outcomes are excluded" in DASHBOARD_HTML
    assert "historical research only and never controls live predictions" in DASHBOARD_HTML
    # DASHBOARD_HTML is produced by a Python triple-quoted string. JavaScript
    # newline delimiters must retain a backslash until the browser parses them.
    assert DASHBOARD_HTML.count('.join("\\n")') >= 2


def test_checkpoint_comparison_endpoint_reports_empty_verified_cohort(monkeypatch):
    from app import main

    calls = []

    def empty_rows():
        calls.append("read")
        return []

    monkeypatch.setattr(main.ledger, "get_checkpoint_comparison_rows", empty_rows)
    response = TestClient(main.app).get("/api/checkpoints/backtest")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "NO_VERIFIED_CHECKPOINT_DATA"
    assert payload["settlement_source"] == "KALSHI_VERIFIED"
    assert payload["accepted_verified_records"] == 0
    assert payload["matched_core_cohort"]["matched_contracts"] == 0
    assert payload["available_checkpoint_metrics"]["SETTLEMENT_2M"]["directional_accuracy_pct"] is None
    assert calls == ["read"]
def test_dashboard_exposes_radar_persistence_and_raw_control_diagnostics():
    from app.main import DASHBOARD_HTML

    assert 'id="radar-leader-stability"' in DASHBOARD_HTML
    assert 'id="radar-control-stability"' in DASHBOARD_HTML
    assert 'id="radar-raw-control-margin"' in DASHBOARD_HTML
    assert "provisional_stability_state" in DASHBOARD_HTML
    assert "control_stability_state" in DASHBOARD_HTML
    assert "raw_control_margin" in DASHBOARD_HTML


def test_confirmed_opposing_radar_reversal_withholds_final_action_without_rewriting_probability():
    from app.engines import FinalDecisionEngine
    from app.models import EarlyPredictionReport, RadarLeadershipReport, WeaknessReport

    now = 1_000_000.0
    contract = _contract(open_timestamp=now - 100.0, seconds_remaining=800.0)
    evidence = EvidenceEngine().analyze(
        now, 90010.0, contract, [], _observed_price_bars(now, 90010.0), [], [],
        official_brti_price=90030.0, official_brti_age_sec=0.5,
    )
    weakness = WeaknessReport(weakness_score=0.0)
    regime = RegimeReport(
        regime=MarketRegime.STABLE,
        volatility_percentile=0.0,
        chop_index=0.0,
        min_confidence_required=0.0,
        explanation="test",
    )
    early = EarlyPredictionReport(
        active_window=False, signal=Signal.WAIT, confidence=50.0,
        up_prob=0.5, down_prob=0.5, rationale="test",
    )
    forecast = ForecastEngine().forecast(
        evidence, weakness, contract, inputs_fresh=True
    )
    engine = FinalDecisionEngine()
    initial = engine.decide(
        evidence, weakness, regime, early, contract,
        {"evidence": 1.0, "early": 1.0},
        forecast=forecast,
        inputs_fresh=True,
    )
    assert initial.directional_signal in (Signal.UP, Signal.DOWN)

    # Isolate the arbitration contract: both core engines have a directional
    # vote, and the confirmed radar reversal is deliberately set opposite.
    core_direction = initial.directional_signal
    evidence = evidence.copy(update={"signal": core_direction})
    forecast = forecast.copy(update={"signal": core_direction})
    baseline = engine.decide(
        evidence, weakness, regime, early, contract,
        {"evidence": 1.0, "early": 1.0},
        forecast=forecast,
        inputs_fresh=True,
    )
    assert baseline.signal == core_direction

    opposing_side = Signal.DOWN if core_direction == Signal.UP else Signal.UP
    confirmed_reversal = RadarLeadershipReport(
        status="READY",
        effective_control=opposing_side,
        control_margin=0.0,
        reversal_confirmed=True,
        absorption_state="CONFIRMED_REVERSAL",
        evidence_quality=0.90,
    )
    guarded = engine.decide(
        evidence, weakness, regime, early, contract,
        {"evidence": 1.0, "early": 1.0},
        forecast=forecast,
        inputs_fresh=True,
        radar_leadership=confirmed_reversal,
    )

    # Confirmed opposite radar control must withhold the actionable verdict.
    assert guarded.signal == Signal.WAIT
    assert guarded.agreement_status == "CONTROL_CONFLICT"
    # The veto must not rewrite the independent probability calculation.
    assert guarded.up_probability == baseline.up_probability
    assert guarded.down_probability == baseline.down_probability
    assert guarded.directional_signal == baseline.directional_signal


def test_prediction_observation_preserves_official_brti_source_and_receipt_timing(monkeypatch):
    from app.orchestrator import PredictorOrchestrator

    now = time.time()
    contract = _contract(
        open_timestamp=now - 10.0,
        close_timestamp=now + 590.0,
        seconds_remaining=590.0,
    )
    hub = MarketDataHub()
    hub.ingest_trade(now, 90010.0, 0.2, False, "BINANCE_SPOT")
    hub.ingest_book(now, [(90009.0, 2.0)], [(90011.0, 2.0)], source="BINANCE_SPOT")
    hub.kalshi_contract = contract
    hub.last_kalshi_ts = now
    hub.brti_status = "LIVE"
    hub.official_brti_price = 90010.0
    hub.last_brti_ts = now - 0.5
    hub.last_brti_received_ts = now - 0.2

    ledger = PredictionLedger()
    captured = {}
    monkeypatch.setattr(
        ledger, "record_prediction_observation",
        lambda **kwargs: captured.update(kwargs),
    )
    monkeypatch.setattr(ledger, "record_multi_exchange_reference", lambda **kwargs: None)

    snapshot = PredictorOrchestrator(hub, ledger).evaluate_once(
        now=now, record_to_db=True
    )

    assert snapshot is not None
    eligibility = captured["payload"]["input_eligibility"]
    assert eligibility["brti_source_timestamp_epoch"] == pytest.approx(now - 0.5)
    assert eligibility["brti_received_timestamp_epoch"] == pytest.approx(now - 0.2)
    assert eligibility["brti_age_seconds"] == pytest.approx(0.5)
    assert eligibility["brti_source_to_receipt_delay_seconds"] == pytest.approx(0.3)

    # The immutable 10-minute checkpoint must preserve the same source/receipt
    # timing evidence; otherwise its historical replay cannot validate BRTI age.
    checkpoints = ledger.get_checkpoint_predictions(contract_ticker=contract.ticker)
    primary = next(row for row in checkpoints if row["checkpoint_type"] == "PRIMARY_10M")
    input_health = primary["payload"]["input_health"]
    assert input_health["brti_source_timestamp_epoch"] == pytest.approx(now - 0.5)
    assert input_health["brti_received_timestamp_epoch"] == pytest.approx(now - 0.2)
    assert input_health["brti_source_to_receipt_delay_seconds"] == pytest.approx(0.3)


def test_forecast_and_early_scoreboard_require_verified_kalshi_contracts():
    ledger = PredictionLedger()
    baseline = ledger.get_scoreboard()
    timestamp_iso = "2026-11-17 00:00:00 UTC"
    epoch_ts = 1794873600.0
    valid_verified = _kalshi_test_ticker()
    valid_proxy = _kalshi_test_ticker()
    malformed_verified = _kalshi_test_ticker().rsplit("-", 1)[0] + "-XX"

    def add_records(ticker):
        ledger.record_forecast_lock({
            "contract_ticker": ticker, "timestamp_iso": timestamp_iso,
            "epoch_ts": epoch_ts, "signal": "UP", "confidence": 75.0,
            "up_prob": 0.75, "down_prob": 0.25,
            "forecast_mode": "OFFICIAL_BRTI", "strike_price": 90000.0,
            "btc_price_at_lock": 90010.0,
        })
        ledger.record_early_engine_checkpoint(
            contract_ticker=ticker, timestamp_iso=timestamp_iso,
            epoch_ts=epoch_ts, seconds_remaining=600.0,
            strike_price=90000.0, signal="UP", confidence=75.0,
            up_prob=0.75, down_prob=0.25,
        )

    for ticker in (valid_verified, valid_proxy, malformed_verified):
        add_records(ticker)

    ledger.settle_contract(valid_verified, 90020.0, official_result="UP",
                           settlement_source="KALSHI_VERIFIED")
    ledger.settle_contract(valid_proxy, 90020.0, official_result=None,
                           settlement_source="SPOT_CLOSE_PROXY")
    ledger.settle_contract(malformed_verified, 90020.0, official_result="UP",
                           settlement_source="KALSHI_VERIFIED")

    # Simulate legacy proxy-graded rows to prove source and ticker filters both apply.
    with ledger._connection() as conn:
        conn.execute(
            """UPDATE early_engine_checkpoints
               SET settled = 1, settlement_source = 'SPOT_CLOSE_PROXY',
                   settlement_price = 90020.0, actual_outcome = 'UP', won = 1
               WHERE contract_ticker = ?""", (valid_proxy,),
        )
        conn.execute(
            """UPDATE early_engine_checkpoints
               SET settled = 1, settlement_source = 'KALSHI_VERIFIED',
                   settlement_price = 90020.0, actual_outcome = 'UP', won = 1
               WHERE contract_ticker = ?""", (malformed_verified,),
        )

    scoreboard = ledger.get_scoreboard()
    assert scoreboard.forecast_scored - baseline.forecast_scored == 1
    assert scoreboard.forecast_brti_scored - baseline.forecast_brti_scored == 1
    assert scoreboard.early_checkpoint_scored - baseline.early_checkpoint_scored == 1
    assert scoreboard.early_checkpoint_wins - baseline.early_checkpoint_wins == 1
