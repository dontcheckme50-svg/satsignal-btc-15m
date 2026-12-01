import os
import uuid

import pytest

from app.database import PredictionLedger
from app.models import MarketRegime, PredictionRecord, Signal, TradeRecord


pytestmark = pytest.mark.skipif(
    not os.getenv("DATABASE_URL"),
    reason="PostgreSQL integration runs in the dedicated CI service job",
)


def test_postgres_ledger_lock_settlement_and_scoreboard():
    ticker = "KXBTC15M-PG-" + uuid.uuid4().hex[:12]
    ledger = PredictionLedger()
    prediction = PredictionRecord(
        contract_ticker=ticker,
        timestamp_iso="2026-11-20 12:00:00 UTC",
        epoch_ts=1795176000.0,
        strike_price=90000.0,
        btc_price_at_pred=90010.0,
        seconds_remaining=300.0,
        main_signal=Signal.UP,
        early_signal=Signal.UP,
        final_signal=Signal.UP,
        confidence=75.0,
        up_prob=0.75,
        down_prob=0.25,
        regime=MarketRegime.STABLE,
        brti_cohort="ALIGNED",
        brti_side_at_lock="UP",
        spot_side_at_lock="UP",
    )
    first_id = ledger.record_prediction(prediction)
    assert first_id > 0
    assert ledger.record_prediction(prediction) == first_id
    assert ledger.has_official_prediction_lock(ticker)

    ledger.record_prediction_observation(
        ticker, epoch_ts=1795176001.0, seconds_remaining=299.0,
        payload={"signal": "UP", "source": "postgres-integration"},
    )
    observations = ledger.get_recent_prediction_observations(10, ticker)
    assert len(observations) == 1
    assert observations[0]["payload"]["signal"] == "UP"

    ledger.record_trade(TradeRecord(
        mode="paper",
        contract_ticker=ticker,
        timestamp_iso="2026-11-20 12:00:00 UTC",
        side="YES",
        contracts=1,
        entry_price=0.20,
        quote_source="KALSHI_LIVE_BOOK",
        fee_paid=0.01,
        fair_prob_at_entry=0.75,
        net_edge=0.54,
        status="OPEN",
        notes="PostgreSQL integration test",
    ))
    assert ticker in ledger.get_unsettled_contract_tickers()
    assert ledger.count_trades_for_ticker(ticker) == 1
    assert ledger.count_open_contracts_for_ticker(ticker) == 1

    assert ledger.settle_contract(
        ticker, settlement_price=90020.0,
        official_result="UP", settlement_source="KALSHI_VERIFIED",
    ) == 1
    assert ledger.settle_contract(
        ticker, settlement_price=90020.0,
        official_result="UP", settlement_source="KALSHI_VERIFIED",
    ) == 0

    scoreboard = ledger.get_scoreboard()
    assert scoreboard.total_predictions >= 1
    assert scoreboard.total_settled >= 1
    assert scoreboard.final_wins >= 1
    assert any(item.contract_ticker == ticker for item in ledger.get_recent_predictions(100))
    assert any(item.contract_ticker == ticker for item in ledger.get_recent_trades(100))
    assert ticker not in ledger.get_unsettled_contract_tickers()
    assert ledger.count_open_contracts_for_ticker(ticker) == 0
    storage_health = ledger.get_storage_health()
    assert storage_health["storage_type"] == "POSTGRESQL"
    assert storage_health["status"] == "HEALTHY"
    assert storage_health["connection_check"] == "ok"
    assert storage_health["integrity_check"] == "not_applicable"



def test_postgres_engine_backtest_rows_join_only_verified_official_settlements():
    ticker = "KXBTC15M-BT-" + uuid.uuid4().hex[:12]
    ledger = PredictionLedger()
    close_ts = 1795176300.0
    prediction = PredictionRecord(
        contract_ticker=ticker,
        timestamp_iso="2026-11-20 12:00:00 UTC",
        epoch_ts=1795176000.0,
        strike_price=90000.0,
        btc_price_at_pred=90010.0,
        seconds_remaining=300.0,
        main_signal=Signal.UP,
        early_signal=Signal.UP,
        final_signal=Signal.UP,
        confidence=75.0,
        up_prob=0.75,
        down_prob=0.25,
        regime=MarketRegime.STABLE,
    )
    ledger.record_prediction(prediction)
    payload = {
        "contract": {
            "ticker": ticker,
            "is_official_kalshi": True,
            "strike_source": "KALSHI_OFFICIAL",
            "open_timestamp": close_ts - 900.0,
            "close_timestamp": close_ts,
            "strike_price": 90000.0,
        },
        "evidence": {"signal": "UP", "evidence_families": {}},
        "weakness": {"family_quality": {}},
        "regime": {"regime": "STABLE MARKET"},
        "early": {"signal": "UP", "up_prob": 0.7},
        "forecast": {"signal": "UP", "model_signal": "UP", "up_probability": 0.7},
        "final": {"signal": "UP", "up_probability": 0.7},
    }
    ledger.record_prediction_observation(
        ticker, epoch_ts=1795176001.0, seconds_remaining=299.0,
        payload=payload,
    )
    # Every periodic snapshot for the contract must remain available to the
    # retrospective evaluator, including observations before the official lock.
    ledger.record_prediction_observation(
        ticker, epoch_ts=1795176002.0, seconds_remaining=298.0,
        payload={**payload, "evidence": {"signal": "DOWN", "evidence_families": {}}},
    )
    assert ledger.settle_contract(
        ticker, settlement_price=90020.0,
        official_result="UP", settlement_source="KALSHI_VERIFIED",
    ) == 1

    # Simulate a contract settled before the verified-settlement registry
    # existed. The legacy official prediction row must remain a valid source.
    with ledger._connection(immediate=True) as conn:
        conn.execute(
            "DELETE FROM verified_contract_settlements WHERE contract_ticker = ?",
            (ticker,),
        )

    rows = ledger.get_engine_observation_backtest_rows()
    matching = [row for row in rows if row["contract_ticker"] == ticker]
    assert len(matching) == 2
    assert [row["seconds_remaining"] for row in matching] == [299.0, 298.0]
    assert all(row["settlement_source"] == "KALSHI_VERIFIED" for row in matching)
    assert all(row["actual_outcome"] == "UP" for row in matching)
    assert all(row["locked_strike_price"] == 90000.0 for row in matching)
    assert all(row["payload"]["contract"]["ticker"] == ticker for row in matching)


def test_postgres_verified_settlement_includes_contract_without_directional_lock():
    ticker = "KXBTC15M-WAIT-" + uuid.uuid4().hex[:12]
    ledger = PredictionLedger()
    close_ts = 1795176300.0
    payload = {
        "contract": {
            "ticker": ticker,
            "is_official_kalshi": True,
            "strike_source": "KALSHI_OFFICIAL",
            "open_timestamp": close_ts - 900.0,
            "close_timestamp": close_ts,
            "strike_price": 90000.0,
        },
        "evidence": {"signal": "WAIT", "evidence_families": {}},
        "forecast": {"signal": "WAIT", "model_signal": "WAIT"},
        "final": {"signal": "WAIT"},
    }
    ledger.record_prediction_observation(
        ticker, epoch_ts=1795176001.0, seconds_remaining=299.0,
        payload=payload,
    )

    # Observation-only contracts must enter official settlement reconciliation.
    assert ticker in ledger.get_unsettled_contract_tickers()
    # No directional prediction lock exists, so no scoreboard row is graded.
    assert ledger.settle_contract(
        ticker, settlement_price=None,
        official_result="UP", settlement_source="KALSHI_VERIFIED",
    ) == 0

    rows = [row for row in ledger.get_engine_observation_backtest_rows()
            if row["contract_ticker"] == ticker]
    assert len(rows) == 1
    assert rows[0]["actual_outcome"] == "UP"
    assert rows[0]["settlement_source"] == "KALSHI_VERIFIED"
    assert rows[0]["payload"]["final"]["signal"] == "WAIT"

    # Verified contract outcomes are first-write-wins and cannot be overwritten.
    ledger.settle_contract(
        ticker, settlement_price=None,
        official_result="DOWN", settlement_source="KALSHI_VERIFIED",
    )
    rows = [row for row in ledger.get_engine_observation_backtest_rows()
            if row["contract_ticker"] == ticker]
    assert len(rows) == 1
    assert rows[0]["actual_outcome"] == "UP"


def test_postgres_contract_scoped_locks_are_first_write_wins_under_concurrency():
    from concurrent.futures import ThreadPoolExecutor

    ticker = "KXBTC15M-IMM-" + uuid.uuid4().hex[:12]
    ledger = PredictionLedger()

    def write_forecast(index):
        signal = "UP" if index % 2 == 0 else "DOWN"
        up_prob = 0.8 if signal == "UP" else 0.2
        return ledger.record_forecast_lock({
            "contract_ticker": ticker,
            "timestamp_iso": f"2026-11-20 12:00:{index:02d} UTC",
            "epoch_ts": 1795176000.0 + index,
            "signal": signal,
            "confidence": 80.0,
            "up_prob": up_prob,
            "down_prob": 1.0 - up_prob,
            "forecast_mode": "OFFICIAL_BRTI",
            "kalshi_yes_probability": 0.7,
            "strike_price": 90000.0,
            "btc_price_at_lock": 90010.0,
        })

    with ThreadPoolExecutor(max_workers=8) as pool:
        forecast_rows = list(pool.map(write_forecast, range(8)))

    stored_forecast = ledger.get_forecast_lock(ticker)
    assert stored_forecast is not None
    assert stored_forecast["signal"] in ("UP", "DOWN")
    assert all(row["signal"] == stored_forecast["signal"] for row in forecast_rows)
    assert all(row["timestamp_iso"] == stored_forecast["timestamp_iso"] for row in forecast_rows)

    def write_checkpoint(index):
        signal = "UP" if index % 2 == 0 else "DOWN"
        up_prob = 0.75 if signal == "UP" else 0.25
        return ledger.record_checkpoint_prediction(
            contract_ticker=ticker,
            checkpoint_type="PRIMARY_10M",
            timestamp_iso=f"2026-11-20 12:00:{index:02d} UTC",
            epoch_ts=1795176000.0 + index,
            strike_price=90000.0,
            btc_price_at_pred=90010.0 + index,
            seconds_remaining=600.0,
            signal=signal,
            confidence=75.0,
            up_prob=up_prob,
            down_prob=1.0 - up_prob,
            status="LOCKED",
            rationale=f"concurrent candidate {index}",
            payload={"candidate": index},
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        checkpoint_rows = list(pool.map(write_checkpoint, range(8)))

    stored_checkpoint = ledger.get_checkpoint_predictions(ticker, limit=10)
    assert len([row for row in stored_checkpoint if row["checkpoint_type"] == "PRIMARY_10M"]) == 1
    first_checkpoint = next(row for row in stored_checkpoint if row["checkpoint_type"] == "PRIMARY_10M")
    assert all(row["id"] == first_checkpoint["id"] for row in checkpoint_rows)
    assert all(row["signal"] == first_checkpoint["signal"] for row in checkpoint_rows)
    assert all(row["payload"] == first_checkpoint["payload"] for row in checkpoint_rows)


def test_postgres_settlement_grades_all_research_records_once():
    ticker = "KXBTC15M-GRADE-" + uuid.uuid4().hex[:12]
    ledger = PredictionLedger()
    prediction = PredictionRecord(
        contract_ticker=ticker,
        timestamp_iso="2026-11-20 12:00:00 UTC",
        epoch_ts=1795176000.0,
        strike_price=90000.0,
        btc_price_at_pred=90010.0,
        seconds_remaining=300.0,
        main_signal=Signal.UP,
        early_signal=Signal.UP,
        final_signal=Signal.UP,
        confidence=75.0,
        up_prob=0.75,
        down_prob=0.25,
        regime=MarketRegime.STABLE,
    )
    ledger.record_prediction(prediction)
    ledger.record_forecast_lock({
        "contract_ticker": ticker,
        "timestamp_iso": "2026-11-20 12:00:00 UTC",
        "epoch_ts": 1795176000.0,
        "signal": "UP",
        "confidence": 75.0,
        "up_prob": 0.75,
        "down_prob": 0.25,
        "forecast_mode": "OFFICIAL_BRTI",
        "kalshi_yes_probability": 0.7,
        "strike_price": 90000.0,
        "btc_price_at_lock": 90010.0,
    })
    ledger.record_checkpoint_prediction(
        contract_ticker=ticker,
        checkpoint_type="PRIMARY_10M",
        timestamp_iso="2026-11-20 12:00:00 UTC",
        epoch_ts=1795176000.0,
        strike_price=90000.0,
        btc_price_at_pred=90010.0,
        seconds_remaining=600.0,
        signal="UP",
        confidence=75.0,
        up_prob=0.75,
        down_prob=0.25,
        status="LOCKED",
    )
    ledger.record_absorption_reversal_observation(
        contract_ticker=ticker,
        epoch_ts=1795176010.0,
        seconds_remaining=290.0,
        strike_price=90000.0,
        classification="CONFIRMED_REVERSAL",
        signal="UP",
        strength=80.0,
        confidence=75.0,
        reversal_confirmed=True,
        payload={"diagnostic": "absorption"},
    )
    ledger.record_settlement_win_radar_observation(
        contract_ticker=ticker,
        epoch_ts=1795176020.0,
        seconds_remaining=280.0,
        strike_price=90000.0,
        brti_price=90010.0,
        up_probability=0.8,
        down_probability=0.2,
        signal="UP",
        evidence_quality=0.9,
        status="READY",
        payload={"diagnostic": "official_brti_radar"},
    )

    assert ledger.settle_contract(
        ticker, settlement_price=89990.0,
        official_result="DOWN", settlement_source="KALSHI_VERIFIED",
    ) == 1
    assert ledger.settle_contract(
        ticker, settlement_price=89990.0,
        official_result="DOWN", settlement_source="KALSHI_VERIFIED",
    ) == 0

    with ledger._connection() as conn:
        forecast = conn.execute(
            "SELECT signal, actual_outcome, won, settlement_source FROM forecast_locks WHERE contract_ticker = ?",
            (ticker,),
        ).fetchone()
        checkpoint = conn.execute(
            "SELECT signal, actual_outcome, won, settlement_source FROM checkpoint_predictions WHERE contract_ticker = ?",
            (ticker,),
        ).fetchone()
        absorption = conn.execute(
            "SELECT signal, actual_outcome, direction_correct, settlement_source FROM absorption_reversal_observations WHERE contract_ticker = ?",
            (ticker,),
        ).fetchone()
        radar = conn.execute(
            "SELECT signal, actual_outcome, direction_correct, brier_score, settlement_source FROM settlement_win_radar_observations WHERE contract_ticker = ?",
            (ticker,),
        ).fetchone()

    assert forecast["actual_outcome"] == "DOWN" and forecast["won"] == 0
    assert checkpoint["actual_outcome"] == "DOWN" and checkpoint["won"] == 0
    assert absorption["actual_outcome"] == "DOWN" and absorption["direction_correct"] == 0
    assert radar["actual_outcome"] == "DOWN" and radar["direction_correct"] == 0
    assert radar["brier_score"] == pytest.approx(0.64)
    assert all(row["settlement_source"] == "KALSHI_VERIFIED" for row in
               (forecast, checkpoint, absorption, radar))



def test_postgres_late_window_shadow_is_persisted_and_graded_only_by_official_result():
    ticker = "KXBTC15M-LATE-" + uuid.uuid4().hex[:12]
    ledger = PredictionLedger()
    observation_id = ledger.record_late_window_strategy_observation(
        contract_ticker=ticker,
        epoch_ts=1795176101.0,
        seconds_remaining=199.0,
        strike_price=90000.0,
        brti_price=90100.0,
        up_probability=0.82,
        down_probability=0.18,
        signal="UP",
        status="CANDIDATE",
        z_score=1.9,
        ask_price=0.70,
        gross_edge_before_fees=0.12,
        payload={"mode": "SHADOW_ONLY", "signal": "UP"},
    )
    assert observation_id > 0
    # Repeated cycle in the same 10-second bucket is idempotent.
    assert ledger.record_late_window_strategy_observation(
        contract_ticker=ticker,
        epoch_ts=1795176105.0,
        seconds_remaining=195.0,
        strike_price=90000.0,
        brti_price=90110.0,
        up_probability=0.83,
        down_probability=0.17,
        signal="UP",
        status="CANDIDATE",
        z_score=2.0,
        ask_price=0.71,
        gross_edge_before_fees=0.12,
        payload={"mode": "SHADOW_ONLY", "signal": "UP"},
    ) == observation_id
    history = ledger.get_late_window_strategy_history(10, ticker)
    assert len(history) == 1
    assert history[0]["settled"] == 0
    assert ticker in ledger.get_unsettled_contract_tickers()

    # Proxy/local settlement must not grade the shadow model.
    ledger.settle_contract(
        ticker, settlement_price=90050.0,
        official_result=None, settlement_source="SPOT_CLOSE_PROXY",
    )
    assert ledger.get_late_window_strategy_history(10, ticker)[0]["settled"] == 0
    assert ticker in ledger.get_unsettled_contract_tickers()

    # Only Kalshi's verified outcome is authoritative for this research score.
    ledger.settle_contract(
        ticker, settlement_price=None,
        official_result="UP", settlement_source="KALSHI_VERIFIED",
    )
    graded = ledger.get_late_window_strategy_history(10, ticker)[0]
    assert graded["settled"] == 1
    assert graded["settlement_source"] == "KALSHI_VERIFIED"
    assert graded["actual_outcome"] == "UP"
    assert graded["direction_correct"] == 1
    assert graded["brier_score"] == pytest.approx((0.82 - 1.0) ** 2)
    assert ticker not in ledger.get_unsettled_contract_tickers()
    stats = ledger.get_late_window_strategy_stats()
    assert stats["grading_source"] == "KALSHI_VERIFIED_ONLY"
    assert stats["verified_observations"] == 1
    assert stats["directional_calls"] == 1
    assert stats["graded_calls"] == 1
    assert stats["correct_calls"] == 1
    assert stats["accuracy_pct"] == 100.0
    assert stats["brier_score"] == pytest.approx((0.82 - 1.0) ** 2)


def test_postgres_late_window_observation_after_official_settlement_is_graded_immediately():
    ticker = "KXBTC15M-LATE-LATE-" + uuid.uuid4().hex[:12]
    ledger = PredictionLedger()

    # Settlement reconciliation may finish before a delayed research write arrives.
    assert ledger.settle_contract(
        ticker, settlement_price=None,
        official_result="DOWN", settlement_source="KALSHI_VERIFIED",
    ) == 0

    observation_id = ledger.record_late_window_strategy_observation(
        contract_ticker=ticker,
        epoch_ts=1795176201.0,
        seconds_remaining=99.0,
        strike_price=90000.0,
        brti_price=89900.0,
        up_probability=0.20,
        down_probability=0.80,
        signal="DOWN",
        status="CANDIDATE",
        z_score=-2.0,
        ask_price=0.70,
        gross_edge_before_fees=0.10,
        payload={"mode": "SHADOW_ONLY", "signal": "DOWN"},
    )
    rows = ledger.get_late_window_strategy_history(10, ticker)
    assert len(rows) == 1
    assert rows[0]["id"] == observation_id
    assert rows[0]["settled"] == 1
    assert rows[0]["settlement_source"] == "KALSHI_VERIFIED"
    assert rows[0]["actual_outcome"] == "DOWN"
    assert rows[0]["direction_correct"] == 1
    assert rows[0]["brier_score"] == pytest.approx((0.20 - 0.0) ** 2)
    assert ticker not in ledger.get_unsettled_contract_tickers()
