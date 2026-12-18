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
    ticker = "KXBTC15M-26NOV301910-00"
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
    ticker = f"KXBTC15M-20NOV261213-{uuid.uuid4().int % 100:02d}"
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

    # A verified label alone must not admit a malformed/non-exchange ticker.
    malformed_ticker = "KXBTC15M-BT-MALFORMED"
    malformed_payload = {
        "contract": {"ticker": malformed_ticker},
        "final": {"signal": "UP"},
    }
    ledger.record_prediction_observation(
        malformed_ticker, epoch_ts=1795176003.0,
        seconds_remaining=297.0, payload=malformed_payload,
    )
    ledger.settle_contract(
        malformed_ticker, settlement_price=None,
        official_result="UP", settlement_source="KALSHI_VERIFIED",
    )
    rows = ledger.get_engine_observation_backtest_rows()
    assert all(row["contract_ticker"] != malformed_ticker for row in rows)


def test_postgres_verified_settlement_includes_contract_without_directional_lock():
    ticker = "KXBTC15M-26NOV301911-00"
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


def test_postgres_two_minute_settlement_checkpoint_is_immutable_and_kalshi_graded():
    ticker = f"KXBTC15M-20NOV261213-{uuid.uuid4().int % 100:02d}"
    ledger = PredictionLedger()
    prediction = PredictionRecord(
        contract_ticker=ticker,
        timestamp_iso="2026-11-20 12:00:00 UTC",
        epoch_ts=1795176000.0,
        strike_price=90000.0,
        btc_price_at_pred=89990.0,
        seconds_remaining=120.0,
        main_signal=Signal.DOWN,
        early_signal=Signal.DOWN,
        final_signal=Signal.DOWN,
        confidence=74.0,
        up_prob=0.26,
        down_prob=0.74,
        regime=MarketRegime.STABLE,
    )
    ledger.record_prediction(prediction)

    initial = dict(
        contract_ticker=ticker,
        checkpoint_type="SETTLEMENT_2M",
        timestamp_iso="2026-11-20 12:13:00 UTC",
        epoch_ts=1795176780.0,
        strike_price=90000.0,
        btc_price_at_pred=89990.0,
        seconds_remaining=120.0,
        signal="DOWN",
        confidence=74.0,
        up_prob=0.26,
        down_prob=0.74,
        status="RESEARCH_CAPTURED",
        rationale="Evidence-qualified two-minute settlement forecast.",
        payload={
            "settlement_2m_evidence_v1": {
                "forecast_source": "FINAL_DECISION_DIRECTIONAL_SIGNAL",
                "forecast_direction": "DOWN",
                "kalshi_role": "COMPARISON_ONLY_NOT_A_DIRECTION_INPUT",
            }
        },
    )
    first = ledger.record_checkpoint_prediction(**initial)
    second = ledger.record_checkpoint_prediction(**{
        **initial,
        "signal": "UP",
        "confidence": 99.0,
        "up_prob": 0.99,
        "down_prob": 0.01,
    })
    assert first["signal"] == second["signal"] == "DOWN"
    assert second["confidence"] == 74.0

    assert ledger.settle_contract(
        ticker,
        settlement_price=90010.0,
        official_result="UP",
        settlement_source="KALSHI_VERIFIED",
    ) == 1

    settled = next(
        row for row in ledger.get_checkpoint_predictions(ticker, limit=10)
        if row["checkpoint_type"] == "SETTLEMENT_2M"
    )
    assert settled["settled"] is True
    assert settled["actual_outcome"] == "UP"
    assert settled["won"] is False
    assert settled["settlement_source"] == "KALSHI_VERIFIED"
    score = next(
        row for row in ledger.get_checkpoint_scoreboard()
        if row["checkpoint_type"] == "SETTLEMENT_2M"
    )
    assert score["wins"] == 0
    assert score["losses"] == 1
    assert score["accuracy_pct"] == 0.0


def test_postgres_checkpoint_comparison_query_returns_only_verified_official_rows():
    ticker = f"KXBTC15M-20NOV261214-{uuid.uuid4().int % 100:02d}"
    ledger = PredictionLedger()
    common = dict(
        contract_ticker=ticker,
        timestamp_iso="2026-11-20 12:00:00 UTC",
        epoch_ts=1795176000.0,
        strike_price=90000.0,
        btc_price_at_pred=90010.0,
        confidence=75.0,
        up_prob=0.75,
        down_prob=0.25,
        status="LOCKED",
        rationale="verified checkpoint comparison query test",
    )
    for checkpoint_type, seconds, signal in (
        ("PRIMARY_10M", 600.0, "UP"),
        ("CONFIRM_7M", 420.0, "DOWN"),
        ("BACKUP_5M", 300.0, "UP"),
        ("SETTLEMENT_2M", 120.0, "UP"),
    ):
        ledger.record_checkpoint_prediction(
            **{
                **common,
                "checkpoint_type": checkpoint_type,
                "seconds_remaining": seconds,
                "signal": signal,
                "payload": {
                    "capture_target_seconds": seconds,
                    "late_capture": False,
                    "settlement_2m_evidence_v1": {
                        "late_capture": False,
                        "captured_seconds_remaining": seconds,
                        "capture_target_seconds": 120.0,
                    } if checkpoint_type == "SETTLEMENT_2M" else {},
                },
            }
        )

    ledger.settle_contract(
        ticker,
        settlement_price=90020.0,
        official_result="UP",
        settlement_source="KALSHI_VERIFIED",
    )

    rows = [
        row for row in ledger.get_checkpoint_comparison_rows()
        if row["contract_ticker"] == ticker
    ]
    assert {row["checkpoint_type"] for row in rows} == {
        "PRIMARY_10M", "CONFIRM_7M", "BACKUP_5M", "SETTLEMENT_2M"
    }
    assert all(row["settlement_source"] == "KALSHI_VERIFIED" for row in rows)
    assert all(row["actual_outcome"] == "UP" for row in rows)
    settlement_row = next(row for row in rows if row["checkpoint_type"] == "SETTLEMENT_2M")
    assert '"late_capture": false' in settlement_row["payload_json"]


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



def test_checkpoint_scoreboard_requires_verified_settlement_and_upgrades_proxy_grade():
    ticker = "KXBTC15M-26DEC021200-00"
    ledger = PredictionLedger()
    ledger.record_checkpoint_prediction(
        contract_ticker=ticker,
        checkpoint_type="PRIMARY_10M",
        timestamp_iso="2026-12-02 12:00:00 UTC",
        epoch_ts=1796212800.0,
        strike_price=90000.0,
        btc_price_at_pred=90010.0,
        seconds_remaining=600.0,
        signal="UP",
        confidence=70.0,
        up_prob=0.70,
        down_prob=0.30,
        status="LOCKED",
        rationale="immutable checkpoint for settlement-grade test",
    )

    # Proxy grading is visible in the ledger but excluded from official metrics.
    ledger.settle_contract(
        ticker, settlement_price=90020.0,
        official_result="UP", settlement_source="SPOT_CLOSE_PROXY",
    )
    proxy_row = next(row for row in ledger.get_checkpoint_predictions(ticker)
                      if row["checkpoint_type"] == "PRIMARY_10M")
    assert proxy_row["settled"] is True
    assert proxy_row["settlement_source"] == "SPOT_CLOSE_PROXY"

    score = next(row for row in ledger.get_checkpoint_scoreboard()
                 if row["checkpoint_type"] == "PRIMARY_10M")
    assert score["verified_scored"] == 0
    assert score["wins"] == 0 and score["losses"] == 0
    assert score["pending"] >= 1
    assert score["unverified_settled"] >= 1

    # Verified settlement upgrades settlement metadata and scores the
    # original immutable checkpoint.
    ledger.settle_contract(
        ticker, settlement_price=89990.0,
        official_result="DOWN", settlement_source="KALSHI_VERIFIED",
    )
    checkpoint = next(row for row in ledger.get_checkpoint_predictions(ticker)
                      if row["checkpoint_type"] == "PRIMARY_10M")
    assert checkpoint["signal"] == "UP"
    assert checkpoint["up_prob"] == pytest.approx(0.70)
    assert checkpoint["actual_outcome"] == "DOWN"
    assert checkpoint["settlement_source"] == "KALSHI_VERIFIED"
    assert checkpoint["won"] is False

    score = next(row for row in ledger.get_checkpoint_scoreboard()
                 if row["checkpoint_type"] == "PRIMARY_10M")
    assert score["verified_scored"] == 1
    assert score["wins"] == 0 and score["losses"] == 1
    assert score["accuracy_pct"] == 0.0
    assert score["brier_score"] == pytest.approx(0.49)


def test_checkpoint_shadow_scoreboard_grades_only_kalshi_verified_candidate(tmp_path):
    ticker = "KXBTC15M-26DEC021200-01"
    ledger = PredictionLedger()
    candidate_payload = {
        "checkpoint_shadow_candidate_v1": {
            "policy_id": "CHECKPOINT_SHADOW_GUARD_V1",
            "shadow_only": True,
            "eligible": True,
            "signal": "UP",
            "source_signal": "UP",
            "confidence": 70.0,
            "confidence_floor": 65.0,
            "reasons": [],
        }
    }
    ledger.record_checkpoint_prediction(
        contract_ticker=ticker,
        checkpoint_type="PRIMARY_10M",
        timestamp_iso="2026-12-02 12:00:00 UTC",
        epoch_ts=1796212800.0,
        strike_price=90000.0,
        btc_price_at_pred=90010.0,
        seconds_remaining=600.0,
        signal="UP",
        confidence=70.0,
        up_prob=0.70,
        down_prob=0.30,
        status="LOCKED",
        rationale="shadow scoreboard source test",
        payload=candidate_payload,
    )

    ledger.settle_contract(
        ticker, settlement_price=90020.0,
        official_result="UP", settlement_source="SPOT_CLOSE_PROXY",
    )
    score = next(
        row for row in ledger.get_checkpoint_scoreboard()
        if row["checkpoint_type"] == "PRIMARY_10M"
    )
    assert score["shadow_policy_observed"] >= 1
    assert score["shadow_eligible"] >= 1
    assert score["shadow_pending"] >= 1
    assert score["shadow_scored"] == 0
    assert score["shadow_accuracy_pct"] is None

    ledger.settle_contract(
        ticker, settlement_price=89990.0,
        official_result="DOWN", settlement_source="KALSHI_VERIFIED",
    )

    # A malformed ticker with a KALSHI_VERIFIED label must not enter the
    # official checkpoint or shadow accuracy totals.
    noncanonical_ticker = "KXBTC15M-SHADOW-FAKE"
    ledger.record_checkpoint_prediction(
        contract_ticker=noncanonical_ticker,
        checkpoint_type="PRIMARY_10M",
        timestamp_iso="2026-12-02 12:00:01 UTC",
        epoch_ts=1796212801.0,
        strike_price=90000.0,
        btc_price_at_pred=90010.0,
        seconds_remaining=599.0,
        signal="UP",
        confidence=90.0,
        up_prob=0.90,
        down_prob=0.10,
        status="LOCKED",
        rationale="malformed ticker must be excluded",
        payload=candidate_payload,
    )
    ledger.settle_contract(
        noncanonical_ticker, settlement_price=90020.0,
        official_result="UP", settlement_source="KALSHI_VERIFIED",
    )
    score = next(
        row for row in ledger.get_checkpoint_scoreboard()
        if row["checkpoint_type"] == "PRIMARY_10M"
    )
    assert score["verified_scored"] == 1
    assert score["shadow_policy_observed"] == 1
    assert score["shadow_eligible"] == 1
    assert score["shadow_scored"] == 1
    assert score["shadow_wins"] == 0
    assert score["shadow_losses"] == 1
    assert score["shadow_accuracy_pct"] == 0.0


def test_checkpoint_scoreboard_cache_avoids_repeated_database_aggregate(monkeypatch):
    ledger = PredictionLedger()
    first = ledger.get_checkpoint_scoreboard()

    def unexpected_connection(*args, **kwargs):
        raise AssertionError("checkpoint scoreboard should be served from its short cache")

    monkeypatch.setattr(ledger, "_connection", unexpected_connection)
    second = ledger.get_checkpoint_scoreboard()
    assert second == first


def test_settlement_batches_multiple_absorption_and_radar_observations():
    ledger = PredictionLedger()
    ticker = f"KXBTC15M-BATCH-{uuid.uuid4().hex}"
    base_epoch = 1795176000.0
    count = 25

    for index in range(count):
        epoch_ts = base_epoch + index * 10.0
        seconds_remaining = float(count - index)
        ledger.record_absorption_reversal_observation(
            ticker,
            epoch_ts=epoch_ts,
            seconds_remaining=seconds_remaining,
            strike_price=100.0,
            classification="ABSORPTION_TEST",
            signal="UP",
            strength=70.0,
            confidence=75.0,
            reversal_confirmed=False,
            payload={"test_index": index},
        )
        ledger.record_settlement_win_radar_observation(
            ticker,
            epoch_ts=epoch_ts,
            seconds_remaining=seconds_remaining,
            strike_price=100.0,
            brti_price=100.0,
            up_probability=0.8,
            down_probability=0.2,
            signal="UP",
            evidence_quality=0.8,
            status="ACTIVE",
            payload={"test_index": index},
        )

    assert ledger.settle_contract(
        ticker,
        settlement_price=100.5,
        settlement_source="SPOT_CLOSE_PROXY",
    ) == 0

    with ledger._connection() as conn:
        absorption = conn.execute(
            "SELECT COUNT(*) AS total, COUNT(*) FILTER (WHERE settled=1 AND actual_outcome='UP' AND direction_correct=1) AS graded FROM absorption_reversal_observations WHERE contract_ticker=?",
            (ticker,),
        ).fetchone()
        radar = conn.execute(
            "SELECT COUNT(*) AS total, COUNT(*) FILTER (WHERE settled=1 AND actual_outcome='UP' AND direction_correct=1 AND ABS(brier_score - 0.04) < 0.000001) AS graded FROM settlement_win_radar_observations WHERE contract_ticker=?",
            (ticker,),
        ).fetchone()

    assert int(absorption["total"]) == count
    assert int(absorption["graded"]) == count
    assert int(radar["total"]) == count
    assert int(radar["graded"]) == count
