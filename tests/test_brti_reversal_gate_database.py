from uuid import uuid4

from app.database import PredictionLedger


def test_reversal_replay_loader_joins_exact_primary_checkpoint_and_verified_settlement():
    ledger = PredictionLedger()
    ticker = "KXBTC15M-REVERSAL-DB-" + uuid4().hex[:12]
    checkpoint_epoch = 1_796_106_900.8629084
    common = dict(
        contract_ticker=ticker,
        timestamp_iso="2027-01-15 08:00:00 UTC",
        epoch_ts=checkpoint_epoch,
        strike_price=90000.0,
        btc_price_at_pred=90010.0,
        seconds_remaining=600.0,
        signal="UP",
        confidence=72.0,
        up_prob=0.72,
        down_prob=0.28,
        status="LOCKED",
        rationale="immutable primary checkpoint",
        payload={"checkpoint_source": "test"},
    )
    ledger.record_checkpoint_prediction(
        checkpoint_type="PRIMARY_10M", **common
    )
    ledger.settle_contract(
        contract_ticker=ticker,
        settlement_price=None,
        official_result="DOWN",
        settlement_source="KALSHI_VERIFIED",
    )

    def observation_payload(evaluated_at_ts):
        return {
            "input_eligibility": {
                "official_brti_fresh": True,
                "evaluated_at_ts": evaluated_at_ts,
            },
            "settlement_win_radar": {
                "status": "READY",
                "brti_price": 89900.0,
                "strike_price": 90000.0,
            },
            "radar_leadership": {
                "reversal_confirmed": True,
                "effective_control": "DOWN",
            },
        }

    ledger.record_prediction_observation(
        ticker, checkpoint_epoch - 1.0, 601.0,
        observation_payload(checkpoint_epoch - 1.0),
    )
    ledger.record_prediction_observation(
        ticker, checkpoint_epoch + 30.0, 570.0,
        observation_payload(checkpoint_epoch + 30.0),
    )

    rows = [
        row for row in ledger.get_brti_reversal_gate_backtest_rows()
        if row["contract_ticker"] == ticker
    ]
    # The loader retains pre-checkpoint rows because the historical database
    # epoch may be rounded; the evaluator filters using the exact payload epoch.
    assert len(rows) == 2
    row = max(rows, key=lambda item: item["payload"]["input_eligibility"]["evaluated_at_ts"])
    assert row["primary_checkpoint_epoch_ts"] == checkpoint_epoch
    # Detect precision loss when PostgreSQL converts DOUBLE PRECISION to text.
    assert row["primary_checkpoint_epoch_ts"].hex() == checkpoint_epoch.hex()
    assert row["primary_checkpoint_signal"] == "UP"
    assert row["epoch_ts"] == checkpoint_epoch + 30.0
    assert row["settlement_source"] == "KALSHI_VERIFIED"
    assert row["actual_outcome"] == "DOWN"
    assert row["payload"]["radar_leadership"]["effective_control"] == "DOWN"
