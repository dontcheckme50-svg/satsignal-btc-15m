from uuid import uuid4

from app.database import PredictionLedger


def _record_raw_sample(ledger, ticker, epoch_ts, *, margin=-48.0, evidence_snapshot=None):
    return ledger.record_radar_leadership_raw_observation(
        contract_ticker=ticker,
        epoch_ts=epoch_ts,
        seconds_remaining=580.0,
        strike_price=90000.0,
        close_timestamp=epoch_ts + 580.0,
        radar_status="READY",
        raw_provisional_leader="DOWN",
        raw_leadership_state="REVERSAL_PENDING_DOWN",
        provisional_quality=0.82,
        raw_effective_control="DOWN",
        raw_control_margin=margin,
        evidence_quality=0.91,
        absorption_detected=False,
        reversal_confirmed=False,
        reversal_direction="WAIT",
        official_brti_fresh=True,
        official_brti_price=89900.0,
        evidence_snapshot=evidence_snapshot or {
            "live_price": 89950.0,
            "momentum_score": -0.42,
            "evidence_families": {
                "price_response": {
                    "signal": "DOWN",
                    "score": -0.42,
                    "quality": 0.88,
                    "evaluated_at": epoch_ts,
                }
            },
            "absorption": {"classification": "BUYER_ABSORPTION"},
        },
    )


def test_raw_radar_samples_are_one_per_second_and_join_only_verified_primary_settlements():
    ledger = PredictionLedger()
    ticker = "KXBTC15M-RAW-RADAR-" + uuid4().hex[:12]
    checkpoint_epoch = 1_796_106_900.8629084
    ledger.record_checkpoint_prediction(
        contract_ticker=ticker,
        checkpoint_type="PRIMARY_10M",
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
    ledger.settle_contract(
        contract_ticker=ticker,
        settlement_price=None,
        official_result="DOWN",
        settlement_source="KALSHI_VERIFIED",
    )

    assert _record_raw_sample(ledger, ticker, checkpoint_epoch + 10.2) is True
    # A second evaluation in the same Unix-second bucket must not overwrite
    # the first immutable observation.
    assert _record_raw_sample(ledger, ticker, checkpoint_epoch + 10.8, margin=-99.0) is False
    assert _record_raw_sample(ledger, ticker, checkpoint_epoch + 11.2) is True

    rows = [
        row for row in ledger.get_radar_leadership_replay_rows()
        if row["contract_ticker"] == ticker
    ]
    assert len(rows) == 2
    assert rows[0]["primary_checkpoint_epoch_ts"].hex() == checkpoint_epoch.hex()
    assert rows[0]["primary_checkpoint_signal"] == "UP"
    assert rows[0]["actual_outcome"] == "DOWN"
    assert rows[0]["settlement_source"] == "KALSHI_VERIFIED"
    assert rows[0]["raw_control_margin"] == -48.0
    assert rows[0]["raw_leadership_state"] == "REVERSAL_PENDING_DOWN"
    assert rows[0]["official_brti_fresh"] is True
    assert rows[0]["official_brti_price"] == 89900.0
    assert rows[0]["evidence_snapshot"]["live_price"] == 89950.0
    assert rows[0]["evidence_snapshot"]["momentum_score"] == -0.42
    assert rows[0]["evidence_snapshot"]["evidence_families"]["price_response"]["signal"] == "DOWN"
    assert rows[0]["evidence_snapshot"]["absorption"]["classification"] == "BUYER_ABSORPTION"

    # A raw sample without an immutable PRIMARY_10M checkpoint and verified
    # Kalshi settlement must not enter the replay cohort.
    unmatched_ticker = "KXBTC15M-RAW-UNMATCHED-" + uuid4().hex[:12]
    assert _record_raw_sample(
        ledger, unmatched_ticker, checkpoint_epoch + 12.2
    ) is True
    assert all(
        row["contract_ticker"] != unmatched_ticker
        for row in ledger.get_radar_leadership_replay_rows()
    )


def test_raw_radar_sample_rejects_fresh_brti_without_price():
    ledger = PredictionLedger()
    ticker = "KXBTC15M-RAW-RADAR-" + uuid4().hex[:12]
    try:
        # A fresh official-feed marker without its observed price is invalid.
        ledger.record_radar_leadership_raw_observation(
            contract_ticker=ticker,
            epoch_ts=1_796_106_901.0,
            seconds_remaining=580.0,
            strike_price=90000.0,
            close_timestamp=1_796_107_480.0,
            radar_status="READY",
            raw_provisional_leader="DOWN",
            raw_leadership_state="STABLE_DOWN",
            provisional_quality=0.8,
            raw_effective_control="DOWN",
            raw_control_margin=-30.0,
            evidence_quality=0.9,
            absorption_detected=False,
            reversal_confirmed=False,
            reversal_direction="WAIT",
            official_brti_fresh=True,
            official_brti_price=None,
        )
    except ValueError as exc:
        assert "Fresh official BRTI requires its observed price" in str(exc)
    else:
        raise AssertionError("Fresh official BRTI without a price must be rejected")



def test_raw_radar_evidence_snapshot_rejects_non_finite_values_and_oversize_payloads():
    ledger = PredictionLedger()
    ticker = "KXBTC15M-RAW-EVIDENCE-" + uuid4().hex[:12]
    base = {
        "contract_ticker": ticker,
        "epoch_ts": 1_796_106_901.0,
        "seconds_remaining": 580.0,
        "strike_price": 90000.0,
        "close_timestamp": 1_796_107_480.0,
        "radar_status": "READY",
        "raw_provisional_leader": "WAIT",
        "raw_leadership_state": "NO_CLEAR_LEADER",
        "provisional_quality": 0.0,
        "raw_effective_control": "WAIT",
        "raw_control_margin": 0.0,
        "evidence_quality": 0.0,
        "absorption_detected": False,
        "reversal_confirmed": False,
        "reversal_direction": "WAIT",
        "official_brti_fresh": False,
        "official_brti_price": None,
    }
    for snapshot, expected in [
        ({"momentum_score": float("nan")}, "finite JSON values"),
        ({"oversized": "x" * 16001}, "exceeds 16000 characters"),
    ]:
        try:
            ledger.record_radar_leadership_raw_observation(
                **base, evidence_snapshot=snapshot
            )
        except ValueError as exc:
            assert expected in str(exc)
        else:
            raise AssertionError("Invalid evidence snapshot must be rejected")
