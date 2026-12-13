from app.radar_leadership_replay import evaluate_radar_leadership_replay


def _contract_rows(
    ticker,
    *,
    checkpoint_signal,
    actual_outcome,
    settled_at,
    raw_direction_after_entry=None,
):
    checkpoint_epoch = settled_at - 200.0
    close_timestamp = settled_at - 10.0
    rows = []
    for second in range(-5, 190):
        if raw_direction_after_entry is None:
            raw = checkpoint_signal
        elif second <= 5:
            raw = checkpoint_signal
        else:
            raw = raw_direction_after_entry
        rows.append({
            "contract_ticker": ticker,
            "epoch_ts": checkpoint_epoch + second,
            "seconds_remaining": 200.0 - second,
            "strike_price": 90000.0,
            "close_timestamp": close_timestamp,
            "radar_status": "READY",
            "raw_provisional_leader": raw,
            "raw_leadership_state": "STABLE_" + raw,
            "provisional_quality": 0.8,
            "raw_effective_control": raw,
            "raw_control_margin": 60.0 if raw == "UP" else -80.0,
            "evidence_quality": 0.9,
            "absorption_detected": False,
            "reversal_confirmed": False,
            "reversal_direction": "WAIT",
            "official_brti_fresh": True,
            "official_brti_price": 90010.0 if raw == "UP" else 89990.0,
            "actual_outcome": actual_outcome,
            "settlement_source": "KALSHI_VERIFIED",
            "settled_at_epoch": settled_at,
            "primary_checkpoint_epoch_ts": checkpoint_epoch,
            "primary_checkpoint_signal": checkpoint_signal,
        })
    return rows


def test_replay_uses_same_filter_and_splits_holdout_chronologically():
    rows = []
    rows += _contract_rows(
        "KXBTC15M-REPLAY-1",
        checkpoint_signal="UP",
        actual_outcome="DOWN",
        settled_at=1000.0,
        raw_direction_after_entry="DOWN",
    )
    rows += _contract_rows(
        "KXBTC15M-REPLAY-2",
        checkpoint_signal="DOWN",
        actual_outcome="DOWN",
        settled_at=1100.0,
    )
    rows += _contract_rows(
        "KXBTC15M-REPLAY-3",
        checkpoint_signal="UP",
        actual_outcome="UP",
        settled_at=1200.0,
    )
    rows += _contract_rows(
        "KXBTC15M-REPLAY-4",
        checkpoint_signal="DOWN",
        actual_outcome="DOWN",
        settled_at=1300.0,
    )

    result = evaluate_radar_leadership_replay(rows)

    assert result["research_only"] is True
    assert result["split"]["method"] == "CHRONOLOGICAL_BY_SETTLEMENT_TIME"
    assert result["split"]["development_contracts"] == 2
    assert result["split"]["holdout_contracts"] == 2

    first = result["contract_results"][0]
    assert first["contract_ticker"] == "KXBTC15M-REPLAY-1"
    # The replay must warm the live filter with pre-checkpoint observations;
    # post-checkpoint reversal timing is measured only after that warm-up.
    assert first["samples_after_checkpoint"] == 189
    assert first["raw_final_signal"] == "DOWN"
    assert first["stable_final_signal"] == "DOWN"
    assert first["stable_final_correct"] is True
    assert first["reversal_detected"] is True
    assert first["reversal_delay_seconds"] is not None
    assert first["status"] == "READY"

    assert result["holdout"]["eligible_contracts"] == 2
    assert result["holdout"]["raw"]["contracts"] == 2
    assert result["holdout"]["stabilized"]["contracts"] == 2


def test_replay_marks_contract_stale_when_last_raw_sample_is_too_old():
    rows = _contract_rows(
        "KXBTC15M-REPLAY-STALE",
        checkpoint_signal="UP",
        actual_outcome="UP",
        settled_at=2000.0,
    )
    rows = [row for row in rows if row["epoch_ts"] < row["close_timestamp"] - 10.0]

    result = evaluate_radar_leadership_replay(rows)

    contract = result["contract_results"][0]
    # A wider filter reset gap must not make an 11-second-old close sample fresh.
    assert contract["last_observation_age_seconds"] == 11.0
    assert contract["status"] == "STALE_FINAL_OBSERVATION"
    assert contract["raw_final_signal"] == "WAIT"
    assert contract["stable_final_signal"] == "WAIT"


def test_replay_rejects_mixed_settlement_truth_for_one_contract():
    rows = _contract_rows(
        "KXBTC15M-REPLAY-CONFLICT",
        checkpoint_signal="UP",
        actual_outcome="UP",
        settled_at=3000.0,
    )
    rows[-1]["actual_outcome"] = "DOWN"

    try:
        evaluate_radar_leadership_replay(rows)
    except ValueError as exc:
        assert "inconsistent checkpoint or settlement join" in str(exc)
    else:
        raise AssertionError("Mixed settlement truth must be rejected")
