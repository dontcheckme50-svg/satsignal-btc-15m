from app.checkpoint_comparison_backtest import evaluate_checkpoint_comparison


def _row(ticker, checkpoint, signal, outcome, epoch, up_probability, source="KALSHI_VERIFIED", late_capture=False):
    return {
        "contract_ticker": ticker,
        "checkpoint_type": checkpoint,
        "epoch_ts": epoch,
        "seconds_remaining": (
            90.0 if checkpoint == "SETTLEMENT_2M" and late_capture else {
                "PRIMARY_10M": 600.0,
                "CONFIRM_7M": 420.0,
                "BACKUP_5M": 300.0,
                "SETTLEMENT_2M": 120.0,
            }[checkpoint]
        ),
        "signal": signal,
        "confidence": 70.0,
        "up_prob": up_probability,
        "down_prob": 1.0 - up_probability,
        "actual_outcome": outcome,
        "settlement_source": source,
        "payload": {
            "capture_target_seconds": {
                "PRIMARY_10M": 600.0,
                "CONFIRM_7M": 420.0,
                "BACKUP_5M": 300.0,
                "SETTLEMENT_2M": 120.0,
            }[checkpoint],
            "late_capture": late_capture,
            "settlement_2m_evidence_v1": {
                "late_capture": late_capture,
                "captured_seconds_remaining": 90.0 if late_capture else 120.0,
                "capture_target_seconds": 120.0,
            } if checkpoint == "SETTLEMENT_2M" else {},
        },
    }


def _sample_rows():
    rows = []
    contracts = {
        "KXBTC15M-20NOV261200-01": "UP",
        "KXBTC15M-20NOV261215-02": "DOWN",
        "KXBTC15M-20NOV261230-03": "UP",
    }
    signals = {
        "KXBTC15M-20NOV261200-01": {
            "PRIMARY_10M": "UP",
            "CONFIRM_7M": "DOWN",
            "BACKUP_5M": "DOWN",
            "SETTLEMENT_2M": "UP",
        },
        "KXBTC15M-20NOV261215-02": {
            "PRIMARY_10M": "DOWN",
            "CONFIRM_7M": "DOWN",
            "SETTLEMENT_2M": "WAIT",
        },
        "KXBTC15M-20NOV261230-03": {
            "PRIMARY_10M": "DOWN",
            "CONFIRM_7M": "UP",
            "BACKUP_5M": "UP",
            "SETTLEMENT_2M": "UP",
        },
    }
    for index, (ticker, outcome) in enumerate(contracts.items()):
        for checkpoint, signal in signals[ticker].items():
            up_probability = {
                ("KXBTC15M-20NOV261200-01", "PRIMARY_10M"): 0.75,
                ("KXBTC15M-20NOV261215-02", "PRIMARY_10M"): 0.35,
                ("KXBTC15M-20NOV261230-03", "PRIMARY_10M"): 0.65,
            }.get((ticker, checkpoint), 0.5 if signal == "WAIT" else 0.7 if signal == "UP" else 0.3)
            rows.append(_row(
                ticker, checkpoint, signal, outcome,
                1795176000.0 + index * 900 + (600.0 - {
                    "PRIMARY_10M": 600.0,
                    "CONFIRM_7M": 420.0,
                    "BACKUP_5M": 300.0,
                    "SETTLEMENT_2M": 120.0,
                }[checkpoint]),
                up_probability,
                late_capture=(ticker == "KXBTC15M-20NOV261215-02" and checkpoint == "SETTLEMENT_2M"),
            ))

    # Neither a proxy-settled row nor a malformed ticker may enter official stats.
    rows.append(_row(
        "KXBTC15M-20NOV261245-04", "SETTLEMENT_2M", "UP", "UP",
        1795179000.0, 0.9, source="SPOT_CLOSE_PROXY",
    ))
    rows.append(_row(
        "SYNTHETIC-20NOV261245-04", "SETTLEMENT_2M", "UP", "UP",
        1795179000.0, 0.9,
    ))
    return rows


def test_checkpoint_comparison_uses_verified_only_and_matched_cohorts():
    result = evaluate_checkpoint_comparison(_sample_rows())

    assert result["status"] == "OK"
    assert result["accepted_verified_records"] == 11
    assert result["rejected_rows"] == 2

    available = result["available_checkpoint_metrics"]
    assert available["PRIMARY_10M"]["verified_records"] == 3
    assert available["PRIMARY_10M"]["directional_accuracy_pct"] == 66.67
    assert available["SETTLEMENT_2M"]["verified_records"] == 3
    assert available["SETTLEMENT_2M"]["directional_calls"] == 2
    assert available["SETTLEMENT_2M"]["passes"] == 1
    assert available["SETTLEMENT_2M"]["directional_accuracy_pct"] == 100.0
    assert available["SETTLEMENT_2M"]["directional_coverage_pct"] == 66.67
    assert available["SETTLEMENT_2M"]["on_time_captures"] == 2
    assert available["SETTLEMENT_2M"]["late_captures"] == 1
    assert available["SETTLEMENT_2M"]["mean_seconds_remaining_at_capture"] == 110.0

    core = result["matched_core_cohort"]
    assert core["matched_contracts"] == 3
    assert all(
        metric["contracts"] == 3 for metric in core["metrics"].values()
    )

    on_time_core = result["matched_core_on_time_2m_cohort"]
    assert on_time_core["matched_contracts"] == 2
    assert all(
        metric["contracts"] == 2 for metric in on_time_core["metrics"].values()
    )
    on_time_transition = result["on_time_2m_paired_direction_transitions"]["10m_to_2m"]
    assert on_time_transition["paired_contracts"] == 2
    assert on_time_transition["flips_corrected_earlier_wrong_to_later_right"] == 1

    backup = result["matched_conditional_backup_cohort"]
    assert backup["matched_contracts"] == 2
    assert all(
        metric["contracts"] == 2 for metric in backup["metrics"].values()
    )


def test_checkpoint_comparison_reports_when_two_minute_change_corrects_or_harms():
    result = evaluate_checkpoint_comparison(_sample_rows())
    transition = result["paired_direction_transitions"]["10m_to_2m"]

    assert transition["paired_contracts"] == 3
    assert transition["both_directional_calls"] == 2
    assert transition["later_waits"] == 1
    assert transition["direction_flips"] == 1
    assert transition["flips_corrected_earlier_wrong_to_later_right"] == 1
    assert transition["flips_harmed_earlier_right_to_later_wrong"] == 0
    assert transition["earlier_accuracy_on_same_directional_pairs_pct"] == 50.0
    assert transition["later_accuracy_on_same_directional_pairs_pct"] == 100.0
    assert transition["later_minus_earlier_accuracy_pp"] == 50.0


def test_checkpoint_comparison_rejects_bad_probability_rows_and_exposes_small_sample():
    rows = _sample_rows()
    rows.append({
        **_row(
            "KXBTC15M-20NOV261300-05", "SETTLEMENT_2M", "UP", "UP",
            1795180000.0, 0.9,
        ),
        "up_prob": 1.2,
        "down_prob": -0.2,
    })

    result = evaluate_checkpoint_comparison(rows)
    assert result["rejected_rows"] == 3
    assert result["available_checkpoint_metrics"]["SETTLEMENT_2M"]["sample_status"] == "LIMITED_SAMPLE"


def test_checkpoint_comparison_empty_dataset_is_explicit():
    result = evaluate_checkpoint_comparison([])

    assert result["status"] == "NO_VERIFIED_CHECKPOINT_DATA"
    assert result["accepted_verified_records"] == 0
    assert result["matched_core_cohort"]["matched_contracts"] == 0
    assert result["available_checkpoint_metrics"]["SETTLEMENT_2M"]["directional_accuracy_pct"] is None
