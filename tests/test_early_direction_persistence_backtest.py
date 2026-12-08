from app.early_direction_persistence_backtest import (
    evaluate_early_direction_persistence,
    evaluate_paired_early_direction_persistence,
)


def _row(ticker, remaining, signal="UP", status="HOLDING", outcome="UP",
         source="KALSHI_VERIFIED", settled=1):
    close = 2000.0
    epoch = close - remaining
    return {
        "contract_ticker": ticker,
        "epoch_ts": epoch,
        "seconds_remaining": remaining,
        "settled": settled,
        "settlement_source": source,
        "actual_outcome": outcome,
        "payload": {
            "contract": {
                "ticker": ticker,
                "is_official_kalshi": True,
                "strike_source": "KALSHI_OFFICIAL",
                "strike_price": 100000.0,
                "open_timestamp": 1100.0,
                "close_timestamp": close,
                "seconds_remaining": remaining,
            },
            "early": {
                "signal": signal,
                "confidence": 60.0,
                "active_window": True,
            },
            "early_direction_persistence": {
                "original_signal": signal,
                "status": status,
                "persistence_score": 80.0,
            },
        },
    }


def test_scores_only_verified_settlements_and_one_row_per_contract_per_window():
    rows = [
        _row("KXBTC15M-01JAN270000-00", 600, outcome="UP"),
        _row("KXBTC15M-01JAN270000-00", 590, outcome="UP"),
        _row("KXBTC15M-01JAN270001-00", 610, signal="DOWN", status="REVERSAL_RISK", outcome="UP"),
        _row("KXBTC15M-01JAN270002-00", 600, outcome="UP", source="PROXY"),
    ]
    result = evaluate_early_direction_persistence(rows)
    ten = result["checkpoints"]["10m"]
    assert result["contracts_with_persistence"] == 2
    assert ten["contracts"] == 2
    assert ten["directional_accuracy_pct"] == 50.0
    assert ten["status_breakdown"]["HOLDING"]["original_direction_accuracy_pct"] == 100.0
    assert ten["status_breakdown"]["REVERSAL_RISK"]["original_direction_accuracy_pct"] == 0.0


def test_all_snapshot_summary_distinguishes_contracts_from_observations():
    ticker = "KXBTC15M-01JAN270017-00"
    rows = [
        _row(ticker, 600, signal="UP", status="HOLDING", outcome="UP"),
        _row(ticker, 590, signal="UP", status="HOLDING", outcome="UP"),
    ]

    result = evaluate_early_direction_persistence(rows)
    holding = result["all_snapshot_status_breakdown"]["HOLDING"]

    # Two correlated snapshots belong to one contract, not two independent contracts.
    assert holding["contracts"] == 1
    assert holding["observations"] == 2


def test_rejects_noncanonical_or_unverified_rows():
    rows = [
        _row("SYNTHETIC-01", 600),
        _row("KXBTC15M-01JAN270003-00", 600, source="PRICE_PROXY"),
        _row("KXBTC15M-01JAN270004-00", 600, settled=0),
    ]
    result = evaluate_early_direction_persistence(rows)
    assert result["status"] == "NO_VERIFIED_PERSISTENCE_DATA"
    assert result["contracts_with_persistence"] == 0


def test_selects_nearest_snapshot_to_checkpoint_target():
    rows = [
        _row("KXBTC15M-01JAN270005-00", 550, outcome="UP"),
        _row("KXBTC15M-01JAN270005-00", 605, outcome="UP", status="WEAKENING"),
    ]
    result = evaluate_early_direction_persistence(rows)
    # 605 seconds is closer to the 600-second target.
    assert result["checkpoints"]["10m"]["status_breakdown"]["WEAKENING"]["contracts"] == 1


def test_baseline_uses_first_qualified_signal_and_exact_matched_checkpoint():
    ticker = "KXBTC15M-01JAN270015-00"
    first = _row(ticker, 610, signal="UP", status="HOLDING", outcome="UP")
    selected = _row(ticker, 605, signal="DOWN", status="WEAKENING", outcome="UP")
    result = evaluate_early_direction_persistence([first, selected])

    # The persistence snapshot nearest 10m is 605s remaining.
    assert result["checkpoints"]["10m"]["status_breakdown"]["WEAKENING"]["contracts"] == 1
    # Baseline remains the first qualified UP signal, not the later DOWN value.
    baseline = result["baseline_early_direction"]
    assert baseline["checkpoints"]["10m"]["directional_accuracy_pct"] == 100.0
    assert baseline["matched_contracts_per_checkpoint"]["10m"] == 1
    assert baseline["matched_to_persistence_checkpoint"] is True


def test_later_first_signal_cannot_leak_into_earlier_persistence_checkpoint():
    ticker = "KXBTC15M-01JAN270016-00"
    persistence = _row(ticker, 605, signal="UP", status="HOLDING", outcome="UP")
    # This earlier snapshot has a monitor report but no qualified early signal.
    persistence["payload"]["early"]["active_window"] = False
    later_baseline = _row(ticker, 595, signal="DOWN", status="HOLDING", outcome="UP")
    later_baseline["payload"].pop("early_direction_persistence")

    result = evaluate_early_direction_persistence([persistence, later_baseline])

    # The first qualified early signal is later than the selected 10m snapshot.
    # It cannot be used as the baseline for that earlier checkpoint.
    assert result["contracts_with_qualified_first_early_signal"] == 1
    assert result["checkpoints"]["10m"]["contracts"] == 0
    assert result["baseline_early_direction"]["checkpoints"]["10m"]["contracts"] == 0
    assert result["baseline_early_direction"]["matched_contracts_per_checkpoint"]["10m"] == 0


def test_final_window_scores_near_settlement_sample():
    rows = [
        _row("KXBTC15M-01JAN270006-00", 25, signal="DOWN", status="REVERSAL_RISK", outcome="DOWN"),
        _row("KXBTC15M-01JAN270006-00", 100, signal="UP", status="HOLDING", outcome="DOWN"),
    ]
    result = evaluate_early_direction_persistence(rows)
    final = result["checkpoints"]["settlement"]
    assert final["contracts"] == 1
    assert final["directional_accuracy_pct"] == 100.0
    assert "REVERSAL_RISK" in final["status_breakdown"]



def test_rejects_malformed_ticker_that_only_has_official_prefix():
    rows = [_row("KXBTC15M-NOT-A-CANONICAL-TICKER", 600)]
    result = evaluate_early_direction_persistence(rows)
    assert result["contracts_with_persistence"] == 0
    assert result["status"] == "NO_VERIFIED_PERSISTENCE_DATA"



def test_reconstructs_legacy_float32_epoch_only_with_independent_remaining_time():
    ticker = "KXBTC15M-26NOV221530-30"
    close = 1795379400.0
    remaining = 648.0
    # 1795378816 is a float32-rounded epoch, 64 seconds later than the
    # independently reconstructed observation time.
    row = _row(ticker, remaining, outcome="UP")
    row["epoch_ts"] = 1795378816.0
    row["seconds_remaining"] = remaining
    row["payload"]["contract"].update({
        "open_timestamp": 1795377800.0,
        "close_timestamp": close,
        "seconds_remaining": remaining,
    })
    result = evaluate_early_direction_persistence([row])
    assert result["legacy_timestamp_reconstructed_rows"] == 1
    assert result["contracts_with_qualified_first_early_signal"] == 1
    assert result["baseline_early_direction"]["matched_contracts_per_checkpoint"]["10m"] == 1
    assert result["baseline_early_direction"]["checkpoints"]["10m"]["contracts"] == 1


def test_rejects_legacy_epoch_when_remaining_time_sources_disagree():
    row = _row("KXBTC15M-26NOV221530-30", 648.0)
    row["epoch_ts"] = 1795378816.0
    row["payload"]["contract"].update({
        "open_timestamp": 1795377800.0,
        "close_timestamp": 1795379400.0,
        "seconds_remaining": 600.0,
    })
    result = evaluate_early_direction_persistence([row])
    assert result["legacy_timestamp_reconstructed_rows"] == 0
    assert result["rejected_or_unusable_rows"] == 1


def _add_legacy_report(row, *, signal=None, status="HOLDING"):
    row["payload"]["early_direction_persistence_baseline"] = {
        "original_signal": signal or row["payload"]["early_direction_persistence"]["original_signal"],
        "status": status,
        "persistence_score": 75.0,
        "evidence_coverage": 0.75,
    }
    return row


def test_paired_monitor_comparison_scores_holding_and_reversal_warning_separately():
    holding = _add_legacy_report(
        _row("KXBTC15M-01JAN270020-00", 600, signal="UP", status="HOLDING", outcome="UP"),
        status="HOLDING",
    )
    reversal = _add_legacy_report(
        _row("KXBTC15M-01JAN270021-00", 600, signal="UP", status="REVERSAL_RISK", outcome="DOWN"),
        status="HOLDING",
    )
    # Primary correctly warns on the DOWN settlement; legacy incorrectly claims HOLDING.
    result = evaluate_paired_early_direction_persistence([holding, reversal])
    ten = result["checkpoints"]["10m"]

    assert result["status"] == "OK"
    assert ten["matched_contracts"] == 2
    assert ten["primary"]["holding_claims"] == 1
    assert ten["primary"]["holding_precision_pct"] == 100.0
    assert ten["primary"]["reversal_risk_warnings"] == 1
    assert ten["primary"]["reversal_warning_precision_pct"] == 100.0
    assert ten["legacy_baseline"]["holding_claims"] == 2
    assert ten["legacy_baseline"]["holding_precision_pct"] == 50.0
    assert ten["legacy_baseline"]["reversal_risk_warnings"] == 0


def test_paired_monitor_comparison_requires_both_reports_and_same_original_direction():
    missing = _row("KXBTC15M-01JAN270022-00", 600)
    mismatch = _add_legacy_report(
        _row("KXBTC15M-01JAN270023-00", 600, signal="UP"),
        signal="DOWN",
    )
    valid = _add_legacy_report(_row("KXBTC15M-01JAN270024-00", 600))

    result = evaluate_paired_early_direction_persistence([missing, mismatch, valid])

    assert result["matched_paired_observations"] == 1
    assert result["rows_missing_either_monitor_report"] == 1
    assert result["rows_with_mismatched_original_direction"] == 1
    assert result["checkpoints"]["10m"]["matched_contracts"] == 1


def test_paired_monitor_comparison_uses_only_verified_settlements():
    unverified = _add_legacy_report(
        _row("KXBTC15M-01JAN270025-00", 600, source="PRICE_PROXY")
    )
    result = evaluate_paired_early_direction_persistence([unverified])

    assert result["status"] == "NO_MATCHED_PAIRED_MONITOR_DATA"
    assert result["rejected_or_unusable_rows"] == 1
    assert result["checkpoints"]["10m"]["matched_contracts"] == 0


def test_paired_monitor_rejects_contract_if_original_direction_changes_over_time():
    ticker = "KXBTC15M-01JAN270026-00"
    first = _add_legacy_report(
        _row(ticker, 600, signal="UP", status="HOLDING", outcome="UP"),
        signal="UP",
    )
    later = _add_legacy_report(
        _row(ticker, 590, signal="DOWN", status="HOLDING", outcome="UP"),
        signal="DOWN",
    )

    result = evaluate_paired_early_direction_persistence([first, later])

    assert result["contracts_with_original_direction_drift"] == 1
    assert result["contracts_with_paired_reports"] == 0
    assert result["matched_paired_observations"] == 0
    assert result["status"] == "NO_MATCHED_PAIRED_MONITOR_DATA"


    assert result["contracts_excluded_for_integrity"] == 1

def test_paired_monitor_rejects_contract_with_conflicting_verified_settlements():
    ticker = "KXBTC15M-01JAN270027-00"
    first = _add_legacy_report(
        _row(ticker, 600, signal="UP", status="HOLDING", outcome="UP"),
        signal="UP",
    )
    conflicting = _add_legacy_report(
        _row(ticker, 590, signal="UP", status="HOLDING", outcome="DOWN"),
        signal="UP",
    )

    result = evaluate_paired_early_direction_persistence([first, conflicting])

    assert result["contracts_with_settlement_outcome_drift"] == 1
    assert result["contracts_with_paired_reports"] == 0
    assert result["matched_paired_observations"] == 0
    assert result["status"] == "NO_MATCHED_PAIRED_MONITOR_DATA"


    assert result["contracts_excluded_for_integrity"] == 1

def test_paired_monitor_rejects_direction_drift_even_on_mismatched_pair():
    ticker = "KXBTC15M-01JAN270028-00"
    valid = _add_legacy_report(
        _row(ticker, 600, signal="UP", status="HOLDING", outcome="UP"),
        signal="UP",
    )
    mismatched_drift = _add_legacy_report(
        _row(ticker, 590, signal="DOWN", status="HOLDING", outcome="UP"),
        signal="UP",
    )

    result = evaluate_paired_early_direction_persistence([valid, mismatched_drift])

    assert result["rows_with_mismatched_original_direction"] == 1
    assert result["contracts_with_original_direction_drift"] == 1
    assert result["contracts_with_paired_reports"] == 0
    assert result["matched_paired_observations"] == 0

    assert result["contracts_excluded_for_integrity"] == 1

def test_paired_monitor_rejects_settlement_drift_even_on_mismatched_pair():
    ticker = "KXBTC15M-01JAN270029-00"
    valid = _add_legacy_report(
        _row(ticker, 600, signal="UP", status="HOLDING", outcome="UP"),
        signal="UP",
    )
    conflicting_mismatch = _add_legacy_report(
        _row(ticker, 590, signal="DOWN", status="HOLDING", outcome="DOWN"),
        signal="UP",
    )

    result = evaluate_paired_early_direction_persistence([valid, conflicting_mismatch])

    assert result["rows_with_mismatched_original_direction"] == 1
    assert result["contracts_with_settlement_outcome_drift"] == 1
    assert result["contracts_with_paired_reports"] == 0
    assert result["matched_paired_observations"] == 0

    assert result["contracts_excluded_for_integrity"] == 1

def test_paired_evaluator_reports_missing_pair_contracts_and_checkpoint_windows():
    ticker = "KXBTC15M-01JAN270030-00"
    complete = _add_legacy_report(
        _row(ticker, 600, signal="UP", status="HOLDING", outcome="UP")
    )
    incomplete = _row(ticker, 590, signal="UP", status="HOLDING", outcome="UP")
    other = _add_legacy_report(
        _row("KXBTC15M-01JAN270031-00", 600, signal="DOWN", status="HOLDING", outcome="DOWN")
    )

    result = evaluate_paired_early_direction_persistence([complete, incomplete, other])

    assert result["rows_missing_either_monitor_report"] == 1
    assert result["contracts_with_any_missing_pair_rows"] == 1
    assert result["contracts_with_paired_and_missing_rows"] == 1
    assert result["contracts_with_missing_pair_rows_only"] == 0
    ten = result["checkpoints"]["10m"]
    assert ten["matched_contracts"] == 2
    assert ten["contracts_with_missing_pair_in_window"] == 1
    # The nearest 10m snapshot is paired; the missing row is farther from target.
    assert ten["contracts_missing_pair_at_selected_checkpoint"] == 0
    assert ten["missing_pair_rows_in_window"] == 1
    # Missing samples are disclosed, not silently added to either monitor's denominator.
    assert ten["primary"]["matched_observations"] == 2
    assert ten["legacy_baseline"]["matched_observations"] == 2


def test_checkpoint_does_not_fall_back_when_nearest_snapshot_is_unpaired():
    ticker = "KXBTC15M-01JAN270034-00"
    older_paired = _add_legacy_report(
        _row(ticker, 590, signal="UP", status="HOLDING", outcome="UP")
    )
    nearest_missing = _row(ticker, 600, signal="UP", status="HOLDING", outcome="UP")
    other = _add_legacy_report(
        _row("KXBTC15M-01JAN270035-00", 600, signal="DOWN", status="HOLDING", outcome="DOWN")
    )

    result = evaluate_paired_early_direction_persistence(
        [older_paired, nearest_missing, other]
    )

    ten = result["checkpoints"]["10m"]
    # The nearest 10m observation has no baseline report. The older paired
    # observation must not be substituted and misrepresented as the checkpoint.
    assert ten["matched_contracts"] == 1
    assert ten["contracts_with_missing_pair_in_window"] == 1
    assert ten["primary"]["matched_observations"] == 1
    assert ten["legacy_baseline"]["matched_observations"] == 1


def test_missing_pair_away_from_selected_checkpoint_is_not_counted_as_selected_missing():
    ticker = "KXBTC15M-01JAN270036-00"
    selected_paired = _add_legacy_report(
        _row(ticker, 600, signal="UP", status="HOLDING", outcome="UP")
    )
    older_missing = _row(ticker, 550, signal="UP", status="HOLDING", outcome="UP")
    other = _add_legacy_report(
        _row("KXBTC15M-01JAN270037-00", 600, signal="DOWN", status="HOLDING", outcome="DOWN")
    )

    result = evaluate_paired_early_direction_persistence(
        [selected_paired, older_missing, other]
    )

    ten = result["checkpoints"]["10m"]
    assert ten["contracts_with_missing_pair_in_window"] == 1
    assert ten["contracts_missing_pair_at_selected_checkpoint"] == 0
    assert ten["matched_contracts"] == 2


def test_missing_pair_contract_with_only_direction_mismatches_is_not_partial_valid_coverage():
    ticker = "KXBTC15M-01JAN270038-00"
    mismatched = _add_legacy_report(
        _row(ticker, 600, signal="UP", status="HOLDING", outcome="UP"),
        signal="DOWN",
    )
    missing = _row(ticker, 590, signal="UP", status="HOLDING", outcome="UP")

    result = evaluate_paired_early_direction_persistence([mismatched, missing])

    assert result["rows_with_mismatched_original_direction"] == 1
    assert result["rows_missing_either_monitor_report"] == 1
    assert result["contracts_with_paired_reports"] == 0
    assert result["contracts_with_paired_and_missing_rows"] == 0
    assert result["contracts_with_missing_pair_rows_only"] == 1


def test_paired_evaluator_rejects_conflicting_duplicate_timestamp_reports():
    import copy

    ticker = "KXBTC15M-01JAN270032-00"
    first = _add_legacy_report(
        _row(ticker, 600, signal="UP", status="HOLDING", outcome="UP"),
        status="HOLDING",
    )
    conflict = copy.deepcopy(first)
    conflict["payload"]["early_direction_persistence"]["status"] = "WEAKENING"

    result = evaluate_paired_early_direction_persistence([first, conflict])

    assert result["contracts_with_conflicting_duplicate_timestamps"] == 1
    assert result["contracts_with_paired_reports"] == 0
    assert result["matched_paired_observations"] == 0

    assert result["contracts_excluded_for_integrity"] == 1

def test_paired_evaluator_tolerates_identical_duplicate_timestamp_reports():
    import copy

    ticker = "KXBTC15M-01JAN270033-00"
    first = _add_legacy_report(
        _row(ticker, 600, signal="UP", status="HOLDING", outcome="UP"),
        status="HOLDING",
    )
    duplicate = copy.deepcopy(first)

    result = evaluate_paired_early_direction_persistence([first, duplicate])

    assert result["contracts_with_conflicting_duplicate_timestamps"] == 0
    assert result["contracts_with_paired_reports"] == 1
    # Duplicate storage rows at one timestamp are tolerated but counted once.
    assert result["matched_paired_observations"] == 1
    assert result["checkpoints"]["10m"]["matched_contracts"] == 1
    assert result["checkpoints"]["10m"]["primary"]["matched_observations"] == 1
    assert result["checkpoints"]["10m"]["legacy_baseline"]["matched_observations"] == 1
