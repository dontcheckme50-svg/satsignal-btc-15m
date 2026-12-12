import pytest

from app.brti_reversal_gate_backtest import (
    _feature_breakdown,
    _research_feature_profile,
    _research_warning_metrics,
    evaluate_brti_reversal_gate,
)


def _row(ticker, epoch, close, remaining, *, outcome="UP", primary="UP",
         control="DOWN", brti="DOWN", fresh=True, confirmed=True):
    brti_price = 101000.0 if brti == "UP" else 99000.0
    return {
        "contract_ticker": ticker,
        "epoch_ts": float(epoch),
        "seconds_remaining": float(remaining),
        "settlement_source": "KALSHI_VERIFIED",
        "settled": 1,
        "actual_outcome": outcome,
        "primary_checkpoint_epoch_ts": float(close) - 600.0,
        "primary_checkpoint_signal": primary,
        "payload": {
            "contract": {
                "ticker": ticker,
                "close_timestamp": float(close),
            },
            "input_eligibility": {
                "official_brti_fresh": fresh,
                "evaluated_at_ts": float(epoch),
            },
            "settlement_win_radar": {
                "status": "READY",
                "brti_price": brti_price,
                "strike_price": 100000.0,
            },
            "radar_leadership": {
                "reversal_confirmed": confirmed,
                "effective_control": control,
            },
        },
    }


def test_brti_gate_confirms_only_persistent_official_brti_aligned_reversal():
    rows = [
        _row("KXBTC15M-A", 410.0, 1000.0, 590.0, outcome="DOWN"),
        _row("KXBTC15M-A", 440.0, 1000.0, 560.0, outcome="DOWN"),
        _row("KXBTC15M-B", 1410.0, 2000.0, 590.0, outcome="UP"),
        _row("KXBTC15M-B", 1440.0, 2000.0, 560.0, outcome="UP"),
        _row("KXBTC15M-C", 2410.0, 3000.0, 590.0, outcome="UP"),
        _row("KXBTC15M-C", 2440.0, 3000.0, 560.0, outcome="UP"),
    ]
    report = evaluate_brti_reversal_gate(rows, holdout_fraction=0.20)

    by_ticker = {event["contract_ticker"]: event for event in report["events"]}
    assert by_ticker["KXBTC15M-A"]["classification"] == "REVERSAL_CONFIRMED"
    assert by_ticker["KXBTC15M-A"]["reversal_correct"] is True
    assert by_ticker["KXBTC15M-B"]["classification"] == "REVERSAL_CONFIRMED"
    assert by_ticker["KXBTC15M-B"]["reversal_correct"] is False
    assert report["holdout"]["confirmed_reversal_warnings"] == 1
    assert report["holdout"]["reversal_precision_pct"] == 0.0
    assert report["diagnostic_only"] is True
    assert report["live_prediction_or_lock_effect"] is False


def test_brti_conflict_suppresses_reversal_and_counts_a_missed_true_reversal():
    rows = [
        _row("KXBTC15M-A", 410.0, 1000.0, 590.0, outcome="DOWN", brti="UP"),
        _row("KXBTC15M-A", 440.0, 1000.0, 560.0, outcome="DOWN", brti="UP"),
        _row("KXBTC15M-B", 1410.0, 2000.0, 590.0, outcome="UP", brti="UP"),
    ]
    report = evaluate_brti_reversal_gate(rows, holdout_fraction=0.5)
    first = next(event for event in report["events"] if event["contract_ticker"] == "KXBTC15M-A")
    assert first["classification"] == "REVERSAL_CONFLICT"
    assert report["train"]["candidate_true_reversals"] == 1
    assert report["train"]["missed_true_reversals"] == 1
    assert report["train"]["reversal_recall_pct"] == 0.0


def test_brti_unavailable_or_nonpersistent_reversal_is_unconfirmed():
    stale = _row("KXBTC15M-A", 410.0, 1000.0, 590.0, fresh=False)
    stale_follow = _row("KXBTC15M-A", 440.0, 1000.0, 560.0, fresh=False)
    single = _row("KXBTC15M-B", 1410.0, 2000.0, 590.0)
    report = evaluate_brti_reversal_gate([stale, stale_follow, single], holdout_fraction=0.5)
    by_ticker = {event["contract_ticker"]: event for event in report["events"]}
    assert by_ticker["KXBTC15M-A"]["classification"] == "REVERSAL_UNCONFIRMED"
    assert by_ticker["KXBTC15M-B"]["classification"] == "REVERSAL_UNCONFIRMED"


def test_candidate_must_be_after_exact_primary_checkpoint_and_verified():
    before = _row("KXBTC15M-A", 390.0, 1000.0, 610.0)
    before["primary_checkpoint_epoch_ts"] = 400.0
    unverified = _row("KXBTC15M-B", 1410.0, 2000.0, 590.0)
    unverified["settlement_source"] = "SPOT_PROXY"
    report = evaluate_brti_reversal_gate([before, unverified])
    assert report["contracts_with_reversal_candidate"] == 0
    assert report["rejected_rows"] == 1



def test_replay_uses_exact_payload_timestamp_not_rounded_database_epoch():
    row = _row("KXBTC15M-A", 410.0, 1000.0, 590.0, outcome="DOWN")
    # Simulate historical float32 rounding in prediction_observations.epoch_ts.
    row["epoch_ts"] = 448.0

    report = evaluate_brti_reversal_gate([row])
    event = report["events"][0]

    assert event["epoch_ts"] == 410.0
    assert event["classification"] == "REVERSAL_UNCONFIRMED"


def test_rows_without_exact_payload_evaluation_timestamp_are_rejected():
    row = _row("KXBTC15M-A", 410.0, 1000.0, 590.0)
    row["payload"]["input_eligibility"].pop("evaluated_at_ts")

    report = evaluate_brti_reversal_gate([row])

    assert report["rejected_rows"] == 1
    assert report["eligible_contracts_for_split"] == 1
    assert report["train"]["eligible_contracts"] == 1


def test_post_settlement_observations_cannot_create_reversal_or_opportunity():
    post_close = _row(
        "KXBTC15M-POST-CLOSE", 1001.0, 1000.0, 1.0,
        outcome="DOWN", primary="UP", control="DOWN", brti="DOWN", confirmed=True,
    )

    report = evaluate_brti_reversal_gate([post_close])

    assert report["eligible_contracts_for_split"] == 1
    assert report["contracts_with_reversal_candidate"] == 0
    assert report["contracts_with_first_opposing_brti_opportunity"] == 0
    assert report["rejected_rows"] == 1
    train = report["research_warning_comparison"]["train"]
    assert train["strict_radar_brti"]["warnings"] == 0
    assert train["persistence_brti_liquidity"]["warnings"] == 0
    assert train["combined"]["warnings"] == 0
    assert train["combined"]["hypothetical_adjusted_accuracy_pct"] == 0.0


def test_invalid_replay_configuration_is_rejected():
    with pytest.raises(ValueError):
        evaluate_brti_reversal_gate([], holdout_fraction=1.0)
    with pytest.raises(ValueError):
        evaluate_brti_reversal_gate([], min_persistence=0)
    with pytest.raises(ValueError):
        evaluate_brti_reversal_gate([], max_gap_seconds=0)

def test_chronological_holdout_includes_contracts_without_reversal_candidates():
    rows = [
        _row("KXBTC15M-A", 410.0, 1000.0, 590.0, outcome="DOWN"),
        _row("KXBTC15M-A", 440.0, 1000.0, 560.0, outcome="DOWN"),
        _row("KXBTC15M-B", 1410.0, 2000.0, 590.0, outcome="UP",
             control="UP", brti="UP", confirmed=False),
        _row("KXBTC15M-C", 2410.0, 3000.0, 590.0, outcome="UP",
             control="UP", brti="UP", confirmed=False),
        _row("KXBTC15M-D", 3410.0, 4000.0, 590.0, outcome="DOWN"),
        _row("KXBTC15M-D", 3440.0, 4000.0, 560.0, outcome="DOWN"),
    ]
    report = evaluate_brti_reversal_gate(rows, holdout_fraction=0.25)

    assert report["eligible_contracts_for_split"] == 4
    assert report["train_contracts"] == 3
    assert report["holdout_contracts"] == 1
    assert report["contracts_with_reversal_candidate"] == 2
    assert report["holdout"]["contracts_with_candidate"] == 1
    assert report["holdout"]["reversal_precision_pct"] == 100.0


def test_contract_rows_with_conflicting_primary_checkpoint_metadata_are_rejected():
    first = _row("KXBTC15M-A", 410.0, 1000.0, 590.0)
    second = _row("KXBTC15M-A", 440.0, 1000.0, 560.0)
    second["primary_checkpoint_signal"] = "DOWN"

    report = evaluate_brti_reversal_gate([first, second])

    assert report["eligible_contracts_for_split"] == 0
    assert report["contracts_with_reversal_candidate"] == 0
    assert report["rejected_rows"] == 2


def test_recall_counts_true_reversals_with_no_radar_candidate():
    rows = [
        _row("KXBTC15M-A", 410.0, 1000.0, 590.0, outcome="DOWN"),
        _row("KXBTC15M-A", 440.0, 1000.0, 560.0, outcome="DOWN"),
        _row("KXBTC15M-B", 1410.0, 2000.0, 590.0, outcome="DOWN",
             control="UP", brti="UP", confirmed=False),
    ]
    report = evaluate_brti_reversal_gate(rows, holdout_fraction=0.5)

    assert report["train"]["actual_checkpoint_to_settlement_reversals"] == 1
    assert report["train"]["confirmed_reversal_true_positives"] == 1
    assert report["train"]["reversal_recall_pct"] == 100.0
    assert report["holdout"]["actual_checkpoint_to_settlement_reversals"] == 1
    assert report["holdout"]["true_reversals_without_radar_candidate"] == 1
    assert report["holdout"]["missed_true_reversals"] == 1
    assert report["holdout"]["reversal_recall_pct"] == 0.0


def test_research_warning_comparison_combines_strict_radar_and_persistence_liquidity():
    persistence_true = _row(
        "KXBTC15M-A", 410.0, 1000.0, 590.0,
        outcome="DOWN", primary="UP", control="DOWN", brti="DOWN", confirmed=False,
    )
    persistence_true["payload"]["early_direction_persistence"] = {
        "status": "REVERSAL_RISK", "original_signal": "UP",
    }
    persistence_true["payload"]["evidence"] = {
        "evidence_families": {"passive_liquidity": {"score": -0.20}},
    }

    persistence_false = _row(
        "KXBTC15M-B", 1410.0, 2000.0, 590.0,
        outcome="UP", primary="UP", control="DOWN", brti="DOWN", confirmed=False,
    )
    persistence_false["payload"]["early_direction_persistence"] = {
        "status": "REVERSAL_RISK", "original_signal": "UP",
    }
    persistence_false["payload"]["evidence"] = {
        "evidence_families": {"passive_liquidity": {"score": -0.15}},
    }

    liquidity_supports_checkpoint = _row(
        "KXBTC15M-C", 2410.0, 3000.0, 590.0,
        outcome="UP", primary="UP", control="DOWN", brti="DOWN", confirmed=False,
    )
    liquidity_supports_checkpoint["payload"]["early_direction_persistence"] = {
        "status": "REVERSAL_RISK", "original_signal": "UP",
    }
    liquidity_supports_checkpoint["payload"]["evidence"] = {
        "evidence_families": {"passive_liquidity": {"score": 0.25}},
    }

    strict_true = _row(
        "KXBTC15M-D", 3410.0, 4000.0, 590.0,
        outcome="DOWN", primary="UP", control="DOWN", brti="DOWN", confirmed=True,
    )

    report = evaluate_brti_reversal_gate(
        [persistence_true, persistence_false, liquidity_supports_checkpoint, strict_true],
        holdout_fraction=0.25,
    )

    train = report["research_warning_comparison"]["train"]
    holdout = report["research_warning_comparison"]["holdout"]

    assert train["persistence_brti_liquidity"]["warnings"] == 2
    assert train["persistence_brti_liquidity"]["true_positives"] == 1
    assert train["persistence_brti_liquidity"]["false_positives"] == 1
    assert train["combined"]["warnings"] == 2
    assert train["combined"]["hypothetical_adjusted_accuracy_pct"] == 66.67
    assert holdout["strict_radar_brti"]["warnings"] == 1
    assert holdout["combined"]["true_positives"] == 1
    assert holdout["combined"]["hypothetical_adjusted_accuracy_pct"] == 100.0




def test_research_warning_metrics_break_down_feature_disagreements():
    aligned = _row(
        "KXBTC15M-A", 410.0, 1000.0, 590.0,
        outcome="DOWN", primary="UP", control="DOWN", brti="DOWN", confirmed=False,
    )
    mixed = _row(
        "KXBTC15M-B", 1410.0, 2000.0, 590.0,
        outcome="UP", primary="UP", control="DOWN", brti="DOWN", confirmed=False,
    )
    no_warning = _row(
        "KXBTC15M-C", 2410.0, 3000.0, 590.0,
        outcome="UP", primary="UP", control="UP", brti="UP", confirmed=False,
    )

    for row in (aligned, mixed):
        row["payload"]["early_direction_persistence"] = {
            "status": "REVERSAL_RISK", "original_signal": "UP",
        }
        row["payload"]["evidence"] = {
            "evidence_families": {
                "passive_liquidity": {"score": -0.20},
                "aggressive_flow": {"signal": "DOWN"},
                "price_response": {"signal": "DOWN"},
            },
        }
        row["payload"]["radar_leadership"].update({
            "cross_venue_status": "READY",
            "cross_venue_signal": "DOWN",
            "kalshi_market_signal": "WAIT",
            "leadership_state": "CONFIRMED",
            "absorption_state": "NONE",
        })
        row["payload"]["regime"] = {"regime": "SHAKY MARKET"}
        row["payload"]["weakness"] = {
            "absorption_detected": False,
            "momentum_fading": False,
            "volume_divergence": False,
        }

    # The second candidate has mixed leadership and aggressive-flow evidence.
    mixed["payload"]["radar_leadership"]["effective_control"] = "UP"
    mixed["payload"]["evidence"]["evidence_families"]["aggressive_flow"]["signal"] = "UP"

    report = evaluate_brti_reversal_gate(
        [aligned, mixed, no_warning], holdout_fraction=0.25,
    )
    breakdown = report["research_warning_comparison"]["train"][
        "persistence_brti_liquidity"
    ]["feature_breakdown"]

    assert breakdown["opportunity_population"] == 2
    aligned_bucket = breakdown["alignment_cohorts"]["Y/Y/Y"]
    assert aligned_bucket["opportunities"] == 1
    assert aligned_bucket["warnings"] == 1
    assert aligned_bucket["true_positives"] == 1
    assert aligned_bucket["precision_pct"] == 100.0
    mixed_bucket = breakdown["alignment_cohorts"]["N/N/Y"]
    assert mixed_bucket["opportunities"] == 1
    assert mixed_bucket["warnings"] == 1
    assert mixed_bucket["false_positives"] == 1
    assert mixed_bucket["precision_pct"] == 0.0
    assert breakdown["by_feature"]["cross_venue_status"]["READY"]["warnings"] == 2
    assert breakdown["by_feature"]["kalshi_market_signal"]["WAIT"]["warnings"] == 2



def test_research_warning_uses_exact_payload_timestamp_not_rounded_database_epoch():
    row = _row(
        "KXBTC15M-A", 410.0, 1000.0, 590.0,
        outcome="DOWN", primary="UP", control="DOWN", brti="DOWN", confirmed=True,
    )
    # The evaluator must use the exact payload evaluation time, not the
    # separately persisted database epoch that may have float32 rounding.
    row["epoch_ts"] = 448.0

    report = evaluate_brti_reversal_gate([row])

    train = report["research_warning_comparison"]["train"]
    assert train["strict_radar_brti"]["warnings"] == 1
    assert train["strict_radar_brti"]["true_positives"] == 1
    assert train["combined"]["warnings"] == 1
    assert train["combined"]["hypothetical_adjusted_accuracy_pct"] == 100.0



def test_missing_research_features_are_unknown_not_misaligned():
    row = _row(
        "KXBTC15M-A", 410.0, 1000.0, 590.0,
        outcome="DOWN", primary="UP", control="DOWN", brti="DOWN", confirmed=False,
    )
    row["payload"]["radar_leadership"].pop("effective_control")
    row["payload"]["early_direction_persistence"] = {
        "status": "REVERSAL_RISK", "original_signal": "UP",
    }
    row["payload"]["evidence"] = {
        "evidence_families": {"passive_liquidity": {"score": -0.20}},
    }

    report = evaluate_brti_reversal_gate([row], holdout_fraction=0.5)
    breakdown = report["research_warning_comparison"]["train"][
        "persistence_brti_liquidity"
    ]["feature_breakdown"]

    assert breakdown["alignment_cohorts"]["?/?/?"]["warnings"] == 1
    assert breakdown["by_feature"]["radar_control_aligned"]["UNKNOWN"]["warnings"] == 1
    assert breakdown["by_feature"]["aggressive_flow_aligned"]["UNKNOWN"]["warnings"] == 1
    assert breakdown["by_feature"]["price_response_aligned"]["UNKNOWN"]["warnings"] == 1



def test_middle_persistence_allows_wait_or_missing_radar_without_changing_strict_gate():
    wait_first = _row(
        "KXBTC15M-WAIT", 410.0, 1000.0, 590.0,
        outcome="DOWN", primary="UP", control="DOWN", brti="DOWN", confirmed=True,
    )
    wait_follow = _row(
        "KXBTC15M-WAIT", 440.0, 1000.0, 560.0,
        outcome="DOWN", primary="UP", control="WAIT", brti="DOWN", confirmed=False,
    )
    missing_first = _row(
        "KXBTC15M-MISSING", 1410.0, 2000.0, 590.0,
        outcome="DOWN", primary="UP", control="DOWN", brti="DOWN", confirmed=True,
    )
    missing_follow = _row(
        "KXBTC15M-MISSING", 1440.0, 2000.0, 560.0,
        outcome="DOWN", primary="UP", control=None, brti="DOWN", confirmed=False,
    )

    report = evaluate_brti_reversal_gate(
        [wait_first, wait_follow, missing_first, missing_follow],
        holdout_fraction=0.5,
    )

    # Existing strict evaluator remains strict: radar must stay confirmed and
    # retain the proposed control on every observation.
    strict_by_ticker = {event["contract_ticker"]: event for event in report["events"]}
    assert strict_by_ticker["KXBTC15M-WAIT"]["classification"] == "REVERSAL_UNCONFIRMED"
    assert strict_by_ticker["KXBTC15M-MISSING"]["classification"] == "REVERSAL_UNCONFIRMED"

    # The new path independently accepts WAIT/absent radar only while official
    # BRTI remains fresh and aligned with the proposed reversal.
    train = report["persistence_variant_comparison"]["train"]
    holdout = report["persistence_variant_comparison"]["holdout"]
    assert train["warnings"] + holdout["warnings"] == 2
    assert train["true_positives"] + holdout["true_positives"] == 2
    assert train["false_positives"] + holdout["false_positives"] == 0
    assert report["diagnostic_only"] is True
    assert report["live_prediction_or_lock_effect"] is False


def test_middle_persistence_rejects_opposing_radar_stale_brti_and_long_gap():
    opposing_first = _row(
        "KXBTC15M-OPPOSE", 410.0, 1000.0, 590.0,
        outcome="DOWN", primary="UP", control="DOWN", brti="DOWN", confirmed=True,
    )
    opposing_follow = _row(
        "KXBTC15M-OPPOSE", 440.0, 1000.0, 560.0,
        outcome="DOWN", primary="UP", control="UP", brti="DOWN", confirmed=True,
    )
    stale_first = _row(
        "KXBTC15M-STALE", 1410.0, 2000.0, 590.0,
        outcome="DOWN", primary="UP", control="DOWN", brti="DOWN", confirmed=True,
    )
    stale_follow = _row(
        "KXBTC15M-STALE", 1440.0, 2000.0, 560.0,
        outcome="DOWN", primary="UP", control="WAIT", brti="DOWN", confirmed=False,
        fresh=False,
    )
    gap_first = _row(
        "KXBTC15M-GAP", 2410.0, 3000.0, 590.0,
        outcome="DOWN", primary="UP", control="DOWN", brti="DOWN", confirmed=True,
    )
    gap_follow = _row(
        "KXBTC15M-GAP", 2471.0, 3000.0, 529.0,
        outcome="DOWN", primary="UP", control="WAIT", brti="DOWN", confirmed=False,
    )

    report = evaluate_brti_reversal_gate(
        [
            opposing_first, opposing_follow,
            stale_first, stale_follow,
            gap_first, gap_follow,
        ],
        holdout_fraction=0.5,
    )

    train = report["persistence_variant_comparison"]["train"]
    assert train["warnings"] == 0
    assert train["baseline_accuracy_pct"] == train["hypothetical_adjusted_accuracy_pct"]


def test_middle_persistence_requires_two_consecutive_aligned_observations():
    first = _row(
        "KXBTC15M-ONE", 410.0, 1000.0, 590.0,
        outcome="DOWN", primary="UP", control="DOWN", brti="DOWN", confirmed=True,
    )
    second = _row(
        "KXBTC15M-ONE", 440.0, 1000.0, 560.0,
        outcome="DOWN", primary="UP", control="WAIT", brti="UP", confirmed=False,
    )
    third = _row(
        "KXBTC15M-ONE", 470.0, 1000.0, 530.0,
        outcome="DOWN", primary="UP", control="WAIT", brti="DOWN", confirmed=False,
    )

    report = evaluate_brti_reversal_gate([first, second, third])

    assert report["persistence_variant_comparison"]["train"]["warnings"] == 0
    assert report["train"]["confirmed_reversal_warnings"] == 0
    assert report["diagnostic_only"] is True
    assert report["live_prediction_or_lock_effect"] is False



def test_feature_breakdown_includes_first_brti_opportunities_without_warnings():
    warned_true = _row(
        "KXBTC15M-WARNED", 410.0, 1000.0, 590.0,
        outcome="DOWN", primary="UP", control="DOWN", brti="DOWN", confirmed=True,
    )
    warned_true_follow = _row(
        "KXBTC15M-WARNED", 440.0, 1000.0, 560.0,
        outcome="DOWN", primary="UP", control="DOWN", brti="DOWN", confirmed=True,
    )
    unwarned_true = _row(
        "KXBTC15M-UNWARNED-TRUE", 1410.0, 2000.0, 590.0,
        outcome="DOWN", primary="UP", control="WAIT", brti="DOWN", confirmed=False,
    )
    unwarned_false = _row(
        "KXBTC15M-UNWARNED-FALSE", 2410.0, 3000.0, 590.0,
        outcome="UP", primary="UP", control="WAIT", brti="DOWN", confirmed=False,
    )
    no_opposing_brti = _row(
        "KXBTC15M-NO-OPPOSING-BRTI", 3410.0, 4000.0, 590.0,
        outcome="UP", primary="UP", control="WAIT", brti="UP", confirmed=False,
    )

    report = evaluate_brti_reversal_gate(
        [warned_true, warned_true_follow, unwarned_true, unwarned_false, no_opposing_brti],
        holdout_fraction=0.25,
    )
    feature = report["research_warning_comparison"]["train"][
        "strict_radar_brti"
    ]["feature_breakdown"]

    assert feature["opportunity_population"] == 3
    # The first opposing-BRTI snapshot for the unwarned contracts is included
    # as a control even though neither contract generated a strict warning.
    radar = feature["by_feature"]["radar_control_aligned"]["UNKNOWN"]
    assert radar["opportunities"] == 2
    assert radar["warnings"] == 0
    assert radar["no_warning_opportunities"] == 2
    assert radar["no_warning_true_reversals"] == 1
    assert radar["no_warning_false_reversals"] == 1
    assert radar["warning_rate_pct"] == 0.0



def test_feature_breakdown_scores_first_opportunity_direction_and_tracks_warning_status_separately():
    profile = {
        "radar_control_aligned": True,
        "aggressive_flow_aligned": True,
        "price_response_aligned": True,
    }
    opportunities = {
        "KXBTC15M-MATCH": {
            "proposed_reversal": "DOWN",
            "feature_profile": profile,
        },
        "KXBTC15M-DIVERGE": {
            "proposed_reversal": "DOWN",
            "feature_profile": profile,
        },
        "KXBTC15M-NO-WARNING": {
            "proposed_reversal": "DOWN",
            "feature_profile": profile,
        },
    }
    warnings = {
        "KXBTC15M-MATCH": {"proposed_reversal": "DOWN"},
        # Defensive fixture: warning direction must not overwrite the
        # first-opportunity direction used for the feature cohort outcome.
        "KXBTC15M-DIVERGE": {"proposed_reversal": "UP"},
    }
    contract_truth = {
        "KXBTC15M-MATCH": {"actual_outcome": "DOWN"},
        "KXBTC15M-DIVERGE": {"actual_outcome": "DOWN"},
        "KXBTC15M-NO-WARNING": {"actual_outcome": "UP"},
    }

    feature = _feature_breakdown(opportunities, warnings, contract_truth)
    cohort = feature["alignment_cohorts"]["Y/Y/Y"]

    assert cohort["opportunities"] == 3
    assert cohort["warnings"] == 2
    assert cohort["true_positives"] == 2
    assert cohort["false_positives"] == 0
    assert cohort["no_warning_false_reversals"] == 1
    assert cohort["warning_direction_matches_opportunity"] == 1
    assert cohort["warning_direction_mismatches_opportunity"] == 1
    assert feature["opportunity_outcome_direction"] == "FIRST_OPPOSING_BRTI_OPPORTUNITY"
    assert feature["warning_direction_consistency"] == {
        "warnings_with_opportunity": 2,
        "warnings_matching_opportunity_direction": 1,
        "warnings_mismatching_opportunity_direction": 1,
    }



def test_research_warning_metrics_lists_only_false_positive_contract_details():
    warnings = {
        "KXBTC15M-FP": {
            "reference_signal": "UP",
            "proposed_reversal": "DOWN",
            "warning_type": "STRICT_RADAR_BRTI",
            "seconds_remaining": 312.0,
            "epoch_ts": 1680000123.5,
            "feature_profile": {
                "leadership_state": "CONFIRMED",
                "aggressive_flow_aligned": False,
                "cross_venue_status": "READY",
            },
        },
        "KXBTC15M-TP": {
            "reference_signal": "UP",
            "proposed_reversal": "DOWN",
            "warning_type": "PERSISTENCE_BRTI_LIQUIDITY",
            "seconds_remaining": 270.0,
            "epoch_ts": 1680000456.5,
            "feature_profile": {"leadership_state": "ABSORPTION_WARNING"},
        },
    }
    truth = {
        "KXBTC15M-FP": {
            "primary_checkpoint_signal": "UP",
            "actual_outcome": "UP",
        },
        "KXBTC15M-TP": {
            "primary_checkpoint_signal": "UP",
            "actual_outcome": "DOWN",
        },
    }

    report = _research_warning_metrics(warnings, truth, {})

    assert report["false_positives"] == 1
    expected_false_positive = {
        "contract_ticker": "KXBTC15M-FP",
        "reference_signal": "UP",
        "proposed_reversal": "DOWN",
        "actual_outcome": "UP",
        "is_true_positive": False,
        "warning_type": "STRICT_RADAR_BRTI",
        "seconds_remaining": 312.0,
        "epoch_ts": 1680000123.5,
        "liquidity_score_aligned_to_checkpoint": None,
        "feature_profile": {
            "leadership_state": "CONFIRMED",
            "aggressive_flow_aligned": False,
            "cross_venue_status": "READY",
        },
    }
    assert report["false_positive_details"] == [expected_false_positive]
    assert len(report["warning_details"]) == 2
    assert report["warning_details"][0] == expected_false_positive
    assert report["warning_details"][1]["contract_ticker"] == "KXBTC15M-TP"
    assert report["warning_details"][1]["is_true_positive"] is True
    assert report["warning_details"][1]["feature_profile"]["leadership_state"] == "ABSORPTION_WARNING"



def test_research_feature_profile_includes_quantitative_warning_context():
    payload = {
        "radar_leadership": {
            "effective_control": "DOWN",
            "cross_venue_signal": "DOWN",
            "cross_venue_status": "READY",
            "kalshi_market_signal": "WAIT",
            "leadership_state": "CONFIRMED",
            "absorption_state": "NONE",
        },
        "settlement_win_radar": {
            "brti_price": 99950.0,
            "strike_price": 100000.0,
        },
        "input_eligibility": {"official_brti_fresh": True},
        "early_direction_persistence": {
            "status": "REVERSAL_RISK",
            "original_signal": "UP",
        },
        "evidence": {
            "evidence_families": {
                "aggressive_flow": {"signal": "DOWN", "score": 0.42},
                "price_response": {"signal": "DOWN", "score": 0.35},
                "passive_liquidity": {"score": -0.18},
            },
        },
    }

    profile = _research_feature_profile(payload, "UP", "DOWN")

    assert profile["official_brti_fresh"] is True
    assert profile["early_persistence_status"] == "REVERSAL_RISK"
    assert profile["early_persistence_original_signal"] == "UP"
    assert profile["brti_price"] == 99950.0
    assert profile["strike_price"] == 100000.0
    assert profile["brti_distance_usd"] == -50.0
    assert profile["brti_distance_bps"] == -5.0
    assert profile["aggressive_flow_score"] == 0.42
    assert profile["price_response_score"] == 0.35
    assert profile["passive_liquidity_score"] == -0.18
    assert profile["passive_liquidity_score_aligned_to_checkpoint"] == -0.18
