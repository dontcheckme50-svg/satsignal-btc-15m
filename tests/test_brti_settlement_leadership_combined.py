import pytest

from app.brti_settlement_leadership_combined import (
    audit_strong_leadership_gates,
    classify_leadership,
    evaluate_combined_brti_leadership_replay,
)


def _row(ticker, epoch, remaining, price, outcome="UP", strike=100.0, source="KALSHI_VERIFIED"):
    return {
        "contract_ticker": ticker,
        "epoch_ts": float(epoch),
        "seconds_remaining": float(remaining),
        "strike_price": float(strike),
        "brti_price": float(price),
        "actual_outcome": outcome,
        "settlement_source": source,
        "settled": 1,
        "status": "READY",
        "payload": {"expected_remaining_move": 5.0},
    }


def _contract(ticker, open_ts, outcome="UP", side="UP"):
    price = 102.0 if side == "UP" else 98.0
    return [
        _row(ticker, open_ts + 300, 600, price, outcome),
        _row(ticker, open_ts + 480, 420, price, outcome),
        _row(ticker, open_ts + 600, 300, price, outcome),
        _row(ticker, open_ts + 720, 180, price, outcome),
        _row(ticker, open_ts + 840, 60, price, outcome),
    ]


def test_classifies_strong_only_when_all_strength_conditions_agree():
    row = {
        "leader": "UP", "lead_cushion_ratio": 1.2,
        "side_persistence_seconds": 360, "side_changes": 1,
        "lead_trend": "STRENGTHENING",
    }
    assert classify_leadership(row) == "STRONG"


def test_classifies_unstable_side_changes_before_other_groups():
    row = {
        "leader": "DOWN", "lead_cushion_ratio": 1.4,
        "side_persistence_seconds": 400, "side_changes": 3,
        "lead_trend": "STRENGTHENING",
    }
    assert classify_leadership(row) == "UNSTABLE"


def test_classifies_weak_only_when_multiple_weakness_conditions_agree():
    row = {
        "leader": "UP", "lead_cushion_ratio": 0.3,
        "side_persistence_seconds": 120, "side_changes": 2,
        "lead_trend": "WEAKENING",
    }
    assert classify_leadership(row) == "WEAK"


def test_classifies_mixed_evidence_as_conflicting():
    row = {
        "leader": "UP", "lead_cushion_ratio": 1.2,
        "side_persistence_seconds": 100, "side_changes": 0,
        "lead_trend": "WEAKENING",
    }
    assert classify_leadership(row) == "CONFLICTING"


def test_10m_strong_candidate_is_checkpoint_limited_not_conflicting():
    row = {
        "leader": "UP", "lead_cushion_ratio": 1.2,
        "side_persistence_seconds": 299.0, "side_changes": 0,
        "lead_trend": "STRENGTHENING", "seconds_remaining": 600.0,
    }
    assert classify_leadership(row) == "CHECKPOINT_LIMITED"

    # At 7m, 480 seconds have elapsed; the 300s persistence requirement
    # is attainable, so a candidate missing that gate remains conflicting.
    later = {**row, "seconds_remaining": 420.0}
    assert classify_leadership(later) == "CONFLICTING"


def test_missing_features_are_reported_unclassified():
    assert classify_leadership({"leader": "UP"}) is None


def test_combined_replay_preserves_chronological_holdout_and_research_limits():
    rows = (
        _contract("KXBTC15M-A", 1000, outcome="UP", side="UP")
        + _contract("KXBTC15M-B", 2000, outcome="DOWN", side="DOWN")
        + _contract("KXBTC15M-C", 3000, outcome="UP", side="UP")
        + _contract("KXBTC15M-D", 4000, outcome="DOWN", side="UP")
        + [_row("KXBTC15M-PROXY", 5000, 600, 102, source="SPOT_CLOSE_PROXY")]
    )
    report = evaluate_combined_brti_leadership_replay(rows, holdout_fraction=0.25)

    assert report["accepted_contracts"] == 4
    # Rejections count invalid source rows, not the five snapshots that a
    # hypothetical five-row invalid contract would contain.
    assert report["rejected_snapshots_or_contract_rows"] == 1
    assert report["train_contracts"] == 3
    assert report["holdout_contracts"] == 1
    assert report["research_only"] is True
    assert report["production_behavior_changed"] is False
    assert report["freshness_validation"]["status"] == "NOT_TESTED"

    ten = report["checkpoint_metrics"]["10m"]
    assert ten["holdout"]["baseline"]["directional_calls"] == 1
    assert set(ten["holdout"]["groups"]) == {
        "STRONG", "WEAK", "UNSTABLE", "CONFLICTING", "CHECKPOINT_LIMITED"
    }
    assert "accuracy_delta_vs_baseline_pp" in ten["holdout"]["groups"]["STRONG"]
    assert "not independent predictions" in " ".join(report["interpretation_limits"])


def test_strong_gate_audit_reports_independent_gates_and_sequential_funnel():
    rows = [
        {
            "leader": "UP", "correct": True, "lead_cushion_ratio": 1.2,
            "side_persistence_seconds": 360, "side_changes": 0,
            "lead_trend": "STRENGTHENING",
        },
        {
            "leader": "UP", "correct": False, "lead_cushion_ratio": 0.8,
            "side_persistence_seconds": 360, "side_changes": 0,
            "lead_trend": "STRENGTHENING",
        },
        {
            "leader": "DOWN", "correct": True, "lead_cushion_ratio": 1.2,
            "side_persistence_seconds": 200, "side_changes": 0,
            "lead_trend": "STRENGTHENING",
        },
        {
            "leader": "UP", "correct": True, "lead_cushion_ratio": 1.2,
            "side_persistence_seconds": 360, "side_changes": 2,
            "lead_trend": "STRENGTHENING",
        },
        {
            "leader": "DOWN", "correct": True, "lead_cushion_ratio": 1.2,
            "side_persistence_seconds": 360, "side_changes": 0,
            "lead_trend": "WEAKENING",
        },
        {
            "leader": "WAIT", "correct": False, "lead_cushion_ratio": 0.1,
            "side_persistence_seconds": 10, "side_changes": 9,
            "lead_trend": "WEAKENING",
        },
    ]

    audit = audit_strong_leadership_gates(rows)
    assert audit["directional_rows"] == 5
    assert audit["feature_valid_rows"] == 5
    assert audit["feature_invalid_rows"] == 0
    assert {
        key: value["directional_calls"]
        for key, value in audit["independent_gate_passes"].items()
    } == {
        "cushion_gte_1": 4,
        "persistence_gte_300s": 4,
        "side_changes_lte_1": 4,
        "trend_supportive": 4,
    }
    assert {
        key: value["directional_calls"]
        for key, value in audit["sequential_funnel"].items()
    } == {
        "after_cushion_gte_1": 4,
        "after_persistence_gte_300s": 3,
        "after_side_changes_lte_1": 2,
        "after_trend_supportive": 1,
    }


def test_replay_rejects_invalid_holdout_fraction():
    with pytest.raises(ValueError):
        evaluate_combined_brti_leadership_replay([], holdout_fraction=1.0)


def test_combined_replay_accepts_compact_database_extracted_expected_move():
    rows = (
        _contract("KXBTC15M-A", 1000, outcome="UP", side="UP")
        + _contract("KXBTC15M-B", 2000, outcome="DOWN", side="DOWN")
    )
    for row in rows:
        row["expected_remaining_move"] = row["payload"].pop("expected_remaining_move")

    report = evaluate_combined_brti_leadership_replay(rows)
    assert report["accepted_contracts"] == 2
    assert report["accepted_snapshots"] == 10
    assert report["rejected_snapshots_or_contract_rows"] == 0

def test_strong_gate_audit_explains_checkpoint_persistence_ceiling():
    rows = [
        {
            "leader": "UP", "correct": True, "lead_cushion_ratio": 1.2,
            "side_persistence_seconds": 299.0, "side_changes": 0,
            "lead_trend": "STRENGTHENING", "seconds_remaining": 600.0,
        },
        {
            "leader": "DOWN", "correct": True, "lead_cushion_ratio": 1.1,
            "side_persistence_seconds": 280.0, "side_changes": 0,
            "lead_trend": "UNCHANGED", "seconds_remaining": 610.0,
        },
    ]

    audit = audit_strong_leadership_gates(rows)
    diagnostics = audit["persistence_diagnostics"]

    assert diagnostics["elapsed_since_contract_open_seconds"]["max"] == 300.0
    assert diagnostics["persistence_seconds"]["max"] == 299.0
    assert diagnostics["persistence_buckets"] == {
        "<60s": 0,
        "60-<180s": 0,
        "180-<300s": 2,
        ">=300s": 0,
    }
    assert diagnostics["persistence_exceeds_elapsed_rows"] == 0


def test_persistence_ratio_diagnostics_are_per_observation_and_do_not_apply_a_cutoff():
    rows = [
        {
            "leader": "UP", "correct": True, "lead_cushion_ratio": 1.2,
            "side_persistence_seconds": 240.0, "side_changes": 0,
            "lead_trend": "STRENGTHENING", "seconds_remaining": 600.0,
        },
        {
            "leader": "DOWN", "correct": False, "lead_cushion_ratio": 0.8,
            "side_persistence_seconds": 120.0, "side_changes": 1,
            "lead_trend": "UNCHANGED", "seconds_remaining": 600.0,
        },
    ]

    audit = audit_strong_leadership_gates(rows)
    ratio = audit["persistence_diagnostics"]["persistence_ratio"]

    assert ratio["method"] == "CONTINUOUS_PERSISTENCE_OVER_ELAPSED_DESCRIPTIVE_NO_CUTOFF"
    assert ratio["ratio_definition"] == "side_persistence_seconds / (900 - seconds_remaining)"
    assert ratio["all"]["count"] == 2
    assert ratio["all"]["median"] == 0.6
    assert ratio["correct"]["median"] == 0.8
    assert ratio["incorrect"]["median"] == 0.4
    assert ratio["higher_ratio_auc_for_correct_settlement_alignment"] == 1.0
    assert ratio["higher_ratio_auc_bootstrap_ci_95"] == [1.0, 1.0]
    assert ratio["auc_bootstrap_replicates"] == 1000
    assert ratio["auc_bootstrap_seed"] == 20261214
    assert ratio["ratios_over_1_count"] == 0
    assert "No threshold is selected" in ratio["note"]
