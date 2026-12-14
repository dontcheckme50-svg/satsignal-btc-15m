import pytest

from app.brti_settlement_leadership_replay import (
    _feature_analysis,
    evaluate_brti_settlement_leadership_replay,
)


def _row(ticker, epoch, remaining, price, outcome="UP", strike=100.0,
         source="KALSHI_VERIFIED", status="READY", expected=5.0):
    return {
        "contract_ticker": ticker,
        "epoch_ts": float(epoch),
        "seconds_remaining": float(remaining),
        "strike_price": float(strike),
        "brti_price": float(price),
        "actual_outcome": outcome,
        "settlement_source": source,
        "settled": 1,
        "status": status,
        "payload": {"expected_remaining_move": float(expected)},
    }


def _contract(ticker, open_ts, outcome="UP", strike=100.0, side="UP"):
    price = 102.0 if side == "UP" else 98.0
    # Exact checkpoint snapshots plus a current row to provide a path ending
    # at the checkpoint. Timestamps are contract-open + elapsed seconds.
    return [
        _row(ticker, open_ts + 300, 600, price, outcome, strike),
        _row(ticker, open_ts + 480, 420, price, outcome, strike),
        _row(ticker, open_ts + 600, 300, price, outcome, strike),
        _row(ticker, open_ts + 720, 180, price, outcome, strike),
        _row(ticker, open_ts + 840, 60, price, outcome, strike),
    ]


def test_replay_uses_verified_official_contracts_and_chronological_holdout():
    rows = (
        _contract("KXBTC15M-A", 1000, outcome="UP")
        + _contract("KXBTC15M-B", 2000, outcome="DOWN", side="DOWN")
        + _contract("KXBTC15M-C", 3000, outcome="UP")
        + [_row("KXBTC15M-PROXY", 4000, 600, 102, source="SPOT_CLOSE_PROXY")]
    )
    report = evaluate_brti_settlement_leadership_replay(rows, holdout_fraction=0.25)
    assert report["accepted_contracts"] == 3
    assert report["holdout_contracts"] == 1
    assert report["checkpoint_metrics"]["10m"]["all"]["contracts_available"] == 3
    assert report["checkpoint_metrics"]["10m"]["holdout"]["contracts_available"] == 1
    assert report["historical_tick_replay"] is False


def test_replay_never_uses_snapshot_after_checkpoint():
    rows = _contract("KXBTC15M-A", 1000)
    # A later observation has the opposite side and is closer in absolute
    # time to 10m, but is after the checkpoint and must not be used.
    rows.append(_row("KXBTC15M-A", 1301, 599, 98, outcome="UP"))
    report = evaluate_brti_settlement_leadership_replay(rows)
    ten = report["checkpoint_metrics"]["10m"]["all"]
    assert ten["directional_accuracy_pct"] == 100.0


def test_replay_marks_feed_freshness_as_not_tested():
    report = evaluate_brti_settlement_leadership_replay(_contract("KXBTC15M-A", 1000))
    assert report["freshness_validation"]["status"] == "NOT_TESTED"
    assert report["freshness_validation"]["replay_assumption_age_seconds"] == 0.0
    assert "no official BRTI source tick timestamp" in report["freshness_validation"]["reason"]


def test_replay_rejects_contract_with_inconsistent_strike_or_outcome():
    rows = _contract("KXBTC15M-A", 1000)
    rows[1]["strike_price"] = 101.0
    rows += _contract("KXBTC15M-B", 2000)
    rows[-1]["actual_outcome"] = "DOWN"
    report = evaluate_brti_settlement_leadership_replay(rows)
    assert report["accepted_contracts"] == 0
    assert report["rejected_snapshots_or_contract_rows"] == 10


def test_replay_requires_expected_move_and_official_verified_settlement():
    rows = _contract("KXBTC15M-A", 1000)
    rows[0]["payload"] = {}
    report = evaluate_brti_settlement_leadership_replay(rows)
    assert report["accepted_snapshots"] == 4
    assert report["rejected_snapshots_or_contract_rows"] == 1


def test_replay_does_not_emit_probabilities_or_trade_authorization():
    report = evaluate_brti_settlement_leadership_replay(_contract("KXBTC15M-A", 1000))
    assert "probability" not in str(report).lower()
    assert "trade_authorization" not in report


def test_replay_rejects_invalid_holdout_fraction():
    with pytest.raises(ValueError):
        evaluate_brti_settlement_leadership_replay([], holdout_fraction=1.0)



def test_replay_reports_fixed_feature_buckets_separately_for_holdout():
    rows = (
        _contract("KXBTC15M-A", 1000, outcome="UP")
        + _contract("KXBTC15M-B", 2000, outcome="DOWN", side="DOWN")
        + _contract("KXBTC15M-C", 3000, outcome="UP")
        # The latest contract deliberately has only its 10m checkpoint row.
        # With no earlier observation 60s before that checkpoint, its trend
        # must be BUILDING_HISTORY rather than inferred from later snapshots.
        + [_row("KXBTC15M-D", 4300, 600, 98, outcome="DOWN")]
    )
    report = evaluate_brti_settlement_leadership_replay(rows)
    ten = report["checkpoint_metrics"]["10m"]
    analysis = ten["feature_analysis"]
    assert analysis["method"] == "FIXED_DESCRIPTIVE_BUCKETS_NO_FITTED_THRESHOLDS"
    holdout_cushion = analysis["holdout"]["lead_cushion_ratio"]["buckets"]
    assert holdout_cushion["0.25-<0.50"]["contracts_available"] == 1
    assert holdout_cushion["0.25-<0.50"]["directional_accuracy_pct"] == 100.0
    assert analysis["holdout"]["side_changes"]["buckets"]["0"]["contracts_available"] == 1
    assert analysis["holdout"]["lead_trend"]["buckets"]["BUILDING_HISTORY"]["contracts_available"] == 1
    assert analysis["train"]["lead_cushion_ratio"]["buckets"]["0.25-<0.50"]["contracts_available"] == 3


def test_feature_analysis_keeps_all_feature_buckets_and_does_not_claim_edge():
    rows = _contract("KXBTC15M-A", 1000)
    report = evaluate_brti_settlement_leadership_replay(rows)
    ten = report["checkpoint_metrics"]["10m"]
    assert set(ten["feature_analysis"]["holdout"]) == {
        "lead_cushion_ratio",
        "side_persistence_seconds",
        "side_changes",
        "lead_trend",
    }
    assert any(
        "not independent predictions" in item
        for item in report["interpretation_limits"]
    )


def test_feature_buckets_report_same_split_baseline_lift_and_wilson_intervals():
    rows = [
        {
            "leader": "UP", "correct": True, "lead_cushion_ratio": 0.5,
            "side_persistence_seconds": 120.0, "side_changes": 0,
            "lead_trend": "STRENGTHENING",
        },
        {
            "leader": "DOWN", "correct": False, "lead_cushion_ratio": 0.4,
            "side_persistence_seconds": 90.0, "side_changes": 1,
            "lead_trend": "STRENGTHENING",
        },
        {
            "leader": "UP", "correct": True, "lead_cushion_ratio": 0.8,
            "side_persistence_seconds": 240.0, "side_changes": 2,
            "lead_trend": "WEAKENING",
        },
    ]
    analysis = _feature_analysis(rows)
    trend = analysis["lead_trend"]
    assert trend["baseline"]["directional_calls"] == 3
    assert trend["baseline"]["directional_accuracy_pct"] == pytest.approx(66.67)
    strengthening = trend["buckets"]["STRENGTHENING"]
    assert strengthening["directional_calls"] == 2
    assert strengthening["directional_accuracy_pct"] == 50.0
    assert strengthening["baseline_directional_accuracy_pct"] == pytest.approx(66.67)
    assert strengthening["accuracy_delta_vs_baseline_pp"] == pytest.approx(-16.67)
    assert strengthening["accuracy_ci_95_pct"] is not None
    weakening = trend["buckets"]["WEAKENING"]
    assert weakening["accuracy_delta_vs_baseline_pp"] == pytest.approx(33.33)
    assert weakening["accuracy_ci_95_pct"] is not None
