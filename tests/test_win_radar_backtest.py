import pytest

from app.win_radar_backtest import evaluate_settlement_win_radar


def _row(ticker, epoch, remaining, outcome="UP", signal="UP", probability=0.8, source="KALSHI_VERIFIED"):
    return {
        "contract_ticker": ticker,
        "epoch_ts": float(epoch),
        "seconds_remaining": float(remaining),
        "contract_close_ts": float(epoch) + float(remaining),
        "strike_price": 100000.0,
        "brti_price": 100100.0,
        "up_probability": float(probability),
        "down_probability": 1.0 - float(probability),
        "signal": signal,
        "settled": 1,
        "status": "READY",
        "settlement_source": source,
        "actual_outcome": outcome,
    }


def test_backtest_accepts_only_official_verified_settlements():
    rows = [
        _row("KXBTC15M-A", 100, 600),
        _row("KXBTC15M-PROXY", 110, 600, source="SPOT_CLOSE_PROXY"),
        _row("SYNTH-BTC15M-B", 120, 600),
    ]
    report = evaluate_settlement_win_radar(rows)
    assert report["accepted_observations"] == 1
    assert report["rejected_observations"] == 2
    assert report["independent_contracts"] == 1
    assert report["holdout"]["observations"] == 0


def test_backtest_keeps_every_observation_for_a_contract_in_one_split():
    rows = [
        _row("KXBTC15M-A", 100, 600),
        _row("KXBTC15M-A", 150, 300),
        _row("KXBTC15M-B", 200, 600),
        _row("KXBTC15M-C", 300, 60),
        _row("KXBTC15M-C", 350, 50),
        _row("KXBTC15M-D", 400, 600),
    ]
    report = evaluate_settlement_win_radar(rows, holdout_fraction=0.25)
    assert report["holdout_contracts"] == ["KXBTC15M-D"]
    assert report["train_contracts"] == ["KXBTC15M-A", "KXBTC15M-B", "KXBTC15M-C"]
    assert report["train"]["observations"] == 5
    assert report["holdout"]["observations"] == 1


def test_backtest_uses_equal_contract_weight_and_checkpoint_windows():
    rows = [
        _row("KXBTC15M-A", 100, 600, probability=0.8),
        _row("KXBTC15M-A", 110, 300, probability=0.7),
        _row("KXBTC15M-A", 120, 60, probability=0.6),
        _row("KXBTC15M-B", 200, 60, outcome="DOWN", signal="DOWN", probability=0.3),
    ]
    report = evaluate_settlement_win_radar(rows)
    # A contract A average Brier is (.04 + .09 + .16)/3; B is .09.
    assert report["checkpoint_contract_metrics"]["10m"]["contracts"] == 1
    assert report["checkpoint_contract_metrics"]["5m"]["contracts"] == 1
    assert report["checkpoint_contract_metrics"]["1m"]["contracts"] == 2
    assert report["independent_contracts"] == 2
    assert report["calibration_status"] == "NOT_FITTED_INSUFFICIENT_CONTRACTS"


def test_backtest_excludes_contracts_with_conflicting_verified_outcomes():
    rows = [
        _row("KXBTC15M-CONFLICT", 100, 600, outcome="UP"),
        _row("KXBTC15M-CONFLICT", 110, 300, outcome="DOWN"),
        _row("KXBTC15M-CLEAN", 200, 600),
    ]
    report = evaluate_settlement_win_radar(rows)
    assert report["accepted_observations"] == 1
    assert report["rejected_observations"] == 2
    assert report["independent_contracts"] == 1


def test_backtest_wait_counts_for_brier_but_not_directional_accuracy():
    report = evaluate_settlement_win_radar([
        _row("KXBTC15M-WAIT", 100, 60, outcome="DOWN", signal="WAIT", probability=0.55)
    ])
    assert report["train"]["observations"] == 1
    assert report["train"]["directional_calls"] == 0
    assert report["train"]["directional_accuracy_pct"] is None


def test_backtest_validates_timestamp_against_official_ticker_close():
    from datetime import datetime, timezone
    from app.win_radar_backtest import _ticker_close_timestamp, evaluate_settlement_win_radar

    ticker = "KXBTC15M-26NOV301914-00"
    expected_close = datetime(2026, 11, 30, 19, 29, tzinfo=timezone.utc).timestamp()
    assert _ticker_close_timestamp(ticker) == expected_close
    valid = _row(ticker, expected_close - 600.0, 600.0)
    valid.pop("contract_close_ts")
    report = evaluate_settlement_win_radar([valid])
    assert report["accepted_observations"] == 1


def test_backtest_rejects_contract_clock_mismatch_and_malformed_ticker():
    from app.win_radar_backtest import evaluate_settlement_win_radar

    mismatched = _row("KXBTC15M-26NOV301914-00", 1_000_000.0, 600.0)
    mismatched["contract_close_ts"] += 1.5
    malformed = _row("KXBTC15M-NOT-A-TICKER", 1_000_000.0, 600.0)
    malformed.pop("contract_close_ts")
    report = evaluate_settlement_win_radar([mismatched, malformed])
    assert report["accepted_observations"] == 0
    assert report["rejected_observations"] == 2


def test_backtest_rejects_invalid_holdout_fraction():
    with pytest.raises(ValueError):
        evaluate_settlement_win_radar([], holdout_fraction=1.0)



def test_backtest_equal_weights_contracts_not_snapshot_counts():
    rows = [
        _row("KXBTC15M-MANY", 100, 600, probability=0.8),
        _row("KXBTC15M-MANY", 110, 300, probability=0.7),
        _row("KXBTC15M-MANY", 120, 60, probability=0.6),
        _row("KXBTC15M-ONE", 200, 600, probability=0.7),
        _row("KXBTC15M-HOLDOUT", 300, 600, probability=0.6),
    ]
    report = evaluate_settlement_win_radar(rows, holdout_fraction=0.25)
    # The newest contract is held out. In train, the 3-snapshot contract
    # and 1-snapshot contract each contribute exactly one mean Brier score.
    many_mean = (0.04 + 0.09 + 0.16) / 3
    one_mean = 0.09
    assert report["train"]["observations"] == 4
    assert report["train"]["contracts"] == 2
    assert report["train"]["contract_mean_brier_score"] == pytest.approx(
        (many_mean + one_mean) / 2, abs=5e-7
    )


def _shadow_row(ticker, epoch, remaining, outcome="UP", baseline_signal="UP",
                shadow_signal="UP", source="KALSHI_VERIFIED", shadow_status="SHADOW_DIRECTIONAL"):
    row = _row(
        ticker, epoch, remaining, outcome=outcome, signal=baseline_signal,
        source=source,
    )
    row["payload"] = {
        "intelligence_shadow": {
            "status": shadow_status,
            "signal": shadow_signal,
            "up_alignment": 0.8 if shadow_signal == "UP" else 0.2,
            "down_alignment": 0.2 if shadow_signal == "UP" else 0.8,
        }
    }
    return row


def test_shadow_evaluation_compares_baseline_and_shadow_on_same_official_cohort():
    from app.win_radar_backtest import evaluate_settlement_win_radar_shadow

    rows = [
        _shadow_row("KXBTC15M-A", 100, 600, outcome="UP", baseline_signal="UP", shadow_signal="DOWN"),
        _shadow_row("KXBTC15M-B", 200, 600, outcome="DOWN", baseline_signal="UP", shadow_signal="DOWN"),
        _shadow_row("KXBTC15M-C", 300, 300, outcome="UP", baseline_signal="DOWN", shadow_signal="UP"),
        _shadow_row("KXBTC15M-D", 400, 60, outcome="DOWN", baseline_signal="DOWN", shadow_signal="UP"),
        _shadow_row("KXBTC15M-PROXY", 500, 600, outcome="UP", source="SPOT_CLOSE_PROXY"),
    ]
    report = evaluate_settlement_win_radar_shadow(rows, holdout_fraction=0.25)

    cohort = report["all_same_cohort"]
    assert report["comparison_cohort_observations"] == 4
    assert report["independent_shadow_contracts"] == 4
    assert cohort["baseline"]["observations"] == cohort["shadow"]["observations"] == 4
    assert cohort["baseline"]["directional_accuracy_pct"] == 50.0
    assert cohort["shadow"]["directional_accuracy_pct"] == 50.0
    assert report["holdout_contracts"] == ["KXBTC15M-D"]
    assert report["holdout"]["baseline"]["observations"] == 1
    assert report["holdout"]["shadow"]["observations"] == 1
    assert report["baseline_probability_evaluation"]["accepted_observations"] == 4


def test_shadow_evaluation_reports_coverage_and_does_not_score_wait_as_direction():
    from app.win_radar_backtest import evaluate_settlement_win_radar_shadow

    rows = [
        _shadow_row("KXBTC15M-A", 100, 600, outcome="UP", shadow_signal="UP"),
        _shadow_row("KXBTC15M-B", 200, 600, outcome="DOWN", shadow_signal="WAIT", shadow_status="SHADOW_CONFLICT_OR_CHOP"),
        _shadow_row("KXBTC15M-C", 300, 600, outcome="UP", shadow_signal="UP"),
    ]
    report = evaluate_settlement_win_radar_shadow(rows)
    shadow = report["all_same_cohort"]["shadow"]
    assert shadow["observations"] == 3
    assert shadow["directional_calls"] == 2
    assert shadow["coverage_pct"] == pytest.approx(66.67)
    assert shadow["directional_accuracy_pct"] == 100.0
    assert report["shadow_missing_or_wait_observations"] == 1


def test_shadow_evaluation_accepts_generator_input_and_excludes_proxy_rows():
    from app.win_radar_backtest import evaluate_settlement_win_radar_shadow

    rows = (
        _shadow_row("KXBTC15M-A", 100, 600, outcome="UP"),
        _shadow_row("KXBTC15M-PROXY", 200, 600, outcome="UP", source="SPOT_CLOSE_PROXY"),
    )
    report = evaluate_settlement_win_radar_shadow(iter(rows))
    assert report["comparison_cohort_observations"] == 1
    assert report["all_same_cohort"]["shadow"]["directional_calls"] == 1



def test_checkpoint_arbitration_uses_baseline_on_conflict_and_waits_when_insufficient():
    from app.win_radar_backtest import evaluate_settlement_win_radar_arbitration

    rows = [
        _shadow_row("KXBTC15M-A", 100, 600, outcome="UP", baseline_signal="UP", shadow_signal="DOWN"),
        _shadow_row("KXBTC15M-B", 200, 600, outcome="DOWN", baseline_signal="UP", shadow_signal="DOWN"),
        _shadow_row("KXBTC15M-C", 300, 600, outcome="UP", baseline_signal="DOWN", shadow_signal="UP"),
        _shadow_row("KXBTC15M-D", 400, 600, outcome="DOWN", baseline_signal="DOWN", shadow_signal="DOWN"),
    ]
    rows[0]["payload"]["intelligence_shadow"]["component_votes"] = {
        "family_official_brti": "UP", "family_kalshi_market": "DOWN"
    }
    rows[1]["payload"]["intelligence_shadow"]["component_votes"] = {
        "family_official_brti": "DOWN", "family_kalshi_market": "UP"
    }
    rows[2]["payload"]["intelligence_shadow"]["component_votes"] = {
        "family_official_brti": "UP", "family_kalshi_market": "UP"
    }
    rows[3]["payload"]["intelligence_shadow"]["component_votes"] = {
        "family_official_brti": "DOWN"
    }

    report = evaluate_settlement_win_radar_arbitration(rows, holdout_fraction=0.25)
    checkpoint = report["checkpoint_metrics"]["10m"]["all"]
    assert checkpoint["contracts"] == 4
    assert checkpoint["family_cohorts"]["CONFLICT"] == 2
    assert checkpoint["family_cohorts"]["UP_ALIGNED"] == 1
    assert checkpoint["family_cohorts"]["INSUFFICIENT"] == 1
    assert checkpoint["arbitration"]["directional_calls"] == 3
    assert checkpoint["arbitration"]["waits"] == 1
    paired = checkpoint["common_directional_comparison"]
    assert paired["common_directional_calls"] == 3
    assert paired["baseline_accuracy_pct"] == pytest.approx(33.33)
    assert paired["arbitration_accuracy_pct"] == pytest.approx(66.67)
    assert paired["accuracy_delta_percentage_points"] == pytest.approx(33.34)
    assert report["holdout_contracts"] == ["KXBTC15M-D"]


def test_checkpoint_arbitration_selects_nearest_observation_per_contract_and_adds_7m():
    from app.win_radar_backtest import evaluate_settlement_win_radar_arbitration

    rows = [
        _shadow_row("KXBTC15M-A", 100, 600, outcome="UP"),
        _shadow_row("KXBTC15M-A", 110, 570, outcome="UP"),
        _shadow_row("KXBTC15M-B", 200, 420, outcome="DOWN", baseline_signal="DOWN", shadow_signal="DOWN"),
        _shadow_row("KXBTC15M-C", 300, 300, outcome="UP"),
        _shadow_row("KXBTC15M-D", 400, 60, outcome="DOWN", baseline_signal="DOWN", shadow_signal="DOWN"),
    ]
    for row in rows:
        row["payload"]["intelligence_shadow"]["component_votes"] = {
            "family_official_brti": row["payload"]["intelligence_shadow"]["signal"],
            "family_kalshi_market": row["payload"]["intelligence_shadow"]["signal"],
        }

    report = evaluate_settlement_win_radar_arbitration(rows, holdout_fraction=0.25)
    assert report["checkpoint_metrics"]["10m"]["all"]["contracts"] == 1
    assert report["checkpoint_metrics"]["7m"]["all"]["contracts"] == 1
    assert report["checkpoint_metrics"]["5m"]["all"]["contracts"] == 1
    assert report["checkpoint_metrics"]["1m"]["all"]["contracts"] == 1
    assert report["checkpoint_metrics"]["10m"]["all"]["baseline"]["contracts"] == 1


def test_checkpoint_arbitration_rejects_proxy_settlements():
    from app.win_radar_backtest import evaluate_settlement_win_radar_arbitration

    rows = [
        _shadow_row("KXBTC15M-A", 100, 600),
        _shadow_row("KXBTC15M-PROXY", 200, 600, source="SPOT_CLOSE_PROXY"),
    ]
    report = evaluate_settlement_win_radar_arbitration(rows)
    assert report["accepted_observations"] == 1
    assert report["rejected_observations"] == 1
