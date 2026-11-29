import pytest

from app.win_radar_backtest import evaluate_settlement_win_radar


def _row(ticker, epoch, remaining, outcome="UP", signal="UP", probability=0.8, source="KALSHI_VERIFIED"):
    return {
        "contract_ticker": ticker,
        "epoch_ts": float(epoch),
        "seconds_remaining": float(remaining),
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
