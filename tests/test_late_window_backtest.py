import pytest

from app.late_window_backtest import evaluate_late_window_history


def _row(ticker, epoch, signal="UP", outcome="UP", up=0.8, remaining=180):
    return {
        "contract_ticker": ticker,
        "epoch_ts": float(epoch),
        "seconds_remaining": float(remaining),
        "up_probability": up,
        "down_probability": 1.0 - up,
        "signal": signal,
        "settled": 1,
        "settlement_source": "KALSHI_VERIFIED",
        "actual_outcome": outcome,
        "payload": {"sigma_1m": 0.001, "z_score": 2.0},
        "ask_price": 0.7,
    }


def test_repeated_snapshots_are_not_counted_as_independent_directional_bets():
    rows = [
        _row("KXBTC15M-A", 100, "UP", "UP"),
        _row("KXBTC15M-A", 110, "UP", "UP"),
        _row("KXBTC15M-A", 120, "DOWN", "UP"),
        _row("KXBTC15M-B", 200, "DOWN", "DOWN", up=0.2),
    ]
    report = evaluate_late_window_history(rows)
    assert report["accepted_observations"] == 4
    assert report["independent_contracts"] == 2
    # Latest directional call for A is DOWN (wrong); B is DOWN (correct).
    assert report["train"]["directional_contracts"] == 1
    assert report["train"]["accuracy_pct"] == 0.0
    assert report["holdout"]["directional_contracts"] == 1
    assert report["holdout"]["accuracy_pct"] == 100.0


def test_only_official_kalshi_settlements_are_accepted():
    official = _row("KXBTC15M-A", 100)
    proxy = {**_row("KXBTC15M-B", 200), "settlement_source": "SPOT_CLOSE_PROXY"}
    other_market = _row("KXETH15M-C", 300)
    report = evaluate_late_window_history([official, proxy, other_market])
    assert report["accepted_observations"] == 1
    assert report["rejected_observations"] == 2


def test_conflicting_official_outcomes_exclude_entire_contract():
    rows = [
        _row("KXBTC15M-A", 100, outcome="UP"),
        _row("KXBTC15M-A", 110, outcome="DOWN"),
        _row("KXBTC15M-B", 200, outcome="UP"),
    ]
    report = evaluate_late_window_history(rows)
    assert report["accepted_observations"] == 1
    assert report["rejected_observations"] == 2
    assert report["independent_contracts"] == 1


def test_horizon_slices_separate_early_and_late_parts_of_window():
    rows = [
        _row("KXBTC15M-A", 100, remaining=120),
        _row("KXBTC15M-B", 200, remaining=180),
    ]
    report = evaluate_late_window_history(rows)
    assert report["horizon_slices_descriptive_only"]["90_to_150_seconds"]["observations"] == 1
    assert report["horizon_slices_descriptive_only"]["150_to_240_seconds"]["observations"] == 1


def test_holdout_fraction_must_be_valid():
    with pytest.raises(ValueError):
        evaluate_late_window_history([], holdout_fraction=1.0)
