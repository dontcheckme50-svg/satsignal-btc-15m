from app.predictive_model_backtest import evaluate_predictive_model


def _observation(index, checkpoint, outcome, *, brti_fresh=True):
    remaining = {"10m": 600.0, "7m": 420.0, "5m": 300.0, "1m": 60.0}[checkpoint]
    close_ts = 1_800_000_000.0 + index * 900.0
    epoch = close_ts - remaining
    strike = 100_000.0
    distance_bps = 18.0 if outcome == "UP" else -18.0
    brti = strike * (1.0 + distance_bps / 10_000.0)
    payload = {
        "contract": {
            "ticker": f"KXBTC15M-TEST-{index}",
            "is_official_kalshi": True,
            "strike_source": "KALSHI_OFFICIAL",
            "strike_price": strike,
            "open_timestamp": close_ts - 900.0,
            "close_timestamp": close_ts,
        },
        "input_eligibility": {"official_brti_fresh": brti_fresh, "engine_inputs_fresh": brti_fresh},
        "evidence": {
            "official_brti_price": brti,
            "brti_spot_spread_bps": 1.2,
            "trade_delta_60s": 2.0 if outcome == "UP" else -2.0,
            "cvd_bias_score": 0.7 if outcome == "UP" else -0.7,
            "cvd_contract_complete": True,
            "momentum_score": 0.8 if outcome == "UP" else -0.8,
            "orderbook_imbalance": 0.4 if outcome == "UP" else -0.4,
            "volatility_annualized": 0.55,
        },
        "weakness": {"absorption_bias_score": 0.2 if outcome == "UP" else -0.2},
        "settlement_win_radar": {
            "trend_60s_bps": 1.5 if outcome == "UP" else -1.5,
            "up_probability": 0.62 if outcome == "UP" else 0.38,
        },
        "radar_leadership": {
            "effective_control": "UP" if outcome == "UP" else "DOWN",
            "control_margin": 0.3,
            "reversal_confirmed": False,
            "kalshi_yes_probability": 0.65 if outcome == "UP" else 0.35,
            "cross_venue_median_delta_ratio": 0.2 if outcome == "UP" else -0.2,
            "cross_venue_agreement_ratio": 0.8,
        },
        "forecast": {"up_probability": 0.60 if outcome == "UP" else 0.40},
        "final": {"up_probability": 0.58 if outcome == "UP" else 0.42},
    }
    return {
        "contract_ticker": f"KXBTC15M-TEST-{index}",
        "epoch_ts": epoch,
        "seconds_remaining": remaining,
        "settlement_source": "KALSHI_VERIFIED",
        "settled": 1,
        "actual_outcome": outcome,
        "payload": payload,
    }


def _dataset(count=60):
    rows = []
    for index in range(count):
        outcome = "UP" if index % 2 == 0 else "DOWN"
        for checkpoint in ("10m", "7m", "5m", "1m"):
            rows.append(_observation(index, checkpoint, outcome))
    return rows


def test_predictive_backtest_fits_separate_chronological_checkpoint_models():
    result = evaluate_predictive_model(_dataset())

    assert result["live_decisions_changed"] is False
    assert result["one_sample_per_contract_per_checkpoint"] is True
    for checkpoint in ("10m", "7m", "5m", "1m"):
        item = result["checkpoints"][checkpoint]
        assert item["model_status"] == "FITTED_CHRONOLOGICAL_HOLDOUT"
        assert item["eligible_contracts"] == 60
        assert item["training_contracts"] == 48
        assert item["holdout_contracts"] == 12
        assert item["holdout_model"]["contracts"] == 12
        assert item["holdout_model"]["brier_score"] < 0.25
        assert item["constant_50_50_baseline"]["brier_score"] == 0.25
        assert set(item["leave_one_feature_group_out_ablation"]) == {
            "official_price_vs_strike", "aggressive_flow_and_cvd",
            "book_and_absorption", "momentum_and_radar_trend", "kalshi_and_cross_venue",
            "radar_leadership", "volatility",
        }
        assert all(x["status"] == "FITTED" for x in item["leave_one_feature_group_out_ablation"].values())


def test_predictive_backtest_refuses_to_fit_without_enough_independent_contracts():
    result = evaluate_predictive_model(_dataset(39))

    for item in result["checkpoints"].values():
        assert item["model_status"] == "NOT_FITTED_INSUFFICIENT_INDEPENDENT_CONTRACTS"
        assert item["holdout_model"] is None


def test_predictive_backtest_rejects_snapshots_without_fresh_official_brti():
    rows = _dataset()
    # All four snapshots for one contract are stale and must be excluded.
    rows = [
        _observation(i, checkpoint, "UP" if i % 2 == 0 else "DOWN",
                     brti_fresh=(i != 0))
        for i in range(60)
        for checkpoint in ("10m", "7m", "5m", "1m")
    ]
    result = evaluate_predictive_model(rows)
    for item in result["checkpoints"].values():
        assert item["eligible_contracts"] == 59


def test_predictive_backtest_uses_newest_contracts_as_holdout():
    result = evaluate_predictive_model(_dataset())
    # 60 contracts -> newest 12 held out, leaving the first 48 for training.
    item = result["checkpoints"]["10m"]
    assert item["training_contracts"] == 48
    assert item["holdout_contracts"] == 12


def test_predictive_backtest_rejects_snapshots_with_stale_spot_or_book_inputs():
    rows = _dataset()
    for row in rows:
        if row["contract_ticker"].endswith("-0"):
            row["payload"]["input_eligibility"]["engine_inputs_fresh"] = False
    result = evaluate_predictive_model(rows)
    for item in result["checkpoints"].values():
        assert item["eligible_contracts"] == 59
