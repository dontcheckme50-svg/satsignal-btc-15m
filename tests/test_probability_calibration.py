from app.database import PredictionLedger


def _seed_settled_directional_rows(
    ledger: PredictionLedger, count: int, include_raw_probability: bool = True
) -> None:
    with ledger._connection() as conn:
        for index in range(count):
            # Deliberately overconfident historical forecasts with a mixed
            # outcome distribution, giving the calibrator something to learn.
            outcome = "UP" if index % 3 == 0 else "DOWN"
            conn.execute(
                """INSERT INTO predictions (
                    contract_ticker, timestamp_iso, epoch_ts, strike_price,
                    btc_price_at_pred, seconds_remaining, main_signal,
                    early_signal, final_signal, confidence, up_prob, down_prob,
                    pre_calibration_up_prob, regime, settled, actual_outcome, final_won, main_won,
                    early_won, is_official_lock, settlement_source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, 1, 'KALSHI_VERIFIED')""",
                (
                    f"KXBTC15M-26NOV{(index // 96) + 1:02d}{(index % 96 // 4):02d}{(index % 4) * 15:02d}-{(index % 4) * 15:02d}", "2026-01-01T00:00:00Z", float(index),
                    100000.0, 100010.0, 100.0, "UP", "UP", "UP",
                    80.0, 0.8, 0.2, 0.5 if include_raw_probability else None,
                    "STABLE", outcome,
                    int(outcome == "UP"), int(outcome == "UP"),
                    int(outcome == "UP"),
                ),
            )


def test_probability_calibration_stays_identity_with_insufficient_samples(tmp_path):
    ledger = PredictionLedger()
    _seed_settled_directional_rows(ledger, 29)

    weights = ledger.get_engine_weights()

    assert weights["calibration_samples"] == 0
    assert weights["calibration_slope"] == 1.0
    assert weights["calibration_intercept"] == 0.0


def test_probability_calibration_activates_only_after_minimum_settled_sample(tmp_path):
    ledger = PredictionLedger()
    _seed_settled_directional_rows(ledger, 45)

    weights = ledger.get_engine_weights()

    assert weights["calibration_samples"] == 45
    assert 0.25 <= weights["calibration_slope"] <= 2.5
    assert -1.0 <= weights["calibration_intercept"] <= 1.0


def test_probability_calibration_ignores_legacy_rows_without_raw_probability():
    ledger = PredictionLedger()
    _seed_settled_directional_rows(ledger, 45, include_raw_probability=False)

    weights = ledger.get_engine_weights()

    assert weights["calibration_samples"] == 0
    assert weights["calibration_slope"] == 1.0
    assert weights["calibration_intercept"] == 0.0



def _seed_forecast_locks(ledger: PredictionLedger, count: int, include_raw_probability: bool = True) -> None:
    with ledger._connection() as conn:
        for index in range(count):
            outcome = "UP" if index % 3 == 0 else "DOWN"
            ticker = f"KXBTC15M-26NOV{(index // 96) + 1:02d}{(index % 96 // 4):02d}{(index % 4) * 15:02d}-{(index % 4) * 15:02d}"
            conn.execute(
                """INSERT INTO forecast_locks (
                    contract_ticker, timestamp_iso, epoch_ts, signal, confidence,
                    up_prob, down_prob, pre_calibration_up_prob, forecast_mode,
                    strike_price, btc_price_at_lock, settled, settlement_source,
                    actual_outcome, won
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'OFFICIAL_BRTI', ?, ?, 1,
                          'KALSHI_VERIFIED', ?, ?)""",
                (ticker, "2026-01-01T00:00:00Z", float(index), "UP", 90.0,
                 0.9, 0.1, 0.5 if include_raw_probability else None,
                 100000.0, 100010.0, outcome, int(outcome == "UP")),
            )


def test_forecast_calibration_uses_pre_calibration_probability():
    ledger = PredictionLedger()
    _seed_forecast_locks(ledger, 30)

    calibration = ledger.get_forecast_calibration()

    assert calibration["calibration_samples"] == 30
    # Raw probability is 0.5 for every row, so the fitted slope stays near its
    # identity prior even though the calibrated/stored probability is 0.9.
    assert 0.9 <= calibration["calibration_slope"] <= 1.1
    assert calibration["calibration_intercept"] < 0.0


def test_forecast_calibration_excludes_legacy_locks_without_raw_probability():
    ledger = PredictionLedger()
    _seed_forecast_locks(ledger, 30, include_raw_probability=False)

    calibration = ledger.get_forecast_calibration()

    assert calibration["calibration_samples"] == 0
    assert calibration["calibration_slope"] == 1.0
    assert calibration["calibration_intercept"] == 0.0
