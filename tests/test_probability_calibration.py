from app.database import PredictionLedger


def _exchange_ticker(index: int) -> str:
    hour, quarter = divmod(index, 4)
    minute = quarter * 15
    return f"KXBTC15M-26NOV17{hour:02d}{minute:02d}-{index % 60:02d}"


def _insert_settled_row(conn, ticker: str, source: str, index: int) -> None:
    outcome = "UP" if index % 3 == 0 else "DOWN"
    conn.execute(
        """INSERT INTO predictions (
            contract_ticker, timestamp_iso, epoch_ts, strike_price,
            btc_price_at_pred, seconds_remaining, main_signal,
            early_signal, final_signal, confidence, up_prob, down_prob,
            regime, settled, settlement_source, actual_outcome, final_won,
            main_won, early_won, is_official_lock
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, 1)""",
        (
            ticker, "2026-11-17 12:00:00 UTC", float(index),
            100000.0, 100010.0, 100.0, "UP", "UP", "UP",
            80.0, 0.8, 0.2, "STABLE", source, outcome,
            int(outcome == "UP"), int(outcome == "UP"), int(outcome == "UP"),
        ),
    )


def _seed_settled_directional_rows(ledger: PredictionLedger, count: int) -> None:
    with ledger._connection() as conn:
        for index in range(count):
            # Deliberately overconfident historical forecasts with a mixed
            # outcome distribution, giving the calibrator something to learn.
            _insert_settled_row(
                conn, _exchange_ticker(index), "KALSHI_VERIFIED", index
            )


def _seed_excluded_calibration_rows(ledger: PredictionLedger) -> None:
    with ledger._connection() as conn:
        # These synthetic tickers are deliberately labelled verified. The
        # ticker-format gate must still keep them out of calibration.
        for index in range(4):
            _insert_settled_row(
                conn, f"KXBTC15M-TEST-CAL-{index}", "KALSHI_VERIFIED", 100 + index
            )
        # Real-format tickers graded by a spot proxy are not official outcomes.
        for index in range(4):
            _insert_settled_row(
                conn, _exchange_ticker(50 + index), "SPOT_CLOSE_PROXY", 200 + index
            )


def test_probability_calibration_stays_identity_with_insufficient_verified_samples(tmp_path):
    ledger = PredictionLedger()
    _seed_settled_directional_rows(ledger, 29)
    _seed_excluded_calibration_rows(ledger)

    weights = ledger.get_engine_weights()

    # 37 settled rows exist, but only 29 are valid Kalshi-verified contracts.
    assert weights["calibration_samples"] == 0
    assert weights["calibration_slope"] == 1.0
    assert weights["calibration_intercept"] == 0.0


def test_probability_calibration_activates_only_after_minimum_verified_sample(tmp_path):
    ledger = PredictionLedger()
    _seed_settled_directional_rows(ledger, 45)
    _seed_excluded_calibration_rows(ledger)

    weights = ledger.get_engine_weights()

    # Synthetic and proxy rows must not inflate the 45 eligible samples.
    assert weights["calibration_samples"] == 45
    assert 0.25 <= weights["calibration_slope"] <= 2.5
    assert -1.0 <= weights["calibration_intercept"] <= 1.0
