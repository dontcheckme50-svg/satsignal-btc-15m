import math

from app.late_window_strategy import evaluate_late_window


def _history(now=10000.0, strike=100000.0):
    rows = []
    # One minute close observations over the prior hour, with small alternating
    # returns so the measured sigma is positive and history is fully populated.
    first_minute_start = math.floor((now - 3600) / 60.0) * 60.0
    for minute in range(60):
        ts = first_minute_start + minute * 60 + 59
        price = strike * (1.0 + (0.0002 if minute % 2 else -0.0002))
        rows.append((ts, price))
    return rows


def _args(**updates):
    values = dict(
        now=9800.0,
        ticker="KXBTC15M-TEST",
        open_timestamp=9000.0,
        close_timestamp=10000.0,
        official_strike=100000.0,
        strike_source="KALSHI_OFFICIAL",
        official_brti_price=100500.0,
        official_brti_age_seconds=0.2,
        official_brti_history=_history(),
        yes_ask=0.80,
        no_ask=0.20,
    )
    values.update(updates)
    return values


def test_late_window_candidate_is_shadow_only_and_does_not_need_execution():
    report = evaluate_late_window(**_args())
    assert report["mode"] == "SHADOW_ONLY"
    assert report["entry_window"] is True
    assert report["z_score"] is not None
    assert report["status"] in {"CANDIDATE", "PRICE_FILTERED", "WAIT"}
    assert report["signal"] in {"UP", "DOWN", "WAIT"}


def test_stale_or_missing_official_brti_fails_closed_without_spot_substitution():
    report = evaluate_late_window(**_args(
        official_brti_price=None, official_brti_age_seconds=None
    ))
    assert report["status"] == "WAITING_FOR_OFFICIAL_BRTI"
    assert report["signal"] == "WAIT"


def test_nonofficial_strike_is_blocked():
    report = evaluate_late_window(**_args(strike_source="SYNTHETIC_OPEN_PROXY"))
    assert report["status"] == "BLOCKED_NON_OFFICIAL_CONTRACT"
    assert report["signal"] == "WAIT"


def test_insufficient_volatility_history_does_not_emit_direction():
    report = evaluate_late_window(**_args(official_brti_history=[(9790.0, 100500.0)]))
    assert report["status"] == "BUILDING_VOLATILITY_HISTORY"
    assert report["signal"] == "WAIT"


def test_entry_price_ceiling_filters_overpriced_contract():
    report = evaluate_late_window(**_args(yes_ask=0.95))
    assert report["status"] in {"PRICE_FILTERED", "WAIT"}
    assert report["signal"] == "WAIT"


def test_outside_entry_window_is_monitoring_not_directional_candidate():
    report = evaluate_late_window(**_args(now=9500.0))
    assert report["status"] == "MONITORING"
    assert report["signal"] == "WAIT"


def test_final_minute_tracker_is_explicitly_provisional():
    now = 9990.0
    history = [(float(ts), 100010.0) for ts in range(9940, 9990)]
    report = evaluate_late_window(**_args(
        now=now, official_brti_price=100010.0,
        official_brti_age_seconds=0.1, official_brti_history=history,
    ))
    tracker = report["final_minute"]
    assert tracker["status"] == "PROVISIONAL_INCOMPLETE"
    assert tracker["observed_seconds"] == 50
    assert tracker["remaining_seconds"] == 10
    assert tracker["required_remaining_average"] is not None
    assert "not verified" in tracker["sampling_note"]


def test_probability_outputs_are_finite_and_sum_to_one():
    report = evaluate_late_window(**_args())
    assert math.isfinite(report["up_probability"])
    assert math.isfinite(report["down_probability"])
    assert report["up_probability"] + report["down_probability"] == 1.0



def test_final_minute_tracker_fails_closed_when_an_elapsed_second_is_missing():
    now = 9990.0
    history = [(float(ts), 100010.0) for ts in range(9940, 9990) if ts != 9960]
    report = evaluate_late_window(**_args(
        now=now, official_brti_price=100010.0,
        official_brti_age_seconds=0.1, official_brti_history=history,
    ))
    tracker = report["final_minute"]
    assert tracker["status"] == "PROVISIONAL_GAPPED"
    assert tracker["observed_seconds"] == 49
    assert tracker["elapsed_seconds"] == 50
    assert tracker["remaining_seconds"] == 10
    assert tracker["missing_elapsed_seconds"] == [20]
    assert tracker["required_remaining_average"] is None


def test_minute_volatility_does_not_compress_missing_minute_buckets():
    from app.late_window_strategy import _minute_returns

    now = 10000.0
    first_minute_start = math.floor((now - 3600) / 60.0) * 60.0
    rows = [
        (float(first_minute_start + minute * 60 + 59), 100000.0 + minute * 10)
        for minute in range(60) if minute != 30
    ]
    returns = _minute_returns(rows, now)
    # The missing minute breaks two adjacent returns; it is not treated as
    # one longer return mislabeled as a one-minute move.
    assert len(returns) == 56



def test_z_score_uses_final_minute_average_horizon():
    report = evaluate_late_window(**_args())
    assert report["settlement_average_horizon_minutes"] == round(200.0 / 60.0 - 2.0 / 3.0, 6)


def test_minute_volatility_rejects_stale_early_minute_samples_as_closes():
    from app.late_window_strategy import _minute_returns

    now = 10000.0
    rows = [
        (float(now - 3600 + minute * 60 + 5), 100000.0 + minute * 10)
        for minute in range(60)
    ]
    # Every sample is 55 seconds before its minute boundary; none is a
    # trustworthy minute-close sample, so no one-minute returns are formed.
    assert _minute_returns(rows, now) == []
