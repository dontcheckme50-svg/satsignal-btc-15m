from app.intelligence_diagnostics import build_intelligence_diagnostics


def test_diagnostics_explain_delta_and_cvd_horizons_without_calling_them_a_bug():
    result = build_intelligence_diagnostics({
        "contract": {"ticker": "KXBTC15M-TEST", "seconds_remaining": 300},
        "evidence": {"trade_delta_60s": 1.2, "cvd_contract": -12.0, "cvd_contract_complete": False},
    })
    codes = {item["code"] for item in result["observations"]}
    assert "FLOW_HORIZONS" in codes
    assert "CVD_PARTIAL" in codes
    assert result["mode"] == "READ_ONLY_DIAGNOSTICS"


def test_diagnostics_disclose_book_snapshot_limit_and_absorption_windows():
    result = build_intelligence_diagnostics({
        "evidence": {"orderbook_imbalance": 0.99},
        "weakness": {"absorption_detected": False},
        "absorption_reversal": {"absorption_detected": True, "reversal_confirmed": True, "reversal_signal": "DOWN"},
        "radar_leadership": {"effective_control": "WAIT", "control_margin": 2.0},
        "final": {"signal": "WAIT"},
    })
    codes = {item["code"] for item in result["observations"]}
    assert "BOOK_SNAPSHOT_ONLY" in codes
    assert "ABSORPTION_WINDOWS_DIFFER" in codes
    assert "REVERSAL_VS_FINAL" in codes
    assert result["limitations"]


def test_win_radar_confidence_is_described_as_data_quality_not_win_probability():
    result = build_intelligence_diagnostics({
        "settlement_win_radar": {"confidence": 100.0, "up_probability": 0.58, "down_probability": 0.42}
    })
    item = next(x for x in result["observations"] if x["code"] == "WIN_RADAR_CONFIDENCE_MEANING")
    assert "data quality" in item["detail"]
    assert "not calibrated win probability" in item["detail"]


def test_locked_engine_f_signal_is_separated_from_live_verdict():
    result = build_intelligence_diagnostics({
        "forecast": {"locked": True, "locked_signal": "UP", "signal": "WAIT"}
    })
    item = next(x for x in result["observations"] if x["code"] == "FORECAST_LOCK_VS_LIVE")
    assert "immutable lock is UP" in item["detail"]
    assert "live verdict is WAIT" in item["detail"]


def test_diagnostics_never_claim_synthetic_replaces_official_brti():
    result = build_intelligence_diagnostics({
        "evidence": {"synthetic_benchmark_used": True}
    })
    item = next(x for x in result["observations"] if x["code"] == "SYNTHETIC_IS_SEPARATE")
    assert "official CF Benchmarks BRTI remains the authoritative" in item["detail"]
