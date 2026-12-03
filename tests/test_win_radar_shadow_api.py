from fastapi.testclient import TestClient

import app.main as main_module


def test_shadow_backtest_endpoint_uses_persisted_shadow_payload(monkeypatch):
    rows = [{
        "contract_ticker": "KXBTC15M-SHADOW-API-TEST",
        "epoch_ts": 1800005001.0,
        "seconds_remaining": 600.0,
        "strike_price": 100000.0,
        "brti_price": 100100.0,
        "up_probability": 0.7,
        "down_probability": 0.3,
        "signal": "UP",
        "status": "READY",
        "settled": 1,
        "settlement_source": "KALSHI_VERIFIED",
        "actual_outcome": "UP",
        "payload": {
            "intelligence_shadow": {
                "status": "SHADOW_DIRECTIONAL",
                "signal": "DOWN",
            }
        },
    }]
    monkeypatch.setattr(
        main_module.ledger,
        "get_settlement_win_radar_backtest_rows",
        lambda: rows,
    )

    response = TestClient(main_module.app).get(
        "/api/radar/win-probability/shadow-backtest"
    )

    assert response.status_code == 200
    result = response.json()
    assert result["comparison_cohort_observations"] == 1
    assert result["all_same_cohort"]["baseline"]["directional_accuracy_pct"] == 100.0
    assert result["all_same_cohort"]["shadow"]["directional_accuracy_pct"] == 0.0
    assert result["all_same_cohort"]["shadow"]["coverage_pct"] == 100.0
