from fastapi.testclient import TestClient

import app.main as main_module


def test_brti_backtest_diagnostics_endpoint_reports_latest_process_state():
    main_module._update_brti_backtest_diagnostics(
        status="running",
        stage="evaluating",
        run_id="test-run-1",
        rows_loaded=1234,
        load_seconds=2.5,
        evaluation_seconds=None,
        error_type=None,
        error_message=None,
    )

    response = TestClient(main_module.app).get(
        "/api/brti-reversal-gate/backtest/diagnostics"
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["diagnostics_scope"] == "process_local_latest_run"
    assert payload["status"] == "running"
    assert payload["stage"] == "evaluating"
    assert payload["run_id"] == "test-run-1"
    assert payload["rows_loaded"] == 1234
    assert payload["load_seconds"] == 2.5
    assert payload["error_message"] is None
    assert payload["updated_at"]
