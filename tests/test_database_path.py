from app.database import PredictionLedger


def test_ledger_uses_supabase_postgres_without_local_database_path():
    ledger = PredictionLedger()

    assert ledger.database_url.startswith(("postgres://", "postgresql://"))
    assert not hasattr(ledger, "db_path")
    health = ledger.get_storage_health()
    assert health["status"] == "HEALTHY"
    assert health["storage_type"] == "POSTGRESQL"
    assert health["provider"] == "SUPABASE"
    expected_tables = {
        "predictions",
        "prediction_observations",
        "absorption_reversal_observations",
        "settlement_win_radar_observations",
        "forecast_locks",
        "trades",
        "multi_exchange_reference",
    }
    assert set(health["record_counts"]) == expected_tables
    # The PostgreSQL test database is shared by the full suite. Other tests
    # create ledger rows before this health check, so validate the diagnostic
    # schema and count types rather than assuming a fresh empty database.
    assert all(
        isinstance(count, int) and count >= 0
        for count in health["record_counts"].values()
    )
