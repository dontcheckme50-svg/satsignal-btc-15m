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
        "checkpoint_predictions",
        "early_engine_checkpoints",
        "absorption_reversal_observations",
        "settlement_win_radar_observations",
        "forecast_locks",
        "trades",
        "multi_exchange_reference",
    }
    assert set(health["record_counts"]) == expected_tables
    assert health["record_counts_estimated"] is True
    assert health["record_count_source"] == "PG_STAT_USER_TABLES_AND_RELTUPLES"
    assert isinstance(health["record_counts_stats_stale_tables"], list)
    assert health["record_counts_stats_max_age_seconds"] == 86400
    assert isinstance(health["database_size_bytes"], int)
    assert health["database_size_bytes"] > 0
    assert expected_tables.issubset(set(health["table_size_bytes"]))
    assert all(
        isinstance(size, int) and size >= 0
        for size in health["table_size_bytes"].values()
    )
    # The PostgreSQL test database is shared by the full suite. Other tests
    # create ledger rows before this health check, so validate the diagnostic
    # schema and count types rather than assuming a fresh empty database.
    assert all(
        count is None or (isinstance(count, int) and count >= 0)
        for count in health["record_counts"].values()
    )


def test_checkpoint_ledger_is_immutable_and_settles_against_official_outcome():
    from uuid import uuid4

    ledger = PredictionLedger()
    ticker = "KXBTC15M-CHECKPOINT-TEST-" + uuid4().hex[:12]
    common = dict(
        contract_ticker=ticker, checkpoint_type="PRIMARY_10M",
        timestamp_iso="2026-11-30T00:00:00Z", epoch_ts=1795996800.0,
        strike_price=90000.0, btc_price_at_pred=90010.0, seconds_remaining=600.0,
        signal="UP", confidence=72.0, up_prob=0.72, down_prob=0.28,
        status="LOCKED", rationale="initial immutable checkpoint",
    )
    first = ledger.record_checkpoint_prediction(**common)
    second = ledger.record_checkpoint_prediction(**dict(common, signal="DOWN", confidence=99.0))
    assert first["signal"] == "UP"
    assert second["signal"] == "UP"
    assert second["confidence"] == 72.0
    assert len(ledger.get_checkpoint_predictions(contract_ticker=ticker)) == 1

    ledger.record_checkpoint_prediction(**dict(common, checkpoint_type="BACKUP_5M", signal="WAIT", status="PASS"))
    ledger.settle_contract(contract_ticker=ticker, settlement_price=None, official_result="UP", settlement_source="KALSHI_VERIFIED")
    rows = {row["checkpoint_type"]: row for row in ledger.get_checkpoint_predictions(ticker)}
    assert rows["PRIMARY_10M"]["settled"] is True
    assert rows["PRIMARY_10M"]["actual_outcome"] == "UP"
    assert rows["PRIMARY_10M"]["won"] is True
    assert rows["PRIMARY_10M"]["settlement_source"] == "KALSHI_VERIFIED"
    assert rows["BACKUP_5M"]["settled"] is True
    assert rows["BACKUP_5M"]["actual_outcome"] == "UP"
    assert rows["BACKUP_5M"]["won"] is None


def test_storage_health_caches_metrics_but_still_checks_database_connection(monkeypatch):
    ledger = PredictionLedger()
    first = ledger.get_storage_health()
    assert first["status"] == "HEALTHY"
    statements = []

    class Cursor:
        def fetchone(self):
            return {"ok": 1}

    class PingOnlyConnection:
        def execute(self, statement):
            statements.append(statement)
            assert statement == "SELECT 1"
            return Cursor()

        def commit(self):
            pass

        def rollback(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(ledger, "_connect", lambda: PingOnlyConnection())
    second = ledger.get_storage_health()
    assert second == first
    assert statements == ["SELECT 1"]

    # Returned dictionaries are isolated from the internal cache.
    second["record_counts"]["predictions"] = -999
    third = ledger.get_storage_health()
    assert third["record_counts"]["predictions"] is None or third["record_counts"]["predictions"] >= 0
