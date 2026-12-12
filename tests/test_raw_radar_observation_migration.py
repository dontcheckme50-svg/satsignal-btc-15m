from pathlib import Path
import os

import psycopg
import pytest


MIGRATION_PATH = (
    Path(__file__).resolve().parents[1]
    / "supabase"
    / "migrations"
    / "20261212050000_add_raw_radar_observation_ledger.sql"
)


def test_raw_radar_migration_is_private_idempotent_and_non_destructive():
    sql = MIGRATION_PATH.read_text(encoding="utf-8").lower()

    assert "create table if not exists public.radar_leadership_raw_observations" in sql
    assert "primary key (contract_ticker, observation_bucket)" in sql
    assert "enable row level security" in sql
    assert "from public, anon, authenticated" in sql
    assert "delete from" not in sql
    assert "truncate" not in sql
    assert "drop table" not in sql


def test_raw_radar_migration_executes_idempotently_against_postgres_test_database():
    database_url = os.getenv("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("TEST_DATABASE_URL is not configured")

    migration_sql = MIGRATION_PATH.read_text(encoding="utf-8")
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(migration_sql, prepare=False)
        row = conn.execute(
            """
            SELECT relrowsecurity
            FROM pg_class
            WHERE oid = 'public.radar_leadership_raw_observations'::regclass
            """
        ).fetchone()
        columns = conn.execute(
            """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = 'public'
              AND table_name = 'radar_leadership_raw_observations'
            ORDER BY ordinal_position
            """
        ).fetchall()

    assert row is not None and row[0] is True
    assert [item[0] for item in columns] == [
        "contract_ticker",
        "observation_bucket",
        "epoch_ts",
        "seconds_remaining",
        "strike_price",
        "close_timestamp",
        "radar_status",
        "raw_provisional_leader",
        "raw_leadership_state",
        "provisional_quality",
        "raw_effective_control",
        "raw_control_margin",
        "evidence_quality",
        "absorption_detected",
        "reversal_confirmed",
        "reversal_direction",
        "official_brti_fresh",
        "official_brti_price",
    ]
