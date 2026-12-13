from pathlib import Path
import os

import psycopg
import pytest


MIGRATION_PATH = (
    Path(__file__).resolve().parents[1]
    / "supabase"
    / "migrations"
    / "20261212220038_add_raw_radar_observation_ledger.sql"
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
        # Supabase provides these API roles; the disposable vanilla PostgreSQL
        # CI database does not. Create only missing roles so the real migration
        # can be exercised without weakening its production grants/revokes.
        conn.execute(
            """
            DO $$
            BEGIN
                IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') THEN
                    CREATE ROLE anon;
                END IF;
                IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
                    CREATE ROLE authenticated;
                END IF;
            END
            $$;
            """
        )
        conn.execute(migration_sql, prepare=False)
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
        api_role_privileges = conn.execute(
            """
            SELECT
                has_table_privilege('anon', 'public.radar_leadership_raw_observations', 'SELECT'),
                has_table_privilege('anon', 'public.radar_leadership_raw_observations', 'INSERT'),
                has_table_privilege('authenticated', 'public.radar_leadership_raw_observations', 'SELECT'),
                has_table_privilege('authenticated', 'public.radar_leadership_raw_observations', 'INSERT')
            """
        ).fetchone()

    assert row is not None and row[0] is True
    assert api_role_privileges == (False, False, False, False)
    expected_base_columns = [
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
    # Later additive migrations may have already run in this shared CI database.
    # Verify the original migration's columns and order without rejecting
    # legitimate columns appended by subsequent migrations.
    actual_columns = [item[0] for item in columns]
    assert actual_columns[:len(expected_base_columns)] == expected_base_columns
