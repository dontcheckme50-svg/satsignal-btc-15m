from pathlib import Path
import os

import psycopg
import pytest


ROOT = Path(__file__).resolve().parents[1]
BASE_MIGRATION = ROOT / "supabase/migrations/20261212220038_add_raw_radar_observation_ledger.sql"
EVIDENCE_MIGRATION = ROOT / "supabase/migrations/20261213010000_add_raw_radar_evidence_snapshots.sql"


def test_evidence_snapshot_migration_is_additive_private_and_non_destructive():
    sql = EVIDENCE_MIGRATION.read_text(encoding="utf-8").lower()
    assert "add column if not exists evidence_snapshot_json text not null default '{}'" in sql
    assert "enable row level security" in sql
    assert "from public, anon, authenticated" in sql
    assert "drop table" not in sql
    assert "delete from" not in sql
    assert "truncate" not in sql


def test_evidence_snapshot_migration_executes_twice_and_preserves_existing_rows():
    database_url = os.getenv("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("TEST_DATABASE_URL is not configured")

    base_sql = BASE_MIGRATION.read_text(encoding="utf-8")
    evidence_sql = EVIDENCE_MIGRATION.read_text(encoding="utf-8")
    with psycopg.connect(database_url, autocommit=True) as conn:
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
        conn.execute(base_sql, prepare=False)
        conn.execute(
            """
            INSERT INTO public.radar_leadership_raw_observations (
                contract_ticker, observation_bucket, epoch_ts, seconds_remaining,
                strike_price, close_timestamp, radar_status, raw_provisional_leader,
                raw_leadership_state, provisional_quality, raw_effective_control,
                raw_control_margin, evidence_quality, absorption_detected,
                reversal_confirmed, reversal_direction, official_brti_fresh,
                official_brti_price
            ) VALUES (
                'KXBTC15M-MIGRATION-EVIDENCE', 1796106901, 1796106901,
                580, 90000, 1796107481, 'READY', 'WAIT', 'NO_CLEAR_LEADER',
                0, 'WAIT', 0, 0, FALSE, FALSE, 'WAIT', FALSE, NULL
            ) ON CONFLICT DO NOTHING
            """
        )
        conn.execute(evidence_sql, prepare=False)
        conn.execute(evidence_sql, prepare=False)
        row = conn.execute(
            """
            SELECT evidence_snapshot_json
            FROM public.radar_leadership_raw_observations
            WHERE contract_ticker = 'KXBTC15M-MIGRATION-EVIDENCE'
            """
        ).fetchone()

    assert row == ("{}",)
