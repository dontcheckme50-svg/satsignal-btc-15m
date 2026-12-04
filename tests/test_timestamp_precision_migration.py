from pathlib import Path
import os
import re

import psycopg
import pytest


MIGRATION_PATH = (
    Path(__file__).resolve().parents[1]
    / "supabase"
    / "migrations"
    / "20261204040000_restore_epoch_timestamp_precision.sql"
)


def _normalized_migration() -> str:
    return re.sub(r"\\s+", " ", MIGRATION_PATH.read_text(encoding="utf-8")).lower()


def test_epoch_precision_migration_converts_only_the_three_legacy_real_columns():
    sql = _normalized_migration()

    for table in (
        "predictions",
        "prediction_observations",
        "multi_exchange_reference",
    ):
        statement = (
            f"alter table public.{table} alter column epoch_ts "
            "type double precision using epoch_ts::double precision"
        )
        assert statement in sql

    # Checkpoint timestamps were already DOUBLE PRECISION and must remain untouched.
    assert "alter table public.checkpoint_predictions" not in sql


def test_prediction_epoch_backfill_uses_only_matching_official_utc_lock_rows():
    sql = _normalized_migration()

    assert "update public.predictions set epoch_ts = extract(" in sql
    assert "where is_official_lock = 1" in sql
    assert "contract_ticker ~ '^kxbtc15m-[0-9]{2}[a-z]{3}[0-9]{6}-[0-9]{2}$'" in sql
    assert (
        "timestamp_iso ~ "
        "'^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2} utc$'"
    ) in sql
    assert "and abs(" in sql
    assert "remaining_mismatches <> 0" in sql


def test_epoch_precision_migration_does_not_delete_or_rewrite_other_ledger_rows():
    sql = _normalized_migration()

    assert "delete from " not in sql
    assert "truncate " not in sql
    assert "update public.prediction_observations" not in sql
    assert "update public.multi_exchange_reference" not in sql


def test_epoch_precision_migration_has_bounded_lock_and_statement_waits():
    sql = _normalized_migration()

    assert "set local lock_timeout = '5s'" in sql
    assert "set local statement_timeout = '60s'" in sql


def test_epoch_precision_migration_executes_against_isolated_postgres_database():
    database_url = os.getenv("MIGRATION_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("MIGRATION_TEST_DATABASE_URL is not configured")

    migration_sql = MIGRATION_PATH.read_text(encoding="utf-8")
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(
            """
            CREATE TABLE public.predictions (
                id BIGINT PRIMARY KEY,
                epoch_ts REAL NOT NULL,
                timestamp_iso TEXT NOT NULL,
                is_official_lock INTEGER NOT NULL,
                contract_ticker TEXT NOT NULL
            );
            CREATE TABLE public.prediction_observations (
                id BIGINT PRIMARY KEY,
                epoch_ts REAL NOT NULL
            );
            CREATE TABLE public.multi_exchange_reference (
                id BIGINT PRIMARY KEY,
                epoch_ts REAL NOT NULL
            );
            CREATE TABLE public.checkpoint_predictions (
                id BIGINT PRIMARY KEY,
                epoch_ts DOUBLE PRECISION NOT NULL
            );
            """
        )

        # The REAL cast deliberately reproduces the precision loss seen in production.
        conn.execute(
            """
            INSERT INTO public.predictions
                (id, epoch_ts, timestamp_iso, is_official_lock, contract_ticker)
            VALUES
                (1, 1796080000::REAL, '2026-11-30 22:43:08 UTC', 1,
                 'KXBTC15M-30NOV202643-00'),
                (2, 1796080000::REAL, '2026-11-30 22:43:08 UTC', 1,
                 'SYNTHETIC-TEST'),
                (3, 1796080000::REAL, 'not-a-canonical-time', 1,
                 'KXBTC15M-30NOV202643-00');
            INSERT INTO public.prediction_observations VALUES (1, 1796080000::REAL);
            INSERT INTO public.multi_exchange_reference VALUES (1, 1796080000::REAL);
            INSERT INTO public.checkpoint_predictions VALUES (1, 1796080000::DOUBLE PRECISION);
            """
        )
        excluded_before = conn.execute(
            "SELECT id, epoch_ts FROM public.predictions WHERE id IN (2, 3) ORDER BY id"
        ).fetchall()
        observation_before = conn.execute(
            "SELECT epoch_ts FROM public.prediction_observations WHERE id = 1"
        ).fetchone()[0]
        reference_before = conn.execute(
            "SELECT epoch_ts FROM public.multi_exchange_reference WHERE id = 1"
        ).fetchone()[0]
        checkpoint_before = conn.execute(
            "SELECT epoch_ts FROM public.checkpoint_predictions WHERE id = 1"
        ).fetchone()[0]

        conn.execute(migration_sql, prepare=False)

        column_types = conn.execute(
            """
            SELECT table_name, data_type
            FROM information_schema.columns
            WHERE table_schema = 'public'
              AND column_name = 'epoch_ts'
            ORDER BY table_name
            """
        ).fetchall()
        assert column_types == [
            ("checkpoint_predictions", "double precision"),
            ("multi_exchange_reference", "double precision"),
            ("prediction_observations", "double precision"),
            ("predictions", "double precision"),
        ]

        corrected_epoch = conn.execute(
            "SELECT epoch_ts FROM public.predictions WHERE id = 1"
        ).fetchone()[0]
        assert corrected_epoch == 1796088188.0

        excluded_after = conn.execute(
            "SELECT id, epoch_ts FROM public.predictions WHERE id IN (2, 3) ORDER BY id"
        ).fetchall()
        assert excluded_after == excluded_before
        assert conn.execute(
            "SELECT epoch_ts FROM public.prediction_observations WHERE id = 1"
        ).fetchone()[0] == observation_before
        assert conn.execute(
            "SELECT epoch_ts FROM public.multi_exchange_reference WHERE id = 1"
        ).fetchone()[0] == reference_before
        assert conn.execute(
            "SELECT epoch_ts FROM public.checkpoint_predictions WHERE id = 1"
        ).fetchone()[0] == checkpoint_before
