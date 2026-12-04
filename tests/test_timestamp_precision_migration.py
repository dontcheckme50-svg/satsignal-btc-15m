from pathlib import Path
import re


MIGRATION_PATH = (
    Path(__file__).resolve().parents[1]
    / "supabase"
    / "migrations"
    / "20261204040000_restore_epoch_timestamp_precision.sql"
)


def _normalized_migration() -> str:
    return re.sub(r"\s+", " ", MIGRATION_PATH.read_text(encoding="utf-8")).lower()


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
