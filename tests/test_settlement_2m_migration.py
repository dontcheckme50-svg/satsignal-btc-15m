from pathlib import Path


MIGRATION_PATH = (
    Path(__file__).resolve().parents[1]
    / "supabase"
    / "migrations"
    / "20261211010000_add_settlement_2m_checkpoint_type.sql"
)


def test_settlement_2m_migration_extends_only_checkpoint_type_constraint():
    sql = MIGRATION_PATH.read_text(encoding="utf-8").lower()

    assert "alter table public.checkpoint_predictions" in sql
    assert "drop constraint %i" in sql
    assert "add constraint checkpoint_predictions_checkpoint_type_check" in sql
    assert "'settlement_2m'" in sql
    assert "'primary_10m'" in sql
    assert "'confirm_7m'" in sql
    assert "'backup_5m'" in sql
    assert "'reversal_warning'" in sql
    assert "delete from" not in sql
    assert "truncate" not in sql
    assert "set local lock_timeout = '5s'" in sql
    assert "set local statement_timeout = '60s'" in sql
