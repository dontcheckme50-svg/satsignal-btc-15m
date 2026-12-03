from pathlib import Path


MIGRATION = (
    Path(__file__).resolve().parents[1]
    / "supabase"
    / "migrations"
    / "20261203030000_restrict_public_ledger_tables.sql"
)


def test_private_ledger_migration_revokes_client_access_and_enables_rls():
    sql = MIGRATION.read_text(encoding="utf-8").lower()

    tables = (
        "forecast_locks",
        "absorption_reversal_observations",
        "settlement_win_radar_observations",
        "checkpoint_predictions",
        "verified_contract_settlements",
        "early_engine_checkpoints",
    )

    assert "revoke all privileges on table" in sql
    assert "from anon, authenticated" in sql
    assert "revoke all privileges on sequence" in sql

    for table in tables:
        assert f"public.{table}" in sql
        assert f"alter table public.{table} enable row level security" in sql
        assert f"public.{table}_id_seq" in sql

    # The migration must not accidentally create a client-facing policy.
    assert "create policy" not in sql
    assert sql.strip().startswith("--")
    assert "begin;" in sql
    assert "commit;" in sql
