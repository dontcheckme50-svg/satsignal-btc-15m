from pathlib import Path


MIGRATION_PATH = (
    Path(__file__).resolve().parents[1]
    / "supabase"
    / "migrations"
    / "20261220010000_add_safe_settled_observation_retention.sql"
)


def test_settled_observation_retention_is_bounded_and_never_touches_official_ledgers():
    sql = MIGRATION_PATH.read_text(encoding="utf-8").lower()

    assert "create or replace function public.satsignal_prune_settled_observations" in sql
    assert "p_retention_days < 30" in sql
    assert "p_retention_days > 3650" in sql
    assert "p_batch_size < 1" in sql
    assert "p_batch_size > 20000" in sql
    assert sql.count("limit p_batch_size") == 5
    assert sql.count("join verified_contract_settlements s using (contract_ticker)") == 5
    assert sql.count("s.settled_at_epoch < v_cutoff") == 5

    expected_delete_targets = (
        "prediction_observations",
        "radar_leadership_raw_observations",
        "absorption_reversal_observations",
        "settlement_win_radar_observations",
        "multi_exchange_reference",
    )
    for table in expected_delete_targets:
        assert f"delete from {table}" in sql

    protected_ledgers = (
        "predictions",
        "checkpoint_predictions",
        "early_engine_checkpoints",
        "verified_contract_settlements",
        "trades",
    )
    for table in protected_ledgers:
        assert f"delete from {table}" not in sql

    assert "revoke all on function public.satsignal_prune_settled_observations(integer, integer) from public" in sql
    assert "pg_cron" not in sql
    assert "schedule" in sql  # The migration documents that cleanup is not scheduled.
