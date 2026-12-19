import os
from pathlib import Path
from uuid import uuid4

import pytest

import psycopg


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
    assert "schedule" in sql


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="isolated PostgreSQL test database is not configured")
def test_retention_function_executes_and_only_prunes_eligible_settled_rows():
    sql = MIGRATION_PATH.read_text(encoding="utf-8")
    conn = psycopg.connect(os.environ["TEST_DATABASE_URL"])
    ticker_old = "RETENTION-OLD-" + uuid4().hex[:12]
    ticker_new = "RETENTION-NEW-" + uuid4().hex[:12]
    ticker_open = "RETENTION-OPEN-" + uuid4().hex[:12]
    old_epoch = 1.0
    new_epoch = 4_102_444_800.0
    try:
        conn.execute(sql)
        for ticker, settled_at in ((ticker_old, old_epoch), (ticker_new, new_epoch)):
            conn.execute(
                """INSERT INTO verified_contract_settlements
                   (contract_ticker, actual_outcome, settlement_source, settled_at_epoch)
                   VALUES (%s, 'UP', 'TEST_VERIFIED', %s)""",
                (ticker, settled_at),
            )
        conn.execute(
            """INSERT INTO prediction_observations
               (contract_ticker, epoch_ts, seconds_remaining, payload_json)
               VALUES (%s, %s, 1, '{}'), (%s, %s, 1, '{}'), (%s, %s, 1, '{}')""",
            (ticker_old, old_epoch, ticker_new, new_epoch, ticker_open, old_epoch),
        )
        conn.execute(
            """INSERT INTO radar_leadership_raw_observations
               (contract_ticker, observation_bucket, epoch_ts, seconds_remaining,
                strike_price, close_timestamp, radar_status, raw_provisional_leader,
                raw_leadership_state, provisional_quality, raw_effective_control,
                raw_control_margin, evidence_quality, absorption_detected,
                reversal_confirmed, reversal_direction, official_brti_fresh,
                official_brti_price)
               VALUES (%s, 1, %s, 1, 100, 2, 'TEST', 'UP', 'TEST', 0.5,
                       'UP', 0.1, 0.5, FALSE, FALSE, 'WAIT', FALSE, NULL)""",
            (ticker_old, old_epoch),
        )
        conn.execute(
            """INSERT INTO absorption_reversal_observations
               (contract_ticker, observation_bucket, epoch_ts, seconds_remaining,
                strike_price, classification, signal, strength, confidence, payload_json)
               VALUES (%s, 1, %s, 1, 100, 'TEST', 'UP', 0.5, 0.5, '{}')""",
            (ticker_old, old_epoch),
        )
        conn.execute(
            """INSERT INTO settlement_win_radar_observations
               (contract_ticker, observation_bucket, epoch_ts, seconds_remaining,
                strike_price, brti_price, up_probability, down_probability, signal,
                evidence_quality, status, payload_json)
               VALUES (%s, 1, %s, 1, 100, 100, 0.5, 0.5, 'WAIT', 0.5, 'TEST', '{}')""",
            (ticker_old, old_epoch),
        )
        conn.execute(
            """INSERT INTO multi_exchange_reference
               (epoch_ts, contract_ticker, reference_status)
               VALUES (%s, %s, 'TEST')""",
            (old_epoch, ticker_old),
        )
        conn.commit()

        counts = conn.execute(
            "SELECT * FROM public.satsignal_prune_settled_observations(30, 100)"
        ).fetchone()
        assert tuple(counts) == (1, 1, 1, 1, 1)

        assert conn.execute(
            "SELECT COUNT(*) FROM prediction_observations WHERE contract_ticker = %s",
            (ticker_old,),
        ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM prediction_observations WHERE contract_ticker = ?",
            (ticker_new,),
        ).fetchone()[0] == 1
        assert conn.execute(
            "SELECT COUNT(*) FROM prediction_observations WHERE contract_ticker = ?",
            (ticker_open,),
        ).fetchone()[0] == 1
        assert conn.execute(
            "SELECT COUNT(*) FROM verified_contract_settlements WHERE contract_ticker = ?",
            (ticker_old,),
        ).fetchone()[0] == 1
    finally:
        conn.execute("DELETE FROM prediction_observations WHERE contract_ticker IN (%s, %s, %s)", (ticker_old, ticker_new, ticker_open))
        conn.execute("DELETE FROM radar_leadership_raw_observations WHERE contract_ticker = ?", (ticker_old,))
        conn.execute("DELETE FROM absorption_reversal_observations WHERE contract_ticker = ?", (ticker_old,))
        conn.execute("DELETE FROM settlement_win_radar_observations WHERE contract_ticker = ?", (ticker_old,))
        conn.execute("DELETE FROM multi_exchange_reference WHERE contract_ticker = ?", (ticker_old,))
        conn.execute("DELETE FROM verified_contract_settlements WHERE contract_ticker IN (?, ?, ?)", (ticker_old, ticker_new, ticker_open))
        conn.commit()
        conn.close()
