"""Bounded, opt-in cleanup for high-volume SATSIGNAL observation tables.

Dry-run is the default. Pass --apply only after reviewing the candidate counts.
Official prediction, checkpoint, lock, trade, and verified settlement ledgers are
never deleted by this utility.
"""
from __future__ import annotations

import argparse
import logging
import time
from typing import Callable

from app.config import settings
from app.postgres_compat import connect

logger = logging.getLogger("storage_retention")

# Only high-volume telemetry tables are eligible. Scored settlement radar rows
# are retained; their oversized JSON payload is compacted after the retention
# window while structured scoring columns remain available for backtests.
DELETE_BATCHES = {
    "prediction_observations": (
        "id",
        """SELECT id FROM public.prediction_observations
           WHERE epoch_ts < extract(epoch FROM now() - (? * interval '1 day'))
             AND epoch_ts <= extract(epoch FROM now())
             AND NOT EXISTS (
               SELECT 1 FROM public.forecast_locks f
               WHERE f.contract_ticker = prediction_observations.contract_ticker
                 AND f.settled = 0
             )
           ORDER BY epoch_ts, id LIMIT ?""",
    ),
    "multi_exchange_reference": (
        "id",
        """SELECT id FROM public.multi_exchange_reference
           WHERE epoch_ts < extract(epoch FROM now() - (? * interval '1 day'))
             AND epoch_ts <= extract(epoch FROM now())
             AND NOT EXISTS (
               SELECT 1 FROM public.forecast_locks f
               WHERE f.contract_ticker = multi_exchange_reference.contract_ticker
                 AND f.settled = 0
             )
           ORDER BY epoch_ts, id LIMIT ?""",
    ),
    "radar_leadership_raw_observations": (
        "(contract_ticker, observation_bucket)",
        """SELECT r.contract_ticker, r.observation_bucket
           FROM public.radar_leadership_raw_observations r
           WHERE r.epoch_ts < extract(epoch FROM now() - (? * interval '1 day'))
             AND r.epoch_ts <= extract(epoch FROM now())
             AND NOT EXISTS (
               SELECT 1 FROM public.forecast_locks f
               WHERE f.contract_ticker = r.contract_ticker AND f.settled = 0
             )
           ORDER BY r.epoch_ts, r.contract_ticker, r.observation_bucket LIMIT ?""",
    ),
    "absorption_reversal_observations": (
        "id",
        """SELECT a.id FROM public.absorption_reversal_observations a
           WHERE a.settled = 1
             AND a.epoch_ts < extract(epoch FROM now() - (? * interval '1 day'))
             AND a.epoch_ts <= extract(epoch FROM now())
           ORDER BY a.epoch_ts, a.id LIMIT ?""",
    ),
}

COMPACT_SETTLEMENT_PAYLOAD = """SELECT s.id
    FROM public.settlement_win_radar_observations s
    WHERE s.settled = 1
      AND s.payload_json <> '{}'
      AND s.epoch_ts < extract(epoch FROM now() - (? * interval '1 day'))
      AND s.epoch_ts <= extract(epoch FROM now())
    ORDER BY s.epoch_ts, s.id LIMIT ?"""


def _count_candidates(conn, table: str, retention_days: int) -> int:
    if table == "settlement_win_radar_observations":
        sql = """SELECT count(*) AS n FROM public.settlement_win_radar_observations
                 WHERE settled = 1 AND payload_json <> '{}'
                   AND epoch_ts < extract(epoch FROM now() - (? * interval '1 day'))
                   AND epoch_ts <= extract(epoch FROM now())"""
    else:
        _, selector = DELETE_BATCHES[table]
        # Count using the same eligibility predicate as the batch selector.
        sql = f"SELECT count(*) AS n FROM public.{table} WHERE id IN ({selector})" if table != "radar_leadership_raw_observations" else None
        if table == "radar_leadership_raw_observations":
            sql = """SELECT count(*) AS n FROM public.radar_leadership_raw_observations r
                     WHERE r.epoch_ts < extract(epoch FROM now() - (? * interval '1 day'))
                       AND r.epoch_ts <= extract(epoch FROM now())
                       AND NOT EXISTS (SELECT 1 FROM public.forecast_locks f
                         WHERE f.contract_ticker=r.contract_ticker AND f.settled=0)"""
        elif table == "absorption_reversal_observations":
            sql = """SELECT count(*) AS n FROM public.absorption_reversal_observations
                     WHERE settled=1 AND epoch_ts < extract(epoch FROM now() - (? * interval '1 day'))
                       AND epoch_ts <= extract(epoch FROM now())"""
        elif table == "prediction_observations":
            sql = """SELECT count(*) AS n FROM public.prediction_observations p
                     WHERE epoch_ts < extract(epoch FROM now() - (? * interval '1 day'))
                       AND epoch_ts <= extract(epoch FROM now())
                       AND NOT EXISTS (SELECT 1 FROM public.forecast_locks f
                         WHERE f.contract_ticker=p.contract_ticker AND f.settled=0)"""
        elif table == "multi_exchange_reference":
            sql = """SELECT count(*) AS n FROM public.multi_exchange_reference m
                     WHERE epoch_ts < extract(epoch FROM now() - (? * interval '1 day'))
                       AND epoch_ts <= extract(epoch FROM now())
                       AND NOT EXISTS (SELECT 1 FROM public.forecast_locks f
                         WHERE f.contract_ticker=m.contract_ticker AND f.settled=0)"""
    row = conn.execute(sql, (retention_days,)).fetchone()
    return int(row["n"] or 0)


def _delete_batch(conn, table: str, retention_days: int, batch_size: int) -> int:
    key, selector = DELETE_BATCHES[table]
    if table == "radar_leadership_raw_observations":
        sql = f"""WITH victims AS ({selector})
                  DELETE FROM public.{table} AS target
                  USING victims
                  WHERE target.contract_ticker=victims.contract_ticker
                    AND target.observation_bucket=victims.observation_bucket"""
    else:
        sql = f"""WITH victims AS ({selector})
                  DELETE FROM public.{table} AS target
                  USING victims WHERE target.id=victims.id"""
    cursor = conn.execute(sql, (retention_days, batch_size))
    return max(0, int(cursor.rowcount))


def _compact_settlement_payloads(conn, retention_days: int, batch_size: int) -> int:
    sql = f"""WITH victims AS ({COMPACT_SETTLEMENT_PAYLOAD})
              UPDATE public.settlement_win_radar_observations AS target
              SET payload_json='{{}}'
              FROM victims WHERE target.id=victims.id"""
    cursor = conn.execute(sql, (retention_days, batch_size))
    return max(0, int(cursor.rowcount))


def run_retention(*, retention_days: int = 7, batch_size: int = 500,
                  apply: bool = False, max_batches: int = 20) -> dict:
    if retention_days < 7:
        raise ValueError("Retention must be at least 7 days.")
    if not 1 <= batch_size <= 1000:
        raise ValueError("Batch size must be between 1 and 1000.")
    if not 1 <= max_batches <= 100:
        raise ValueError("max_batches must be between 1 and 100.")
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is required.")

    conn = connect(settings.database_url)
    result = {
        "mode": "apply" if apply else "dry_run",
        "retention_days": retention_days,
        "batch_size": batch_size,
        "deleted_rows": {},
        "compacted_settlement_payload_rows": 0,
        "candidate_rows": {},
        "max_batches_per_table": max_batches,
    }
    try:
        db_clock = conn.execute("SELECT extract(epoch FROM now()) AS now_epoch").fetchone()
        now_epoch = float(db_clock["now_epoch"])
        result["database_now_epoch"] = now_epoch
        for table in (*DELETE_BATCHES.keys(), "settlement_win_radar_observations"):
            result["candidate_rows"][table] = _count_candidates(conn, table, retention_days)
        if apply:
            for table in DELETE_BATCHES:
                total = 0
                for _ in range(max_batches):
                    deleted = _delete_batch(conn, table, retention_days, batch_size)
                    conn.commit()
                    total += deleted
                    if deleted < batch_size:
                        break
                result["deleted_rows"][table] = total
            compacted = 0
            for _ in range(max_batches):
                changed = _compact_settlement_payloads(conn, retention_days, batch_size)
                conn.commit()
                compacted += changed
                if changed < batch_size:
                    break
            result["compacted_settlement_payload_rows"] = compacted
        else:
            result["deleted_rows"] = {table: 0 for table in DELETE_BATCHES}
        return result
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retention-days", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--max-batches", type=int, default=20)
    parser.add_argument("--apply", action="store_true",
                        help="perform cleanup; without this flag the command is read-only")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = run_retention(
        retention_days=args.retention_days,
        batch_size=args.batch_size,
        max_batches=args.max_batches,
        apply=args.apply,
    )
    for key, value in result.items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
