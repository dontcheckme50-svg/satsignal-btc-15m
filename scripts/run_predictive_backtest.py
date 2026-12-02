"""Run the research-only predictive backtest against Supabase in read-only mode.

Requires DATABASE_URL in the local environment or .env file. This script does
not start market feeds, write rows, alter schemas, or deploy the application.
"""
from __future__ import annotations

import json

import psycopg
from psycopg.rows import dict_row

from app.config import settings
from app.predictive_model_backtest import evaluate_predictive_model


SETTLED_OBSERVATIONS_SQL = """
WITH verified_settlements AS (
    SELECT contract_ticker, actual_outcome, settlement_source,
           settled_at_epoch, NULL AS locked_strike_price
    FROM verified_contract_settlements
    WHERE settlement_source = 'KALSHI_VERIFIED'
      AND actual_outcome IN ('UP', 'DOWN')
    UNION ALL
    SELECT p.contract_ticker, p.actual_outcome, p.settlement_source,
           p.epoch_ts AS settled_at_epoch, p.strike_price AS locked_strike_price
    FROM predictions p
    WHERE p.is_official_lock = 1
      AND p.settled = 1
      AND p.settlement_source = 'KALSHI_VERIFIED'
      AND p.actual_outcome IN ('UP', 'DOWN')
      AND NOT EXISTS (
          SELECT 1 FROM verified_contract_settlements s
          WHERE s.contract_ticker = p.contract_ticker
      )
)
SELECT o.contract_ticker, o.epoch_ts, o.seconds_remaining,
       o.payload_json, s.actual_outcome, s.settlement_source,
       1 AS settled, s.locked_strike_price
FROM prediction_observations o
INNER JOIN verified_settlements s
  ON s.contract_ticker = o.contract_ticker
WHERE o.contract_ticker LIKE 'KXBTC15M%'
ORDER BY s.settled_at_epoch ASC, o.epoch_ts ASC
"""


def main() -> None:
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is required; no fallback database is used.")

    with psycopg.connect(settings.database_url, row_factory=dict_row) as conn:
        conn.execute("SET TRANSACTION READ ONLY")
        rows = [dict(row) for row in conn.execute(SETTLED_OBSERVATIONS_SQL).fetchall()]

    for row in rows:
        raw_payload = row.pop("payload_json", None) or "{}"
        try:
            row["payload"] = json.loads(raw_payload)
        except (TypeError, ValueError):
            row["payload"] = None

    report = evaluate_predictive_model(rows)
    output = {
        "database_access": "READ_ONLY",
        "database_writes_performed": False,
        "schema_changes_performed": False,
        "joined_observation_rows": len(rows),
        "independent_contracts_in_join": len({row["contract_ticker"] for row in rows}),
        "report": report,
    }
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
