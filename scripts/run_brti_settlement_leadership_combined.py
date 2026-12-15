"""Run the read-only combined BRTI leadership reliability replay."""
from __future__ import annotations

import json
import sys

from app.brti_settlement_leadership_combined import evaluate_combined_brti_leadership_replay
from app.config import settings
from app.database import PredictionLedger


def main() -> int:
    if not settings.database_url:
        print("DATABASE_URL is required; no database was queried.", file=sys.stderr)
        return 2

    # Bypass __init__: this research runner must not initialize schemas/migrate.
    ledger = PredictionLedger.__new__(PredictionLedger)
    ledger.database_url = settings.database_url
    # Fetch only the fields consumed by the replay. The full payload_json is
    # approximately 426 MiB in the current historical dataset; PostgreSQL
    # extracts the one required value so it is not transferred to Python.
    with ledger._connection() as conn:
        rows = conn.execute(
            """SELECT contract_ticker, epoch_ts, seconds_remaining, strike_price,
                      brti_price, status, settled, settlement_source, actual_outcome,
                      payload_json::jsonb ->> 'expected_remaining_move'
                          AS expected_remaining_move
               FROM settlement_win_radar_observations
               WHERE settled = 1
               ORDER BY epoch_ts ASC, contract_ticker ASC"""
        ).fetchall()
    report = evaluate_combined_brti_leadership_replay(rows)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
