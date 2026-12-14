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
    rows = ledger.get_settlement_win_radar_backtest_rows()
    report = evaluate_combined_brti_leadership_replay(rows)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
