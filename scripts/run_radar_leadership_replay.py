"""Run the research-only raw-versus-stabilized radar replay.

This script bypasses PredictionLedger.__init__ and invokes only a SELECT-only
loader. It does not apply migrations or write to the configured database.
"""
from __future__ import annotations

import json
import sys

from app.config import settings
from app.database import PredictionLedger
from app.radar_leadership_replay import evaluate_radar_leadership_replay


def main() -> int:
    if not settings.database_url:
        print("DATABASE_URL is required; no database was queried.", file=sys.stderr)
        return 2

    ledger = PredictionLedger.__new__(PredictionLedger)
    ledger.database_url = settings.database_url
    rows = ledger.get_radar_leadership_replay_rows()
    result = evaluate_radar_leadership_replay(rows)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
