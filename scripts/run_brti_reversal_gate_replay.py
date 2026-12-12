"""Run the BRTI reversal-gate research evaluator against the configured Supabase DB.

This script bypasses PredictionLedger.__init__ so it does not run schema
initialization or migrations. It calls only the existing SELECT-only replay
loader, then evaluates the returned persisted observations in Python.
"""
from __future__ import annotations

import json
import sys

from app.brti_reversal_gate_backtest import evaluate_brti_reversal_gate
from app.config import settings
from app.database import PredictionLedger


def main() -> int:
    if not settings.database_url:
        print("DATABASE_URL is required; no database was queried.", file=sys.stderr)
        return 2

    # Avoid __init__ because it performs schema initialization. The replay
    # loader itself is read-only and uses the configured PostgreSQL URL.
    ledger = PredictionLedger.__new__(PredictionLedger)
    ledger.database_url = settings.database_url

    rows = ledger.get_brti_reversal_gate_backtest_rows()
    result = evaluate_brti_reversal_gate(rows)

    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
