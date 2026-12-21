# SATSIGNAL storage retention repair

## Why this exists

The Supabase database has grown beyond the configured free-plan allowance. The
largest tables are high-volume observation telemetry, not the canonical
prediction, lock, trade, or verified-settlement ledgers.

This repair adds a bounded maintenance command. It does not run automatically
on application startup and it does not modify production data unless the
operator explicitly supplies `--apply`.

## Policy

The default policy keeps seven days of detailed observations:

- Old `prediction_observations`, `multi_exchange_reference`, and
  `radar_leadership_raw_observations` rows are eligible for deletion after
  the retention window, except rows belonging to a contract with an unsettled
  forecast lock.
- Only settled `absorption_reversal_observations` are eligible for deletion.
  Unsettled rows are always retained.
- `settlement_win_radar_observations` rows are never deleted by this tool.
  For settled rows older than the retention window, only the large
  `payload_json` field is replaced with an empty JSON object. Structured
  probability, direction, outcome, correctness, and Brier-score fields remain.
- Predictions, checkpoint predictions, forecast locks, early checkpoints,
  trades, and verified contract settlements are not touched.
- Rows with future timestamps are excluded from cleanup.
- Work is committed in small batches. A run is capped at 20 batches per table
  (10,000 rows per table with the default batch size).

## Dry run first

From the repository root, with the production `DATABASE_URL` configured:

```powershell
python -m scripts.storage_retention --retention-days 7 --batch-size 500
```

This reports candidate counts only. It does not delete or update rows.

Review the candidate counts and ensure the policy is acceptable before applying:

```powershell
python -m scripts.storage_retention --retention-days 7 --batch-size 500 --apply
```

Repeat the apply command as needed; each invocation is bounded. Do not run it
against a database unless the operator has confirmed that the database backup
and retention policy are acceptable.

## Important operational notes

- The utility uses the database clock and explicitly excludes future-dated rows.
  The current database contains a small number of future timestamps; investigate
  their source separately rather than deleting them as stale.
- PostgreSQL may retain freed table pages for reuse. A DELETE does not guarantee
  an immediate reduction in `pg_database_size`; avoid running VACUUM FULL on a
  live free-tier database because it takes an exclusive lock and can require
  substantial temporary disk space.
- This command is deliberately opt-in. A scheduled invocation should only be
  configured after a reviewed dry run and successful production verification.
- The application's health endpoint reports database size; compare it before
  and after cleanup. Also inspect table sizes and confirm prediction, scoreboard,
  trade, and settlement endpoints still return valid data.

## Follow-up

After the immediate cleanup, add a low-frequency scheduled invocation through
the hosting platform's cron facility or a dedicated maintenance worker. Do not
run cleanup on every 15-minute market cycle.
