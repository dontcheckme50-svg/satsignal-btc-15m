# Production ledger access hardening

## Scope

This migration restricts six SATSIGNAL ledger/observation tables from Supabase's public client roles (anon and authenticated) and enables row-level security without adding client-facing policies:

- forecast_locks
- absorption_reversal_observations
- settlement_win_radar_observations
- checkpoint_predictions
- verified_contract_settlements
- early_engine_checkpoints

The FastAPI service uses a direct PostgreSQL connection from DATABASE_URL (psycopg), not the Supabase REST client. The deployment's database role must therefore be a trusted server-side role that can bypass RLS (the documented Supabase postgres role) or this migration will block the app's ledger queries/writes. Do not run it until the actual Hostless runtime role has been verified.

## Preflight (run from the app's DATABASE_URL connection)

```sql
SELECT current_user,
       r.rolbypassrls,
       has_table_privilege(current_user, 'public.checkpoint_predictions', 'SELECT') AS can_read_checkpoints,
       has_table_privilege(current_user, 'public.checkpoint_predictions', 'INSERT') AS can_insert_checkpoints
FROM pg_roles r
WHERE r.rolname = current_user;
```

Expected: a dedicated trusted server role, rolbypassrls = true, and SELECT/INSERT privileges for the ledger. Do not paste or expose the connection string.

## Apply and verify

Apply supabase/migrations/20261203030000_restrict_public_ledger_tables.sql through the approved Supabase SQL migration process. It revokes table and associated sequence privileges from anon and authenticated, enables RLS, and intentionally creates no client policies. It does not change table data, prediction rows, settlement grades, or forecast locks.

Verify afterward:

```sql
SELECT c.relname, c.relrowsecurity, c.relforcerowsecurity
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE n.nspname = 'public'
  AND c.relname IN (
    'forecast_locks',
    'absorption_reversal_observations',
    'settlement_win_radar_observations',
    'checkpoint_predictions',
    'verified_contract_settlements',
    'early_engine_checkpoints'
  )
ORDER BY c.relname;

SELECT table_name, grantee, privilege_type
FROM information_schema.role_table_grants
WHERE table_schema = 'public'
  AND table_name IN (
    'forecast_locks',
    'absorption_reversal_observations',
    'settlement_win_radar_observations',
    'checkpoint_predictions',
    'verified_contract_settlements',
    'early_engine_checkpoints'
  )
  AND grantee IN ('anon', 'authenticated')
ORDER BY table_name, grantee, privilege_type;
```

Expected: relrowsecurity = true for all six tables and no table privileges for either public client role. Then smoke-test app health, checkpoint reads, forecast lock persistence, and official settlement reconciliation before deployment is considered healthy.

This is a separate security change; it must not be bundled with PR #76's forecast behavior changes.
