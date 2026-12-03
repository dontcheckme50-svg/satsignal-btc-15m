-- SATSIGNAL production ledger access hardening.
-- Apply only after confirming the app's DATABASE_URL role is a trusted
-- server-side role with BYPASSRLS (the documented Supabase postgres role).
-- The app connects directly to PostgreSQL; it must never use anon/authenticated.
BEGIN;

REVOKE ALL PRIVILEGES ON TABLE
    public.forecast_locks,
    public.absorption_reversal_observations,
    public.settlement_win_radar_observations,
    public.checkpoint_predictions,
    public.verified_contract_settlements,
    public.early_engine_checkpoints
FROM anon, authenticated;

-- Private operational forecasts, immutable locks, settlement evidence, and
-- model observations are server-side only. No client policies are created.
ALTER TABLE public.forecast_locks ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.absorption_reversal_observations ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.settlement_win_radar_observations ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.checkpoint_predictions ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.verified_contract_settlements ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.early_engine_checkpoints ENABLE ROW LEVEL SECURITY;

-- Prevent direct client use of the BIGSERIAL sequences associated with these
-- ledger tables, including sequence-value disclosure or mutation.
REVOKE ALL PRIVILEGES ON SEQUENCE
    public.forecast_locks_id_seq,
    public.absorption_reversal_observations_id_seq,
    public.settlement_win_radar_observations_id_seq,
    public.checkpoint_predictions_id_seq,
    public.verified_contract_settlements_id_seq,
    public.early_engine_checkpoints_id_seq
FROM anon, authenticated;

COMMIT;
