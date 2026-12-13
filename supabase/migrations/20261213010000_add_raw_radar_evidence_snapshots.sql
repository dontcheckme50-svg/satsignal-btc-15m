-- Add immutable research evidence captured alongside each raw radar observation.
-- Existing rows remain intact and receive an empty snapshot; only new captures
-- contain the measurements needed for price-response replay.

BEGIN;

SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';

ALTER TABLE public.radar_leadership_raw_observations
    ADD COLUMN IF NOT EXISTS evidence_snapshot_json TEXT NOT NULL DEFAULT '{}';

REVOKE ALL PRIVILEGES ON TABLE public.radar_leadership_raw_observations
    FROM PUBLIC, anon, authenticated;
ALTER TABLE public.radar_leadership_raw_observations ENABLE ROW LEVEL SECURITY;

COMMIT;
