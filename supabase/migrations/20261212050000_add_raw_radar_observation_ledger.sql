-- Private, compact one-second raw radar samples for research-only hysteresis replay.
-- These records are not consumed by live forecasts, locks, warnings, or execution.

BEGIN;

SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';

CREATE TABLE IF NOT EXISTS public.radar_leadership_raw_observations (
    contract_ticker TEXT NOT NULL,
    observation_bucket BIGINT NOT NULL,
    epoch_ts DOUBLE PRECISION NOT NULL,
    seconds_remaining DOUBLE PRECISION NOT NULL CHECK (seconds_remaining >= 0),
    strike_price DOUBLE PRECISION NOT NULL CHECK (strike_price > 0),
    close_timestamp DOUBLE PRECISION NOT NULL CHECK (close_timestamp > epoch_ts),
    radar_status TEXT NOT NULL,
    raw_provisional_leader TEXT NOT NULL
        CHECK (raw_provisional_leader IN ('UP','DOWN','WAIT')),
    raw_leadership_state TEXT NOT NULL,
    provisional_quality DOUBLE PRECISION NOT NULL
        CHECK (provisional_quality BETWEEN 0 AND 1),
    raw_effective_control TEXT NOT NULL
        CHECK (raw_effective_control IN ('UP','DOWN','WAIT')),
    raw_control_margin DOUBLE PRECISION NOT NULL,
    evidence_quality DOUBLE PRECISION NOT NULL
        CHECK (evidence_quality BETWEEN 0 AND 1),
    absorption_detected BOOLEAN NOT NULL,
    reversal_confirmed BOOLEAN NOT NULL,
    reversal_direction TEXT NOT NULL
        CHECK (reversal_direction IN ('UP','DOWN','WAIT')),
    official_brti_fresh BOOLEAN NOT NULL,
    official_brti_price DOUBLE PRECISION,
    PRIMARY KEY (contract_ticker, observation_bucket),
    CHECK (
        official_brti_fresh = FALSE
        OR (official_brti_price IS NOT NULL AND official_brti_price > 0)
    )
);

CREATE INDEX IF NOT EXISTS idx_radar_raw_contract_epoch
    ON public.radar_leadership_raw_observations(contract_ticker, epoch_ts);

DO $
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') THEN
        EXECUTE 'REVOKE ALL PRIVILEGES ON TABLE public.radar_leadership_raw_observations FROM anon';
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
        EXECUTE 'REVOKE ALL PRIVILEGES ON TABLE public.radar_leadership_raw_observations FROM authenticated';
    END IF;
END
$;

ALTER TABLE public.radar_leadership_raw_observations ENABLE ROW LEVEL SECURITY;

COMMIT;
