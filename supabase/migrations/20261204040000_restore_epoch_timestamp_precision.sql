-- Restore full-precision epoch timestamps in the production prediction ledger.
--
-- The application schema has always declared these columns DOUBLE PRECISION.
-- Older production tables were created with REAL (float4), which rounds modern
-- Unix epoch values in increments large enough to break ISO/epoch integrity
-- checks and distort time ordering.
--
-- The predictions backfill is deliberately limited to real-format official
-- KXBTC15M contract locks with the canonical UTC text format. The ISO field
-- records the same source instant to whole-second precision, so it is the
-- safest recoverable timestamp for the affected legacy rows. Synthetic/test
-- tickers and malformed legacy timestamps are not rewritten.
--
-- Historical epoch precision in prediction_observations and
-- multi_exchange_reference cannot be reconstructed because those rows have
-- no paired ISO timestamp. Their types are corrected for future writes only.

BEGIN;

SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';

ALTER TABLE public.predictions
    ALTER COLUMN epoch_ts TYPE DOUBLE PRECISION
    USING epoch_ts::DOUBLE PRECISION;

ALTER TABLE public.prediction_observations
    ALTER COLUMN epoch_ts TYPE DOUBLE PRECISION
    USING epoch_ts::DOUBLE PRECISION;

ALTER TABLE public.multi_exchange_reference
    ALTER COLUMN epoch_ts TYPE DOUBLE PRECISION
    USING epoch_ts::DOUBLE PRECISION;

-- Recover exact whole-second event times from the matching UTC display value.
-- Do not touch synthetic/test tickers or timestamps in noncanonical formats.
UPDATE public.predictions
SET epoch_ts = EXTRACT(
    EPOCH FROM (timestamp_iso::TIMESTAMP AT TIME ZONE 'UTC')
)::DOUBLE PRECISION
WHERE is_official_lock = 1
  AND contract_ticker ~ '^KXBTC15M-[0-9]{2}[A-Z]{3}[0-9]{6}-[0-9]{2}$'
  AND timestamp_iso ~ '^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2} UTC$'
  AND ABS(
      epoch_ts - EXTRACT(
          EPOCH FROM (timestamp_iso::TIMESTAMP AT TIME ZONE 'UTC')
      )::DOUBLE PRECISION
  ) >= 1.0;

DO $$
DECLARE
    remaining_mismatches BIGINT;
BEGIN
    SELECT COUNT(*)
    INTO remaining_mismatches
    FROM public.predictions
    WHERE is_official_lock = 1
      AND contract_ticker ~ '^KXBTC15M-[0-9]{2}[A-Z]{3}[0-9]{6}-[0-9]{2}$'
      AND timestamp_iso ~ '^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2} UTC$'
      AND ABS(
          epoch_ts - EXTRACT(
              EPOCH FROM (timestamp_iso::TIMESTAMP AT TIME ZONE 'UTC')
          )::DOUBLE PRECISION
      ) >= 1.0;

    IF remaining_mismatches <> 0 THEN
        RAISE EXCEPTION
            'Epoch precision migration left % official prediction timestamp mismatches',
            remaining_mismatches;
    END IF;

    IF EXISTS (
        SELECT 1
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name IN (
              'predictions',
              'prediction_observations',
              'multi_exchange_reference'
          )
          AND column_name = 'epoch_ts'
          AND data_type <> 'double precision'
    ) THEN
        RAISE EXCEPTION
            'Epoch precision migration did not convert every target column to DOUBLE PRECISION';
    END IF;
END
$$;

COMMIT;
