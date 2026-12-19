-- Safe, opt-in retention for high-volume research observations.
-- Only rows for contracts with verified settlements older than the retention
-- window are eligible. Official prediction/settlement/trade ledgers are untouched.
-- This function is intentionally not scheduled or invoked automatically.

CREATE OR REPLACE FUNCTION public.satsignal_prune_settled_observations(
    p_retention_days integer DEFAULT 30,
    p_batch_size integer DEFAULT 5000
)
RETURNS TABLE (
    prediction_observations_deleted bigint,
    radar_leadership_deleted bigint,
    absorption_reversal_deleted bigint,
    settlement_win_radar_deleted bigint,
    multi_exchange_reference_deleted bigint
)
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = public, pg_temp
AS $$
DECLARE
    v_cutoff double precision;
    v_prediction bigint := 0;
    v_radar bigint := 0;
    v_absorption bigint := 0;
    v_win_radar bigint := 0;
    v_multi bigint := 0;
    v_count bigint;
BEGIN
    IF p_retention_days IS NULL OR p_retention_days < 30 OR p_retention_days > 3650 THEN
        RAISE EXCEPTION 'retention_days must be between 30 and 3650';
    END IF;
    IF p_batch_size IS NULL OR p_batch_size < 1 OR p_batch_size > 20000 THEN
        RAISE EXCEPTION 'batch_size must be between 1 and 20000';
    END IF;

    v_cutoff := extract(epoch FROM (now() - make_interval(days => p_retention_days)));

    WITH doomed AS (
        SELECT o.id
        FROM prediction_observations o
        JOIN verified_contract_settlements s USING (contract_ticker)
        WHERE o.epoch_ts < v_cutoff AND s.settled_at_epoch < v_cutoff
        ORDER BY o.epoch_ts
        LIMIT p_batch_size
    )
    DELETE FROM prediction_observations o USING doomed d
    WHERE o.id = d.id;
    GET DIAGNOSTICS v_prediction = ROW_COUNT;

    WITH doomed AS (
        SELECT r.contract_ticker, r.observation_bucket
        FROM radar_leadership_raw_observations r
        JOIN verified_contract_settlements s USING (contract_ticker)
        WHERE r.epoch_ts < v_cutoff AND s.settled_at_epoch < v_cutoff
        ORDER BY r.epoch_ts
        LIMIT p_batch_size
    )
    DELETE FROM radar_leadership_raw_observations r USING doomed d
    WHERE r.contract_ticker = d.contract_ticker
      AND r.observation_bucket = d.observation_bucket;
    GET DIAGNOSTICS v_radar = ROW_COUNT;

    WITH doomed AS (
        SELECT o.id
        FROM absorption_reversal_observations o
        JOIN verified_contract_settlements s USING (contract_ticker)
        WHERE o.epoch_ts < v_cutoff AND s.settled_at_epoch < v_cutoff
        ORDER BY o.epoch_ts
        LIMIT p_batch_size
    )
    DELETE FROM absorption_reversal_observations o USING doomed d
    WHERE o.id = d.id;
    GET DIAGNOSTICS v_absorption = ROW_COUNT;

    WITH doomed AS (
        SELECT o.id
        FROM settlement_win_radar_observations o
        JOIN verified_contract_settlements s USING (contract_ticker)
        WHERE o.epoch_ts < v_cutoff AND s.settled_at_epoch < v_cutoff
        ORDER BY o.epoch_ts
        LIMIT p_batch_size
    )
    DELETE FROM settlement_win_radar_observations o USING doomed d
    WHERE o.id = d.id;
    GET DIAGNOSTICS v_win_radar = ROW_COUNT;

    WITH doomed AS (
        SELECT r.id
        FROM multi_exchange_reference r
        JOIN verified_contract_settlements s USING (contract_ticker)
        WHERE r.epoch_ts < v_cutoff AND s.settled_at_epoch < v_cutoff
        ORDER BY r.epoch_ts
        LIMIT p_batch_size
    )
    DELETE FROM multi_exchange_reference r USING doomed d
    WHERE r.id = d.id;
    GET DIAGNOSTICS v_multi = ROW_COUNT;

    RETURN QUERY SELECT v_prediction, v_radar, v_absorption, v_win_radar, v_multi;
END;
$$;

REVOKE ALL ON FUNCTION public.satsignal_prune_settled_observations(integer, integer) FROM PUBLIC;
