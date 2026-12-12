-- Allow one immutable, research-only two-minute settlement evidence checkpoint.
-- Existing checkpoint rows and their settlement grades are not rewritten.

BEGIN;

SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';

DO $$
DECLARE
    existing_constraint RECORD;
BEGIN
    FOR existing_constraint IN
        SELECT conname
        FROM pg_constraint
        WHERE conrelid = 'public.checkpoint_predictions'::regclass
          AND contype = 'c'
          AND pg_get_constraintdef(oid) ILIKE '%checkpoint_type%'
    LOOP
        EXECUTE format(
            'ALTER TABLE public.checkpoint_predictions DROP CONSTRAINT %I',
            existing_constraint.conname
        );
    END LOOP;

    ALTER TABLE public.checkpoint_predictions
        ADD CONSTRAINT checkpoint_predictions_checkpoint_type_check
        CHECK (
            checkpoint_type IN (
                'PRIMARY_10M',
                'CONFIRM_7M',
                'BACKUP_5M',
                'REVERSAL_WARNING',
                'SETTLEMENT_2M'
            )
        );
END
$$;

COMMIT;
