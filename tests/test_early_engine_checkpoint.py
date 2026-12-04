from uuid import uuid4

import pytest

def _kalshi_test_ticker():
    value = uuid4().int
    day = value % 28 + 1
    slot = (value >> 8) % 96
    hour, quarter = divmod(slot, 4)
    minute = quarter * 15
    return f"KXBTC15M-26NOV{day:02d}{hour:02d}{minute:02d}-{minute:02d}"


from app.database import PredictionLedger
from app.models import ContractInfo, EarlyPredictionReport, Signal
from app.orchestrator import PredictorOrchestrator


class _CheckpointLedger:
    def __init__(self):
        self.rows = []

    def record_early_engine_checkpoint(self, **row):
        self.rows.append(row)
        return len(self.rows)


def _contract(remaining=600.0, official=True):
    return ContractInfo(
        ticker="KXBTC15M-EARLY-TEST",
        strike_price=100000.0,
        strike_source="KALSHI_OFFICIAL" if official else "SYNTHETIC_OPEN_PROXY",
        open_timestamp=0.0,
        close_timestamp=900.0,
        seconds_remaining=remaining,
        checkpoint_seconds_remaining=60.0,
        is_official_kalshi=official,
    )


def _report(active=True):
    return EarlyPredictionReport(
        active_window=active, signal=Signal.DOWN, confidence=62.0,
        up_prob=0.38, down_prob=0.62, rationale="test checkpoint",
    )


def test_early_engine_checkpoint_captures_once_in_11_to_10_minute_window():
    ledger = _CheckpointLedger()
    orchestrator = object.__new__(PredictorOrchestrator)
    orchestrator.ledger = ledger
    orchestrator._early_checkpoint_recorded_ticker = None
    contract = _contract()

    first = orchestrator._maybe_record_early_engine_checkpoint(
        contract, _report(), inputs_fresh=True, now=900000000.0, record_to_db=True
    )
    second = orchestrator._maybe_record_early_engine_checkpoint(
        contract, _report(), inputs_fresh=True, now=900000001.0, record_to_db=True
    )

    assert first == 1
    assert second is None
    assert len(ledger.rows) == 1
    assert ledger.rows[0]["seconds_remaining"] == 600.0
    assert ledger.rows[0]["signal"] == "DOWN"


@pytest.mark.parametrize(
    "remaining,fresh,active,official,record",
    [
        (661.0, True, True, True, True),
        (599.0, True, True, True, True),
        (600.0, False, True, True, True),
        (600.0, True, False, True, True),
        (600.0, True, True, False, True),
        (600.0, True, True, True, False),
    ],
)
def test_early_engine_checkpoint_rejects_invalid_capture_conditions(
    remaining, fresh, active, official, record
):
    ledger = _CheckpointLedger()
    orchestrator = object.__new__(PredictorOrchestrator)
    orchestrator.ledger = ledger
    orchestrator._early_checkpoint_recorded_ticker = None

    result = orchestrator._maybe_record_early_engine_checkpoint(
        _contract(remaining=remaining, official=official), _report(active),
        inputs_fresh=fresh, now=900000000.0, record_to_db=record,
    )

    assert result is None
    assert ledger.rows == []


def test_early_engine_checkpoint_is_immutable_and_only_verified_kalshi_grades_it():
    ledger = PredictionLedger()
    ticker = _kalshi_test_ticker()
    args = dict(
        contract_ticker=ticker,
        timestamp_iso="2026-12-01 12:05:00 UTC",
        epoch_ts=1796126700.0,
        seconds_remaining=600.0,
        strike_price=100000.0,
        signal="DOWN",
        confidence=62.0,
        up_prob=0.38,
        down_prob=0.62,
    )
    first_id = ledger.record_early_engine_checkpoint(**args)
    duplicate_id = ledger.record_early_engine_checkpoint(**dict(args, signal="UP", confidence=90.0))
    assert first_id == duplicate_id

    ledger.settle_contract(
        ticker, settlement_price=100100.0, official_result=None,
        settlement_source="SPOT_CLOSE_PROXY",
    )
    with ledger._connection() as conn:
        row = conn.execute(
            "SELECT settled, signal, won FROM early_engine_checkpoints WHERE contract_ticker = ?",
            (ticker,),
        ).fetchone()
    assert row["settled"] == 0
    assert row["signal"] == "DOWN"

    assert ticker in ledger.get_unsettled_contract_tickers()
    ledger.settle_contract(
        ticker, settlement_price=None, official_result="UP",
        settlement_source="KALSHI_VERIFIED",
    )
    with ledger._connection() as conn:
        row = conn.execute(
            "SELECT settled, actual_outcome, won, settlement_source FROM early_engine_checkpoints WHERE contract_ticker = ?",
            (ticker,),
        ).fetchone()
    assert row["settled"] == 1
    assert row["actual_outcome"] == "UP"
    assert row["won"] == 0
    assert row["settlement_source"] == "KALSHI_VERIFIED"



def test_early_engine_checkpoint_database_failure_is_non_fatal_and_retryable():
    class FlakyLedger(_CheckpointLedger):
        def __init__(self):
            super().__init__()
            self.fail_once = True

        def record_early_engine_checkpoint(self, **row):
            if self.fail_once:
                self.fail_once = False
                raise RuntimeError("temporary database outage")
            return super().record_early_engine_checkpoint(**row)

    ledger = FlakyLedger()
    orchestrator = object.__new__(PredictorOrchestrator)
    orchestrator.ledger = ledger
    orchestrator._early_checkpoint_recorded_ticker = None
    contract = _contract()

    first = orchestrator._maybe_record_early_engine_checkpoint(
        contract, _report(), inputs_fresh=True, now=900000000.0, record_to_db=True
    )
    assert first is None
    assert orchestrator._early_checkpoint_recorded_ticker is None
    assert ledger.rows == []

    second = orchestrator._maybe_record_early_engine_checkpoint(
        contract, _report(), inputs_fresh=True, now=900000001.0, record_to_db=True
    )
    assert second == 1
    assert orchestrator._early_checkpoint_recorded_ticker == contract.ticker
    assert len(ledger.rows) == 1



def test_early_engine_wait_is_verified_but_excluded_from_directional_accuracy():
    ledger = PredictionLedger()
    before = ledger.get_scoreboard()
    ticker = "KXBTC15M-EARLY-WAIT-" + uuid4().hex[:12]
    ledger.record_early_engine_checkpoint(
        contract_ticker=ticker,
        timestamp_iso="2026-12-01 12:05:00 UTC",
        epoch_ts=1796126700.0,
        seconds_remaining=600.0,
        strike_price=100000.0,
        signal="WAIT",
        confidence=50.0,
        up_prob=0.5,
        down_prob=0.5,
    )

    ledger.settle_contract(
        ticker, settlement_price=None, official_result="DOWN",
        settlement_source="KALSHI_VERIFIED",
    )
    with ledger._connection() as conn:
        row = conn.execute(
            "SELECT settled, actual_outcome, won FROM early_engine_checkpoints WHERE contract_ticker = ?",
            (ticker,),
        ).fetchone()

    after = ledger.get_scoreboard()
    assert row["settled"] == 1
    assert row["actual_outcome"] == "DOWN"
    assert row["won"] is None
    assert after.early_checkpoint_scored == before.early_checkpoint_scored
    assert after.early_checkpoint_wins == before.early_checkpoint_wins
    assert after.early_checkpoint_losses == before.early_checkpoint_losses
