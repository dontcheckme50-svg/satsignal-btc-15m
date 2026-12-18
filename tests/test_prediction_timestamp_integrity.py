import pytest
from contextlib import contextmanager
from types import SimpleNamespace

from app.database import PredictionLedger, _validate_prediction_timestamp_pair


def test_prediction_timestamp_pair_accepts_subsecond_epoch_precision():
    _validate_prediction_timestamp_pair(
        "2026-11-17 00:00:00 UTC",
        1794873600.75,
    )


@pytest.mark.parametrize(
    ("timestamp_iso", "epoch_ts"),
    [
        ("2026-11-17 00:00:00 UTC", 1794874600.0),
        ("2026-11-17 00:00:00 UTC", 1794872600.0),
        ("not-a-utc-timestamp", 1794873600.0),
        ("2026-11-17 00:00:00 UTC", float("nan")),
        ("2026-11-17 00:00:00 UTC", float("inf")),
    ],
)
def test_prediction_timestamp_pair_rejects_corrupt_values(timestamp_iso, epoch_ts):
    with pytest.raises(ValueError, match="Prediction timestamp integrity failure"):
        _validate_prediction_timestamp_pair(timestamp_iso, epoch_ts)


def test_prediction_timestamp_mismatch_reports_validation_stage_and_values():
    with pytest.raises(ValueError) as error:
        _validate_prediction_timestamp_pair(
            "2026-11-17 00:00:00 UTC",
            1794874600.0,
            context="prediction database readback",
        )

    message = str(error.value)
    assert "prediction database readback" in message
    assert "epoch_ts=1794874600.000000" in message
    assert "timestamp_epoch=1794873600.000000" in message
    assert "difference=1000.000 seconds" in message


def test_prediction_insert_sets_full_float_precision_before_returning(monkeypatch):
    timestamp_iso = "2026-12-15 18:46:26 UTC"
    epoch_ts = 1797360386.194928646
    statements = []

    class Cursor:
        rowcount = 1

        def fetchone(self):
            return {
                "id": 15017,
                "timestamp_iso": timestamp_iso,
                "epoch_ts": epoch_ts + 5e-6,
            }

    class FakeConnection:
        def execute(self, sql, params=()):
            statements.append(sql.strip())
            return Cursor()

    connection = FakeConnection()

    @contextmanager
    def fake_connection():
        yield connection

    ledger = PredictionLedger.__new__(PredictionLedger)
    monkeypatch.setattr(ledger, "_connection", fake_connection)

    signal = SimpleNamespace(value="UP")
    record = SimpleNamespace(
        contract_ticker="KXBTC15M-15DEC261845-45",
        timestamp_iso=timestamp_iso,
        epoch_ts=epoch_ts,
        strike_price=90000.0,
        btc_price_at_pred=90010.0,
        seconds_remaining=600.0,
        main_signal=signal,
        early_signal=signal,
        final_signal=signal,
        confidence=0.8,
        up_prob=0.8,
        down_prob=0.2,
        pre_calibration_up_prob=0.79,
        regime=SimpleNamespace(value="STABLE"),
        brti_cohort="ALIGNED",
        brti_side_at_lock="UP",
        spot_side_at_lock="UP",
    )

    assert ledger.record_prediction(record) == 15017
    assert statements[0] == "SET LOCAL extra_float_digits = 3"
    assert statements[1].lstrip().startswith("INSERT INTO predictions")



def test_prediction_insert_rejects_millisecond_readback_drift(monkeypatch):
    timestamp_iso = "2026-12-15 18:46:26 UTC"
    epoch_ts = 1797360386.194928646

    class Cursor:
        rowcount = 1

        def fetchone(self):
            return {
                "id": 15018,
                "timestamp_iso": timestamp_iso,
                "epoch_ts": epoch_ts + 1e-3,
            }

    class FakeConnection:
        def execute(self, sql, params=()):
            return Cursor()

    @contextmanager
    def fake_connection():
        yield FakeConnection()

    ledger = PredictionLedger.__new__(PredictionLedger)
    monkeypatch.setattr(ledger, "_connection", fake_connection)

    signal = SimpleNamespace(value="UP")
    record = SimpleNamespace(
        contract_ticker="KXBTC15M-15DEC261845-46",
        timestamp_iso=timestamp_iso,
        epoch_ts=epoch_ts,
        strike_price=90000.0,
        btc_price_at_pred=90010.0,
        seconds_remaining=600.0,
        main_signal=signal,
        early_signal=signal,
        final_signal=signal,
        confidence=0.8,
        up_prob=0.8,
        down_prob=0.2,
        pre_calibration_up_prob=0.79,
        regime=SimpleNamespace(value="STABLE"),
        brti_cohort="ALIGNED",
        brti_side_at_lock="UP",
        spot_side_at_lock="UP",
    )

    with pytest.raises(RuntimeError, match="values differ from the submitted prediction"):
        ledger.record_prediction(record)


def test_prediction_insert_rejects_changed_iso_timestamp(monkeypatch):
    timestamp_iso = "2026-12-15 18:46:26 UTC"
    epoch_ts = 1797360386.194928646

    class Cursor:
        rowcount = 1

        def fetchone(self):
            return {
                "id": 15019,
                "timestamp_iso": "2026-12-15 18:46:27 UTC",
                "epoch_ts": epoch_ts,
            }

    class FakeConnection:
        def execute(self, sql, params=()):
            return Cursor()

    @contextmanager
    def fake_connection():
        yield FakeConnection()

    ledger = PredictionLedger.__new__(PredictionLedger)
    monkeypatch.setattr(ledger, "_connection", fake_connection)

    signal = SimpleNamespace(value="UP")
    record = SimpleNamespace(
        contract_ticker="KXBTC15M-15DEC261845-47",
        timestamp_iso=timestamp_iso,
        epoch_ts=epoch_ts,
        strike_price=90000.0,
        btc_price_at_pred=90010.0,
        seconds_remaining=600.0,
        main_signal=signal,
        early_signal=signal,
        final_signal=signal,
        confidence=0.8,
        up_prob=0.8,
        down_prob=0.2,
        pre_calibration_up_prob=0.79,
        regime=SimpleNamespace(value="STABLE"),
        brti_cohort="ALIGNED",
        brti_side_at_lock="UP",
        spot_side_at_lock="UP",
    )

    with pytest.raises(RuntimeError, match="values differ from the submitted prediction"):
        ledger.record_prediction(record)
