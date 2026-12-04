import pytest

from app.database import _validate_prediction_timestamp_pair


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
