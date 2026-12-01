import pytest

from app.settlement_average import (
    calculate_closing_window,
    round_settlement_price,
    settlement_outcome,
)


def _one_hz(close=1600.0, price=100000.0):
    return [(close - 60 + index, price + index * 0.01) for index in range(60)]


def _five_hz(close=1600.0, price=100000.0):
    return [(close - 60 + index * 0.2, price + index * 0.001) for index in range(300)]


def test_calculates_complete_one_hz_sixty_second_average():
    result = calculate_closing_window(_one_hz(), 1600.0)
    assert result["status"] == "READY"
    assert result["sample_count"] == 60
    assert result["expected_sample_count"] == 60
    assert result["rounded_average"] == round_settlement_price(result["average"])


def test_calculates_complete_five_hz_sixty_second_average():
    result = calculate_closing_window(_five_hz(), 1600.0)
    assert result["status"] == "READY"
    assert result["sample_count"] == 300
    assert result["expected_sample_count"] == 300


def test_excludes_observation_at_close_and_observation_before_window():
    rows = _one_hz()
    rows.extend([(1539.999, 1.0), (1600.0, 999999.0)])
    result = calculate_closing_window(rows, 1600.0)
    assert result["status"] == "READY"
    assert result["sample_count"] == 60


def test_missing_sample_fails_closed_instead_of_filling_it():
    rows = _one_hz()
    rows.pop(30)
    result = calculate_closing_window(rows, 1600.0)
    assert result["status"] == "INCOMPLETE_OR_GAPPED_WINDOW"
    assert result["average"] is None


def test_duplicate_timestamp_fails_closed():
    rows = _one_hz()
    rows.append(rows[10])
    result = calculate_closing_window(rows, 1600.0)
    assert result["status"] == "DUPLICATE_TIMESTAMP"
    assert result["average"] is None


def test_large_gap_fails_closed():
    rows = _one_hz()
    rows = [row for row in rows if row[0] < 1580 or row[0] >= 1585]
    result = calculate_closing_window(rows, 1600.0)
    assert result["status"] == "INCOMPLETE_OR_GAPPED_WINDOW"
    assert result["average"] is None


def test_five_second_spike_is_weighted_only_by_its_observed_samples():
    rows = _one_hz(price=100000.0)
    rows = [(ts, 101000.0 if ts >= 1595.0 else price) for ts, price in rows]
    result = calculate_closing_window(rows, 1600.0)
    assert result["status"] == "READY"
    assert result["average"] == pytest.approx(100000.0 + (5.0 / 60.0) * 1000.0)


def test_half_up_rounding_not_bankers_rounding():
    assert round_settlement_price(100000.125) == 100000.13
    assert round_settlement_price(100000.124) == 100000.12


def test_equal_rounded_values_resolve_up():
    assert settlement_outcome(100000.004, 100000.0) == "UP"
    assert settlement_outcome(100000.0, 100000.0) == "UP"


def test_one_cent_below_target_resolves_down():
    assert settlement_outcome(99999.994, 100000.0) == "DOWN"


def test_invalid_prices_are_rejected():
    with pytest.raises(ValueError):
        settlement_outcome(float("nan"), 100000.0)
    with pytest.raises(ValueError):
        round_settlement_price(0.0)



def test_out_of_order_timestamp_fails_closed():
    rows = _one_hz()
    rows[20], rows[21] = rows[21], rows[20]
    result = calculate_closing_window(rows, 1600.0)
    assert result["status"] == "OUT_OF_ORDER_TIMESTAMP"
    assert result["average"] is None
