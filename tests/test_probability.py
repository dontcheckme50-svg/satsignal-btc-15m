import math

import pytest

from app.probability import normal_cdf


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (-8.0, 6.22096057427178e-16),
        (-3.0, 0.0013498980316301035),
        (-1.0, 0.15865525393145707),
        (0.0, 0.5),
        (1.0, 0.8413447460685429),
        (2.0, 0.9772498680518208),
        (3.0, 0.9986501019683699),
        (8.0, 0.9999999999999993),
    ],
)
def test_normal_cdf_matches_standard_normal_reference_values(value, expected):
    assert normal_cdf(value) == pytest.approx(expected, abs=1e-15)


def test_normal_cdf_is_symmetric():
    for value in (0.1, 0.5, 1.0, 2.5, 5.0):
        assert normal_cdf(value) + normal_cdf(-value) == pytest.approx(1.0)


def test_normal_cdf_handles_infinities_and_nan():
    assert normal_cdf(float("-inf")) == 0.0
    assert normal_cdf(float("inf")) == 1.0
    assert math.isnan(normal_cdf(float("nan")))
