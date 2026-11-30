"""Regression tests for the common SATSIGNAL signal semantics."""
from app.intelligence import (
    clamp_quality,
    direction_from_probability,
    direction_from_score,
    has_opposing_directional_votes,
    opposes,
)
from app.models import Signal


def test_signed_score_direction_uses_a_symmetric_neutral_deadband():
    assert direction_from_score(18.0, 18.0) == Signal.UP
    assert direction_from_score(-18.0, 18.0) == Signal.DOWN
    assert direction_from_score(17.99, 18.0) == Signal.WAIT
    assert direction_from_score(-17.99, 18.0) == Signal.WAIT


def test_probability_direction_uses_a_symmetric_neutral_band():
    assert direction_from_probability(0.56) == Signal.UP
    assert direction_from_probability(0.44) == Signal.DOWN
    assert direction_from_probability(0.5599) == Signal.WAIT
    assert direction_from_probability(0.4401) == Signal.WAIT


def test_invalid_scores_and_probabilities_fail_neutral():
    assert direction_from_score(float("nan"), 18.0) == Signal.WAIT
    assert direction_from_probability(float("inf")) == Signal.WAIT
    assert direction_from_probability(1.2) == Signal.WAIT


def test_wait_never_counts_as_an_opposing_direction():
    assert not opposes(Signal.UP, Signal.WAIT)
    assert not opposes(Signal.WAIT, Signal.DOWN)
    assert not has_opposing_directional_votes([Signal.UP, Signal.WAIT])
    assert has_opposing_directional_votes([Signal.UP, Signal.WAIT, Signal.DOWN])


def test_quality_is_bounded_and_invalid_values_are_zero():
    assert clamp_quality(0.75) == 0.75
    assert clamp_quality(2.0) == 1.0
    assert clamp_quality(-1.0) == 0.0
    assert clamp_quality(float("nan")) == 0.0
    assert clamp_quality(None) == 0.0
