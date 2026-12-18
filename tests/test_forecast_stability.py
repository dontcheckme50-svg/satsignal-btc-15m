from app.forecast_stability import ForecastStabilityFilter, gate_actionable_signal
from app.models import Signal


def test_initial_direction_requires_persistence_not_single_tick():
    filt = ForecastStabilityFilter()
    first = filt.update("contract-a", Signal.UP, 0.70, 100.0)
    assert first.signal == Signal.WAIT
    assert first.status == "ENTRY_PENDING_UP"

    for second in range(1, 5):
        result = filt.update("contract-a", Signal.UP, 0.70, 100.0 + second)
    assert result.signal == Signal.WAIT

    result = filt.update("contract-a", Signal.UP, 0.70, 105.0)
    assert result.signal == Signal.UP
    assert result.status == "STABLE_UP"


def test_one_tick_opposite_move_does_not_reverse_stable_direction():
    filt = ForecastStabilityFilter()
    for second in range(6):
        result = filt.update("contract-a", Signal.UP, 0.70, 100.0 + second)
    assert result.signal == Signal.UP

    result = filt.update("contract-a", Signal.DOWN, 0.30, 106.0)
    assert result.signal == Signal.UP
    assert result.status in ("STABLE_UP", "REVERSAL_PENDING_DOWN")


def test_sustained_strong_reversal_eventually_changes_direction():
    filt = ForecastStabilityFilter()
    for second in range(6):
        result = filt.update("contract-a", Signal.UP, 0.70, 100.0 + second)
    assert result.signal == Signal.UP

    for second in range(6, 24):
        result = filt.update("contract-a", Signal.DOWN, 0.30, 100.0 + second)
    assert result.signal == Signal.DOWN


def test_new_contract_resets_previous_direction():
    filt = ForecastStabilityFilter()
    for second in range(6):
        result = filt.update("contract-a", Signal.UP, 0.70, 100.0 + second)
    assert result.signal == Signal.UP

    result = filt.update("contract-b", Signal.DOWN, 0.30, 106.0)
    assert result.signal == Signal.WAIT
    assert result.status == "ENTRY_PENDING_DOWN"


def test_neutral_evidence_releases_old_direction_after_timeout():
    filt = ForecastStabilityFilter()
    for second in range(6):
        result = filt.update("contract-a", Signal.UP, 0.70, 100.0 + second)
    assert result.signal == Signal.UP

    for second in range(6, 28):
        result = filt.update("contract-a", Signal.WAIT, 0.50, 100.0 + second)
    assert result.signal == Signal.WAIT



def test_initial_actionable_direction_remains_subject_to_two_vote_lock():
    # Stability hysteresis is a reversal guard, not a replacement for the
    # existing two-consecutive-evaluation initial lock.
    assert gate_actionable_signal(Signal.UP, Signal.WAIT) == Signal.UP
    assert gate_actionable_signal(Signal.DOWN, Signal.WAIT) == Signal.DOWN


def test_opposite_action_is_withheld_until_reversal_is_stable():
    assert gate_actionable_signal(Signal.DOWN, Signal.UP) == Signal.WAIT
    assert gate_actionable_signal(Signal.UP, Signal.DOWN) == Signal.WAIT


def test_actionable_direction_releases_only_matching_stable_side():
    assert gate_actionable_signal(Signal.UP, Signal.UP) == Signal.UP
    assert gate_actionable_signal(Signal.DOWN, Signal.DOWN) == Signal.DOWN


def test_raw_wait_never_inherits_a_stale_stable_direction():
    assert gate_actionable_signal(Signal.WAIT, Signal.UP) == Signal.WAIT
