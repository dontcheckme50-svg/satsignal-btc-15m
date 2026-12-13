from app.models import Signal
from app.radar_stability import RadarLeadershipStabilityFilter


def _step(
    filt,
    now,
    *,
    ticker="contract-a",
    provisional=Signal.WAIT,
    provisional_quality=0.0,
    control=Signal.UP,
    margin=60.0,
    quality=0.90,
    inputs_ready=True,
    absorption=False,
    reversal=False,
    reversal_direction=Signal.WAIT,
    context="BUILDING",
):
    return filt.update(
        contract_ticker=ticker,
        now=now,
        raw_provisional_signal=provisional,
        provisional_quality=provisional_quality,
        provisional_context_state=context,
        raw_effective_control=control,
        raw_control_margin=margin,
        evidence_quality=quality,
        inputs_ready=inputs_ready,
        absorption_detected=absorption,
        reversal_confirmed=reversal,
        reversal_direction=reversal_direction,
    )


def _stabilise_up(filt, *, ticker="contract-a", start=100.0):
    result = None
    for second in range(5):
        result = _step(filt, start + second, ticker=ticker)
    assert result is not None
    assert result.effective_control == Signal.UP
    return result


def test_initial_control_requires_four_seconds_of_qualified_evidence():
    filt = RadarLeadershipStabilityFilter()

    for second in range(4):
        result = _step(filt, 100.0 + second)
        assert result.effective_control == Signal.WAIT
        assert result.control_state == "ENTRY_PENDING_UP"

    result = _step(filt, 104.0)
    assert result.effective_control == Signal.UP
    assert result.control_state == "STABLE_UP"
    assert result.control_margin > 0.0


def test_one_opposite_tick_does_not_flip_stable_control():
    filt = RadarLeadershipStabilityFilter()
    _stabilise_up(filt)

    result = _step(
        filt, 105.0, control=Signal.DOWN, margin=-70.0
    )

    assert result.effective_control == Signal.UP
    assert result.control_state in ("STABLE_UP", "HOLDING_UP_THROUGH_NOISE")
    assert result.control_margin >= 0.0


def test_sustained_strong_opposite_evidence_confirms_control_reversal():
    filt = RadarLeadershipStabilityFilter()
    _stabilise_up(filt)

    result = None
    for second in range(5, 31):
        result = _step(
            filt, 100.0 + second, control=Signal.DOWN, margin=-80.0
        )

    assert result is not None
    assert result.effective_control == Signal.DOWN
    assert result.control_state == "STABLE_DOWN"
    assert result.control_margin < 0.0


def test_strong_control_reversal_timing_includes_margin_smoothing_and_confirmation():
    filt = RadarLeadershipStabilityFilter()
    _stabilise_up(filt)

    # The raw DOWN evidence starts at t=105, but the EWMA margin must first
    # cross the strong-opposite threshold before the six-second timer starts.
    for second in range(5, 11):
        result = _step(
            filt, 100.0 + second, control=Signal.DOWN, margin=-80.0
        )
        assert result.effective_control == Signal.UP

    assert result.control_candidate == Signal.DOWN
    assert result.control_candidate_seconds == 0.0
    assert result.control_state == "REVERSAL_PENDING_DOWN"

    # Five seconds of qualified opposite evidence are not enough to flip.
    for second in range(11, 16):
        result = _step(
            filt, 100.0 + second, control=Signal.DOWN, margin=-80.0
        )
        assert result.effective_control == Signal.UP
        assert result.control_state == "REVERSAL_PENDING_DOWN"

    assert result.control_candidate_seconds == 5.0

    # At six full seconds after the smoothed margin crossed the threshold,
    # confirmed control transfers to DOWN (12 seconds after first raw tick).
    result = _step(
        filt, 116.0, control=Signal.DOWN, margin=-80.0
    )
    assert result.effective_control == Signal.DOWN
    assert result.control_state == "STABLE_DOWN"
    assert result.control_margin < 0.0


def test_neutral_evidence_releases_control_to_wait_instead_of_flipping():
    filt = RadarLeadershipStabilityFilter()
    _stabilise_up(filt)

    result = None
    observed_states = []
    for second in range(5, 35):
        result = _step(
            filt, 100.0 + second, control=Signal.WAIT, margin=0.0
        )
        observed_states.append(result.control_state)

    assert result is not None
    assert "WAIT_NEUTRAL_RELEASED" in observed_states
    assert result.effective_control == Signal.WAIT
    assert result.control_state == "WAIT_MARGIN_OR_CONFLICT"
    assert result.control_margin == 0.0


def test_unconfirmed_absorption_clears_control_immediately():
    filt = RadarLeadershipStabilityFilter()
    _stabilise_up(filt)

    result = _step(
        filt, 105.0, control=Signal.WAIT, margin=0.0,
        absorption=True, reversal=False,
    )

    assert result.effective_control == Signal.WAIT
    assert result.control_state == "WAIT_ABSORPTION_UNCONFIRMED"


def test_confirmed_absorption_reversal_transfers_control_without_wrong_signed_margin():
    filt = RadarLeadershipStabilityFilter()
    _stabilise_up(filt)

    result = _step(
        filt, 105.0, control=Signal.UP, margin=55.0,
        absorption=True, reversal=True, reversal_direction=Signal.DOWN,
    )

    assert result.effective_control == Signal.DOWN
    assert result.control_state == "CONFIRMED_REVERSAL_DOWN"
    # Do not let a positive raw composite margin produce an UP probability
    # adjustment while the separately confirmed reversal has control DOWN.
    assert result.control_margin == 0.0


def test_low_quality_or_unready_inputs_fail_closed_and_clear_prior_control():
    filt = RadarLeadershipStabilityFilter()
    _stabilise_up(filt)

    result = _step(
        filt, 105.0, quality=0.20, inputs_ready=False
    )

    assert result.effective_control == Signal.WAIT
    assert result.control_state == "WAIT_INPUT_QUALITY"


def test_contract_rollover_resets_control_and_requires_a_fresh_entry_window():
    filt = RadarLeadershipStabilityFilter()
    _stabilise_up(filt)

    result = _step(
        filt, 105.0, ticker="contract-b",
        control=Signal.DOWN, margin=-60.0,
    )

    assert result.effective_control == Signal.WAIT
    assert result.control_state == "ENTRY_PENDING_DOWN"


def test_observed_seven_second_cycle_gap_preserves_stable_control():
    filt = RadarLeadershipStabilityFilter()
    _stabilise_up(filt)

    result = _step(
        filt, 111.0, ticker="contract-a",
        control=Signal.UP, margin=60.0,
    )

    assert result.effective_control == Signal.UP
    assert result.control_state == "STABLE_UP"


def test_sustained_opposite_evidence_across_observed_cycle_gaps_confirms_reversal():
    filt = RadarLeadershipStabilityFilter()
    _stabilise_up(filt)

    pending = _step(
        filt, 111.0, ticker="contract-a",
        control=Signal.DOWN, margin=-80.0,
    )
    assert pending.effective_control == Signal.UP
    assert pending.control_candidate == Signal.DOWN
    assert pending.control_state == "REVERSAL_PENDING_DOWN"

    result = _step(
        filt, 118.0, ticker="contract-a",
        control=Signal.DOWN, margin=-80.0,
    )
    assert result.effective_control == Signal.DOWN
    assert result.control_state == "STABLE_DOWN"


def test_gap_longer_than_twelve_seconds_resets_previous_stable_control():
    filt = RadarLeadershipStabilityFilter()
    _stabilise_up(filt)

    result = _step(
        filt, 117.0, ticker="contract-a",
        control=Signal.DOWN, margin=-60.0,
    )

    assert result.effective_control == Signal.WAIT
    assert result.control_state == "ENTRY_PENDING_DOWN"


def test_provisional_leader_requires_persistence_and_does_not_chase_one_tick_flips():
    filt = RadarLeadershipStabilityFilter()

    first = _step(
        filt, 100.0, provisional=Signal.UP, provisional_quality=0.80,
        control=Signal.WAIT, margin=0.0, inputs_ready=False,
    )
    assert first.provisional_leader == Signal.WAIT
    assert first.provisional_state == "ENTRY_PENDING_UP"

    opposite = _step(
        filt, 101.0, provisional=Signal.DOWN, provisional_quality=0.80,
        control=Signal.WAIT, margin=0.0, inputs_ready=False,
    )
    assert opposite.provisional_leader == Signal.WAIT
    assert opposite.provisional_state == "ENTRY_PENDING_DOWN"

    result = None
    for second in range(2, 6):
        result = _step(
            filt, 100.0 + second,
            provisional=Signal.UP, provisional_quality=0.80,
            control=Signal.WAIT, margin=0.0, inputs_ready=False,
        )
    assert result is not None
    assert result.provisional_leader == Signal.UP
    assert result.provisional_state == "STABLE_UP"

    one_tick = _step(
        filt, 106.0, provisional=Signal.DOWN, provisional_quality=0.80,
        control=Signal.WAIT, margin=0.0, inputs_ready=False,
    )
    assert one_tick.provisional_leader == Signal.UP
    assert one_tick.provisional_state == "REVERSAL_PENDING_DOWN"


def test_low_quality_provisional_read_does_not_preserve_a_false_leader():
    filt = RadarLeadershipStabilityFilter()
    for second in range(4):
        result = _step(
            filt, 100.0 + second,
            provisional=Signal.UP, provisional_quality=0.80,
            control=Signal.WAIT, margin=0.0, inputs_ready=False,
        )
    assert result.provisional_leader == Signal.UP

    result = _step(
        filt, 104.0, provisional=Signal.UP, provisional_quality=0.10,
        control=Signal.WAIT, margin=0.0, inputs_ready=False,
    )
    assert result.provisional_leader == Signal.WAIT
    assert result.provisional_state == "WAIT_LOW_QUALITY"
