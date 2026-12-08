from types import SimpleNamespace

from app.early_direction_persistence import EarlyDirectionPersistenceMonitor
from app.models import Signal


def _structure(signal=Signal.UP, quality=0.9):
    return SimpleNamespace(status="READY", signal=signal, quality=quality)


def _leadership(signal=Signal.UP, quality=0.9):
    return SimpleNamespace(status="READY", effective_control=signal, evidence_quality=quality)


def _absorption(signal=Signal.UP, quality=0.9, reversal=False, reversal_signal=Signal.WAIT):
    return SimpleNamespace(
        status="READY",
        directional_bias=signal,
        trade_sample_quality=quality,
        confidence=quality * 100.0,
        reversal_confirmed=reversal,
        reversal_signal=reversal_signal,
    )


def _update(monitor, *, now, early=Signal.UP, brti=100100.0, brti_z=1.0,
            structure=None, leadership=None, absorption=None,
            fresh=True, degraded=False, ticker="KXBTC15M-PERSIST"):
    return monitor.update(
        contract_ticker=ticker,
        now=now,
        seconds_remaining=900.0 - (now - 1000.0),
        early_signal=early,
        early_active=True,
        early_confidence=70.0,
        brti_price=brti,
        brti_z_score=brti_z,
        strike_price=100000.0,
        brti_fresh=fresh,
        structure=structure,
        leadership=leadership,
        absorption=absorption,
        feed_degraded=degraded,
    )


def test_first_qualified_early_direction_is_immutable_for_contract():
    monitor = EarlyDirectionPersistenceMonitor()
    first = _update(monitor, now=1000.0, early=Signal.UP,
                    structure=_structure(), leadership=_leadership())
    later = _update(monitor, now=1001.0, early=Signal.DOWN, brti=99900.0,
                    structure=_structure(Signal.DOWN), leadership=_leadership(Signal.DOWN))

    assert first.original_signal == Signal.UP
    assert later.original_signal == Signal.UP
    assert later.status == "REVERSAL_RISK" or later.status == "WEAKENING"


def test_aligned_official_brti_and_structure_report_holding():
    monitor = EarlyDirectionPersistenceMonitor()
    result = _update(
        monitor, now=1000.0, structure=_structure(), leadership=_leadership()
    )
    assert result.original_signal == Signal.UP
    assert result.status == "HOLDING"
    assert result.persistence_score is not None
    assert result.evidence_coverage >= 0.45


def test_opposing_evidence_must_persist_before_reversal_warning():
    monitor = EarlyDirectionPersistenceMonitor()
    _update(monitor, now=1000.0, structure=_structure(), leadership=_leadership())
    first = _update(
        monitor, now=1001.0, brti=99900.0,
        structure=_structure(Signal.DOWN), leadership=_leadership(Signal.DOWN),
    )
    confirmed = _update(
        monitor, now=1016.0, brti=99900.0,
        structure=_structure(Signal.DOWN), leadership=_leadership(Signal.DOWN),
    )
    assert first.status == "WEAKENING"
    assert confirmed.status == "REVERSAL_RISK"
    assert confirmed.original_signal == Signal.UP
    assert confirmed.opposing_seconds >= 15.0


def test_stale_or_degraded_inputs_never_claim_holding():
    monitor = EarlyDirectionPersistenceMonitor()
    result = _update(
        monitor, now=1000.0, structure=_structure(), leadership=_leadership(),
        fresh=False, degraded=True,
    )
    assert result.status == "WAIT"
    assert result.persistence_score is None


def test_unqualified_absorption_reversal_flag_cannot_bypass_quality_gate():
    monitor = EarlyDirectionPersistenceMonitor()
    unqualified_absorption = SimpleNamespace(
        status="INSUFFICIENT_HISTORY",
        directional_bias=Signal.DOWN,
        reversal_confirmed=True,
        reversal_signal=Signal.DOWN,
        trade_sample_quality=0.95,
        confidence=95.0,
    )
    result = _update(
        monitor,
        now=1000.0,
        structure=_structure(),
        leadership=_leadership(),
        absorption=unqualified_absorption,
    )
    assert result.status == "HOLDING"
    assert result.original_signal == Signal.UP


def test_new_contract_resets_original_early_direction():
    monitor = EarlyDirectionPersistenceMonitor()
    _update(monitor, now=1000.0, early=Signal.UP,
            structure=_structure(), leadership=_leadership())
    result = _update(
        monitor, now=1001.0, early=Signal.DOWN, brti=99900.0,
        structure=_structure(Signal.DOWN), leadership=_leadership(Signal.DOWN),
        ticker="KXBTC15M-NEXT",
    )
    assert result.contract_ticker == "KXBTC15M-NEXT"
    assert result.original_signal == Signal.DOWN
    assert result.status == "HOLDING"


def test_brti_exactly_at_strike_is_neutral_not_down():
    monitor = EarlyDirectionPersistenceMonitor()
    result = _update(
        monitor, now=1000.0, brti=100000.0,
        structure=None, leadership=None, absorption=None,
    )
    assert result.status == "WAIT"
    assert result.persistence_score is None
    assert result.evidence_coverage == 0.0


def test_observation_gap_resets_opposing_continuity_without_erasing_original_signal():
    monitor = EarlyDirectionPersistenceMonitor()
    _update(monitor, now=1000.0, structure=_structure(), leadership=_leadership())
    _update(monitor, now=1001.0, brti=99900.0,
            structure=_structure(Signal.DOWN), leadership=_leadership(Signal.DOWN))
    after_gap = _update(monitor, now=1040.0, structure=_structure(), leadership=_leadership())
    assert after_gap.original_signal == Signal.UP
    assert after_gap.seconds_since_first_signal == 40.0
    assert after_gap.opposing_seconds == 0.0
    assert after_gap.observations == 3


def test_clock_cannot_move_backwards_within_contract():
    monitor = EarlyDirectionPersistenceMonitor()
    _update(monitor, now=1000.0, structure=_structure(), leadership=_leadership())
    import pytest
    with pytest.raises(ValueError, match="move backwards"):
        _update(monitor, now=999.0, structure=_structure(), leadership=_leadership())


def test_direction_outside_early_window_is_not_captured():
    monitor = EarlyDirectionPersistenceMonitor()
    result = monitor.update(
        contract_ticker="KXBTC15M-PERSIST", now=1000.0,
        seconds_remaining=800.0, early_signal=Signal.UP,
        early_active=False, early_confidence=90.0,
        brti_price=100100.0, strike_price=100000.0, brti_fresh=True,
        structure=_structure(), leadership=_leadership(), absorption=None,
    )
    assert result.original_signal == Signal.WAIT
    assert result.status == "WAIT"


def test_low_confidence_early_direction_is_not_captured():
    monitor = EarlyDirectionPersistenceMonitor()
    result = monitor.update(
        contract_ticker="KXBTC15M-PERSIST", now=1000.0,
        seconds_remaining=800.0, early_signal=Signal.UP,
        early_active=True, early_confidence=54.9,
        brti_price=100100.0, strike_price=100000.0, brti_fresh=True,
        structure=_structure(), leadership=_leadership(), absorption=None,
    )
    assert result.original_signal == Signal.WAIT
    assert result.status == "WAIT"


def test_degraded_inputs_block_immediate_absorption_reversal_override():
    monitor = EarlyDirectionPersistenceMonitor()
    result = _update(
        monitor,
        now=1000.0,
        structure=None,
        leadership=None,
        absorption=_absorption(
            signal=Signal.DOWN, quality=0.95,
            reversal=True, reversal_signal=Signal.DOWN,
        ),
        fresh=False,
        degraded=True,
    )
    assert result.original_signal == Signal.UP
    assert result.status == "WAIT"
    assert result.persistence_score is None


def test_brti_inside_volatility_adjusted_neutral_zone_does_not_vote():
    monitor = EarlyDirectionPersistenceMonitor()
    result = _update(
        monitor, now=1000.0, brti=99900.0, brti_z=-0.49,
        structure=_structure(Signal.UP), leadership=_leadership(Signal.UP),
        absorption=None,
    )
    # With BRTI neutral, only the two independent structure/leadership
    # sources contribute; the nearby below-strike print cannot weaken UP.
    assert result.original_signal == Signal.UP
    assert result.persistence_score == 100.0
    assert result.evidence_coverage == 0.45


def test_brti_at_volatility_adjusted_threshold_is_eligible_to_vote():
    monitor = EarlyDirectionPersistenceMonitor()
    result = _update(
        monitor, now=1000.0, brti=99900.0, brti_z=-0.5,
        structure=_structure(Signal.UP), leadership=_leadership(Signal.UP),
        absorption=None,
    )
    # At the boundary, official BRTI contributes its 0.30 weight.
    assert result.original_signal == Signal.UP
    assert result.evidence_coverage == 0.75
    assert result.persistence_score == 60.0



def test_primary_and_legacy_shadow_are_compared_on_identical_near_strike_inputs():
    primary = EarlyDirectionPersistenceMonitor()
    legacy = EarlyDirectionPersistenceMonitor(brti_min_abs_z_score=None)
    shared_inputs = dict(
        now=1000.0, brti=99900.0, brti_z=-0.01,
        structure=_structure(Signal.UP), leadership=_leadership(Signal.UP),
        absorption=None,
    )

    primary_result = _update(primary, **shared_inputs)
    legacy_result = _update(legacy, **shared_inputs)

    assert primary_result.original_signal == legacy_result.original_signal == Signal.UP
    assert primary_result.persistence_score == 100.0
    assert legacy_result.persistence_score == 60.0
    assert primary_result.evidence_coverage == 0.45
    assert legacy_result.evidence_coverage == 0.75


def test_legacy_shadow_monitor_votes_when_z_score_is_missing():
    monitor = EarlyDirectionPersistenceMonitor(brti_min_abs_z_score=None)
    result = monitor.update(
        contract_ticker="KXBTC15M-PERSIST", now=1000.0,
        seconds_remaining=800.0, early_signal=Signal.UP,
        early_active=True, early_confidence=70.0,
        brti_price=100100.0, brti_z_score=None, strike_price=100000.0,
        brti_fresh=True, structure=None, leadership=None, absorption=None,
    )
    assert result.original_signal == Signal.UP
    assert result.status == "WAIT"
    assert result.persistence_score is None



def test_malformed_brti_price_and_strike_are_treated_as_unavailable():
    monitor = EarlyDirectionPersistenceMonitor()
    result = _update(
        monitor,
        now=1000.0,
        brti="not-a-price",
        structure=_structure(),
        leadership=_leadership(),
        absorption=None,
    )
    assert result.status == "HOLDING"
    assert result.persistence_score == 100.0
    assert result.evidence_coverage == 0.45

    next_result = monitor.update(
        contract_ticker="KXBTC15M-NEXT",
        now=1001.0,
        seconds_remaining=800.0,
        early_signal=Signal.UP,
        early_active=True,
        early_confidence=70.0,
        brti_price=100100.0,
        brti_z_score=1.0,
        strike_price="invalid-strike",
        brti_fresh=True,
        structure=_structure(),
        leadership=_leadership(),
        absorption=None,
    )
    assert next_result.status == "HOLDING"
    assert next_result.evidence_coverage == 0.45


def test_malformed_absorption_confidence_is_treated_as_unqualified():
    monitor = EarlyDirectionPersistenceMonitor()
    malformed_absorption = SimpleNamespace(
        status="READY",
        directional_bias=Signal.DOWN,
        trade_sample_quality=0.95,
        confidence="not-a-number",
        reversal_confirmed=True,
        reversal_signal=Signal.DOWN,
    )
    result = _update(
        monitor,
        now=1000.0,
        structure=_structure(),
        leadership=_leadership(),
        absorption=malformed_absorption,
    )
    assert result.status == "HOLDING"
    assert result.persistence_score == 100.0
    # Malformed absorption is ignored; official BRTI, structure, and
    # leadership remain three qualified evidence sources (0.30 + 0.25 + 0.25).
    assert result.evidence_coverage == 0.75


def test_non_finite_brti_values_are_treated_as_unavailable():
    monitor = EarlyDirectionPersistenceMonitor()
    result = _update(
        monitor,
        now=1000.0,
        brti=float("nan"),
        structure=_structure(),
        leadership=_leadership(),
        absorption=None,
    )
    assert result.status == "HOLDING"
    assert result.evidence_coverage == 0.45
