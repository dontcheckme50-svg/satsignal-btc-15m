"""Contract-scoped hysteresis for the live radar display and control input.

The raw radar is evaluated on the orchestrator's live cycle. This filter produces
stable, explicitly time-confirmed provisional leadership and market control.
It never uses Kalshi odds and fails closed on invalid inputs or long data gaps.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from app.models import Signal


@dataclass(frozen=True)
class RadarStabilitySnapshot:
    provisional_leader: Signal
    provisional_candidate: Signal
    provisional_state: str
    provisional_candidate_seconds: float
    effective_control: Signal
    control_candidate: Signal
    control_state: str
    control_candidate_seconds: float
    control_margin: float


class RadarLeadershipStabilityFilter:
    """Time-based, contract-scoped hysteresis for raw radar observations."""

    SMOOTHING_TAU_SECONDS = 6.0
    PROVISIONAL_ENTRY_CONFIRM_SECONDS = 3.0
    PROVISIONAL_REVERSAL_CONFIRM_SECONDS = 6.0
    PROVISIONAL_NEUTRAL_RELEASE_SECONDS = 2.0
    CONTROL_ENTRY_CONFIRM_SECONDS = 4.0
    CONTROL_REVERSAL_CONFIRM_SECONDS = 6.0
    CONTROL_NEUTRAL_RELEASE_SECONDS = 3.0
    # Normal persisted evaluation gaps are about 7s (p99 about 10s); reset on longer outages.
    RESET_GAP_SECONDS = 12.0

    MIN_PROVISIONAL_QUALITY = 0.35
    MIN_CONTROL_QUALITY = 0.55
    MIN_CONTROL_ENTRY_MARGIN = 18.0
    MIN_CONTROL_REVERSAL_MARGIN = 24.0
    MIN_CONTROL_HOLD_MARGIN = 6.0
    MIN_CONTROL_REVERSAL_QUALITY = 0.60

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._ticker: str | None = None
        self._last_ts: float | None = None
        self._smoothed_margin = 0.0

        self._provisional = Signal.WAIT
        self._provisional_candidate = Signal.WAIT
        self._provisional_candidate_since: float | None = None
        self._provisional_neutral_since: float | None = None

        self._control = Signal.WAIT
        self._control_candidate = Signal.WAIT
        self._control_candidate_since: float | None = None
        self._control_neutral_since: float | None = None

    @staticmethod
    def _signal(value) -> Signal:
        try:
            return Signal(value)
        except (TypeError, ValueError):
            return Signal.WAIT

    @staticmethod
    def _number(value, default: float = 0.0) -> float:
        try:
            result = float(value)
        except (TypeError, ValueError, OverflowError):
            return default
        return result if math.isfinite(result) else default

    @staticmethod
    def _quality(value) -> float:
        return min(1.0, max(0.0, RadarLeadershipStabilityFilter._number(value)))

    @staticmethod
    def _candidate_age(since: float | None, now: float) -> float:
        return round(max(0.0, now - since), 2) if since is not None else 0.0

    def _update_provisional(
        self,
        raw_signal: Signal,
        quality: float,
        base_state: str,
        now: float,
    ) -> tuple[Signal, Signal, str, float]:
        if quality < self.MIN_PROVISIONAL_QUALITY:
            self._provisional = Signal.WAIT
            self._provisional_candidate = Signal.WAIT
            self._provisional_candidate_since = None
            self._provisional_neutral_since = None
            return Signal.WAIT, Signal.WAIT, "WAIT_LOW_QUALITY", 0.0

        if raw_signal in (Signal.UP, Signal.DOWN):
            self._provisional_neutral_since = None
            if raw_signal == self._provisional:
                self._provisional_candidate = Signal.WAIT
                self._provisional_candidate_since = None
                return (
                    self._provisional,
                    Signal.WAIT,
                    f"STABLE_{self._provisional.value}",
                    0.0,
                )

            if raw_signal != self._provisional_candidate:
                self._provisional_candidate = raw_signal
                self._provisional_candidate_since = now
            age = self._candidate_age(self._provisional_candidate_since, now)
            required = (
                self.PROVISIONAL_REVERSAL_CONFIRM_SECONDS
                if self._provisional in (Signal.UP, Signal.DOWN)
                else self.PROVISIONAL_ENTRY_CONFIRM_SECONDS
            )
            if age >= required:
                self._provisional = raw_signal
                self._provisional_candidate = Signal.WAIT
                self._provisional_candidate_since = None
                return self._provisional, Signal.WAIT, f"STABLE_{self._provisional.value}", 0.0

            state = (
                f"REVERSAL_PENDING_{raw_signal.value}"
                if self._provisional in (Signal.UP, Signal.DOWN)
                else f"ENTRY_PENDING_{raw_signal.value}"
            )
            return self._provisional, self._provisional_candidate, state, age

        self._provisional_candidate = Signal.WAIT
        self._provisional_candidate_since = None
        if self._provisional in (Signal.UP, Signal.DOWN):
            if self._provisional_neutral_since is None:
                self._provisional_neutral_since = now
            neutral_age = self._candidate_age(self._provisional_neutral_since, now)
            if neutral_age >= self.PROVISIONAL_NEUTRAL_RELEASE_SECONDS:
                self._provisional = Signal.WAIT
                self._provisional_neutral_since = None
                return Signal.WAIT, Signal.WAIT, "NO_CLEAR_LEADER", 0.0
            return (
                self._provisional,
                Signal.WAIT,
                f"NEUTRAL_HOLD_{self._provisional.value}",
                neutral_age,
            )

        state = "ABSORPTION_WARNING" if base_state == "ABSORPTION_WARNING" else "NO_CLEAR_LEADER"
        return Signal.WAIT, Signal.WAIT, state, 0.0

    def _update_control(
        self,
        *,
        raw_signal: Signal,
        raw_margin: float,
        quality: float,
        inputs_ready: bool,
        absorption_detected: bool,
        reversal_confirmed: bool,
        reversal_direction: Signal,
        now: float,
    ) -> tuple[Signal, Signal, str, float, float]:
        if not inputs_ready or quality < self.MIN_CONTROL_QUALITY:
            self._control = Signal.WAIT
            self._control_candidate = Signal.WAIT
            self._control_candidate_since = None
            self._control_neutral_since = None
            return Signal.WAIT, Signal.WAIT, "WAIT_INPUT_QUALITY", 0.0, 0.0

        if absorption_detected and not reversal_confirmed:
            # An absorption watch is an explicit no-control state. Never let a
            # previously stable side remain actionable through an unresolved
            # absorption event.
            self._control = Signal.WAIT
            self._control_candidate = Signal.WAIT
            self._control_candidate_since = None
            self._control_neutral_since = None
            return Signal.WAIT, Signal.WAIT, "WAIT_ABSORPTION_UNCONFIRMED", 0.0, 0.0

        if reversal_confirmed and reversal_direction in (Signal.UP, Signal.DOWN):
            # The absorption detector already requires a prior trend, an
            # adverse price response, adequate 15s data, and a fresh spot bar.
            # Keep that emergency path immediate, but do not reuse the raw
            # composite margin with the opposite sign for probability scoring.
            self._control = reversal_direction
            self._control_candidate = Signal.WAIT
            self._control_candidate_since = None
            self._control_neutral_since = None
            return (
                self._control,
                Signal.WAIT,
                f"CONFIRMED_REVERSAL_{self._control.value}",
                0.0,
                0.0,
            )

        stable = self._control
        candidate_side = (
            Signal.UP
            if self._smoothed_margin >= self.MIN_CONTROL_ENTRY_MARGIN
            else Signal.DOWN
            if self._smoothed_margin <= -self.MIN_CONTROL_ENTRY_MARGIN
            else Signal.WAIT
        )
        raw_aligned = (
            raw_signal == candidate_side
            and candidate_side in (Signal.UP, Signal.DOWN)
            and (
                (candidate_side == Signal.UP and raw_margin > 0.0)
                or (candidate_side == Signal.DOWN and raw_margin < 0.0)
            )
        )

        if stable == Signal.WAIT:
            if raw_aligned:
                if candidate_side != self._control_candidate:
                    self._control_candidate = candidate_side
                    self._control_candidate_since = now
                age = self._candidate_age(self._control_candidate_since, now)
                if age >= self.CONTROL_ENTRY_CONFIRM_SECONDS:
                    self._control = candidate_side
                    self._control_candidate = Signal.WAIT
                    self._control_candidate_since = None
                    self._control_neutral_since = None
                    stable_margin = (
                        max(0.0, self._smoothed_margin)
                        if self._control == Signal.UP
                        else min(0.0, self._smoothed_margin)
                    )
                    return self._control, Signal.WAIT, f"STABLE_{self._control.value}", 0.0, stable_margin
                return Signal.WAIT, self._control_candidate, f"ENTRY_PENDING_{candidate_side.value}", age, 0.0

            self._control_candidate = Signal.WAIT
            self._control_candidate_since = None
            return Signal.WAIT, Signal.WAIT, "WAIT_MARGIN_OR_CONFLICT", 0.0, 0.0

        stable_sign = 1.0 if stable == Signal.UP else -1.0
        stable_support = stable_sign * self._smoothed_margin

        strong_opposite = (
            raw_signal == (Signal.DOWN if stable == Signal.UP else Signal.UP)
            and stable_sign * self._smoothed_margin <= -self.MIN_CONTROL_REVERSAL_MARGIN
            and abs(raw_margin) >= self.MIN_CONTROL_ENTRY_MARGIN
            and quality >= self.MIN_CONTROL_REVERSAL_QUALITY
            and (
                (raw_signal == Signal.UP and raw_margin > 0.0)
                or (raw_signal == Signal.DOWN and raw_margin < 0.0)
            )
        )
        if strong_opposite:
            opposite = Signal.DOWN if stable == Signal.UP else Signal.UP
            if opposite != self._control_candidate:
                self._control_candidate = opposite
                self._control_candidate_since = now
            age = self._candidate_age(self._control_candidate_since, now)
            if age >= self.CONTROL_REVERSAL_CONFIRM_SECONDS:
                self._control = opposite
                self._control_candidate = Signal.WAIT
                self._control_candidate_since = None
                self._control_neutral_since = None
                stable_margin = (
                    max(0.0, self._smoothed_margin)
                    if self._control == Signal.UP
                    else min(0.0, self._smoothed_margin)
                )
                return self._control, Signal.WAIT, f"STABLE_{self._control.value}", 0.0, stable_margin
            # Hold the prior stable label during a strong reversal candidate,
            # but withhold the old directional probability adjustment.
            return stable, opposite, f"REVERSAL_PENDING_{opposite.value}", age, 0.0

        self._control_candidate = Signal.WAIT
        self._control_candidate_since = None
        if stable_support >= self.MIN_CONTROL_HOLD_MARGIN:
            self._control_neutral_since = None
            stable_margin = (
                max(0.0, self._smoothed_margin)
                if stable == Signal.UP
                else min(0.0, self._smoothed_margin)
            )
            state = f"STABLE_{stable.value}"
            if raw_signal != stable:
                state = f"HOLDING_{stable.value}_THROUGH_NOISE"
            return stable, Signal.WAIT, state, 0.0, stable_margin

        if self._control_neutral_since is None:
            self._control_neutral_since = now
        neutral_age = self._candidate_age(self._control_neutral_since, now)
        if neutral_age >= self.CONTROL_NEUTRAL_RELEASE_SECONDS:
            self._control = Signal.WAIT
            self._control_neutral_since = None
            return Signal.WAIT, Signal.WAIT, "WAIT_NEUTRAL_RELEASED", 0.0, 0.0

        return stable, Signal.WAIT, f"NEUTRAL_HOLD_{stable.value}", neutral_age, max(
            0.0, self._smoothed_margin
        ) if stable == Signal.UP else min(0.0, self._smoothed_margin)

    def update(
        self,
        *,
        contract_ticker: str,
        now: float,
        raw_provisional_signal: Signal,
        provisional_quality: float,
        provisional_context_state: str,
        raw_effective_control: Signal,
        raw_control_margin: float,
        evidence_quality: float,
        inputs_ready: bool,
        absorption_detected: bool,
        reversal_confirmed: bool,
        reversal_direction: Signal,
    ) -> RadarStabilitySnapshot:
        now = float(now)
        if not math.isfinite(now):
            raise ValueError("now must be finite")
        margin = self._number(raw_control_margin)
        quality = self._quality(evidence_quality)
        provisional_quality = self._quality(provisional_quality)

        reset_state = (
            self._ticker != contract_ticker
            or self._last_ts is None
            or now < self._last_ts
            or now - self._last_ts > self.RESET_GAP_SECONDS
        )
        if reset_state:
            self.reset()
            self._ticker = contract_ticker
            self._last_ts = now
            self._smoothed_margin = margin
        else:
            dt = max(0.0, now - self._last_ts)
            alpha = 1.0 - math.exp(-dt / self.SMOOTHING_TAU_SECONDS)
            self._smoothed_margin += alpha * (margin - self._smoothed_margin)
            self._last_ts = now

        provisional, provisional_candidate, provisional_state, provisional_age = (
            self._update_provisional(
                self._signal(raw_provisional_signal),
                provisional_quality,
                provisional_context_state,
                now,
            )
        )
        control, control_candidate, control_state, control_age, stable_margin = (
            self._update_control(
                raw_signal=self._signal(raw_effective_control),
                raw_margin=margin,
                quality=quality,
                inputs_ready=bool(inputs_ready),
                absorption_detected=bool(absorption_detected),
                reversal_confirmed=bool(reversal_confirmed),
                reversal_direction=self._signal(reversal_direction),
                now=now,
            )
        )

        return RadarStabilitySnapshot(
            provisional_leader=provisional,
            provisional_candidate=provisional_candidate,
            provisional_state=provisional_state,
            provisional_candidate_seconds=provisional_age,
            effective_control=control,
            control_candidate=control_candidate,
            control_state=control_state,
            control_candidate_seconds=control_age,
            control_margin=round(stable_margin, 1),
        )
