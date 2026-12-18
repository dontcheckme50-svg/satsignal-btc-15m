"""Time-based forecast smoothing and hysteresis for noisy short-horizon signals.

This stabilizes the direction display/action gate without modifying the raw
model calculation. It is contract-scoped and resets on a new contract or a
long observation gap.
"""
from dataclasses import dataclass
import math

from app.models import Signal


@dataclass(frozen=True)
class StabilitySnapshot:
    signal: Signal
    smoothed_up_probability: float
    candidate_signal: Signal
    candidate_seconds: float
    status: str


class ForecastStabilityFilter:
    """EWMA + directional hysteresis; time-based, not tick-count-based."""

    SMOOTHING_TAU_SECONDS = 6.0
    INITIAL_CONFIRM_SECONDS = 5.0
    REVERSAL_CONFIRM_SECONDS = 6.0
    NEUTRAL_RELEASE_SECONDS = 20.0
    RESET_GAP_SECONDS = 30.0
    INITIAL_ENTRY_UP = 0.58
    INITIAL_ENTRY_DOWN = 0.42
    REVERSAL_UP = 0.62
    REVERSAL_DOWN = 0.38
    NEUTRAL_UP = 0.53
    NEUTRAL_DOWN = 0.47

    def __init__(self) -> None:
        self._ticker = None
        self._last_ts = None
        self._smoothed_up = 0.5
        self._stable = Signal.WAIT
        self._candidate = Signal.WAIT
        self._candidate_since = None
        self._neutral_since = None

    def reset(self) -> None:
        self._ticker = None
        self._last_ts = None
        self._smoothed_up = 0.5
        self._stable = Signal.WAIT
        self._candidate = Signal.WAIT
        self._candidate_since = None
        self._neutral_since = None

    def update(
        self,
        contract_ticker: str,
        raw_signal: Signal,
        raw_up_probability: float,
        now: float,
    ) -> StabilitySnapshot:
        probability = float(raw_up_probability)
        if not math.isfinite(probability):
            probability = 0.5
        probability = min(0.98, max(0.02, probability))
        now = float(now)

        new_contract = contract_ticker != self._ticker
        gap_reset = (
            self._last_ts is not None
            and (now - self._last_ts) > self.RESET_GAP_SECONDS
        )
        if new_contract or self._last_ts is None or gap_reset:
            self._ticker = contract_ticker
            self._last_ts = now
            self._smoothed_up = probability
            self._stable = Signal.WAIT
            self._candidate = Signal.WAIT
            self._candidate_since = None
            self._neutral_since = None
        else:
            dt = max(0.0, now - self._last_ts)
            alpha = 1.0 - math.exp(-dt / self.SMOOTHING_TAU_SECONDS)
            self._smoothed_up += alpha * (probability - self._smoothed_up)
            self._last_ts = max(self._last_ts, now)

        # A raw direction is eligible only when the model itself qualified it.
        # Probability thresholds add a deadband to prevent near-coin-flip churn.
        raw_signal = Signal(raw_signal)
        candidate = Signal.WAIT
        if self._stable == Signal.WAIT:
            if raw_signal == Signal.UP and self._smoothed_up >= self.INITIAL_ENTRY_UP:
                candidate = Signal.UP
            elif raw_signal == Signal.DOWN and self._smoothed_up <= self.INITIAL_ENTRY_DOWN:
                candidate = Signal.DOWN
        elif raw_signal == self._stable:
            if (
                (self._stable == Signal.UP and self._smoothed_up >= self.NEUTRAL_UP)
                or (self._stable == Signal.DOWN and self._smoothed_up <= self.NEUTRAL_DOWN)
            ):
                self._neutral_since = None
            else:
                if self._neutral_since is None:
                    self._neutral_since = now
        elif raw_signal in (Signal.UP, Signal.DOWN):
            strong_reversal = (
                raw_signal == Signal.UP and self._smoothed_up >= self.REVERSAL_UP
            ) or (
                raw_signal == Signal.DOWN and self._smoothed_up <= self.REVERSAL_DOWN
            )
            if strong_reversal:
                candidate = raw_signal
                if self._neutral_since is None:
                    self._neutral_since = now
            else:
                if self._neutral_since is None:
                    self._neutral_since = now
        else:
            if self._neutral_since is None:
                self._neutral_since = now

        if candidate == Signal.WAIT:
            self._candidate = Signal.WAIT
            self._candidate_since = None
        elif candidate != self._candidate:
            self._candidate = candidate
            self._candidate_since = now

        if self._candidate in (Signal.UP, Signal.DOWN) and self._candidate_since is not None:
            elapsed = max(0.0, now - self._candidate_since)
            required = (
                self.REVERSAL_CONFIRM_SECONDS
                if self._stable in (Signal.UP, Signal.DOWN)
                else self.INITIAL_CONFIRM_SECONDS
            )
            if elapsed >= required:
                self._stable = self._candidate
                self._candidate = Signal.WAIT
                self._candidate_since = None
                self._neutral_since = None

        if (
            self._stable in (Signal.UP, Signal.DOWN)
            and self._neutral_since is not None
            and now - self._neutral_since >= self.NEUTRAL_RELEASE_SECONDS
            and self._candidate == Signal.WAIT
        ):
            self._stable = Signal.WAIT
            self._neutral_since = None

        candidate_seconds = (
            max(0.0, now - self._candidate_since)
            if self._candidate_since is not None else 0.0
        )
        if self._candidate in (Signal.UP, Signal.DOWN):
            status = f"REVERSAL_PENDING_{self._candidate.value}" if self._stable in (Signal.UP, Signal.DOWN) else f"ENTRY_PENDING_{self._candidate.value}"
        elif self._stable in (Signal.UP, Signal.DOWN):
            status = f"STABLE_{self._stable.value}"
        else:
            status = "WAIT_DEADBAND"

        return StabilitySnapshot(
            signal=self._stable,
            smoothed_up_probability=round(self._smoothed_up, 4),
            candidate_signal=self._candidate,
            candidate_seconds=round(candidate_seconds, 2),
            status=status,
        )


def gate_actionable_signal(raw_action_signal: Signal, stable_signal: Signal) -> Signal:
    """Block a reversal until hysteresis confirms it; preserve initial two-vote lock.

    Initial direction is still protected by the official two-consecutive-
    evaluation lock. The time-based filter adds a separate, stronger safeguard
    against flipping an already established direction on a brief counter-move.
    """
    raw_signal = Signal(raw_action_signal)
    confirmed_signal = Signal(stable_signal)
    if (
        raw_signal in (Signal.UP, Signal.DOWN)
        and confirmed_signal in (Signal.UP, Signal.DOWN)
        and confirmed_signal != raw_signal
    ):
        return Signal.WAIT
    return raw_signal
