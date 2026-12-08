"""Track whether the first qualified early direction remains supported to settlement.

This is a research monitor only: it never rewrites the original early signal,
changes trade actionability, or represents its score as a calibrated probability.
"""
from dataclasses import dataclass
import math
from typing import Optional

from app.models import Signal


@dataclass(frozen=True)
class EarlyDirectionPersistenceSnapshot:
    contract_ticker: str
    original_signal: Signal
    status: str
    persistence_score: Optional[float]
    evidence_coverage: float
    observations: int
    seconds_since_first_signal: float
    opposing_seconds: float
    seconds_remaining: float
    rationale: str


class EarlyDirectionPersistenceMonitor:
    """Contract-scoped, quality-weighted evidence monitor for an early signal."""

    MIN_COVERAGE = 0.45
    HOLD_THRESHOLD = 0.60
    WEAK_THRESHOLD = 0.35
    REVERSAL_CONFIRM_SECONDS = 15.0
    RESET_GAP_SECONDS = 30.0
    # Historical verified-settlement holdout supports treating |z| < 0.5
    # as neutral for this research-only persistence monitor.
    BRTI_MIN_ABS_Z_SCORE = 0.5

    def __init__(self, *, brti_min_abs_z_score: Optional[float] = BRTI_MIN_ABS_Z_SCORE) -> None:
        if brti_min_abs_z_score is None:
            self._brti_min_abs_z_score = None
        else:
            threshold = float(brti_min_abs_z_score)
            if not math.isfinite(threshold) or threshold < 0:
                raise ValueError("brti_min_abs_z_score must be finite and non-negative")
            self._brti_min_abs_z_score = threshold
        self.reset()

    def reset(self) -> None:
        self._ticker = None
        self._original = Signal.WAIT
        self._first_signal_at = None
        self._last_observation_at = None
        self._opposing_since = None
        self._observations = 0

    @staticmethod
    def _finite_number(value) -> Optional[float]:
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return number if math.isfinite(number) else None

    @classmethod
    def _quality(cls, value) -> float:
        number = cls._finite_number(value)
        return min(1.0, max(0.0, number)) if number is not None else 0.0

    @staticmethod
    def _vote(signal, original: Signal) -> float:
        try:
            signal = Signal(signal)
        except (TypeError, ValueError):
            return 0.0
        if signal == original:
            return 1.0
        if signal in (Signal.UP, Signal.DOWN):
            return -1.0
        return 0.0

    def update(
        self,
        *,
        contract_ticker: str,
        now: float,
        seconds_remaining: float,
        early_signal: Signal,
        early_active: bool = False,
        early_confidence: float = 0.0,
        brti_price: Optional[float],
        brti_z_score: Optional[float] = None,
        strike_price: float,
        brti_fresh: bool,
        structure,
        leadership,
        absorption,
        feed_degraded: bool = False,
    ) -> EarlyDirectionPersistenceSnapshot:
        now = float(now)
        if not math.isfinite(now):
            raise ValueError("now must be finite")
        remaining = float(seconds_remaining)
        if not math.isfinite(remaining):
            raise ValueError("seconds_remaining must be finite")
        remaining = max(0.0, remaining)
        if contract_ticker != self._ticker:
            self.reset()
            self._ticker = contract_ticker
        elif self._last_observation_at is not None and now < self._last_observation_at:
            raise ValueError("now must not move backwards within a contract")
        elif (
            self._last_observation_at is not None
            and now - self._last_observation_at > self.RESET_GAP_SECONDS
        ):
            # A long observation gap invalidates opposing-evidence continuity,
            # but must never erase the first qualified direction for this contract.
            self._opposing_since = None
            self._last_observation_at = now

        try:
            confidence = float(early_confidence)
        except (TypeError, ValueError, OverflowError):
            confidence = 0.0
        early_is_qualified = (
            bool(early_active) and math.isfinite(confidence) and confidence >= 55.0
            and early_signal in (Signal.UP, Signal.DOWN)
        )
        if self._original == Signal.WAIT and early_is_qualified:
            self._original = Signal(early_signal)
            self._first_signal_at = now

        self._last_observation_at = max(
            now, self._last_observation_at if self._last_observation_at is not None else now
        )
        if self._original == Signal.WAIT:
            return EarlyDirectionPersistenceSnapshot(
                contract_ticker, Signal.WAIT, "WAIT", None, 0.0, 0, 0.0, 0.0,
                remaining, "Waiting for the first qualified early UP/DOWN direction.",
            )

        self._observations += 1
        weighted_votes = []
        total_weight = 0.0

        # Official CF BRTI is the only price reference used for strike-side support.
        # A near-strike reading is neutral unless volatility/time-normalized
        # distance reaches the historically validated research threshold.
        try:
            if self._brti_min_abs_z_score is None:
                # Legacy baseline reproduces the pre-neutral-zone BRTI vote.
                brti_distance_qualified = True
            else:
                z_score = float(brti_z_score)
                brti_distance_qualified = (
                    math.isfinite(z_score)
                    and abs(z_score) >= self._brti_min_abs_z_score
                )
        except (TypeError, ValueError, OverflowError):
            brti_distance_qualified = False
        brti_value = self._finite_number(brti_price)
        strike_value = self._finite_number(strike_price)
        if (
            brti_distance_qualified
            and brti_fresh and brti_value is not None
            and strike_value is not None and strike_value > 0
            and not math.isclose(brti_value, strike_value, rel_tol=0.0, abs_tol=1e-9)
        ):
            side = Signal.UP if brti_value > strike_value else Signal.DOWN
            weighted_votes.append((self._vote(side, self._original), 0.30))
            total_weight += 0.30

        if structure is not None and getattr(structure, "status", None) == "READY":
            q = self._quality(getattr(structure, "quality", 0.0))
            if q >= 0.55:
                weighted_votes.append((self._vote(getattr(structure, "signal", Signal.WAIT), self._original), 0.25 * q))
                total_weight += 0.25 * q

        if leadership is not None and getattr(leadership, "status", None) == "READY":
            q = self._quality(getattr(leadership, "evidence_quality", 0.0))
            if q >= 0.55:
                weighted_votes.append((self._vote(getattr(leadership, "effective_control", Signal.WAIT), self._original), 0.25 * q))
                total_weight += 0.25 * q

        confirmed_absorption_reversal = False
        if absorption is not None and getattr(absorption, "status", None) == "READY":
            confidence_pct = self._finite_number(getattr(absorption, "confidence", 0.0))
            confidence_quality = (
                self._quality(confidence_pct / 100.0)
                if confidence_pct is not None else 0.0
            )
            q = min(
                self._quality(getattr(absorption, "trade_sample_quality", 0.0)),
                confidence_quality,
            )
            if q >= 0.50:
                reversal = bool(getattr(absorption, "reversal_confirmed", False))
                side = getattr(absorption, "reversal_signal", Signal.WAIT) if reversal else getattr(absorption, "directional_bias", Signal.WAIT)
                vote = self._vote(side, self._original)
                weighted_votes.append((vote, 0.20 * q))
                total_weight += 0.20 * q
                confirmed_absorption_reversal = reversal and vote < 0 and not feed_degraded

        coverage = min(1.0, total_weight)
        if feed_degraded:
            coverage *= 0.5
        score = None
        if total_weight > 0 and coverage >= self.MIN_COVERAGE and not feed_degraded:
            signed = sum(vote * weight for vote, weight in weighted_votes) / total_weight
            score = round(min(100.0, max(0.0, (signed + 1.0) * 50.0)), 1)

        opposing = score is not None and score < (self.WEAK_THRESHOLD * 100.0)
        if opposing:
            if self._opposing_since is None:
                self._opposing_since = now
        else:
            self._opposing_since = None
        opposing_seconds = (
            max(0.0, now - self._opposing_since)
            if self._opposing_since is not None else 0.0
        )

        if score is None:
            status = "WAIT"
            rationale = "Insufficient fresh, qualified evidence to judge whether the original direction is holding."
        elif (
            confirmed_absorption_reversal
            or (opposing_seconds >= self.REVERSAL_CONFIRM_SECONDS)
        ):
            status = "REVERSAL_RISK"
            rationale = "Fresh evidence persistently opposes the immutable early direction; this is a warning, not a replacement prediction."
        elif score >= self.HOLD_THRESHOLD * 100.0:
            status = "HOLDING"
            rationale = "Qualified evidence currently supports the original early direction."
        elif score >= self.WEAK_THRESHOLD * 100.0:
            status = "WEAKENING"
            rationale = "Support for the original early direction has weakened; continued confirmation is required."
        else:
            status = "WEAKENING"
            rationale = "Evidence currently leans against the original early direction, but reversal confirmation is not complete."

        elapsed = max(0.0, now - self._first_signal_at) if self._first_signal_at is not None else 0.0
        return EarlyDirectionPersistenceSnapshot(
            contract_ticker=contract_ticker,
            original_signal=self._original,
            status=status,
            persistence_score=score,
            evidence_coverage=round(coverage, 3),
            observations=self._observations,
            seconds_since_first_signal=round(elapsed, 1),
            opposing_seconds=round(opposing_seconds, 1),
            seconds_remaining=round(remaining, 1),
            rationale=rationale,
        )
