"""Early structure hold/failure intelligence from the official active-contract BRTI path.

This is a bounded evidence feature, not a promise that a level will hold. It
requires enough fresh contract-specific observations and labels uncertainty.
"""
from __future__ import annotations

import math
from typing import Iterable, Optional, Tuple

from app.models import (
    AbsorptionReversalReport,
    ContractInfo,
    RadarLeadershipReport,
    Signal,
    StructureHoldReport,
)


class StructureHoldEngine:
    """Detect whether the current strike-side structure is strengthening or failing."""

    MIN_OBSERVATIONS = 45
    MIN_SPAN_SECONDS = 45.0
    MAX_AGE_SECONDS = 5.0
    BREAK_TOLERANCE_BPS = 1.5

    @staticmethod
    def _return_bps(first: float, last: float) -> float:
        return ((last - first) / first) * 10000.0 if first > 0 else 0.0

    @staticmethod
    def _clip(value: float, low: float = -1.0, high: float = 1.0) -> float:
        return max(low, min(high, value))

    def analyze(
        self,
        now: float,
        contract: ContractInfo,
        brti_observations: Iterable[Tuple[float, float]],
        official_brti_price: Optional[float],
        official_brti_age_sec: Optional[float],
        radar_leadership: Optional[RadarLeadershipReport] = None,
        absorption: Optional[AbsorptionReversalReport] = None,
    ) -> StructureHoldReport:
        if not contract.is_official_kalshi or contract.strike_source != "KALSHI_OFFICIAL":
            return StructureHoldReport(status="BLOCKED_NON_OFFICIAL_CONTRACT")
        if not all(math.isfinite(float(x)) for x in (
            now, contract.open_timestamp, contract.close_timestamp, contract.strike_price
        )) or contract.strike_price <= 0:
            return StructureHoldReport(status="INVALID_CONTRACT")
        if (
            contract.open_timestamp <= 0
            or contract.close_timestamp <= contract.open_timestamp
            or now < contract.open_timestamp
            or now >= contract.close_timestamp
        ):
            return StructureHoldReport(status="CONTRACT_NOT_ACTIVE")
        if (
            official_brti_price is None or official_brti_age_sec is None
            or not math.isfinite(float(official_brti_price))
            or not math.isfinite(float(official_brti_age_sec))
            or float(official_brti_price) <= 0
            or not 0 <= float(official_brti_age_sec) <= self.MAX_AGE_SECONDS
        ):
            return StructureHoldReport(status="WAITING_FOR_OFFICIAL_BRTI")

        rows = []
        for item in brti_observations:
            try:
                ts, price = float(item[0]), float(item[1])
            except (TypeError, ValueError, IndexError, KeyError, OverflowError):
                continue
            if (
                math.isfinite(ts) and math.isfinite(price) and price > 0
                and contract.open_timestamp <= ts <= now
                and ts >= now - 180.0
            ):
                rows.append((ts, price))
        rows.sort(key=lambda x: x[0])
        deduped = {ts: price for ts, price in rows}
        rows = list(deduped.items())
        if (
            len(rows) < self.MIN_OBSERVATIONS
            or rows[-1][0] < now - self.MAX_AGE_SECONDS
            or rows[-1][0] - rows[0][0] < self.MIN_SPAN_SECONDS
        ):
            return StructureHoldReport(
                status="BUILDING_HISTORY",
                observation_count=len(rows),
                observation_span_seconds=round(rows[-1][0] - rows[0][0], 2) if rows else 0.0,
            )

        current = float(official_brti_price)
        strike = float(contract.strike_price)
        # Require the path's last tick to agree with the official current tick.
        if abs(rows[-1][1] - current) / current * 10000.0 > 0.10:
            return StructureHoldReport(
                status="BRTI_HISTORY_MISMATCH",
                observation_count=len(rows),
                observation_span_seconds=round(rows[-1][0] - rows[0][0], 2),
            )

        all15 = [price for ts, price in rows if ts >= now - 15.0]
        all60 = [price for ts, price in rows if ts >= now - 60.0]
        if len(all15) < 2 or len(all60) < 6:
            return StructureHoldReport(status="BUILDING_HISTORY", observation_count=len(rows))

        ret15 = self._return_bps(all15[0], all15[-1])
        ret60 = self._return_bps(all60[0], all60[-1])
        prior60 = [price for ts, price in rows if now - 120.0 <= ts < now - 60.0]
        recent60 = all60
        if len(prior60) < 6:
            structure = 0.0
            structural_quality = 0.0
            hh = hl = lh = ll = False
        else:
            prior_high, prior_low = max(prior60), min(prior60)
            recent_high, recent_low = max(recent60), min(recent60)
            tolerance = strike * self.BREAK_TOLERANCE_BPS / 10000.0
            hh = recent_high > prior_high + tolerance
            hl = recent_low > prior_low + tolerance
            lh = recent_high < prior_high - tolerance
            ll = recent_low < prior_low - tolerance
            if hh and hl:
                structure = 1.0
            elif lh and ll:
                structure = -1.0
            elif hh or hl:
                structure = 0.45
            elif lh or ll:
                structure = -0.45
            else:
                structure = 0.0
            structural_quality = 1.0 if (hh and hl) or (lh and ll) else 0.55

        # Trend contributes, but is capped so a single short burst cannot
        # override the two-window structure or a validated absorption reading.
        trend = self._clip(ret15 / 8.0) * 0.20 + self._clip(ret60 / 18.0) * 0.30
        score = 0.50 * structure + trend
        # A fresh break of the prior 27-second range is explicit evidence that
        # the nearby high/low is failing. Exclude the last 3 seconds from the
        # reference range so the current break cannot define its own boundary.
        prior30 = [price for ts, price in rows if now - 30.0 <= ts <= now - 3.0]
        tolerance = strike * self.BREAK_TOLERANCE_BPS / 10000.0
        break_down = bool(prior30 and current < min(prior30) - tolerance)
        break_up = bool(prior30 and current > max(prior30) + tolerance)
        if break_down:
            score = -1.0
        elif break_up:
            score = 1.0

        # Confirmed flow leadership and absorption are contextual confirmations.
        # They are bounded, quality-gated, and never used to replace official BRTI.
        if (
            radar_leadership is not None
            and radar_leadership.status == "READY"
            and radar_leadership.effective_control in (Signal.UP, Signal.DOWN)
            and radar_leadership.evidence_quality >= 0.60
            and radar_leadership.reversal_confirmed
        ):
            flow_sign = 1.0 if radar_leadership.effective_control == Signal.UP else -1.0
            score += 0.20 * flow_sign * self._clip(radar_leadership.evidence_quality, 0.0, 1.0)
        # Radar Leadership is computed from this same absorption report.
        # When its confirmed-control contribution is already applied above,
        # do not add the underlying absorption event a second time.
        radar_absorption_already_counted = bool(
            radar_leadership is not None
            and radar_leadership.status == "READY"
            and radar_leadership.effective_control in (Signal.UP, Signal.DOWN)
            and radar_leadership.evidence_quality >= 0.60
            and radar_leadership.reversal_confirmed
            and absorption is not None
            and absorption.reversal_confirmed
            and absorption.directional_bias == radar_leadership.effective_control
        )
        if (
            not radar_absorption_already_counted
            and absorption is not None
            and absorption.status == "READY"
            and absorption.absorption_detected
            and absorption.reversal_confirmed
            and absorption.confidence >= 60.0
            and absorption.directional_bias in (Signal.UP, Signal.DOWN)
        ):
            absorb_sign = 1.0 if absorption.directional_bias == Signal.UP else -1.0
            score += 0.15 * absorb_sign * self._clip(absorption.confidence / 100.0, 0.0, 1.0)

        score = self._clip(score)
        # Data quality requires sufficient samples, time coverage, and a
        # measurable paired swing structure; never manufacture certainty.
        sample_quality = min(1.0, len(rows) / 90.0)
        span_quality = min(1.0, (rows[-1][0] - rows[0][0]) / 120.0)
        quality = self._clip(sample_quality * span_quality * (0.65 + 0.35 * structural_quality), 0.0, 1.0)
        signal = Signal.UP if score >= 0.30 else Signal.DOWN if score <= -0.30 else Signal.WAIT

        above = current >= strike
        if break_down and above:
            state = "LOSING_UP"
        elif break_up and not above:
            state = "LOSING_DOWN"
        elif signal == Signal.UP:
            state = "HOLDING_UP" if above else "LOSING_DOWN"
        elif signal == Signal.DOWN:
            state = "HOLDING_DOWN" if not above else "LOSING_UP"
        else:
            state = "UNCERTAIN"
        status = "READY" if quality >= 0.45 and signal != Signal.WAIT else "UNCERTAIN"
        rationale = (
            f"{state}: official BRTI structure score {score:+.2f}; "
            f"15s/60s returns {ret15:+.2f}/{ret60:+.2f} bps; "
            f"higher-high={hh}, higher-low={hl}, lower-high={lh}, lower-low={ll}; "
            f"range-break-down={break_down}, range-break-up={break_up}. "
            "This is a probabilistic structure assessment, not a guaranteed settlement."
        )
        return StructureHoldReport(
            status=status,
            state=state,
            signal=signal,
            score=round(score, 4),
            quality=round(quality, 3),
            trend_15s_bps=round(ret15, 3),
            trend_60s_bps=round(ret60, 3),
            higher_high=hh,
            higher_low=hl,
            lower_high=lh,
            lower_low=ll,
            break_up_confirmed=break_up,
            break_down_confirmed=break_down,
            observation_count=len(rows),
            observation_span_seconds=round(rows[-1][0] - rows[0][0], 2),
            rationale=rationale,
        )
