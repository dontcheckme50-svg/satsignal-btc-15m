"""Shadow-only official-BRTI settlement leadership diagnostics.

This module is intentionally not imported by the production orchestrator.
It describes the current BRTI side and its observed path without changing
forecast probabilities, locks, trade decisions, or existing radar outputs.
"""
from __future__ import annotations

import math
from typing import Iterable, Tuple


class BRTISettlementLeadershipShadow:
    """Summarize strike-side leadership from contract-scoped official BRTI."""

    MAX_CURRENT_AGE_SECONDS = 5.0
    COMPARISON_LOOKBACK_SECONDS = 60.0

    @staticmethod
    def _finite(value) -> bool:
        try:
            return math.isfinite(float(value))
        except (TypeError, ValueError, OverflowError):
            return False

    def analyze(
        self,
        *,
        now: float,
        contract_open_ts: float,
        strike_price: float,
        official_brti_price: float | None,
        official_brti_age_seconds: float | None,
        expected_remaining_move: float | None,
        brti_observations: Iterable[Tuple[float, float]],
    ) -> dict:
        """Return diagnostics only; no probabilities or trade authorization."""
        unavailable = {
            "status": "WAIT",
            "leader": "WAIT",
            "lead_cushion_ratio": None,
            "side_persistence_seconds": None,
            "side_changes": None,
            "lead_change_60s": None,
            "lead_trend": "UNAVAILABLE",
            "rationale": "",
        }
        if not all(self._finite(v) for v in (now, contract_open_ts, strike_price)):
            return {**unavailable, "rationale": "Invalid time or official strike."}
        if float(strike_price) <= 0 or float(contract_open_ts) > float(now):
            return {**unavailable, "rationale": "Invalid active-contract inputs."}
        if (
            not self._finite(official_brti_price)
            or float(official_brti_price) <= 0
            or not self._finite(official_brti_age_seconds)
            or not 0 <= float(official_brti_age_seconds) <= self.MAX_CURRENT_AGE_SECONDS
        ):
            return {**unavailable, "rationale": "Official BRTI is stale or unavailable."}
        if not self._finite(expected_remaining_move) or float(expected_remaining_move) <= 0:
            return {**unavailable, "rationale": "Expected remaining movement is unavailable."}

        samples = []
        try:
            source = iter(brti_observations)
        except TypeError:
            source = iter(())
        for item in source:
            try:
                ts, price = float(item[0]), float(item[1])
            except (TypeError, ValueError, IndexError, KeyError, OverflowError):
                continue
            if (
                math.isfinite(ts) and math.isfinite(price) and price > 0
                and float(contract_open_ts) <= ts <= float(now)
            ):
                samples.append((ts, price))
        deduped = {}
        for ts, price in samples:
            deduped[ts] = price
        samples = sorted(deduped.items())
        if not samples or samples[-1][0] < float(now) - self.MAX_CURRENT_AGE_SECONDS:
            return {**unavailable, "rationale": "No fresh contract-scoped BRTI path is available."}

        current = float(official_brti_price)
        if abs(samples[-1][1] - current) / current * 10000.0 > 0.10:
            return {**unavailable, "rationale": "Official BRTI price and timestamped history disagree."}

        strike = float(strike_price)
        distance = current - strike
        leader = "UP" if distance > 0 else "DOWN" if distance < 0 else "WAIT"
        ratio = abs(distance) / float(expected_remaining_move)

        # Count flips and measure the current-side run from all valid samples
        # in this contract, even when a full 60-second comparison is not yet
        # available. The 60-second trend remains unavailable until its own
        # historical comparison point exists.
        side_changes = 0
        previous_side = None
        for _, price in samples:
            side = "UP" if price > strike else "DOWN" if price < strike else "WAIT"
            if side != "WAIT":
                if previous_side is not None and side != previous_side:
                    side_changes += 1
                previous_side = side

        persistence_start = float(now)
        for ts, price in reversed(samples):
            side = "UP" if price > strike else "DOWN" if price < strike else "WAIT"
            if side != leader:
                break
            persistence_start = ts
        persistence = max(0.0, float(now) - persistence_start)

        prior = [item for item in samples if item[0] <= float(now) - self.COMPARISON_LOOKBACK_SECONDS]
        prior_sample = prior[-1] if prior else None
        if prior_sample:
            prior_distance = prior_sample[1] - strike
            prior_leader = "UP" if prior_distance > 0 else "DOWN" if prior_distance < 0 else "WAIT"
            lead_change = abs(distance) - abs(prior_distance)
            if leader != prior_leader:
                trend = "SIDE_CHANGED"
            elif lead_change > 0:
                trend = "STRENGTHENING"
            elif lead_change < 0:
                trend = "WEAKENING"
            else:
                trend = "UNCHANGED"
        else:
            lead_change = None
            trend = "BUILDING_HISTORY"

        if leader == "WAIT":
            rationale = "Official BRTI is exactly at the strike; neither side leads."
        else:
            cushion = f"{ratio:.2f} expected moves from strike"
            hold = (
                f"same-side for {persistence:.1f}s"
                if persistence is not None else "persistence history is incomplete"
            )
            change = (
                f"lead {trend.lower().replace('_', ' ')}"
                if trend != "BUILDING_HISTORY" else "60-second comparison is building"
            )
            rationale = f"{leader} leads: BRTI is {abs(distance):.2f} {'above' if leader == 'UP' else 'below'} strike, {cushion}; {hold}; {change}."

        return {
            "status": "READY" if leader != "WAIT" else "AT_STRIKE",
            "leader": leader,
            "lead_cushion_ratio": round(ratio, 4),
            "side_persistence_seconds": round(persistence, 2) if persistence is not None else None,
            "side_changes": side_changes,
            "lead_change_60s": round(lead_change, 4) if lead_change is not None else None,
            "lead_trend": trend,
            "rationale": rationale,
        }
