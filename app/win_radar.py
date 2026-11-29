"""Settlement-outcome radar, deliberately independent of trade-flow inputs."""
import math
from typing import Iterable, Tuple

from app.models import ContractInfo, SettlementWinRadarReport, Signal


class SettlementWinRadarEngine:
    """Estimate which side is more likely to finish beyond the official strike.

    Directional inputs are exclusively official CF Benchmarks BRTI observations,
    the official Kalshi strike, and time remaining. No trades, pressure, CVD,
    order book, aggressor, or synthetic benchmark fields are accepted.
    """

    MIN_OBSERVATIONS = 12
    MIN_SPAN_SECONDS = 10.0
    MAX_SAMPLE_AGE_SECONDS = 5.0
    MIN_DIRECTIONAL_PROBABILITY = 0.58

    @staticmethod
    def _normal_cdf(value: float) -> float:
        return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))

    @staticmethod
    def _return_bps(first: float, last: float) -> float:
        return ((last - first) / first) * 10000.0 if first > 0 else 0.0

    def analyze(
        self,
        now: float,
        contract: ContractInfo,
        brti_observations: Iterable[Tuple[float, float]],
        official_brti_price: float | None,
        official_brti_age_sec: float | None,
        volatility_annualized: float | None = None,
    ) -> SettlementWinRadarReport:
        if not contract.is_official_kalshi or contract.strike_source != "KALSHI_OFFICIAL":
            return SettlementWinRadarReport(
                status="BLOCKED_NON_OFFICIAL_CONTRACT",
                rationale="Win radar requires the active official Kalshi contract and strike.",
            )
        if (
            official_brti_price is None
            or not math.isfinite(float(official_brti_price))
            or float(official_brti_price) <= 0
            or official_brti_age_sec is None
            or not math.isfinite(float(official_brti_age_sec))
            or not 0.0 <= float(official_brti_age_sec) <= self.MAX_SAMPLE_AGE_SECONDS
        ):
            return SettlementWinRadarReport(
                status="WAITING_FOR_OFFICIAL_BRTI",
                rationale="Official CF Benchmarks BRTI is stale or unavailable; no substitute price is used.",
            )

        samples = []
        for ts, price in brti_observations:
            try:
                ts, price = float(ts), float(price)
            except (TypeError, ValueError, OverflowError):
                continue
            if (
                contract.open_timestamp <= ts <= now
                and math.isfinite(ts) and math.isfinite(price) and price > 0
            ):
                samples.append((ts, price))
        samples.sort(key=lambda item: item[0])
        # De-duplicate source timestamps; retain the last valid value for each tick.
        deduped = {}
        for ts, price in samples:
            deduped[ts] = price
        samples = list(deduped.items())
        if not samples or samples[-1][0] < now - self.MAX_SAMPLE_AGE_SECONDS:
            return SettlementWinRadarReport(
                status="STALE_BRTI_HISTORY",
                brti_price=round(float(official_brti_price), 2),
                strike_price=round(float(contract.strike_price), 2),
                seconds_remaining=round(float(contract.seconds_remaining), 1),
                rationale="No recent official BRTI history is available for the active contract.",
            )

        current = float(official_brti_price)
        strike = float(contract.strike_price)
        distance = current - strike
        distance_bps = (distance / strike) * 10000.0 if strike > 0 else 0.0
        span = max(0.0, samples[-1][0] - samples[0][0])
        if len(samples) < self.MIN_OBSERVATIONS or span < self.MIN_SPAN_SECONDS:
            return SettlementWinRadarReport(
                status="BUILDING_HISTORY",
                brti_price=round(current, 2),
                strike_price=round(strike, 2),
                distance_from_strike=round(distance, 2),
                distance_bps=round(distance_bps, 3),
                seconds_remaining=round(float(contract.seconds_remaining), 1),
                observation_count=len(samples),
                observation_span_seconds=round(span, 2),
                rationale="Collecting a verified official BRTI path for this contract before declaring a side.",
            )

        def window_return(seconds: float) -> float | None:
            cutoff = now - seconds
            window = [item for item in samples if item[0] >= cutoff]
            if len(window) < 2 or window[-1][0] - window[0][0] < seconds * 0.60:
                return None
            return self._return_bps(window[0][1], window[-1][1])

        trend_15 = window_return(15.0)
        trend_60 = window_return(60.0)
        # Use only the official BRTI path to estimate realized short-horizon
        # movement. A small sample cannot establish a volatility estimate.
        recent = [item for item in samples if item[0] >= now - 120.0]
        returns = []
        for left, right in zip(recent, recent[1:]):
            dt = right[0] - left[0]
            if 0.20 <= dt <= 5.0 and left[1] > 0 and right[1] > 0:
                returns.append(math.log(right[1] / left[1]))
        observed_vol = None
        if len(returns) >= 20:
            avg_dt = sum(
                recent[i + 1][0] - recent[i][0]
                for i in range(len(recent) - 1)
                if 0.20 <= recent[i + 1][0] - recent[i][0] <= 5.0
            ) / len(returns)
            if avg_dt > 0:
                observed_vol = min(2.5, math.sqrt(sum(r * r for r in returns) / len(returns) / avg_dt * (365.25 * 86400.0)))

        # Use the larger of official-BRTI realized movement and the observed
        # BTC spot volatility estimate as a conservative risk envelope. Spot is
        # used only to avoid understating movement risk; it never supplies the
        # price level, strike distance, trend direction, or winner side.
        spot_volatility = None
        if volatility_annualized is not None:
            try:
                candidate = float(volatility_annualized)
                if math.isfinite(candidate) and candidate > 0:
                    spot_volatility = min(2.5, candidate)
            except (TypeError, ValueError, OverflowError):
                pass
        vol_candidates = [value for value in (observed_vol, spot_volatility) if value is not None and value > 0]
        vol = max(vol_candidates) if vol_candidates else None
        seconds = max(1.0, float(contract.seconds_remaining))
        expected_move = (
            current * vol * math.sqrt(seconds / (365.25 * 86400.0))
            if vol is not None and vol > 0 else None
        )
        if expected_move is None or expected_move <= 0:
            return SettlementWinRadarReport(
                status="VOLATILITY_UNAVAILABLE",
                brti_price=round(current, 2),
                strike_price=round(strike, 2),
                distance_from_strike=round(distance, 2),
                distance_bps=round(distance_bps, 3),
                seconds_remaining=round(seconds, 1),
                trend_15s_bps=round(trend_15, 3) if trend_15 is not None else None,
                trend_60s_bps=round(trend_60, 3) if trend_60 is not None else None,
                observation_count=len(samples),
                observation_span_seconds=round(span, 2),
                rationale="Official BRTI path is present, but there is not enough movement history to estimate remaining settlement risk.",
            )

        # Baseline probability is the probability of finishing above strike
        # under a zero-drift lognormal approximation. Recent BRTI trend is used
        # only as a modest stability adjustment, never as a substitute for
        # strike distance or the remaining-time risk.
        z_score = distance / expected_move
        base_up = self._normal_cdf(z_score)
        trend_quality = min(1.0, span / 60.0)
        trend_alignment = 0.0
        if trend_15 is not None and trend_60 is not None:
            if trend_15 > 0 and trend_60 > 0:
                trend_alignment = min(1.0, min(abs(trend_15), abs(trend_60)) / 3.0)
            elif trend_15 < 0 and trend_60 < 0:
                trend_alignment = -min(1.0, min(abs(trend_15), abs(trend_60)) / 3.0)
        trend_adjustment = 0.04 * trend_alignment * trend_quality
        up_probability = min(0.99, max(0.01, base_up + trend_adjustment))
        down_probability = 1.0 - up_probability
        probability_gap = abs(up_probability - 0.5) * 2.0
        quality = min(1.0, len(samples) / 60.0) * min(1.0, span / 60.0)
        quality *= 1.0 if trend_15 is not None and trend_60 is not None else 0.65
        confidence = min(95.0, 50.0 + (probability_gap * quality * 45.0))
        signal = Signal.WAIT
        if quality >= 0.60 and up_probability >= self.MIN_DIRECTIONAL_PROBABILITY:
            signal = Signal.UP
        elif quality >= 0.60 and down_probability >= self.MIN_DIRECTIONAL_PROBABILITY:
            signal = Signal.DOWN

        if signal == Signal.WAIT:
            rationale = "BRTI-versus-strike advantage is not strong or stable enough after accounting for time remaining and movement risk."
        else:
            side = signal.value
            rationale = (
                f"{side} favored: official BRTI is {abs(distance):.2f} "
                f"({'above' if distance >= 0 else 'below'} strike); expected remaining movement "
                f"is about {expected_move:.2f}, with {seconds:.0f}s left. "
                f"Recent official BRTI trend is "
                f"{'aligned' if trend_alignment * (1 if signal == Signal.UP else -1) > 0 else 'not fully aligned'}."
            )
        return SettlementWinRadarReport(
            status="READY",
            signal=signal,
            up_probability=round(up_probability, 4),
            down_probability=round(down_probability, 4),
            confidence=round(confidence, 1),
            brti_price=round(current, 2),
            strike_price=round(strike, 2),
            distance_from_strike=round(distance, 2),
            distance_bps=round(distance_bps, 3),
            expected_remaining_move=round(expected_move, 2),
            z_score=round(z_score, 4),
            seconds_remaining=round(seconds, 1),
            trend_15s_bps=round(trend_15, 3) if trend_15 is not None else None,
            trend_60s_bps=round(trend_60, 3) if trend_60 is not None else None,
            evidence_quality=round(quality, 3),
            observation_count=len(samples),
            observation_span_seconds=round(span, 2),
            rationale=rationale,
        )
