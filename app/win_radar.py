"""Settlement-outcome radar, deliberately independent of trade-flow inputs."""
import math
from typing import Iterable, Tuple

from app.models import ContractInfo, SettlementWinRadarReport, Signal


class SettlementWinRadarEngine:
    """Estimate settlement-side probability from official BRTI vs Kalshi strike.

    Directional probability uses only the official CF Benchmarks BRTI level,
    official strike, remaining contract time, and volatility risk. The spot
    volatility estimate is permitted only as a conservative risk envelope.
    Recent BRTI trend is reported as context, not converted into an arbitrary
    probability adjustment. Trade flow and order-book data are not accepted.
    """

    MIN_OBSERVATIONS = 12
    MIN_SPAN_SECONDS = 10.0
    MIN_REALIZED_VOL_SPAN_SECONDS = 30.0
    MAX_SAMPLE_AGE_SECONDS = 5.0
    MAX_ANNUALIZED_VOLATILITY = 2.5
    YEAR_SECONDS = 365.25 * 86400.0

    @staticmethod
    def _normal_cdf(value: float) -> float:
        return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))

    @staticmethod
    def _return_bps(first: float, last: float) -> float:
        return ((last - first) / first) * 10000.0 if first > 0 else 0.0

    @staticmethod
    def _finite_number(value) -> bool:
        try:
            return math.isfinite(float(value))
        except (TypeError, ValueError, OverflowError):
            return False

    @staticmethod
    def _empty(status: str, rationale: str, **values) -> SettlementWinRadarReport:
        return SettlementWinRadarReport(status=status, signal=Signal.WAIT, rationale=rationale, **values)

    def analyze(
        self,
        now: float,
        contract: ContractInfo,
        brti_observations: Iterable[Tuple[float, float]],
        official_brti_price: float | None,
        official_brti_age_sec: float | None,
        volatility_annualized: float | None = None,
    ) -> SettlementWinRadarReport:
        if (
            not contract.is_official_kalshi
            or contract.strike_source != "KALSHI_OFFICIAL"
        ):
            return self._empty(
                "BLOCKED_NON_OFFICIAL_CONTRACT",
                "Win radar requires the active official Kalshi contract and strike.",
            )

        if (
            not self._finite_number(now)
            or not self._finite_number(contract.open_timestamp)
            or not self._finite_number(contract.close_timestamp)
            or float(contract.open_timestamp) <= 0
            or float(contract.close_timestamp) <= float(contract.open_timestamp)
            or not self._finite_number(contract.strike_price)
            or float(contract.strike_price) <= 0
        ):
            return self._empty(
                "INVALID_CONTRACT_DATA",
                "Contract timestamps or official strike are invalid; no probability is produced.",
            )

        now = float(now)
        open_ts = float(contract.open_timestamp)
        close_ts = float(contract.close_timestamp)
        if now < open_ts or now >= close_ts:
            return self._empty(
                "CONTRACT_NOT_ACTIVE",
                "The official contract is not currently inside its settlement window.",
                strike_price=round(float(contract.strike_price), 2),
                seconds_remaining=round(max(0.0, close_ts - now), 1),
            )

        if (
            not self._finite_number(official_brti_price)
            or float(official_brti_price) <= 0
            or not self._finite_number(official_brti_age_sec)
            or not 0.0 <= float(official_brti_age_sec) <= self.MAX_SAMPLE_AGE_SECONDS
        ):
            return self._empty(
                "WAITING_FOR_OFFICIAL_BRTI",
                "Official CF Benchmarks BRTI is stale or unavailable; no substitute price is used.",
            )

        current = float(official_brti_price)
        strike = float(contract.strike_price)
        distance = current - strike
        distance_bps = (distance / strike) * 10000.0

        samples = []
        try:
            iterator = iter(brti_observations)
        except TypeError:
            iterator = iter(())
        for item in iterator:
            try:
                ts, price = float(item[0]), float(item[1])
            except (TypeError, ValueError, IndexError, KeyError, OverflowError):
                continue
            if (
                math.isfinite(ts)
                and math.isfinite(price)
                and open_ts <= ts <= now
                and price > 0
            ):
                samples.append((ts, price))
        samples.sort(key=lambda item: item[0])
        deduped = {}
        for ts, price in samples:
            deduped[ts] = price
        samples = list(deduped.items())

        base_values = dict(
            brti_price=round(current, 2),
            strike_price=round(strike, 2),
            distance_from_strike=round(distance, 2),
            distance_bps=round(distance_bps, 3),
            seconds_remaining=round(close_ts - now, 1),
            observation_count=len(samples),
        )
        if not samples or samples[-1][0] < now - self.MAX_SAMPLE_AGE_SECONDS:
            return self._empty(
                "STALE_BRTI_HISTORY",
                "No recent official BRTI history is available for the active contract.",
                **base_values,
            )

        # The live price and history must describe the same latest official tick.
        # A mismatch is a feed-integrity issue, not an opportunity to blend data.
        latest_history_price = samples[-1][1]
        if abs(latest_history_price - current) / current * 10000.0 > 0.10:
            return self._empty(
                "BRTI_HISTORY_MISMATCH",
                "Latest official BRTI price does not match its timestamped history; waiting for a consistent tick.",
                **base_values,
                observation_span_seconds=round(samples[-1][0] - samples[0][0], 2),
            )

        span = max(0.0, samples[-1][0] - samples[0][0])
        if len(samples) < self.MIN_OBSERVATIONS or span < self.MIN_SPAN_SECONDS:
            return self._empty(
                "BUILDING_HISTORY",
                "Collecting a verified official BRTI path for this contract before declaring a side.",
                **base_values,
                observation_span_seconds=round(span, 2),
            )

        def window_return(seconds: float) -> float | None:
            cutoff = now - seconds
            window = [item for item in samples if item[0] >= cutoff]
            if len(window) < 2 or window[-1][0] - window[0][0] < seconds * 0.60:
                return None
            return self._return_bps(window[0][1], window[-1][1])

        trend_15 = window_return(15.0)
        trend_60 = window_return(60.0)

        recent = [item for item in samples if item[0] >= now - 120.0]
        valid_returns = []
        for left, right in zip(recent, recent[1:]):
            dt = right[0] - left[0]
            if 0.20 <= dt <= 5.0 and left[1] > 0 and right[1] > 0:
                valid_returns.append((math.log(right[1] / left[1]), dt))
        observed_vol = None
        realized_span = sum(dt for _, dt in valid_returns)
        if (
            len(valid_returns) >= 20
            and realized_span >= self.MIN_REALIZED_VOL_SPAN_SECONDS
        ):
            realized_variance_per_second = (
                sum(ret * ret for ret, _ in valid_returns) / realized_span
            )
            observed_vol = min(
                self.MAX_ANNUALIZED_VOLATILITY,
                math.sqrt(max(0.0, realized_variance_per_second) * self.YEAR_SECONDS),
            )

        # Spot-derived volatility is used only as a conservative risk envelope.
        # It never supplies the settlement price, strike distance, trend, or side.
        spot_volatility = None
        if self._finite_number(volatility_annualized):
            candidate = float(volatility_annualized)
            if candidate > 0:
                spot_volatility = min(self.MAX_ANNUALIZED_VOLATILITY, candidate)
        candidates = [
            value for value in (observed_vol, spot_volatility)
            if value is not None and math.isfinite(value) and value > 0
        ]
        volatility = max(candidates) if candidates else None
        seconds_remaining = close_ts - now
        time_years = seconds_remaining / self.YEAR_SECONDS

        if volatility is None or time_years <= 0:
            return self._empty(
                "VOLATILITY_UNAVAILABLE",
                "Official BRTI path is present, but remaining-movement risk cannot be estimated safely.",
                **base_values,
                trend_15s_bps=round(trend_15, 3) if trend_15 is not None else None,
                trend_60s_bps=round(trend_60, 3) if trend_60 is not None else None,
                observation_span_seconds=round(span, 2),
            )

        # Exact zero-drift lognormal probability:
        # P(S_T > K) = Phi((ln(S/K) - 0.5*sigma^2*T)/(sigma*sqrt(T))).
        # This avoids the arithmetic-distance approximation and correctly
        # accounts for the lognormal drift correction over the remaining time.
        sigma_sqrt_t = volatility * math.sqrt(time_years)
        if sigma_sqrt_t <= 0 or not math.isfinite(sigma_sqrt_t):
            return self._empty(
                "VOLATILITY_UNAVAILABLE",
                "Volatility/time scale is invalid; no probability is produced.",
                **base_values,
            )
        z_score = (
            math.log(current / strike) - (0.5 * volatility * volatility * time_years)
        ) / sigma_sqrt_t
        up_probability = min(0.999, max(0.001, self._normal_cdf(z_score)))
        down_probability = 1.0 - up_probability
        expected_move = current * sigma_sqrt_t
        settlement_cushion_ratio = abs(distance) / expected_move if expected_move > 0 else None
        if settlement_cushion_ratio is None or not math.isfinite(settlement_cushion_ratio):
            lead_strength = "UNAVAILABLE"
            settlement_cushion_ratio = None
        elif settlement_cushion_ratio < 0.25:
            lead_strength = "FRAGILE"
        elif settlement_cushion_ratio < 0.75:
            lead_strength = "CONTESTED"
        else:
            lead_strength = "STRONG"

        # Trend is shown separately as context. It cannot artificially move
        # settlement probability across the decision threshold.
        quality = min(1.0, len(samples) / 60.0) * min(1.0, span / 60.0)
        quality *= 1.0 if trend_15 is not None and trend_60 is not None else 0.65
        # This is a research forecast, not an actionability verdict. Once a
        # valid probability is available, always expose the more likely side;
        # weak edge or lower evidence quality must not erase the directional
        # estimate behind WAIT. Trade-entry safeguards remain in Engine E.
        if up_probability > down_probability:
            signal = Signal.UP
        elif down_probability > up_probability:
            signal = Signal.DOWN
        else:
            signal = Signal.WAIT

        # Confidence here is explicitly data quality, not a calibrated win rate.
        confidence = quality * 100.0
        probability_edge = abs(up_probability - 0.5)
        if signal == Signal.WAIT:
            rationale = (
                "The official-BRTI settlement model is effectively even at "
                "50/50; no side has a higher estimated probability."
            )
        else:
            rationale = (
                f"Most likely settlement side: {signal.value} at "
                f"{max(up_probability, down_probability) * 100.0:.1f}% model "
                f"probability (edge {probability_edge * 100.0:.1f} percentage "
                f"points over 50%). BRTI is {abs(distance):.2f} "
                f"({'above' if distance >= 0 else 'below'} strike), estimated "
                f"remaining one-standard-deviation move is {expected_move:.2f}, "
                f"and {seconds_remaining:.0f}s remain. The current lead cushion is "
                f"{settlement_cushion_ratio:.2f}x the expected move ({lead_strength}). "
                "This is a distance-to-risk description, not a calibrated survival probability. "
                f"Data quality is "
                f"{quality * 100.0:.0f}%; probability is uncalibrated until "
                "scored against verified settlements. This is a forecast, not "
                "a trade-entry authorization."
            )

        return SettlementWinRadarReport(
            status="READY",
            signal=signal,
            up_probability=round(up_probability, 4),
            down_probability=round(down_probability, 4),
            confidence=round(confidence, 1),
            **base_values,
            expected_remaining_move=round(expected_move, 2),
            settlement_cushion_ratio=round(settlement_cushion_ratio, 4) if settlement_cushion_ratio is not None else None,
            lead_strength=lead_strength,
            z_score=round(z_score, 4),
            trend_15s_bps=round(trend_15, 3) if trend_15 is not None else None,
            trend_60s_bps=round(trend_60, 3) if trend_60 is not None else None,
            evidence_quality=round(quality, 3),
            observation_span_seconds=round(span, 2),
            rationale=rationale,
        )
