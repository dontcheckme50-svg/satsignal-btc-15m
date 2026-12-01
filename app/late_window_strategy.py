"""Late-window BTC strategy research signal.

Shadow-only: this module never places orders or changes SATSIGNAL's verdict.
It uses official Kalshi strike and official CF Benchmarks BRTI only. Probabilities
are uncalibrated research estimates, not promised win rates.
"""
from __future__ import annotations

import math
from statistics import stdev
from typing import Iterable


ENTRY_MIN_REMAINING_SECONDS = 90.0
ENTRY_MAX_REMAINING_SECONDS = 240.0
MIN_HISTORY_MINUTES = 30
MAX_HISTORY_MINUTES = 60
Z_THRESHOLD = 1.75
MAX_ASK_PRICE = 0.88
FINAL_MINUTE_SECONDS = 60.0


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def _valid(value) -> bool:
    try:
        return math.isfinite(float(value)) and float(value) > 0
    except (TypeError, ValueError, OverflowError):
        return False


def _minute_returns(observations: Iterable[tuple], now: float) -> list[float]:
    """Build true one-minute log returns; never compress gaps into fake 1m bars."""
    buckets: dict[int, tuple[float, float]] = {}
    try:
        rows = list(observations)
    except (TypeError, ValueError):
        return []
    for item in rows:
        try:
            ts, price = float(item[0]), float(item[1])
        except (TypeError, ValueError, IndexError, OverflowError):
            continue
        if not math.isfinite(ts) or not _valid(price) or ts > now or ts < now - 3600:
            continue
        minute = int(ts // 60)
        # Only completed UTC minute buckets are valid volatility samples.
        if minute >= int(now // 60):
            continue
        previous = buckets.get(minute)
        if previous is None or ts > previous[0]:
            buckets[minute] = (ts, price)

    returns: list[float] = []
    minute_ids = sorted(buckets)
    for left_minute, right_minute in zip(minute_ids, minute_ids[1:]):
        # A missing minute is a data gap, not a longer return that can be
        # mislabeled as a one-minute volatility observation.
        if right_minute != left_minute + 1:
            continue
        left = buckets[left_minute][1]
        right = buckets[right_minute][1]
        if _valid(left) and _valid(right):
            returns.append(math.log(right / left))
    return returns[-MAX_HISTORY_MINUTES:]


def evaluate_late_window(
    *,
    now: float,
    ticker: str,
    open_timestamp: float,
    close_timestamp: float,
    official_strike: float,
    strike_source: str,
    official_brti_price: float | None,
    official_brti_age_seconds: float | None,
    official_brti_history: Iterable[tuple],
    yes_ask: float | None = None,
    no_ask: float | None = None,
) -> dict:
    """Return shadow entry assessment plus a clearly provisional final-minute tracker."""
    result = {
        "status": "WAIT",
        "mode": "SHADOW_ONLY",
        "ticker": ticker,
        "signal": "WAIT",
        "seconds_remaining": None,
        "z_score": None,
        "up_probability": 0.5,
        "down_probability": 0.5,
        "sigma_1m": None,
        "settlement_average_horizon_minutes": None,
        "history_minutes": 0,
        "entry_window": False,
        "ask_price": None,
        "gross_edge_before_fees": None,
        "price_filter_passed": False,
        "final_minute": {
            "status": "NOT_STARTED",
            "observed_seconds": 0,
            "required_remaining_average": None,
            "provisional_average": None,
            "sampling_note": "Not an official settlement calculation; feed transport is 5Hz.",
        },
        "rationale": "",
    }
    try:
        now = float(now)
        opened = float(open_timestamp)
        closed = float(close_timestamp)
        strike = float(official_strike)
    except (TypeError, ValueError, OverflowError):
        result["status"] = "INVALID_CONTRACT"
        result["rationale"] = "Contract timestamps or official strike are invalid."
        return result
    if (
        not all(math.isfinite(x) for x in (now, opened, closed, strike))
        or opened <= 0 or closed <= opened or strike <= 0
        or strike_source != "KALSHI_OFFICIAL"
        or not str(ticker or "").startswith("KXBTC15M")
    ):
        result["status"] = "BLOCKED_NON_OFFICIAL_CONTRACT"
        result["rationale"] = "Requires the active official KXBTC15M contract and Kalshi floor_strike."
        return result

    remaining = closed - now
    result["seconds_remaining"] = round(max(0.0, remaining), 3)
    if not opened <= now < closed:
        result["status"] = "CONTRACT_NOT_ACTIVE"
        result["rationale"] = "The official contract is not active."
        return result
    if (
        not _valid(official_brti_price)
        or official_brti_age_seconds is None
        or not math.isfinite(float(official_brti_age_seconds))
        or not 0 <= float(official_brti_age_seconds) <= 5.0
    ):
        result["status"] = "WAITING_FOR_OFFICIAL_BRTI"
        result["rationale"] = "Official BRTI is stale or unavailable; no spot or synthetic substitute is used."
        return result

    current = float(official_brti_price)
    history = list(official_brti_history or [])
    returns = _minute_returns(history, now)
    result["history_minutes"] = len(returns)
    if len(returns) >= MIN_HISTORY_MINUTES:
        sigma = stdev(returns)
        result["sigma_1m"] = sigma
    else:
        sigma = None

    # Final-minute running diagnostic: one last official tick per elapsed
    # second, selected from the 5Hz transport. This is explicitly provisional.
    if remaining <= FINAL_MINUTE_SECONDS:
        start = closed - FINAL_MINUTE_SECONDS
        by_second: dict[int, tuple[float, float]] = {}
        for item in history:
            try:
                ts, price = float(item[0]), float(item[1])
            except (TypeError, ValueError, IndexError, OverflowError):
                continue
            if not math.isfinite(ts) or not _valid(price) or not start <= ts <= now:
                continue
            second = int(ts)
            previous = by_second.get(second)
            if previous is None or ts > previous[0]:
                by_second[second] = (ts, price)
        elapsed = sorted(by_second)
        values = [by_second[second][1] for second in elapsed]
        if values:
            running_sum = sum(values)
            elapsed_count = len(values)
            remaining_count = max(0, 60 - elapsed_count)
            required = (
                (60.0 * strike - running_sum) / remaining_count
                if remaining_count else None
            )
            result["final_minute"] = {
                "status": "PROVISIONAL_INCOMPLETE" if remaining_count else "PROVISIONAL_COMPLETE",
                "observed_seconds": elapsed_count,
                "remaining_seconds": remaining_count,
                "provisional_average": running_sum / elapsed_count,
                "required_remaining_average": required,
                "sampling_note": (
                    "One latest official BRTI transport tick per elapsed second; "
                    "provisional only, not verified against Kalshi's settlement sampling."
                ),
            }
        else:
            result["final_minute"]["status"] = "NO_FINAL_MINUTE_OBSERVATIONS"

    if sigma is None or not math.isfinite(sigma) or sigma <= 0:
        result["status"] = "BUILDING_VOLATILITY_HISTORY"
        result["rationale"] = "At least 30 valid one-minute BRTI returns are required; no probability is asserted."
        return result

    # Entry window excludes the final 60-second averaging interval itself.
    in_window = ENTRY_MIN_REMAINING_SECONDS <= remaining <= ENTRY_MAX_REMAINING_SECONDS
    result["entry_window"] = in_window
    if not in_window:
        result["status"] = "MONITORING"
        result["rationale"] = "Waiting for the 11:00–13:30 remaining-time entry window."
        return result

    # Approximate variance of the final 60-second arithmetic average, not
    # merely the BTC price at expiry or at the midpoint of that minute.
    # For a zero-drift Brownian price process with constant per-minute
    # volatility, Var(avg[close-1m, close] - current) = sigma^2 * (H - 2/3),
    # where H is minutes remaining. sigma is relative log-return volatility,
    # so current * sigma approximates dollar volatility. This is a research
    # approximation requiring calibration against official Kalshi settlements.
    horizon_minutes = max(0.0, remaining / 60.0 - (2.0 / 3.0))
    result["settlement_average_horizon_minutes"] = round(horizon_minutes, 6)
    if horizon_minutes <= 0:
        result["status"] = "WAITING_FOR_SETTLEMENT_AVERAGING_HORIZON"
        result["rationale"] = "Insufficient time remains for the modeled final-minute average horizon."
        return result
    denominator = sigma * math.sqrt(horizon_minutes)
    z = ((current / strike) - 1.0) / denominator
    up = min(0.999, max(0.001, _normal_cdf(z)))
    down = 1.0 - up
    signal = "UP" if z >= Z_THRESHOLD else ("DOWN" if z <= -Z_THRESHOLD else "WAIT")
    ask = yes_ask if signal == "UP" else (no_ask if signal == "DOWN" else None)
    valid_ask = ask is not None and math.isfinite(float(ask)) and 0.0 <= float(ask) <= 1.0
    price_pass = bool(signal in ("UP", "DOWN") and valid_ask and float(ask) <= MAX_ASK_PRICE)
    probability = up if signal == "UP" else down if signal == "DOWN" else max(up, down)
    result.update({
        "status": "CANDIDATE" if price_pass else ("PRICE_FILTERED" if signal in ("UP", "DOWN") else "WAIT"),
        "signal": signal if price_pass else "WAIT",
        "z_score": round(z, 5),
        "up_probability": round(up, 6),
        "down_probability": round(down, 6),
        "ask_price": float(ask) if valid_ask else None,
        "gross_edge_before_fees": round(probability - float(ask), 6) if valid_ask else None,
        "price_filter_passed": price_pass,
        "rationale": (
            "Shadow candidate only; 1.75 Z threshold and $0.88 ask ceiling are unvalidated hypotheses. "
            "Probability assumes a diffusion model and is not calibrated to settlement-average outcomes."
            if price_pass else
            "No shadow entry: directional threshold or ask-price filter was not satisfied."
        ),
    })
    return result    try:
        brti_age = float(official_brti_age_seconds)
    except (TypeError, ValueError, OverflowError):
        brti_age = math.inf
    if not _valid(official_brti_price) or not math.isfinite(brti_age) or not 0 <= brti_age <= 5.0:
        result["status"] = "WAITING_FOR_OFFICIAL_BRTI"
        result["rationale"] = "Official BRTI is stale or unavailable; no spot or synthetic substitute is used."
        return result

    current = float(official_brti_price)
    try:
        history = list(official_brti_history or [])
    except (TypeError, ValueError):
        history = []
    returns = _minute_returns(history, now)
    result["history_minutes"] = len(returns)
    if len(returns) >= MIN_HISTORY_MINUTES:
        sigma = stdev(returns)
        result["sigma_1m"] = sigma
    else:
        sigma = None

    # Provisional diagnostic only. The intended contract interval is half-open:
    # [close - 60s, close). We choose one latest official transport tick in
    # each elapsed whole-second bucket, but never invent a missing observation.
    if remaining <= FINAL_MINUTE_SECONDS:
        start = closed - FINAL_MINUTE_SECONDS
        elapsed_seconds = min(60, max(0, int(math.floor(now - start))))
        by_second: dict[int, tuple[float, float]] = {}
        for item in history:
            try:
                ts, price = float(item[0]), float(item[1])
            except (TypeError, ValueError, IndexError, OverflowError):
                continue
            if not math.isfinite(ts) or not _valid(price) or not start <= ts < min(now, closed):
                continue
            second_index = int(math.floor(ts - start))
            if not 0 <= second_index < elapsed_seconds:
                continue
            previous = by_second.get(second_index)
            if previous is None or ts > previous[0]:
                by_second[second_index] = (ts, price)

        observed_indices = sorted(by_second)
        missing_elapsed = sorted(set(range(elapsed_seconds)) - set(observed_indices))
        future_seconds = 60 - elapsed_seconds
        values = [by_second[index][1] for index in observed_indices]
        if values:
            running_sum = sum(values)
            complete_elapsed_coverage = not missing_elapsed and len(values) == elapsed_seconds
            # If an elapsed second is missing, its value cannot be recovered
            # by asking for a future average. Fail closed rather than misstate
            # the required future average.
            required = (
                (60.0 * strike - running_sum) / future_seconds
                if complete_elapsed_coverage and future_seconds > 0 else
                (None if future_seconds == 0 else None)
            )
            if not complete_elapsed_coverage:
                tracker_status = "PROVISIONAL_GAPPED"
            elif future_seconds:
                tracker_status = "PROVISIONAL_INCOMPLETE"
            else:
                tracker_status = "PROVISIONAL_COMPLETE"
            result["final_minute"] = {
                "status": tracker_status,
                "observed_seconds": len(values),
                "elapsed_seconds": elapsed_seconds,
                "remaining_seconds": future_seconds,
                "missing_elapsed_seconds": missing_elapsed,
                "provisional_average": running_sum / len(values),
                "required_remaining_average": required,
                "sampling_note": (
                    "One latest official BRTI transport tick per elapsed second in "
                    "[close-60s, close); provisional only, not verified against "
                    "Kalshi's exact settlement sampling convention."
                ),
            }
        else:
            result["final_minute"].update({
                "status": "NO_FINAL_MINUTE_OBSERVATIONS",
                "elapsed_seconds": elapsed_seconds,
                "remaining_seconds": future_seconds,
                "missing_elapsed_seconds": list(range(elapsed_seconds)),
            })

