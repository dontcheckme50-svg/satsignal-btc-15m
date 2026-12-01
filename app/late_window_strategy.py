"""Late-window BTC strategy research signal.

Shadow-only: never places orders or changes SATSIGNAL's verdict.
Uses official Kalshi strike and official CF Benchmarks BRTI only.
Probabilities are uncalibrated research estimates.
"""
from __future__ import annotations

import math
from statistics import stdev
from typing import Iterable

ENTRY_MIN_REMAINING_SECONDS = 90.0
ENTRY_MAX_REMAINING_SECONDS = 240.0
MIN_HISTORY_MINUTES = 30
MAX_HISTORY_MINUTES = 60
MAX_MINUTE_CLOSE_AGE_SECONDS = 10.0
Z_THRESHOLD = 1.75
MAX_ASK_PRICE = 0.88
FINAL_MINUTE_SECONDS = 60.0


def _valid(value) -> bool:
    try:
        number = float(value)
        return math.isfinite(number) and number > 0
    except (TypeError, ValueError, OverflowError):
        return False


def _minute_returns(observations: Iterable[tuple], now: float) -> list[float]:
    """Completed consecutive UTC minute-close log returns; gaps are excluded."""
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
        if minute >= int(now // 60):  # ignore the still-forming UTC minute
            continue
        # A tick from early in a minute is not a defensible minute-close
        # observation if the feed then went quiet. Require a recent sample
        # near that UTC minute's end; otherwise fail closed on that bucket.
        if ts < ((minute + 1) * 60.0 - MAX_MINUTE_CLOSE_AGE_SECONDS):
            continue
        previous = buckets.get(minute)
        if previous is None or ts > previous[0]:
            buckets[minute] = (ts, price)

    returns: list[float] = []
    minute_ids = sorted(buckets)
    for left_minute, right_minute in zip(minute_ids, minute_ids[1:]):
        if right_minute != left_minute + 1:
            continue
        left, right = buckets[left_minute][1], buckets[right_minute][1]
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
    """Return shadow entry assessment and a provisional final-minute tracker."""
    result = {
        "status": "WAIT", "mode": "SHADOW_ONLY", "ticker": ticker,
        "signal": "WAIT", "seconds_remaining": None, "z_score": None,
        "up_probability": 0.5, "down_probability": 0.5, "sigma_1m": None,
        "settlement_average_horizon_minutes": None, "history_minutes": 0,
        "entry_window": False, "ask_price": None,
        "gross_edge_before_fees": None, "price_filter_passed": False,
        "final_minute": {
            "status": "NOT_STARTED", "observed_seconds": 0,
            "required_remaining_average": None, "provisional_average": None,
            "sampling_note": "Provisional diagnostic only; not official settlement.",
        },
        "rationale": "",
    }
    try:
        now = float(now)
        opened = float(open_timestamp)
        closed = float(close_timestamp)
        strike = float(official_strike)
    except (TypeError, ValueError, OverflowError):
        result.update(status="INVALID_CONTRACT", rationale="Invalid contract timestamps or strike.")
        return result

    if (
        not all(math.isfinite(x) for x in (now, opened, closed, strike))
        or opened <= 0 or closed <= opened or strike <= 0
        or strike_source != "KALSHI_OFFICIAL"
        or not str(ticker or "").startswith("KXBTC15M")
    ):
        result.update(
            status="BLOCKED_NON_OFFICIAL_CONTRACT",
            rationale="Requires active official KXBTC15M contract and Kalshi floor_strike.",
        )
        return result

    remaining = closed - now
    result["seconds_remaining"] = round(max(0.0, remaining), 3)
    if not opened <= now < closed:
        result.update(status="CONTRACT_NOT_ACTIVE", rationale="Official contract is not active.")
        return result

    try:
        brti_age = float(official_brti_age_seconds)
    except (TypeError, ValueError, OverflowError):
        brti_age = math.inf
    if not _valid(official_brti_price) or not math.isfinite(brti_age) or not 0 <= brti_age <= 5.0:
        result.update(
            status="WAITING_FOR_OFFICIAL_BRTI",
            rationale="Official BRTI is stale or unavailable; no spot or synthetic substitute is used.",
        )
        return result

    current = float(official_brti_price)
    try:
        history = list(official_brti_history or [])
    except (TypeError, ValueError):
        history = []
    returns = _minute_returns(history, now)
    result["history_minutes"] = len(returns)
    sigma = stdev(returns) if len(returns) >= MIN_HISTORY_MINUTES else None
    if sigma is not None:
        result["sigma_1m"] = sigma

    # Half-open contract window [close-60s, close); missing elapsed seconds
    # invalidate the required-future-average calculation.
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
            index = int(math.floor(ts - start))
            if not 0 <= index < elapsed_seconds:
                continue
            previous = by_second.get(index)
            if previous is None or ts > previous[0]:
                by_second[index] = (ts, price)

        indices = sorted(by_second)
        missing = sorted(set(range(elapsed_seconds)) - set(indices))
        values = [by_second[index][1] for index in indices]
        future_seconds = 60 - elapsed_seconds
        if values:
            complete = not missing and len(values) == elapsed_seconds
            running_sum = sum(values)
            required = (
                (60.0 * strike - running_sum) / future_seconds
                if complete and future_seconds > 0 else None
            )
            status = (
                "PROVISIONAL_GAPPED" if not complete else
                "PROVISIONAL_INCOMPLETE" if future_seconds else
                "PROVISIONAL_COMPLETE"
            )
            result["final_minute"] = {
                "status": status, "observed_seconds": len(values),
                "elapsed_seconds": elapsed_seconds, "remaining_seconds": future_seconds,
                "missing_elapsed_seconds": missing,
                "provisional_average": running_sum / len(values),
                "required_remaining_average": required,
                "sampling_note": (
                    "Latest official BRTI transport tick per elapsed second in "
                    "[close-60s, close); provisional only, sampling not verified "
                    "against Kalshi's exact settlement convention."
                ),
            }
        else:
            result["final_minute"].update(
                status="NO_FINAL_MINUTE_OBSERVATIONS",
                elapsed_seconds=elapsed_seconds,
                remaining_seconds=future_seconds,
                missing_elapsed_seconds=list(range(elapsed_seconds)),
            )

    if sigma is None or not math.isfinite(sigma) or sigma <= 0:
        result.update(
            status="BUILDING_VOLATILITY_HISTORY",
            rationale="At least 30 valid consecutive one-minute BRTI returns are required.",
        )
        return result

    in_window = ENTRY_MIN_REMAINING_SECONDS <= remaining <= ENTRY_MAX_REMAINING_SECONDS
    result["entry_window"] = in_window
    if not in_window:
        result.update(status="MONITORING", rationale="Outside the proposed 11:00–13:30 remaining-time window.")
        return result

    # Zero-drift Brownian approximation for the final 60s arithmetic average:
    # Var(avg - current) ~= (current*sigma)^2 * (H - 2/3), H in minutes.
    # For an average over [T-1, T], the covariance integral is T - 2/3.
    # This remains an uncalibrated research model, not a settlement guarantee.
    horizon = max(0.0, remaining / 60.0 - (2.0 / 3.0))
    result["settlement_average_horizon_minutes"] = round(horizon, 6)
    if horizon <= 0:
        result.update(
            status="WAITING_FOR_SETTLEMENT_AVERAGING_HORIZON",
            rationale="Insufficient modeled horizon remains.",
        )
        return result

    z = ((current / strike) - 1.0) / (sigma * math.sqrt(horizon))
    up = min(0.999, max(0.001, 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))))
    down = 1.0 - up
    direction = "UP" if z >= Z_THRESHOLD else "DOWN" if z <= -Z_THRESHOLD else "WAIT"
    ask = yes_ask if direction == "UP" else no_ask if direction == "DOWN" else None
    try:
        ask_value = float(ask)
        valid_ask = math.isfinite(ask_value) and 0.0 <= ask_value <= 1.0
    except (TypeError, ValueError, OverflowError):
        ask_value, valid_ask = math.nan, False
    price_pass = direction in ("UP", "DOWN") and valid_ask and ask_value <= MAX_ASK_PRICE
    probability = up if direction == "UP" else down
    result.update({
        "status": "CANDIDATE" if price_pass else "PRICE_FILTERED" if direction != "WAIT" else "WAIT",
        "signal": direction if price_pass else "WAIT",
        "z_score": round(z, 5),
        "up_probability": round(up, 6),
        "down_probability": round(down, 6),
        "ask_price": ask_value if valid_ask else None,
        "gross_edge_before_fees": round(probability - ask_value, 6) if valid_ask and direction != "WAIT" else None,
        "price_filter_passed": bool(price_pass),
        "rationale": (
            "Shadow candidate only; thresholds and ask ceiling are unvalidated hypotheses. "
            "Probability is not calibrated to realized settlement-average outcomes."
            if price_pass else
            "No shadow entry: directional threshold or ask-price filter was not satisfied."
        ),
    })
    return result
