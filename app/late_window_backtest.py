"""Leakage-aware evaluation helpers for the shadow late-window strategy.

Repeated 10-second snapshots from one contract are correlated. This evaluator
therefore reports observation-level probability diagnostics separately from
one-decision-per-contract directional results, and splits by contract in time.
Only KALSHI_VERIFIED settlements are eligible.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Iterable

OFFICIAL_PREFIX = "KXBTC15M"
VERIFIED_SOURCE = "KALSHI_VERIFIED"


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _normalise(row: dict) -> dict | None:
    if not isinstance(row, dict):
        return None
    ticker = str(row.get("contract_ticker") or "")
    if not ticker.startswith(OFFICIAL_PREFIX):
        return None
    if row.get("settled") not in (1, True, "1", "true", "TRUE"):
        return None
    if row.get("settlement_source") != VERIFIED_SOURCE:
        return None
    outcome = str(row.get("actual_outcome") or "").upper()
    signal = str(row.get("signal") or "").upper()
    if outcome not in ("UP", "DOWN") or signal not in ("UP", "DOWN", "WAIT"):
        return None
    required = ("epoch_ts", "seconds_remaining", "up_probability", "down_probability")
    if not all(_finite(row.get(key)) for key in required):
        return None
    epoch = float(row["epoch_ts"])
    remaining = float(row["seconds_remaining"])
    up = float(row["up_probability"])
    down = float(row["down_probability"])
    if epoch <= 0 or not 0 <= remaining <= 240:
        return None
    if not (0 <= up <= 1 and 0 <= down <= 1 and abs(up + down - 1) <= 0.002):
        return None
    payload = row.get("payload")
    sigma = payload.get("sigma_1m") if isinstance(payload, dict) else None
    z_score = payload.get("z_score") if isinstance(payload, dict) else row.get("z_score")
    return {
        "ticker": ticker, "epoch": epoch, "remaining": remaining,
        "up": up, "signal": signal, "outcome": outcome,
        "sigma_1m": float(sigma) if _finite(sigma) and float(sigma) > 0 else None,
        "z_score": float(z_score) if _finite(z_score) else None,
        "ask_price": float(row["ask_price"]) if _finite(row.get("ask_price")) else None,
    }


def _probability_metrics(rows: list[dict]) -> dict:
    if not rows:
        return {"observations": 0, "brier_score": None}
    scores = [
        (row["up"] - (1.0 if row["outcome"] == "UP" else 0.0)) ** 2
        for row in rows
    ]
    return {
        "observations": len(rows),
        "brier_score": round(sum(scores) / len(scores), 6),
    }


def _contract_direction_metrics(rows: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["ticker"]].append(row)
    decisions = []
    for ticker, contract_rows in grouped.items():
        contract_rows.sort(key=lambda item: item["epoch"])
        # A repeated 10-second signal is not an independent trade. Score only
        # the final directional candidate recorded for that contract.
        directional = [row for row in contract_rows if row["signal"] in ("UP", "DOWN")]
        if directional:
            latest = directional[-1]
            decisions.append((ticker, latest["signal"] == latest["outcome"]))
    return {
        "contracts": len(grouped),
        "directional_contracts": len(decisions),
        "correct": sum(int(correct) for _, correct in decisions),
        "accuracy_pct": (
            round(sum(int(correct) for _, correct in decisions) / len(decisions) * 100, 2)
            if decisions else None
        ),
    }


def evaluate_late_window_history(
    observations: Iterable[dict], holdout_fraction: float = 0.20
) -> dict:
    """Evaluate persisted observations without treating correlated snapshots as bets."""
    if not _finite(holdout_fraction) or not 0 < float(holdout_fraction) < 1:
        raise ValueError("holdout_fraction must be greater than 0 and less than 1")
    accepted, rejected = [], 0
    for raw in observations:
        item = _normalise(raw)
        if item is None:
            rejected += 1
        else:
            accepted.append(item)

    outcomes: dict[str, set[str]] = defaultdict(set)
    for row in accepted:
        outcomes[row["ticker"]].add(row["outcome"])
    conflicted = {ticker for ticker, values in outcomes.items() if len(values) != 1}
    rejected += sum(1 for row in accepted if row["ticker"] in conflicted)
    accepted = [row for row in accepted if row["ticker"] not in conflicted]

    by_contract: dict[str, list[dict]] = defaultdict(list)
    for row in accepted:
        by_contract[row["ticker"]].append(row)
    ordered = sorted(
        by_contract,
        key=lambda ticker: (min(row["epoch"] for row in by_contract[ticker]), ticker),
    )
    if len(ordered) >= 2:
        count = max(1, math.ceil(len(ordered) * float(holdout_fraction)))
        holdout_tickers = set(ordered[-count:])
        train_tickers = set(ordered[:-count])
        split_status = "CHRONOLOGICAL_CONTRACT_HOLDOUT"
    else:
        train_tickers, holdout_tickers = set(ordered), set()
        split_status = "INSUFFICIENT_CONTRACTS_FOR_HOLDOUT"

    train = [row for row in accepted if row["ticker"] in train_tickers]
    holdout = [row for row in accepted if row["ticker"] in holdout_tickers]

    # Descriptive slices only; these are not independent samples and must not
    # be used to tune thresholds on the holdout set.
    horizons = {}
    for label, low, high in (
        ("90_to_150_seconds", 90, 150),
        ("150_to_240_seconds", 150, 240),
    ):
        subset = [row for row in accepted if low <= row["remaining"] < high]
        horizons[label] = {
            **_probability_metrics(subset),
            **_contract_direction_metrics(subset),
        }

    return {
        "evaluation_type": "SHADOW_LATE_WINDOW_SETTLEMENT_EVALUATION",
        "settlement_source": VERIFIED_SOURCE,
        "accepted_observations": len(accepted),
        "rejected_observations": rejected,
        "independent_contracts": len(ordered),
        "split_status": split_status,
        "train": {
            **_probability_metrics(train),
            **_contract_direction_metrics(train),
        },
        "holdout": {
            **_probability_metrics(holdout),
            **_contract_direction_metrics(holdout),
        },
        "horizon_slices_descriptive_only": horizons,
        "limitations": [
            "Repeated snapshots within one contract are correlated; directional accuracy uses only the latest directional call per contract.",
            "Brier scores are observation-level diagnostics and remain clustered by contract.",
            "The holdout is chronological by contract and is not a substitute for a large independent sample.",
            "No fee-adjusted execution return is calculated because fills, fee schedule, and executable bid/ask history are not archived here.",
            "Volatility-regime results require a separate preregistered analysis; this report does not fit thresholds or calibrate probabilities.",
        ],
    }
