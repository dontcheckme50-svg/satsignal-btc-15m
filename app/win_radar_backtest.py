"""Leakage-safe evaluation of persisted settlement-win-radar snapshots.

This module scores forecasts that were actually stored at prediction time. It is
not a raw-tick historical replay: missing BRTI ticks cannot be reconstructed
from the snapshot ledger.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Iterable


OFFICIAL_TICKER_PREFIX = "KXBTC15M"
OFFICIAL_SETTLEMENT_SOURCE = "KALSHI_VERIFIED"
CHECKPOINT_WINDOWS = {
    "10m": (540.0, 660.0),
    "5m": (240.0, 360.0),
    "1m": (0.0, 120.0),
}


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _normalise_row(row: dict) -> dict | None:
    """Return a validated official settled observation, else None."""
    if not isinstance(row, dict):
        return None
    ticker = str(row.get("contract_ticker") or "")
    if not ticker.startswith(OFFICIAL_TICKER_PREFIX):
        return None
    source = str(row.get("settlement_source") or "")
    if source != OFFICIAL_SETTLEMENT_SOURCE:
        return None
    if str(row.get("status") or "") != "READY":
        return None
    if row.get("settled") not in (1, True, "1", "true", "TRUE"):
        return None
    outcome = str(row.get("actual_outcome") or "").upper()
    if outcome not in ("UP", "DOWN"):
        return None
    signal = str(row.get("signal") or "").upper()
    if signal not in ("UP", "DOWN", "WAIT"):
        return None

    numeric_fields = ("epoch_ts", "seconds_remaining", "strike_price",
                      "brti_price", "up_probability", "down_probability")
    if not all(_finite(row.get(field)) for field in numeric_fields):
        return None
    epoch = float(row["epoch_ts"])
    remaining = float(row["seconds_remaining"])
    strike = float(row["strike_price"])
    brti = float(row["brti_price"])
    up = float(row["up_probability"])
    down = float(row["down_probability"])
    if epoch <= 0 or remaining < 0 or strike <= 0 or brti <= 0:
        return None
    if not (0.0 <= up <= 1.0 and 0.0 <= down <= 1.0
            and abs(up + down - 1.0) <= 0.002):
        return None
    return {
        "contract_ticker": ticker,
        "epoch_ts": epoch,
        "seconds_remaining": remaining,
        "strike_price": strike,
        "brti_price": brti,
        "up_probability": up,
        "down_probability": down,
        "signal": signal,
        "actual_outcome": outcome,
    }


def _score(rows: list[dict]) -> dict:
    if not rows:
        return {
            "observations": 0,
            "contracts": 0,
            "brier_score": None,
            "directional_calls": 0,
            "directional_accuracy_pct": None,
        }

    by_contract: dict[str, list[dict]] = defaultdict(list)
    observation_briers = []
    directional_correct = []
    for row in rows:
        by_contract[row["contract_ticker"]].append(row)
        actual_up = 1.0 if row["actual_outcome"] == "UP" else 0.0
        observation_briers.append((row["up_probability"] - actual_up) ** 2)
        if row["signal"] in ("UP", "DOWN"):
            directional_correct.append(int(row["signal"] == row["actual_outcome"]))

    # Equal-weight each contract, regardless of how many snapshots it has.
    contract_briers = []
    latest_directional = []
    for contract_rows in by_contract.values():
        contract_rows.sort(key=lambda item: item["epoch_ts"])
        contract_briers.append(sum(
            (row["up_probability"] -
             (1.0 if row["actual_outcome"] == "UP" else 0.0)) ** 2
            for row in contract_rows
        ) / len(contract_rows))
        latest = next(
            (row for row in reversed(contract_rows)
             if row["signal"] in ("UP", "DOWN")),
            None,
        )
        if latest is not None:
            latest_directional.append(
                int(latest["signal"] == latest["actual_outcome"])
            )

    return {
        "observations": len(rows),
        "contracts": len(by_contract),
        "observation_brier_score": round(sum(observation_briers) / len(observation_briers), 6),
        "contract_mean_brier_score": round(sum(contract_briers) / len(contract_briers), 6),
        "directional_calls": len(directional_correct),
        "directional_accuracy_pct": (
            round(sum(directional_correct) / len(directional_correct) * 100, 2)
            if directional_correct else None
        ),
        "contracts_with_directional_call": len(latest_directional),
        "latest_directional_accuracy_pct": (
            round(sum(latest_directional) / len(latest_directional) * 100, 2)
            if latest_directional else None
        ),
    }


def evaluate_settlement_win_radar(rows: Iterable[dict], holdout_fraction: float = 0.20) -> dict:
    """Score stored forecasts, with a chronological contract-level holdout.

    All observations for a contract stay in the same partition. The newest
    contracts form the holdout; no observation-row random split is performed.
    Only KALSHI_VERIFIED settlements are accepted. Spot proxies are excluded.
    """
    if not _finite(holdout_fraction) or not 0.0 < float(holdout_fraction) < 1.0:
        raise ValueError("holdout_fraction must be greater than 0 and less than 1")

    accepted = []
    rejected_rows = 0
    for raw in rows:
        row = _normalise_row(raw)
        if row is None:
            rejected_rows += 1
        else:
            accepted.append(row)

    # A ticker must resolve to exactly one verified outcome. Conflicting
    # outcomes indicate corrupted settlement provenance; exclude that contract.
    outcomes_by_contract: dict[str, set[str]] = defaultdict(set)
    for row in accepted:
        outcomes_by_contract[row["contract_ticker"]].add(row["actual_outcome"])
    conflicted = {
        ticker for ticker, outcomes in outcomes_by_contract.items()
        if len(outcomes) != 1
    }
    if conflicted:
        rejected_rows += sum(
            1 for row in accepted if row["contract_ticker"] in conflicted
        )
        accepted = [
            row for row in accepted
            if row["contract_ticker"] not in conflicted
        ]

    by_contract: dict[str, list[dict]] = defaultdict(list)
    for row in accepted:
        by_contract[row["contract_ticker"]].append(row)

    # Order by each contract's first recorded forecast time. All rows for a
    # contract remain together, so later observations cannot leak into train.
    contract_order = sorted(
        by_contract,
        key=lambda ticker: (
            min(row["epoch_ts"] for row in by_contract[ticker]), ticker
        ),
    )
    if len(contract_order) >= 2:
        holdout_count = max(1, math.ceil(len(contract_order) * float(holdout_fraction)))
        holdout_tickers = set(contract_order[-holdout_count:])
        train_tickers = set(contract_order[:-holdout_count])
        split_status = "CHRONOLOGICAL_HOLDOUT_AVAILABLE"
    else:
        holdout_tickers = set()
        train_tickers = set(contract_order)
        split_status = "INSUFFICIENT_CONTRACTS_FOR_HOLDOUT"

    train_rows = [row for row in accepted if row["contract_ticker"] in train_tickers]
    holdout_rows = [row for row in accepted if row["contract_ticker"] in holdout_tickers]

    checkpoints = {}
    for name, (low, high) in CHECKPOINT_WINDOWS.items():
        subset = [
            row for row in accepted
            if low <= row["seconds_remaining"] <= high
        ]
        checkpoints[name] = _score(subset)

    return {
        "evaluation_type": "STORED_SNAPSHOT_SETTLEMENT_SCORING",
        "historical_tick_replay": False,
        "settlement_source": OFFICIAL_SETTLEMENT_SOURCE,
        "accepted_observations": len(accepted),
        "rejected_observations": rejected_rows,
        "independent_contracts": len(contract_order),
        "split_status": split_status,
        "train": _score(train_rows),
        "holdout": _score(holdout_rows),
        "checkpoint_contract_metrics": checkpoints,
        "holdout_contracts": sorted(holdout_tickers),
        "train_contracts": sorted(train_tickers),
        "calibration_status": (
            "NOT_FITTED_INSUFFICIENT_CONTRACTS"
            if len(contract_order) < 30
            else "ELIGIBLE_FOR_SEPARATE_CALIBRATION_REVIEW_NOT_FITTED"
        ),
        "limitations": [
            "Scores only persisted READY snapshots; it cannot reconstruct missing observations.",
            "Raw official BRTI tick history is not archived by this ledger.",
            "Holdout scores are descriptive until a sufficiently large independent sample exists.",
            "WAIT forecasts are included in Brier scoring but excluded from directional accuracy.",
        ],
    }
