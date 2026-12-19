"""Leakage-safe evaluation of persisted settlement-win-radar snapshots.

This module scores forecasts that were actually stored at prediction time. It is
not a raw-tick historical replay: missing BRTI ticks cannot be reconstructed
from the snapshot ledger.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable


OFFICIAL_TICKER_PREFIX = "KXBTC15M"
OFFICIAL_SETTLEMENT_SOURCE = "KALSHI_VERIFIED"
MAX_CONTRACT_CLOCK_SKEW_SECONDS = 1.0
CONTRACT_TICKER_PATTERN = re.compile(r"^KXBTC15M-(\d{2}[A-Z]{3}\d{2}\d{4})-(\d{2})$")
CHECKPOINT_WINDOWS = {
    "10m": (540.0, 660.0),
    "7m": (360.0, 480.0),
    "5m": (240.0, 360.0),
    "1m": (0.0, 120.0),
}


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _ticker_close_timestamp(ticker: str) -> float | None:
    """Derive the scheduled UTC close from the official 15-minute ticker.

    Kalshi KXBTC15M tickers encode the UTC opening minute as YYMMMDDHHMM;
    the contract closes exactly 15 minutes later. Malformed or impossible
    ticker timestamps are rejected rather than inferred from observation data.
    """
    match = CONTRACT_TICKER_PATTERN.fullmatch(str(ticker or ""))
    if match is None:
        return None
    try:
        opened = datetime.strptime(match.group(1), "%y%b%d%H%M").replace(
            tzinfo=timezone.utc
        )
    except (TypeError, ValueError, OverflowError):
        return None
    # The ticker minute is authoritative; it need not align to a wall-clock
    # quarter-hour boundary.
    return (opened + timedelta(minutes=15)).timestamp()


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
    # Production rows derive close time from the canonical ticker. Explicit
    # close timestamps support deterministic fixtures and face the same guard.
    explicit_close = row.get("contract_close_ts")
    if explicit_close is not None:
        if not _finite(explicit_close):
            return None
        close_ts = float(explicit_close)
    else:
        close_ts = _ticker_close_timestamp(ticker)
    if close_ts is None or not _finite(close_ts):
        return None
    brti = float(row["brti_price"])
    up = float(row["up_probability"])
    down = float(row["down_probability"])
    if (
        epoch <= 0 or remaining < 0 or remaining > 900.0
        or strike <= 0 or brti <= 0 or close_ts <= epoch
        or abs((epoch + remaining) - close_ts) > MAX_CONTRACT_CLOCK_SKEW_SECONDS
    ):
        return None
    if not (0.0 <= up <= 1.0 and 0.0 <= down <= 1.0
            and abs(up + down - 1.0) <= 0.002):
        return None
    return {
        "contract_ticker": ticker,
        "epoch_ts": epoch,
        "seconds_remaining": remaining,
        "contract_close_ts": close_ts,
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


def _shadow_signal_from_payload(row: dict) -> str | None:
    payload = row.get("payload")
    if isinstance(payload, str):
        try:
            import json
            payload = json.loads(payload)
        except (TypeError, ValueError):
            return None
    if not isinstance(payload, dict):
        return None
    shadow = payload.get("intelligence_shadow")
    if not isinstance(shadow, dict):
        return None
    if shadow.get("status") != "SHADOW_DIRECTIONAL":
        return None
    signal = str(shadow.get("signal") or "").upper()
    return signal if signal in ("UP", "DOWN") else None


def _score_shadow_cohort(rows: list[dict], signal_getter) -> dict:
    by_contract: dict[str, list[dict]] = defaultdict(list)
    calls = []
    for row in rows:
        by_contract[row["contract_ticker"]].append(row)
        signal = signal_getter(row)
        if signal in ("UP", "DOWN"):
            calls.append(int(signal == row["actual_outcome"]))

    latest = []
    for contract_rows in by_contract.values():
        contract_rows.sort(key=lambda item: item["epoch_ts"])
        latest_row = next(
            (row for row in reversed(contract_rows)
             if signal_getter(row) in ("UP", "DOWN")),
            None,
        )
        if latest_row is not None:
            latest.append(int(signal_getter(latest_row) == latest_row["actual_outcome"]))

    total = len(rows)
    return {
        "observations": total,
        "contracts": len(by_contract),
        "directional_calls": len(calls),
        "coverage_pct": round(len(calls) / total * 100.0, 2) if total else None,
        "directional_accuracy_pct": round(sum(calls) / len(calls) * 100.0, 2) if calls else None,
        "contracts_with_directional_call": len(latest),
        "latest_directional_accuracy_pct": round(sum(latest) / len(latest) * 100.0, 2) if latest else None,
    }


def evaluate_settlement_win_radar_shadow(
    rows: Iterable[dict], holdout_fraction: float = 0.20
) -> dict:
    """Compare shadow direction with baseline on the exact same verified cohort.

    Shadow reports must have been persisted at prediction time. No component is
    reconstructed from later observations, and proxy settlements are excluded.
    Probabilistic scores remain the baseline's responsibility: shadow alignment
    is deliberately not interpreted as a calibrated probability.
    """
    rows = list(rows)
    baseline_report = evaluate_settlement_win_radar(rows, holdout_fraction)
    accepted = []
    rejected_shadow = 0
    for raw in rows:
        normalised = _normalise_row(raw)
        if normalised is None:
            continue
        shadow_signal = _shadow_signal_from_payload(raw)
        if shadow_signal is None:
            rejected_shadow += 1
        # Retain every verified baseline observation in the comparison cohort.
        # Missing/WAIT shadow results count against coverage, not accuracy.
        accepted.append({**normalised, "_shadow_signal": shadow_signal})

    # Keep only contracts with one verified outcome, matching the baseline guard.
    outcomes: dict[str, set[str]] = defaultdict(set)
    for row in accepted:
        outcomes[row["contract_ticker"]].add(row["actual_outcome"])
    conflicted = {ticker for ticker, values in outcomes.items() if len(values) != 1}
    accepted = [row for row in accepted if row["contract_ticker"] not in conflicted]

    baseline_cohort = _score_shadow_cohort(accepted, lambda row: row["signal"])
    shadow_cohort = _score_shadow_cohort(accepted, lambda row: row["_shadow_signal"])

    ordered_contracts = sorted(
        {row["contract_ticker"] for row in accepted},
        key=lambda ticker: (
            min(row["epoch_ts"] for row in accepted if row["contract_ticker"] == ticker),
            ticker,
        ),
    )
    if len(ordered_contracts) >= 2:
        holdout_count = max(1, math.ceil(len(ordered_contracts) * float(holdout_fraction)))
        holdout_tickers = set(ordered_contracts[-holdout_count:])
        train_tickers = set(ordered_contracts[:-holdout_count])
        split_status = "CHRONOLOGICAL_HOLDOUT_AVAILABLE"
    else:
        holdout_tickers = set()
        train_tickers = set(ordered_contracts)
        split_status = "INSUFFICIENT_CONTRACTS_FOR_HOLDOUT"

    def partition(tickers: set[str]) -> dict:
        subset = [row for row in accepted if row["contract_ticker"] in tickers]
        return {
            "baseline": _score_shadow_cohort(subset, lambda row: row["signal"]),
            "shadow": _score_shadow_cohort(subset, lambda row: row["_shadow_signal"]),
        }

    checkpoints = {}
    for name, (low, high) in CHECKPOINT_WINDOWS.items():
        subset = [
            row for row in accepted
            if low <= row["seconds_remaining"] <= high
        ]
        checkpoints[name] = {
            "baseline": _score_shadow_cohort(subset, lambda row: row["signal"]),
            "shadow": _score_shadow_cohort(subset, lambda row: row["_shadow_signal"]),
        }

    return {
        "evaluation_type": "PERSISTED_SHADOW_VS_BASELINE_DIRECTIONAL_COMPARISON",
        "settlement_source": OFFICIAL_SETTLEMENT_SOURCE,
        "baseline_probability_evaluation": baseline_report,
        "comparison_cohort_observations": len(accepted),
        "shadow_directional_observations": sum(1 for row in accepted if row["_shadow_signal"] in ("UP", "DOWN")),
        "shadow_missing_or_wait_observations": rejected_shadow,
        "independent_shadow_contracts": len(ordered_contracts),
        "split_status": split_status,
        "all_same_cohort": {
            "baseline": baseline_cohort,
            "shadow": shadow_cohort,
        },
        "train": partition(train_tickers),
        "holdout": partition(holdout_tickers),
        "checkpoint_same_cohort": checkpoints,
        "holdout_contracts": sorted(holdout_tickers),
        "train_contracts": sorted(train_tickers),
        "limitations": [
            "Only persisted shadow reports and KALSHI_VERIFIED outcomes are scored.",
            "Baseline and shadow directional accuracy use exactly the same observation cohort.",
            "Coverage is reported separately; WAIT and missing shadow reports are not directional calls.",
            "Shadow alignment is not a calibrated probability; no shadow Brier score is reported.",
            "This is stored-snapshot scoring, not raw-tick historical replay.",
        ],
    }



def _family_vote_cohort(row: dict) -> tuple[str, int, int, int]:
    """Classify persisted independent family votes without rebuilding evidence."""
    payload = row.get("payload")
    if isinstance(payload, str):
        try:
            import json
            payload = json.loads(payload)
        except (TypeError, ValueError):
            payload = None
    shadow = payload.get("intelligence_shadow") if isinstance(payload, dict) else None
    votes = shadow.get("component_votes") if isinstance(shadow, dict) else None
    if not isinstance(votes, dict):
        return "INSUFFICIENT", 0, 0, 0
    values = [
        str(value or "").upper()
        for key, value in votes.items()
        if str(key).startswith("family_")
    ]
    up = sum(value == "UP" for value in values)
    down = sum(value == "DOWN" for value in values)
    qualified = up + down
    if qualified < 2:
        cohort = "INSUFFICIENT"
    elif up and down:
        cohort = "CONFLICT"
    elif up:
        cohort = "UP_ALIGNED"
    elif down:
        cohort = "DOWN_ALIGNED"
    else:
        cohort = "INSUFFICIENT"
    return cohort, up, down, qualified


def _arbitration_signal(row: dict) -> tuple[str, str]:
    """Conflict -> baseline; insufficient families -> WAIT; aligned -> shadow."""
    cohort, _, _, _ = _family_vote_cohort(row)
    if cohort == "CONFLICT":
        return str(row.get("signal") or "WAIT").upper(), cohort
    if cohort == "INSUFFICIENT":
        return "WAIT", cohort
    shadow = _shadow_signal_from_payload(row)
    if shadow not in ("UP", "DOWN"):
        return "WAIT", cohort
    return shadow, cohort


def _score_checkpoint_policy(rows: list[dict], signal_getter) -> dict:
    calls = [
        signal_getter(row) for row in rows
    ]
    calls = [signal for signal in calls if signal in ("UP", "DOWN")]
    correct = [
        int(signal == row["actual_outcome"])
        for row in rows
        for signal in [signal_getter(row)]
        if signal in ("UP", "DOWN")
    ]
    return {
        "contracts": len(rows),
        "directional_calls": len(calls),
        "waits": len(rows) - len(calls),
        "coverage_pct": round(len(calls) / len(rows) * 100.0, 2) if rows else None,
        "directional_accuracy_pct": round(sum(correct) / len(correct) * 100.0, 2) if correct else None,
    }

def _score_common_directional_calls(rows: list[dict], baseline_getter, arbitration_getter) -> dict:
    """Compare accuracy only where both policies make a directional call."""
    paired = [
        (baseline_getter(row), arbitration_getter(row), row["actual_outcome"])
        for row in rows
    ]
    paired = [
        item for item in paired
        if item[0] in ("UP", "DOWN") and item[1] in ("UP", "DOWN")
    ]
    if not paired:
        return {
            "common_directional_calls": 0,
            "baseline_accuracy_pct": None,
            "arbitration_accuracy_pct": None,
            "accuracy_delta_percentage_points": None,
            "baseline_correct": 0,
            "arbitration_correct": 0,
        }
    baseline_correct = sum(int(baseline == outcome) for baseline, _, outcome in paired)
    arbitration_correct = sum(int(arbitration == outcome) for _, arbitration, outcome in paired)
    baseline_accuracy = baseline_correct / len(paired) * 100.0
    arbitration_accuracy = arbitration_correct / len(paired) * 100.0
    return {
        "common_directional_calls": len(paired),
        "baseline_accuracy_pct": round(baseline_accuracy, 2),
        "arbitration_accuracy_pct": round(arbitration_accuracy, 2),
        "accuracy_delta_percentage_points": round(arbitration_accuracy - baseline_accuracy, 2),
        "baseline_correct": baseline_correct,
        "arbitration_correct": arbitration_correct,
    }


def evaluate_settlement_win_radar_arbitration(
    rows: Iterable[dict], holdout_fraction: float = 0.20
) -> dict:
    """Evaluate checkpoint arbitration on one persisted observation per contract.

    The policy is intentionally diagnostic: conflicting family votes fall back
    to the stored baseline signal; fewer than two independent family votes
    produce WAIT; unanimous directional family votes use the persisted shadow
    signal. It never changes live decision behavior.
    """
    if not _finite(holdout_fraction) or not 0.0 < float(holdout_fraction) < 1.0:
        raise ValueError("holdout_fraction must be greater than 0 and less than 1")

    accepted = []
    rejected = 0
    for raw in rows:
        normalised = _normalise_row(raw)
        if normalised is None:
            rejected += 1
            continue
        item = dict(normalised)
        payload = raw.get("payload")
        if isinstance(payload, str):
            try:
                import json
                payload = json.loads(payload)
            except (TypeError, ValueError):
                payload = None
        item["payload"] = payload if isinstance(payload, dict) else {}
        accepted.append(item)

    outcomes: dict[str, set[str]] = defaultdict(set)
    for row in accepted:
        outcomes[row["contract_ticker"]].add(row["actual_outcome"])
    conflicted = {ticker for ticker, values in outcomes.items() if len(values) != 1}
    rejected += sum(1 for row in accepted if row["contract_ticker"] in conflicted)
    accepted = [row for row in accepted if row["contract_ticker"] not in conflicted]

    by_contract: dict[str, list[dict]] = defaultdict(list)
    for row in accepted:
        by_contract[row["contract_ticker"]].append(row)
    ordered = sorted(
        by_contract,
        key=lambda ticker: (min(r["epoch_ts"] for r in by_contract[ticker]), ticker),
    )
    if len(ordered) >= 2:
        holdout_count = max(1, math.ceil(len(ordered) * float(holdout_fraction)))
        holdout_tickers = set(ordered[-holdout_count:])
        train_tickers = set(ordered[:-holdout_count])
        split_status = "CHRONOLOGICAL_HOLDOUT_AVAILABLE"
    else:
        holdout_tickers = set()
        train_tickers = set(ordered)
        split_status = "INSUFFICIENT_CONTRACTS_FOR_HOLDOUT"

    checkpoint_reports = {}
    for name, (low, high) in CHECKPOINT_WINDOWS.items():
        target = {"10m": 600.0, "7m": 420.0, "5m": 300.0, "1m": 60.0}[name]
        selected = []
        for ticker, contract_rows in by_contract.items():
            candidates = [r for r in contract_rows if low <= r["seconds_remaining"] <= high]
            if candidates:
                selected.append(min(
                    candidates,
                    key=lambda r: (abs(r["seconds_remaining"] - target), -r["epoch_ts"]),
                ))
        def report_for(subset: list[dict]) -> dict:
            cohorts = {"CONFLICT": 0, "INSUFFICIENT": 0, "UP_ALIGNED": 0, "DOWN_ALIGNED": 0}
            for row in subset:
                _, cohort = _arbitration_signal(row)
                cohorts[cohort] = cohorts.get(cohort, 0) + 1
            baseline_getter = lambda row: row["signal"]
            arbitration_getter = lambda row: _arbitration_signal(row)[0]
            return {
                "contracts": len(subset),
                "baseline": _score_checkpoint_policy(subset, baseline_getter),
                "arbitration": _score_checkpoint_policy(subset, arbitration_getter),
                "common_directional_comparison": _score_common_directional_calls(
                    subset, baseline_getter, arbitration_getter
                ),
                "family_cohorts": cohorts,
            }
        train = [r for r in selected if r["contract_ticker"] in train_tickers]
        holdout = [r for r in selected if r["contract_ticker"] in holdout_tickers]
        checkpoint_reports[name] = {
            "all": report_for(selected),
            "train": report_for(train),
            "holdout": report_for(holdout),
        }

    return {
        "evaluation_type": "CHECKPOINT_FAMILY_ARBITRATION_DIAGNOSTIC",
        "settlement_source": OFFICIAL_SETTLEMENT_SOURCE,
        "accepted_observations": len(accepted),
        "rejected_observations": rejected,
        "independent_contracts": len(ordered),
        "split_status": split_status,
        "holdout_contracts": sorted(holdout_tickers),
        "train_contracts": sorted(train_tickers),
        "checkpoint_metrics": checkpoint_reports,
        "policy": {
            "conflicting_families": "USE_STORED_BASELINE_SIGNAL",
            "fewer_than_two_directional_families": "WAIT",
            "unanimous_directional_families": "USE_PERSISTED_SHADOW_SIGNAL",
            "probability_calibration": "NOT_APPLICABLE_SHADOW_IS_NOT_A_PROBABILITY",
        },
        "limitations": [
            "One nearest-to-target persisted READY observation per contract and checkpoint.",
            "Only official KALSHI_VERIFIED settlements are accepted.",
            "Family votes are read from persisted shadow payload; no later evidence is reconstructed.",
            "This is a diagnostic policy comparison and does not change live decisions.",
            "Small checkpoint holdouts are descriptive and require broader historical validation.",
        ],
    }
