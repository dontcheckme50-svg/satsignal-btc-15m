"""Research-only combined BRTI leadership reliability replay.

This module reuses the validated stored-snapshot replay's normalisation,
checkpoint selection, and scoring helpers. It does not import production
orchestrator code and does not change any production decision.
"""
from __future__ import annotations

import math
from typing import Iterable

from app.brti_settlement_leadership_replay import (
    CHECKPOINTS,
    _evaluate_checkpoint,
    _normalise,
    _score,
)

GROUPS = ("STRONG", "WEAK", "UNSTABLE", "CONFLICTING")
VALID_TRENDS = {"STRENGTHENING", "WEAKENING", "SIDE_CHANGED", "UNCHANGED", "BUILDING_HISTORY"}


def classify_leadership(row: dict) -> str | None:
    """Classify a directional observation using fixed existing feature bands.

    None means a required feature is unavailable, so the row is not silently
    forced into a quality bucket. Boundaries reuse the existing replay's
    cushion/persistence buckets and side-change/trend categories.
    """
    try:
        cushion = float(row["lead_cushion_ratio"])
        persistence = float(row["side_persistence_seconds"])
        changes = float(row["side_changes"])
        trend = row["lead_trend"]
    except (KeyError, TypeError, ValueError, OverflowError):
        return None

    if not all(math.isfinite(value) for value in (cushion, persistence, changes)):
        return None
    if cushion < 0 or persistence < 0 or changes < 0 or trend not in VALID_TRENDS:
        return None
    if row.get("leader") not in ("UP", "DOWN"):
        return None

    # A side flip or at least three observed changes is unstable regardless
    # of the current distance from strike.
    if changes >= 3 or trend == "SIDE_CHANGED":
        return "UNSTABLE"

    # Strong requires agreement across distance, persistence, low churn,
    # and a non-weakening trend.
    if (
        cushion >= 1.0
        and persistence >= 300.0
        and changes <= 1
        and trend in ("STRENGTHENING", "UNCHANGED")
    ):
        return "STRONG"

    # Weak requires both a small cushion and short persistence, plus either
    # weakening trend or at least two observed side changes.
    if cushion < 0.5 and persistence < 180.0 and (
        trend == "WEAKENING" or changes >= 2
    ):
        return "WEAK"

    # Remaining valid observations do not show a coherent strong or weak
    # pattern. Keep them visible as mixed/conflicting rather than overstate.
    return "CONFLICTING"


def _combined_split(rows: list[dict]) -> dict:
    baseline = _score(rows)
    baseline_accuracy = baseline["directional_accuracy_pct"]
    classified: dict[str, list[dict]] = {group: [] for group in GROUPS}
    unclassified = 0

    for row in rows:
        # WAIT/AT_STRIKE rows are not directional baseline calls; keep them
        # out of both the classified-call numerator and unclassified count.
        if row.get("leader") not in ("UP", "DOWN"):
            continue
        group = classify_leadership(row)
        if group is None:
            unclassified += 1
        else:
            classified[group].append(row)

    groups = {}
    for group in GROUPS:
        score = _score(classified[group])
        accuracy = score["directional_accuracy_pct"]
        score["accuracy_delta_vs_baseline_pp"] = (
            round(accuracy - baseline_accuracy, 2)
            if accuracy is not None and baseline_accuracy is not None
            else None
        )
        groups[group] = score

    classified_calls = sum(item["directional_calls"] for item in groups.values())
    total_calls = baseline["directional_calls"]
    return {
        "baseline": baseline,
        "groups": groups,
        "unclassified_rows": unclassified,
        "classified_directional_calls": classified_calls,
        "classification_coverage_pct": (
            round(classified_calls / total_calls * 100.0, 2)
            if total_calls else None
        ),
    }


def evaluate_combined_brti_leadership_replay(
    rows: Iterable[dict], holdout_fraction: float = 0.20
) -> dict:
    """Evaluate combined fixed leadership groups on all/train/holdout splits."""
    if not math.isfinite(float(holdout_fraction)) or not 0.0 < float(holdout_fraction) < 1.0:
        raise ValueError("holdout_fraction must be greater than 0 and less than 1")

    grouped, rejected = _normalise(rows)
    ordered = sorted(grouped, key=lambda ticker: (grouped[ticker][0]["epoch_ts"], ticker))
    if len(ordered) >= 2:
        holdout_count = max(1, math.ceil(len(ordered) * float(holdout_fraction)))
        holdout = set(ordered[-holdout_count:])
        train = set(ordered[:-holdout_count])
        split_status = "CHRONOLOGICAL_CONTRACT_HOLDOUT"
    else:
        holdout, train = set(), set(ordered)
        split_status = "INSUFFICIENT_CONTRACTS_FOR_HOLDOUT"

    checkpoint_results = {}
    for name, target in CHECKPOINTS.items():
        checkpoint_rows = []
        for ticker in ordered:
            result = _evaluate_checkpoint(grouped[ticker], target)
            if result is not None:
                result["contract_ticker"] = ticker
                checkpoint_rows.append(result)

        train_rows = [row for row in checkpoint_rows if row["contract_ticker"] in train]
        holdout_rows = [row for row in checkpoint_rows if row["contract_ticker"] in holdout]
        checkpoint_results[name] = {
            "all": _combined_split(checkpoint_rows),
            "train": _combined_split(train_rows),
            "holdout": _combined_split(holdout_rows),
        }

    return {
        "evaluation_type": "STORED_SNAPSHOT_COMBINED_BRTI_LEADERSHIP_RELIABILITY_REPLAY",
        "research_only": True,
        "production_behavior_changed": False,
        "settlement_source": "KALSHI_VERIFIED",
        "historical_tick_replay": False,
        "accepted_contracts": len(grouped),
        "accepted_snapshots": sum(len(items) for items in grouped.values()),
        "rejected_snapshots_or_contract_rows": rejected,
        "split_status": split_status,
        "train_contracts": len(train),
        "holdout_contracts": len(holdout),
        "classification_method": "FIXED_RULES_REUSING_EXISTING_FEATURE_BUCKET_BOUNDARIES",
        "classification_rules": {
            "UNSTABLE": "side_changes >= 3 OR lead_trend == SIDE_CHANGED",
            "STRONG": "cushion >= 1.00 AND persistence >= 300s AND side_changes <= 1 AND trend in STRENGTHENING/UNCHANGED",
            "WEAK": "cushion < 0.50 AND persistence < 180s AND (trend == WEAKENING OR side_changes >= 2)",
            "CONFLICTING": "valid directional rows not meeting the fixed STRONG, WEAK, or UNSTABLE rules",
            "UNCLASSIFIED": "one or more required features unavailable or invalid",
        },
        "checkpoint_metrics": checkpoint_results,
        "freshness_validation": {
            "status": "NOT_TESTED",
            "reason": "Stored observations do not contain official BRTI source tick timestamps or feed age. This replay cannot validate live feed freshness.",
        },
        "interpretation_limits": [
            "This is a stored-snapshot path replay, not raw-tick replay; intra-snapshot side flips are invisible.",
            "Checkpoint selection uses only observations at or before the checkpoint; later observations are excluded.",
            "The leader is official BRTI side-of-strike, not an independent prediction.",
            "Feature groups are descriptive conditional slices of the same BRTI baseline, not independent predictions or causal effects.",
            "Fixed rules reuse existing feature bucket boundaries and are not fitted on the holdout.",
            "Small group counts and overlapping Wilson intervals do not establish reliable differences.",
            "Source-tick freshness is NOT_TESTED.",
            "No probabilities, trade authorizations, threshold tuning, or production decisions are produced.",
        ],
    }
