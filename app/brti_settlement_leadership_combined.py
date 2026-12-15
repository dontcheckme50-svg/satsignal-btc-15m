"""Research-only combined BRTI leadership reliability replay.

This module reuses the validated stored-snapshot replay's normalisation,
checkpoint selection, and scoring helpers. It does not import production
orchestrator code and does not change any production decision.
"""
from __future__ import annotations

import math
import random
import statistics
from bisect import bisect_left, bisect_right
from typing import Iterable

from app.brti_settlement_leadership_replay import (
    CHECKPOINTS,
    _evaluate_checkpoint,
    _normalise,
    _score,
)

GROUPS = ("STRONG", "WEAK", "UNSTABLE", "CONFLICTING", "CHECKPOINT_LIMITED")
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

    # At the 10m checkpoint, elapsed contract time is at most 300s.
    # A 300s same-side persistence requirement therefore cannot be met by
    # the observed path at that checkpoint. Keep otherwise-strong observations
    # in a separate bucket rather than mislabeling them as conflicting.
    elapsed = None
    if _finite_number(row.get("seconds_remaining")):
        elapsed = 900.0 - float(row["seconds_remaining"])
    if (
        cushion >= 1.0
        and persistence < 300.0
        and changes <= 1
        and trend in ("STRENGTHENING", "UNCHANGED")
        and elapsed is not None
        and elapsed <= 300.0
    ):
        return "CHECKPOINT_LIMITED"

    # Remaining valid observations do not show a coherent strong or weak
    # pattern. Keep them visible as mixed/conflicting rather than overstate.
    return "CONFLICTING"


def _finite_number(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def audit_strong_leadership_gates(rows: list[dict]) -> dict:
    """Describe which fixed STRONG conditions are available at each checkpoint.

    Gate counts are independent; the funnel is sequential and uses the same
    fixed thresholds as classify_leadership. This is diagnostic only and does
    not fit or change thresholds.
    """
    directional = [row for row in rows if row.get("leader") in ("UP", "DOWN")]
    valid = []
    invalid = 0
    for row in directional:
        try:
            cushion = float(row["lead_cushion_ratio"])
            persistence = float(row["side_persistence_seconds"])
            changes = float(row["side_changes"])
            trend = row["lead_trend"]
        except (KeyError, TypeError, ValueError, OverflowError):
            invalid += 1
            continue
        if (
            not all(math.isfinite(value) for value in (cushion, persistence, changes))
            or cushion < 0 or persistence < 0 or changes < 0
            or trend not in VALID_TRENDS
        ):
            invalid += 1
            continue
        valid.append((row, {
            "cushion_gte_1": cushion >= 1.0,
            "persistence_gte_300s": persistence >= 300.0,
            "side_changes_lte_1": changes <= 1,
            "trend_supportive": trend in ("STRENGTHENING", "UNCHANGED"),
        }))

    gate_order = (
        "cushion_gte_1",
        "persistence_gte_300s",
        "side_changes_lte_1",
        "trend_supportive",
    )
    independent = {}
    for gate in gate_order:
        selected = [row for row, gates in valid if gates[gate]]
        score = _score(selected)
        independent[gate] = {
            "directional_calls": score["directional_calls"],
            "accuracy_pct": score["directional_accuracy_pct"],
            "accuracy_ci_95_pct": score["accuracy_ci_95_pct"],
        }

    funnel = {}
    selected = list(valid)
    for gate in gate_order:
        selected = [(row, gates) for row, gates in selected if gates[gate]]
        score = _score([row for row, _ in selected])
        funnel["after_" + gate] = {
            "directional_calls": score["directional_calls"],
            "accuracy_pct": score["directional_accuracy_pct"],
            "accuracy_ci_95_pct": score["accuracy_ci_95_pct"],
        }

    persistence_values = [float(row["side_persistence_seconds"]) for row, _ in valid]
    elapsed_values = [
        900.0 - float(row["seconds_remaining"])
        for row, _ in valid
        if _finite_number(row.get("seconds_remaining"))
    ]
    persistence_buckets = {
        "<60s": sum(value < 60.0 for value in persistence_values),
        "60-<180s": sum(60.0 <= value < 180.0 for value in persistence_values),
        "180-<300s": sum(180.0 <= value < 300.0 for value in persistence_values),
        ">=300s": sum(value >= 300.0 for value in persistence_values),
    }

    def distribution(values):
        ordered_values = sorted(values)
        return {
            "count": len(ordered_values),
            "min": round(ordered_values[0], 2) if ordered_values else None,
            "median": round(statistics.median(ordered_values), 2) if ordered_values else None,
            "max": round(ordered_values[-1], 2) if ordered_values else None,
        }

    persistence_elapsed_pairs = [
        (float(row["side_persistence_seconds"]), 900.0 - float(row["seconds_remaining"]))
        for row, _ in valid
        if _finite_number(row.get("seconds_remaining"))
    ]

    return {
        "method": "FIXED_STRONG_RULE_GATE_AUDIT_NO_THRESHOLD_FITTING",
        "directional_rows": len(directional),
        "feature_valid_rows": len(valid),
        "feature_invalid_rows": invalid,
        "independent_gate_passes": independent,
        "sequential_funnel": funnel,
        "persistence_diagnostics": {
            "persistence_seconds": distribution(persistence_values),
            "persistence_buckets": persistence_buckets,
            "elapsed_since_contract_open_seconds": distribution(elapsed_values),
            "persistence_exceeds_elapsed_rows": sum(
                persistence > elapsed + 0.01
                for persistence, elapsed in persistence_elapsed_pairs
            ),
            "persistence_ratio": _persistence_ratio_diagnostics(valid),
            "note": "Elapsed time is derived from the 15-minute contract duration and checkpoint seconds_remaining. It is an upper bound on possible observed same-side persistence; stored-snapshot cadence can make actual persistence shorter.",
        },
    }


def _persistence_ratio_diagnostics(valid_rows: list[tuple[dict, dict]]) -> dict:
    """Describe persistence/elapsed ratios without selecting a threshold.

    Ratios are calculated per observation. This is descriptive research only:
    no ratio cutoff is fitted, selected, or applied to classification.
    """
    observations = []
    for row, _ in valid_rows:
        if not _finite_number(row.get("seconds_remaining")):
            continue
        elapsed = 900.0 - float(row["seconds_remaining"])
        persistence = float(row["side_persistence_seconds"])
        if elapsed <= 0:
            continue
        observations.append({
            "ratio": persistence / elapsed,
            "correct": bool(row.get("correct")),
        })

    def distribution(values):
        ordered = sorted(values)
        return {
            "count": len(ordered),
            "min": round(ordered[0], 4) if ordered else None,
            "p25": round(statistics.quantiles(ordered, n=4, method="inclusive")[0], 4) if len(ordered) >= 2 else (round(ordered[0], 4) if ordered else None),
            "median": round(statistics.median(ordered), 4) if ordered else None,
            "p75": round(statistics.quantiles(ordered, n=4, method="inclusive")[2], 4) if len(ordered) >= 2 else (round(ordered[0], 4) if ordered else None),
            "max": round(ordered[-1], 4) if ordered else None,
        }

    correct = [item["ratio"] for item in observations if item["correct"]]
    incorrect = [item["ratio"] for item in observations if not item["correct"]]

    # Mann-Whitney rank AUC: probability a correct observation has a higher
    # ratio than an incorrect one, with half credit for ties.
    def rank_auc(good_values, bad_values):
        if not good_values or not bad_values:
            return None
        ordered_bad = sorted(bad_values)
        rank_wins = sum(
            (bisect_left(ordered_bad, value) + bisect_right(ordered_bad, value)) / 2.0
            for value in good_values
        )
        return rank_wins / (len(good_values) * len(bad_values))

    auc = rank_auc(correct, incorrect)
    auc_ci = None
    bootstrap_replicates = 1000
    if correct and incorrect:
        rng = random.Random(20261214)
        bootstrap_aucs = []
        for _ in range(bootstrap_replicates):
            sampled_correct = rng.choices(correct, k=len(correct))
            sampled_incorrect = rng.choices(incorrect, k=len(incorrect))
            bootstrap_aucs.append(rank_auc(sampled_correct, sampled_incorrect))
        bootstrap_aucs.sort()
        lower_index = int(0.025 * (bootstrap_replicates - 1))
        upper_index = int(0.975 * (bootstrap_replicates - 1))
        auc_ci = [
            round(bootstrap_aucs[lower_index], 4),
            round(bootstrap_aucs[upper_index], 4),
        ]

    return {
        "method": "CONTINUOUS_PERSISTENCE_OVER_ELAPSED_DESCRIPTIVE_NO_CUTOFF",
        "ratio_definition": "side_persistence_seconds / (900 - seconds_remaining)",
        "all": distribution([item["ratio"] for item in observations]),
        "correct": distribution(correct),
        "incorrect": distribution(incorrect),
        "higher_ratio_auc_for_correct_settlement_alignment": round(auc, 4) if auc is not None else None,
        "higher_ratio_auc_bootstrap_ci_95": auc_ci,
        "auc_bootstrap_replicates": bootstrap_replicates if correct and incorrect else 0,
        "auc_bootstrap_seed": 20261214,
        "ratios_over_1_count": sum(item["ratio"] > 1.0001 for item in observations),
        "note": "Ratios are computed per observation. AUC is descriptive ranking separation, not causal evidence or proof of tradable edge. No threshold is selected or applied.",
    }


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
        "strong_gate_audit": audit_strong_leadership_gates(rows),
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
            "CONFLICTING": "valid directional rows not meeting STRONG, WEAK, UNSTABLE, or CHECKPOINT_LIMITED rules",
            "CHECKPOINT_LIMITED": "cushion >= 1.00 AND side_changes <= 1 AND supportive trend, but persistence < 300s while elapsed contract time <= 300s",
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
