"""Research-only chronological replay for official-BRTI settlement leadership.

This replays stored snapshots, not raw ticks. The source tick age was not
persisted, so age=0 is an explicit simulation assumption and freshness gating
is reported as NOT_TESTED. Nothing in this module is imported by production.
"""
from __future__ import annotations

import math
import statistics
from collections import defaultdict
from typing import Any, Iterable

from app.brti_settlement_leadership_shadow import BRTISettlementLeadershipShadow

OFFICIAL_PREFIX = "KXBTC15M"
OFFICIAL_SETTLEMENT_SOURCE = "KALSHI_VERIFIED"
CHECKPOINTS = {"10m": 600.0, "7m": 420.0, "5m": 300.0, "3m": 180.0, "1m": 60.0}
CHECKPOINT_TOLERANCE_SECONDS = 20.0


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _payload(row: dict) -> dict:
    value = row.get("payload")
    if isinstance(value, str):
        import json
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return {}
    return value if isinstance(value, dict) else {}


def _normalise(rows: Iterable[dict]) -> tuple[dict[str, list[dict]], int]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    rejected = 0
    for raw in rows:
        if not isinstance(raw, dict):
            rejected += 1
            continue
        ticker = str(raw.get("contract_ticker") or "")
        outcome = str(raw.get("actual_outcome") or "").upper()
        if (
            not ticker.startswith(OFFICIAL_PREFIX)
            or raw.get("settlement_source") != OFFICIAL_SETTLEMENT_SOURCE
            or raw.get("settled") not in (1, True, "1", "true", "TRUE")
            or outcome not in ("UP", "DOWN")
            or str(raw.get("status") or "") != "READY"
        ):
            rejected += 1
            continue
        numeric = ("epoch_ts", "seconds_remaining", "strike_price", "brti_price")
        if not all(_finite(raw.get(key)) for key in numeric):
            rejected += 1
            continue
        epoch, remaining, strike, price = (float(raw[key]) for key in numeric)
        payload = _payload(raw)
        expected = raw.get("expected_remaining_move", payload.get("expected_remaining_move"))
        if epoch <= 0 or remaining < 0 or strike <= 0 or price <= 0 or not _finite(expected) or float(expected) <= 0:
            rejected += 1
            continue
        open_ts = epoch - (900.0 - remaining)
        grouped[ticker].append({
            "contract_ticker": ticker,
            "epoch_ts": epoch,
            "seconds_remaining": remaining,
            "strike_price": strike,
            "brti_price": price,
            "expected_remaining_move": float(expected),
            "actual_outcome": outcome,
            "inferred_open_ts": open_ts,
        })

    clean: dict[str, list[dict]] = {}
    for ticker, items in grouped.items():
        items.sort(key=lambda item: item["epoch_ts"])
        outcomes = {item["actual_outcome"] for item in items}
        strikes = {round(item["strike_price"], 8) for item in items}
        opens = [item["inferred_open_ts"] for item in items]
        if len(outcomes) != 1 or len(strikes) != 1 or max(opens) - min(opens) > 2.0:
            rejected += len(items)
            continue
        clean[ticker] = items
    return clean, rejected



def _analyze_stored_path(*, now, contract_open_ts, strike_price, official_brti_price, expected_remaining_move, observations):
    """Run the same isolated leadership logic used by the live shadow diagnostic.

    Stored snapshots do not preserve source-tick age. The replay therefore
    supplies age=0 only as an explicit simulation assumption; freshness
    validation remains NOT_TESTED in the report.
    """
    return BRTISettlementLeadershipShadow().analyze(
        now=now,
        contract_open_ts=contract_open_ts,
        strike_price=strike_price,
        official_brti_price=official_brti_price,
        official_brti_age_seconds=0.0,
        expected_remaining_move=expected_remaining_move,
        brti_observations=observations,
    )

def _evaluate_checkpoint(contract_rows: list[dict], target_remaining: float) -> dict | None:
    # Only use a snapshot at or before the target checkpoint. A later snapshot
    # (smaller seconds_remaining) is forbidden to prevent look-ahead leakage.
    candidates = [
        row for row in contract_rows
        if target_remaining <= row["seconds_remaining"] <= target_remaining + CHECKPOINT_TOLERANCE_SECONDS
    ]
    if not candidates:
        return None
    row = min(candidates, key=lambda item: (item["seconds_remaining"] - target_remaining, -item["epoch_ts"]))
    history = [
        (item["epoch_ts"], item["brti_price"])
        for item in contract_rows if item["epoch_ts"] <= row["epoch_ts"]
    ]
    report = _analyze_stored_path(
        now=row["epoch_ts"],
        contract_open_ts=row["inferred_open_ts"],
        strike_price=row["strike_price"],
        official_brti_price=row["brti_price"],
        expected_remaining_move=row["expected_remaining_move"],
        observations=history,
    )
    return {
        "contract_ticker": row["contract_ticker"],
        "checkpoint": target_remaining,
        "seconds_remaining": row["seconds_remaining"],
        "leader": report["leader"],
        "status": report["status"],
        "actual_outcome": row["actual_outcome"],
        "correct": report["leader"] == row["actual_outcome"],
        "lead_cushion_ratio": report["lead_cushion_ratio"],
        "side_persistence_seconds": report["side_persistence_seconds"],
        "side_changes": report["side_changes"],
        "lead_trend": report["lead_trend"],
    }


def _wilson_interval(correct: int, total: int, z: float = 1.96) -> list[float] | None:
    """Return a two-sided Wilson 95% interval for a binomial accuracy rate."""
    if total <= 0:
        return None
    proportion = correct / total
    denominator = 1.0 + z * z / total
    centre = (proportion + z * z / (2.0 * total)) / denominator
    margin = (
        z * math.sqrt(proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total))
        / denominator
    )
    return [round(max(0.0, centre - margin) * 100.0, 2),
            round(min(1.0, centre + margin) * 100.0, 2)]


def _score(rows: list[dict]) -> dict:
    calls = [row for row in rows if row["leader"] in ("UP", "DOWN")]
    correct = sum(bool(row["correct"]) for row in calls)
    accuracy = correct / len(calls) * 100.0 if calls else None
    return {
        "contracts_available": len(rows),
        "directional_calls": len(calls),
        "coverage_pct": round(len(calls) / len(rows) * 100.0, 2) if rows else None,
        "directional_accuracy_pct": round(accuracy, 2) if accuracy is not None else None,
        "accuracy_ci_95_pct": _wilson_interval(correct, len(calls)),
        "median_lead_cushion_ratio": round(statistics.median(row["lead_cushion_ratio"] for row in calls if row["lead_cushion_ratio"] is not None), 4) if any(row["lead_cushion_ratio"] is not None for row in calls) else None,
        "median_side_persistence_seconds": round(statistics.median(row["side_persistence_seconds"] for row in calls if row["side_persistence_seconds"] is not None), 2) if any(row["side_persistence_seconds"] is not None for row in calls) else None,
        "median_observed_side_changes": round(statistics.median(row["side_changes"] for row in calls if row["side_changes"] is not None), 2) if any(row["side_changes"] is not None for row in calls) else None,
        "lead_trend_counts": {
            trend: sum(1 for row in calls if row["lead_trend"] == trend)
            for trend in ("STRENGTHENING", "WEAKENING", "SIDE_CHANGED", "UNCHANGED", "BUILDING_HISTORY")
        },
    }



def _bucket_for(row: dict, feature: str) -> str | None:
    value = row.get(feature)
    if feature == "lead_trend":
        return str(value) if value in _FEATURE_BUCKETS["lead_trend"] else None
    if value is None or not _finite(value):
        return None
    number = float(value)
    if feature == "lead_cushion_ratio":
        if number < 0.25:
            return "<0.25"
        if number < 0.50:
            return "0.25-<0.50"
        if number < 0.75:
            return "0.50-<0.75"
        if number < 1.00:
            return "0.75-<1.00"
        return ">=1.00"
    if feature == "side_persistence_seconds":
        if number < 60:
            return "<60s"
        if number < 180:
            return "60-<180s"
        if number < 300:
            return "180-<300s"
        if number < 600:
            return "300-<600s"
        return ">=600s"
    if feature == "side_changes":
        if number < 1:
            return "0"
        if number < 2:
            return "1"
        if number < 3:
            return "2"
        return "3+"
    return None


_FEATURE_BUCKETS = {
    "lead_cushion_ratio": ("<0.25", "0.25-<0.50", "0.50-<0.75", "0.75-<1.00", ">=1.00"),
    "side_persistence_seconds": ("<60s", "60-<180s", "180-<300s", "300-<600s", ">=600s"),
    "side_changes": ("0", "1", "2", "3+"),
    "lead_trend": ("STRENGTHENING", "WEAKENING", "SIDE_CHANGED", "UNCHANGED", "BUILDING_HISTORY"),
}


def _feature_analysis(rows: list[dict]) -> dict:
    """Compare fixed feature buckets with the same-split BRTI baseline."""
    baseline = _score(rows)
    baseline_accuracy = baseline["directional_accuracy_pct"]
    result = {}
    for feature, labels in _FEATURE_BUCKETS.items():
        buckets = {}
        for label in labels:
            subset = [row for row in rows if _bucket_for(row, feature) == label]
            score = _score(subset)
            bucket_accuracy = score["directional_accuracy_pct"]
            score["baseline_directional_accuracy_pct"] = baseline_accuracy
            score["accuracy_delta_vs_baseline_pp"] = (
                round(bucket_accuracy - baseline_accuracy, 2)
                if bucket_accuracy is not None and baseline_accuracy is not None else None
            )
            buckets[label] = score
        result[feature] = {
            "bucket_definitions": list(labels),
            "baseline": baseline,
            "buckets": buckets,
        }
    return result


def evaluate_brti_settlement_leadership_replay(
    rows: Iterable[dict], holdout_fraction: float = 0.20
) -> dict:
    """Replay fixed checkpoints using only observations available by each checkpoint."""
    if not _finite(holdout_fraction) or not 0.0 < float(holdout_fraction) < 1.0:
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

    evaluated = []
    per_checkpoint = {}
    for name, target in CHECKPOINTS.items():
        checkpoint_rows = []
        for ticker in ordered:
            result = _evaluate_checkpoint(grouped[ticker], target)
            if result is not None:
                result["contract_ticker"] = ticker
                checkpoint_rows.append(result)
        train_rows = [row for row in checkpoint_rows if row["contract_ticker"] in train]
        holdout_rows = [row for row in checkpoint_rows if row["contract_ticker"] in holdout]
        per_checkpoint[name] = {
            "all": _score(checkpoint_rows),
            "train": _score(train_rows),
            "holdout": _score(holdout_rows),
            "feature_analysis": {
                "method": "FIXED_DESCRIPTIVE_BUCKETS_NO_FITTED_THRESHOLDS",
                "train": _feature_analysis(train_rows),
                "holdout": _feature_analysis(holdout_rows),
            },
        }
        evaluated.extend(checkpoint_rows)

    return {
        "evaluation_type": "STORED_SNAPSHOT_CHRONOLOGICAL_BRTI_LEADERSHIP_REPLAY",
        "research_only": True,
        "production_behavior_changed": False,
        "settlement_source": OFFICIAL_SETTLEMENT_SOURCE,
        "historical_tick_replay": False,
        "accepted_contracts": len(grouped),
        "accepted_snapshots": sum(len(items) for items in grouped.values()),
        "rejected_snapshots_or_contract_rows": rejected,
        "split_status": split_status,
        "train_contracts": len(train),
        "holdout_contracts": len(holdout),
        "checkpoint_tolerance_seconds": CHECKPOINT_TOLERANCE_SECONDS,
        "checkpoint_metrics": per_checkpoint,
        "all_checkpoint_rows": _score(evaluated),
        "freshness_validation": {
            "status": "NOT_TESTED",
            "replay_assumption_age_seconds": 0.0,
            "reason": "Stored rows contain snapshot capture time but no official BRTI source tick timestamp or feed age. The replay assumption only allows the diagnostic to run; it does not validate the production freshness gate.",
        },
        "interpretation_limits": [
            "This is a stored-snapshot path replay, not raw-tick replay; intra-snapshot side flips are invisible.",
            "Only snapshots at or before each checkpoint are used; later snapshots are excluded.",
            "The reported leader is the official BRTI side of strike, not an independent prediction. Accuracy describes settlement alignment, not incremental edge over BRTI.",
            "Persistence and side-change counts reflect observed snapshots only and depend on the recorded cadence.",
            "Expected remaining move is read from the saved snapshot payload; no future data is used.",
            "Feature buckets are descriptive reliability slices of the same BRTI-side baseline. Their accuracy deltas are conditional comparisons, not independent predictions, causal effects, or proof of tradable incremental edge.",
            "Wilson 95% intervals describe binomial sampling uncertainty for each accuracy estimate; overlapping intervals and small bucket counts must not be interpreted as proof of a difference.",
            "Feature bucket boundaries are fixed in code and are not fitted on the holdout.",
            "No probabilities, trade authorizations, threshold tuning, or production decisions are produced.",
        ],
    }
