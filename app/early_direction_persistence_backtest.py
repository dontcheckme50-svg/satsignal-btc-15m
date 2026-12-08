"""Settlement-linked evaluation for the early-direction persistence monitor.

Only prediction observations joined to KALSHI_VERIFIED settlements are scored.
This evaluator is retrospective and never changes live prediction behavior.
"""
from __future__ import annotations

from collections import defaultdict
import math
import re
import struct

from app.engine_observation_backtest import _normalise_observation

OFFICIAL_TICKER_PATTERN = re.compile(r"^KXBTC15M-[0-9]{2}[A-Z]{3}[0-9]{6}-[0-9]{2}$")

WINDOWS = {
    "10m": (540.0, 660.0, 600.0),
    "7m": (360.0, 480.0, 420.0),
    "5m": (240.0, 360.0, 300.0),
    "1m": (0.0, 120.0, 60.0),
    "settlement": (0.0, 30.0, 0.0),
}


def _normalise_persistence_observation(raw: dict) -> tuple[dict | None, bool]:
    """Normalise exact timestamps, or safely recover legacy float32 epochs.

    Older rows were written with Unix epoch seconds rounded to float32. At
    current epoch magnitudes that representation has a 128-second spacing
    and up to 64 seconds of rounding error. The independently stored
    seconds_remaining and contract close time recover the observation epoch.
    Recovery is accepted only when the stored epoch is exactly representable
    as float32, the error is <=64.01s, both remaining-time fields agree within
    0.05s, and the reconstructed epoch remains inside the official contract.
    """
    row = _normalise_observation(raw)
    if row is not None:
        return row, False
    if not isinstance(raw, dict):
        return None, False

    try:
        epoch = float(raw.get("epoch_ts"))
        remaining = float(raw.get("seconds_remaining"))
        payload = raw.get("payload")
        if isinstance(payload, str):
            import json
            payload = json.loads(payload)
        if not isinstance(payload, dict):
            return None, False
        contract = payload.get("contract")
        if not isinstance(contract, dict):
            return None, False
        close_ts = float(contract.get("close_timestamp"))
        open_ts = float(contract.get("open_timestamp"))
        payload_remaining = float(contract.get("seconds_remaining"))
        if not all(math.isfinite(v) for v in (
            epoch, remaining, close_ts, open_ts, payload_remaining
        )):
            return None, False
        float32_epoch = struct.unpack("!f", struct.pack("!f", epoch))[0]
        if float32_epoch != epoch:
            return None, False
        reconstructed_epoch = close_ts - remaining
        if abs((close_ts - epoch) - remaining) > 64.01:
            return None, False
        if abs(remaining - payload_remaining) > 0.05:
            return None, False
        if not open_ts <= reconstructed_epoch < close_ts:
            return None, False
    except (TypeError, ValueError, OverflowError, struct.error):
        return None, False

    repaired = dict(raw)
    repaired["epoch_ts"] = reconstructed_epoch
    row = _normalise_observation(repaired)
    return (row, True) if row is not None else (None, False)


def _report(row: dict) -> dict | None:
    report = row["payload"].get("early_direction_persistence")
    if not isinstance(report, dict):
        return None
    signal = str(report.get("original_signal") or "").upper()
    status = str(report.get("status") or "").upper()
    if signal not in ("UP", "DOWN"):
        return None
    if status not in ("HOLDING", "WEAKENING", "REVERSAL_RISK", "WAIT"):
        return None
    return {"signal": signal, "status": status}


def _baseline_signal(row: dict) -> dict | None:
    early = row["payload"].get("early")
    if not isinstance(early, dict):
        return None
    signal = str(early.get("signal") or "").upper()
    try:
        confidence = float(early.get("confidence"))
    except (TypeError, ValueError, OverflowError):
        return None
    if (
        signal not in ("UP", "DOWN")
        or early.get("active_window") is not True
        or not math.isfinite(confidence)
        or confidence < 55.0
    ):
        return None
    return {"signal": signal, "status": "EARLY_SIGNAL"}


def _summarise(samples: list[dict]) -> dict:
    by_status: dict[str, list[bool]] = defaultdict(list)
    correct = []
    for sample in samples:
        hit = sample["signal"] == sample["actual_outcome"]
        correct.append(hit)
        by_status[sample["status"]].append(hit)
    return {
        "contracts": len({sample.get("contract_ticker") for sample in samples
                          if sample.get("contract_ticker") is not None}) or len(samples),
        "observations": len(samples),
        "directional_calls": len(samples),
        "directional_accuracy_pct": round(sum(correct) / len(correct) * 100.0, 2) if correct else None,
        "status_breakdown": {
            status: {
                "contracts": len({
                    sample.get("contract_ticker") for sample in samples
                    if sample.get("status") == status
                    and sample.get("contract_ticker") is not None
                }) or len(results),
                "observations": len(results),
                "original_direction_accuracy_pct": round(sum(results) / len(results) * 100.0, 2),
            }
            for status, results in sorted(by_status.items())
        },
    }


def _score_matched_checkpoints(
    by_contract: dict[str, list[dict]],
    first_baseline: dict[str, dict],
) -> tuple[dict, dict, dict]:
    """Score persistence and its immutable first-signal baseline on identical rows."""
    persistence_checkpoints = {}
    baseline_checkpoints = {}
    matched_counts = {}
    for name, (lower, upper, target) in WINDOWS.items():
        persistence_samples = []
        baseline_samples = []
        for ticker, contract_rows in by_contract.items():
            eligible = [
                row for row in contract_rows
                if lower <= row["seconds_remaining"] <= upper
            ]
            baseline = first_baseline.get(ticker)
            if not eligible or baseline is None:
                continue
            chosen = min(
                eligible,
                key=lambda row: (abs(row["seconds_remaining"] - target), row["seconds_remaining"]),
            )
            # Do not let a later first-signal observation leak backward into
            # an earlier persistence checkpoint.
            if baseline["epoch_ts"] > chosen["epoch_ts"]:
                continue
            persistence_samples.append({
                "contract_ticker": ticker,
                "signal": chosen["signal"],
                "status": chosen["status"],
                "actual_outcome": chosen["actual_outcome"],
                "seconds_remaining": chosen["seconds_remaining"],
            })
            baseline_samples.append({
                "contract_ticker": ticker,
                "signal": baseline["signal"],
                "status": "FIRST_QUALIFIED_EARLY_SIGNAL",
                "actual_outcome": chosen["actual_outcome"],
                "seconds_remaining": chosen["seconds_remaining"],
            })
        persistence_checkpoints[name] = _summarise(persistence_samples)
        baseline_checkpoints[name] = _summarise(baseline_samples)
        matched_counts[name] = len(persistence_samples)
    return persistence_checkpoints, baseline_checkpoints, matched_counts


def evaluate_early_direction_persistence(rows: list[dict]) -> dict:
    """Score persistence against its immutable first signal on a matched verified cohort."""
    by_contract: dict[str, list[dict]] = defaultdict(list)
    first_baseline: dict[str, dict] = {}
    rejected = 0
    legacy_reconstructed_rows = 0

    for raw in rows:
        raw_ticker = str(raw.get("contract_ticker") or "") if isinstance(raw, dict) else ""
        if not OFFICIAL_TICKER_PATTERN.fullmatch(raw_ticker):
            rejected += 1
            continue
        row, reconstructed = _normalise_persistence_observation(raw)
        if row is None:
            rejected += 1
            continue
        if reconstructed:
            legacy_reconstructed_rows += 1

        baseline = _baseline_signal(row)
        if baseline is not None:
            ticker = row["contract_ticker"]
            prior = first_baseline.get(ticker)
            if prior is None or row["epoch_ts"] < prior["epoch_ts"]:
                first_baseline[ticker] = {
                    "signal": baseline["signal"],
                    "epoch_ts": row["epoch_ts"],
                }

        report = _report(row)
        if report is not None:
            by_contract[row["contract_ticker"]].append({**row, **report})

    persistence_checkpoints, baseline_checkpoints, matched_counts = (
        _score_matched_checkpoints(by_contract, first_baseline)
    )
    status_samples = [
        {
            "contract_ticker": row["contract_ticker"],
            "signal": row["signal"],
            "status": row["status"],
            "actual_outcome": row["actual_outcome"],
        }
        for contract_rows in by_contract.values()
        for row in contract_rows
    ]
    return {
        "status": "OK" if by_contract else "NO_VERIFIED_PERSISTENCE_DATA",
        "settlement_source": "KALSHI_VERIFIED",
        "contracts_with_persistence": len(by_contract),
        "contracts_with_qualified_first_early_signal": len(first_baseline),
        "verified_observations": len(status_samples),
        "rejected_or_unusable_rows": rejected,
        "legacy_timestamp_reconstructed_rows": legacy_reconstructed_rows,
        "checkpoints": persistence_checkpoints,
        "baseline_early_direction": {
            "method": "First qualified early UP/DOWN signal per contract, held immutable.",
            "matched_to_persistence_checkpoint": True,
            "checkpoints": baseline_checkpoints,
            "matched_contracts_per_checkpoint": matched_counts,
        },
        "all_snapshot_status_breakdown": _summarise(status_samples)["status_breakdown"],
        "method": (
            "Only observations joined to KALSHI_VERIFIED settlements are scored. "
            "One nearest-to-target persistence snapshot per contract per time window. "
            "The baseline is the first qualified early-engine UP/DOWN signal per contract, "
            "held immutable and scored against the exact same selected persistence "
            "checkpoint rows and verified outcomes. Legacy epoch timestamps are "
            "reconstructed only when the stored epoch is exactly float32-representable, "
            "the maximum 64.01-second rounding bound holds, and both remaining-time "
            "fields agree within 0.05s. The persistence score is not treated as a probability."
        ),
    }



def _paired_monitor_report(row: dict, key: str) -> dict | None:
    """Read one monitor report without treating its score as a probability."""
    report = row["payload"].get(key)
    if not isinstance(report, dict):
        return None
    signal = str(report.get("original_signal") or "").upper()
    status = str(report.get("status") or "").upper()
    if signal not in ("UP", "DOWN") or status not in (
        "HOLDING", "WEAKENING", "REVERSAL_RISK", "WAIT"
    ):
        return None
    return {"signal": signal, "status": status}


def _monitor_status_metrics(samples: list[dict]) -> dict:
    """Measure status claims separately; WEAKENING/WAIT are not direction calls."""
    holding = [sample for sample in samples if sample["status"] == "HOLDING"]
    reversal = [sample for sample in samples if sample["status"] == "REVERSAL_RISK"]
    total = len(samples)

    def rate(values: list[dict], predicate) -> float | None:
        return round(sum(bool(predicate(item)) for item in values) / len(values) * 100.0, 2) if values else None

    return {
        "matched_observations": total,
        "holding_claims": len(holding),
        "holding_coverage_pct": round(len(holding) / total * 100.0, 2) if total else None,
        "holding_precision_pct": rate(
            holding, lambda item: item["signal"] == item["actual_outcome"]
        ),
        "reversal_risk_warnings": len(reversal),
        "reversal_warning_coverage_pct": round(len(reversal) / total * 100.0, 2) if total else None,
        "reversal_warning_precision_pct": rate(
            reversal, lambda item: item["signal"] != item["actual_outcome"]
        ),
        "status_breakdown": {
            status: {
                "observations": len(group),
                "contracts": len({item["contract_ticker"] for item in group}),
                "original_direction_correct_pct": rate(
                    group, lambda item: item["signal"] == item["actual_outcome"]
                ),
            }
            for status in ("HOLDING", "WEAKENING", "REVERSAL_RISK", "WAIT")
            if (group := [item for item in samples if item["status"] == status])
        },
    }


def evaluate_paired_early_direction_persistence(rows: list[dict]) -> dict:
    """Compare primary and legacy shadow status claims on identical verified rows.

    Only a HOLDING claim is scored as asserting that the immutable early side
    remains correct at settlement. REVERSAL_RISK is scored as a warning that
    the immutable early side will be wrong. WEAKENING and WAIT are abstentions,
    not directional predictions. Both reports must exist on the same
    observation and agree on the immutable original direction.
    """
    by_contract: dict[str, list[dict]] = defaultdict(list)
    integrity_by_contract: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: {"primary_sides": set(), "legacy_sides": set(), "outcomes": set()}
    )
    missing_pairs_by_contract: dict[str, dict[str, int]] = defaultdict(
        lambda: defaultdict(int)
    )
    reports_by_contract_timestamp: dict[str, dict[float, set[tuple[str, str, str, str]]]] = defaultdict(
        lambda: defaultdict(set)
    )
    checkpoint_candidates: dict[str, list[dict]] = defaultdict(list)
    paired_timestamps_by_contract: dict[str, set[float]] = defaultdict(set)
    rejected = missing_pair = mismatched_original = 0
    reconstructed = 0

    for raw in rows:
        ticker = str(raw.get("contract_ticker") or "") if isinstance(raw, dict) else ""
        if not OFFICIAL_TICKER_PATTERN.fullmatch(ticker):
            rejected += 1
            continue
        row, was_reconstructed = _normalise_persistence_observation(raw)
        if row is None:
            rejected += 1
            continue
        reconstructed += int(was_reconstructed)
        primary = _paired_monitor_report(row, "early_direction_persistence")
        candidate = {
            "epoch_ts": row["epoch_ts"],
            "seconds_remaining": row["seconds_remaining"],
            "paired": None,
        }
        checkpoint_candidates[ticker].append(candidate)
        legacy = _paired_monitor_report(row, "early_direction_persistence_baseline")
        if primary is None or legacy is None:
            missing_pair += 1
            for window_name, (lower, upper, _target) in WINDOWS.items():
                if lower <= row["seconds_remaining"] <= upper:
                    missing_pairs_by_contract[ticker][window_name] += 1
            continue
        # Track contract integrity before rejecting a row-level direction mismatch.
        # Otherwise a drifting direction or conflicting settlement on a mismatched
        # pair could be silently omitted and leave the remaining contract scoreable.
        integrity = integrity_by_contract[ticker]
        integrity["primary_sides"].add(primary["signal"])
        integrity["legacy_sides"].add(legacy["signal"])
        integrity["outcomes"].add(row["actual_outcome"])
        reports_by_contract_timestamp[ticker][row["epoch_ts"]].add((
            primary["signal"], primary["status"],
            legacy["signal"], legacy["status"],
        ))
        if primary["signal"] != legacy["signal"]:
            mismatched_original += 1
            continue
        paired_row = {
            "contract_ticker": ticker,
            "epoch_ts": row["epoch_ts"],
            "seconds_remaining": row["seconds_remaining"],
            "actual_outcome": row["actual_outcome"],
            "primary": primary,
            "legacy": legacy,
        }
        # Identical duplicate persistence rows are tolerated for integrity, but
        # count the underlying timestamp only once in observation totals.
        if row["epoch_ts"] not in paired_timestamps_by_contract[ticker]:
            by_contract[ticker].append(paired_row)
            paired_timestamps_by_contract[ticker].add(row["epoch_ts"])
        candidate["paired"] = paired_row

    # Each monitor's original direction must remain constant for the entire
    # contract, not merely agree with its paired monitor on each individual row.
    # Reject the whole contract if either monitor changes its claimed original side.
    direction_drift_contracts = 0
    settlement_outcome_drift_contracts = 0
    conflicting_duplicate_timestamp_contracts = 0
    for ticker, integrity in integrity_by_contract.items():
        if any(len(signatures) > 1 for signatures in reports_by_contract_timestamp[ticker].values()):
            conflicting_duplicate_timestamp_contracts += 1
            by_contract.pop(ticker, None)
            continue
        if len(integrity["outcomes"]) > 1:
            settlement_outcome_drift_contracts += 1
            by_contract.pop(ticker, None)
            continue
        if len(integrity["primary_sides"]) > 1 or len(integrity["legacy_sides"]) > 1:
            direction_drift_contracts += 1
            by_contract.pop(ticker, None)

    # Count partial coverage only when the contract retains at least one
    # valid, integrity-clean paired observation after contract-level exclusions.
    valid_paired_contracts = set(by_contract)
    contracts_with_paired_and_missing_rows = len(
        valid_paired_contracts & set(missing_pairs_by_contract)
    )
    contracts_with_missing_rows_only = len(
        set(missing_pairs_by_contract) - valid_paired_contracts
    )

    checkpoints = {}
    for name, (lower, upper, target) in WINDOWS.items():
        selected = []
        missing_at_selected_checkpoint = 0
        for ticker, contract_rows in by_contract.items():
            # Select the nearest persisted observation first, even if one monitor
            # report is missing. Never fall back to an older paired row and label
            # it as the checkpoint when the actual nearest snapshot is unpaired.
            candidates = [
                row for row in checkpoint_candidates.get(ticker, [])
                if lower <= row["seconds_remaining"] <= upper
            ]
            if not candidates:
                continue
            chosen_candidate = min(
                candidates,
                key=lambda row: (
                    abs(row["seconds_remaining"] - target),
                    row["seconds_remaining"],
                    row["epoch_ts"],
                ),
            )
            if chosen_candidate["paired"] is None:
                missing_at_selected_checkpoint += 1
                continue
            selected.append(chosen_candidate["paired"])

        primary_samples = [
            {**row["primary"], "contract_ticker": row["contract_ticker"],
             "actual_outcome": row["actual_outcome"]}
            for row in selected
        ]
        legacy_samples = [
            {**row["legacy"], "contract_ticker": row["contract_ticker"],
             "actual_outcome": row["actual_outcome"]}
            for row in selected
        ]
        missing_contracts = {
            ticker: counts[name]
            for ticker, counts in missing_pairs_by_contract.items()
            if counts.get(name, 0) > 0
        }
        checkpoints[name] = {
            "matched_contracts": len(selected),
            "contracts_missing_pair_at_selected_checkpoint": missing_at_selected_checkpoint,
            "contracts_with_missing_pair_in_window": len(missing_contracts),
            "missing_pair_rows_in_window": sum(missing_contracts.values()),
            "primary": _monitor_status_metrics(primary_samples),
            "legacy_baseline": _monitor_status_metrics(legacy_samples),
        }

    total_matched_observations = sum(len(values) for values in by_contract.values())
    integrity_excluded_contracts = (
        conflicting_duplicate_timestamp_contracts
        + settlement_outcome_drift_contracts
        + direction_drift_contracts
    )
    return {
        "status": "OK" if total_matched_observations else "NO_MATCHED_PAIRED_MONITOR_DATA",
        "settlement_source": "KALSHI_VERIFIED",
        "contracts_with_paired_reports": len(by_contract),
        "contracts_excluded_for_integrity": integrity_excluded_contracts,
        "matched_paired_observations": total_matched_observations,
        "rejected_or_unusable_rows": rejected,
        "rows_missing_either_monitor_report": missing_pair,
        "contracts_with_any_missing_pair_rows": len(missing_pairs_by_contract),
        "contracts_with_paired_and_missing_rows": contracts_with_paired_and_missing_rows,
        "contracts_with_missing_pair_rows_only": contracts_with_missing_rows_only,
        "rows_with_mismatched_original_direction": mismatched_original,
        "contracts_with_original_direction_drift": direction_drift_contracts,
        "contracts_with_settlement_outcome_drift": settlement_outcome_drift_contracts,
        "contracts_with_conflicting_duplicate_timestamps": conflicting_duplicate_timestamp_contracts,
        "legacy_timestamp_reconstructed_rows": reconstructed,
        "checkpoints": checkpoints,
        "scoring_rules": {
            "HOLDING": "Correct only when immutable original direction matches verified settlement.",
            "REVERSAL_RISK": "Correct warning only when immutable original direction differs from verified settlement.",
            "WEAKENING": "Abstention; reported separately and not counted as a directional call.",
            "WAIT": "Abstention; reported separately and not counted as a directional call.",
            "pairing": "Both monitors must be present on the exact same persisted observation and share the same immutable original direction.",
            "immutability": "A contract is excluded if either monitor's original direction changes across any observation with both valid monitor reports, including row-level direction mismatches.",
            "settlement_consistency": "A contract is excluded if its verified settlement outcome differs across any observation with both valid monitor reports.",
            "duplicate_timestamps": "A contract is excluded if the same observation timestamp has conflicting primary or legacy monitor direction/status reports; identical duplicate records are tolerated.",
            "sampling": "One nearest-to-target paired observation per verified contract per checkpoint window.",
            "probability_claim": "Persistence scores are not probabilities and are not used as calibrated confidence.",
        },
    }
