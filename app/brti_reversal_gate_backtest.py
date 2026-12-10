"""Research-only BRTI-aligned reversal gate replay.

Consumes persisted, verified contract observations joined to the exact
PRIMARY_10M checkpoint epoch. This is not raw-tick replay and never feeds
live prediction, locks, warnings, or execution.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Iterable


DIRECTIONAL = {"UP", "DOWN"}


def _direction(value: Any) -> str | None:
    value = str(value or "").upper()
    return value if value in DIRECTIONAL else None


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _brti_direction(payload: dict, epoch_ts: float) -> tuple[str | None, str]:
    eligibility = payload.get("input_eligibility") or {}
    radar = payload.get("settlement_win_radar") or {}
    if not isinstance(eligibility, dict) or not isinstance(radar, dict):
        return None, "REVERSAL_UNCONFIRMED"
    if eligibility.get("official_brti_fresh") is not True:
        return None, "REVERSAL_UNCONFIRMED"
    if radar.get("status") != "READY":
        return None, "REVERSAL_UNCONFIRMED"
    # The persisted evaluation timestamp lives in input_eligibility, not
    # in the SettlementWinRadar model. Require it so stale/misaligned snapshots
    # cannot be treated as contemporaneous official-BRTI evidence.
    evaluated_at = eligibility.get("evaluated_at_ts")
    if not _finite(evaluated_at) or abs(float(evaluated_at) - epoch_ts) > 1.0:
        return None, "REVERSAL_UNCONFIRMED"
    brti = radar.get("brti_price")
    strike = radar.get("strike_price")
    if not _finite(brti) or not _finite(strike):
        return None, "REVERSAL_UNCONFIRMED"
    brti, strike = float(brti), float(strike)
    if brti <= 0 or strike <= 0 or math.isclose(brti, strike, rel_tol=0.0, abs_tol=0.01):
        return None, "REVERSAL_UNCONFIRMED"
    return ("UP" if brti > strike else "DOWN"), "READY"


def _first_candidate(rows: list[dict], min_persistence: int, max_gap_seconds: float) -> dict | None:
    """Find first opposing confirmed control and classify its consecutive run."""
    ordered = sorted(rows, key=lambda row: float(row["epoch_ts"]))
    checkpoint_epoch = float(ordered[0]["primary_checkpoint_epoch_ts"])
    reference = _direction(ordered[0].get("primary_checkpoint_signal"))
    if reference is None:
        return None
    for index, row in enumerate(ordered):
        epoch = float(row["epoch_ts"])
        if epoch <= checkpoint_epoch:
            continue
        payload = row.get("payload") or {}
        radar = payload.get("radar_leadership") or {}
        if not isinstance(radar, dict) or radar.get("reversal_confirmed") is not True:
            continue
        proposed = _direction(radar.get("effective_control"))
        if proposed is None or proposed == reference:
            continue

        brti_direction, brti_status = _brti_direction(payload, epoch)
        persistence = 0
        previous_epoch = None
        for follow in ordered[index:]:
            follow_epoch = float(follow["epoch_ts"])
            if follow_epoch <= checkpoint_epoch:
                continue
            if previous_epoch is not None and follow_epoch - previous_epoch > max_gap_seconds:
                break
            follow_payload = follow.get("payload") or {}
            follow_radar = follow_payload.get("radar_leadership") or {}
            if (
                not isinstance(follow_radar, dict)
                or follow_radar.get("reversal_confirmed") is not True
                or _direction(follow_radar.get("effective_control")) != proposed
            ):
                break
            follow_brti, follow_status = _brti_direction(follow_payload, follow_epoch)
            if follow_status != "READY" or follow_brti != proposed:
                break
            persistence += 1
            previous_epoch = follow_epoch

        if brti_status != "READY":
            classification = "REVERSAL_UNCONFIRMED"
        elif brti_direction != proposed:
            classification = "REVERSAL_CONFLICT"
        elif persistence >= min_persistence:
            classification = "REVERSAL_CONFIRMED"
        else:
            classification = "REVERSAL_UNCONFIRMED"

        return {
            "contract_ticker": row["contract_ticker"],
            "actual_outcome": row["actual_outcome"],
            "reference_signal": reference,
            "proposed_reversal": proposed,
            "seconds_remaining": float(row["seconds_remaining"]),
            "epoch_ts": epoch,
            "brti_direction": brti_direction,
            "brti_status": brti_status,
            "persistence_count": persistence,
            "classification": classification,
            "reversal_correct": proposed == row["actual_outcome"],
            "reference_correct": reference == row["actual_outcome"],
        }
    return None


def _metrics(events: list[dict], contract_truth: dict[str, dict]) -> dict:
    """Score candidate quality and total checkpoint-to-settlement reversal recall."""
    confirmed = [event for event in events if event["classification"] == "REVERSAL_CONFIRMED"]
    candidate_true_reversals = [event for event in events if event["reversal_correct"]]
    false_reversals = [event for event in events if not event["reversal_correct"]]
    actual_reversals = {
        ticker for ticker, truth in contract_truth.items()
        if truth["primary_checkpoint_signal"] != truth["actual_outcome"]
    }
    detected_true_reversals = {
        event["contract_ticker"] for event in confirmed if event["reversal_correct"]
    }
    candidate_tickers = {event["contract_ticker"] for event in events}
    missed_true_reversals = actual_reversals - detected_true_reversals
    return {
        "eligible_contracts": len(contract_truth),
        "actual_checkpoint_to_settlement_reversals": len(actual_reversals),
        "contracts_with_candidate": len(events),
        "candidate_true_reversals": len(candidate_true_reversals),
        "true_reversals_without_radar_candidate": len(actual_reversals - candidate_tickers),
        "confirmed_reversal_warnings": len(confirmed),
        "confirmed_reversal_true_positives": len(detected_true_reversals),
        "confirmed_reversal_false_positives": sum(not event["reversal_correct"] for event in confirmed),
        "reversal_precision_pct": round(
            len(detected_true_reversals) / len(confirmed) * 100.0, 2
        ) if confirmed else None,
        "missed_true_reversals": len(missed_true_reversals),
        "reversal_recall_pct": round(
            len(detected_true_reversals) / len(actual_reversals) * 100.0, 2
        ) if actual_reversals else None,
        "false_alarm_reduction_pct": round(
            (1.0 - sum(
                event["classification"] == "REVERSAL_CONFIRMED" and not event["reversal_correct"]
                for event in events
            ) / len(false_reversals)) * 100.0, 2
        ) if false_reversals else None,
        "classifications": {
            name: sum(event["classification"] == name for event in events)
            for name in ("REVERSAL_CONFIRMED", "REVERSAL_CONFLICT", "REVERSAL_UNCONFIRMED")
        },
    }


def evaluate_brti_reversal_gate(
    rows: Iterable[dict],
    *,
    holdout_fraction: float = 0.20,
    min_persistence: int = 2,
    max_gap_seconds: float = 60.0,
) -> dict:
    """Evaluate first post-PRIMARY_10M opposing-control event per verified contract.

    Each input row must be a normalized persisted observation with exact
    primary_checkpoint_epoch_ts and primary_checkpoint_signal fields joined
    from checkpoint_predictions. Newest contracts form the untouched holdout.
    """
    if not _finite(holdout_fraction) or not 0.0 < float(holdout_fraction) < 1.0:
        raise ValueError("holdout_fraction must be between 0 and 1")
    if isinstance(min_persistence, bool) or not isinstance(min_persistence, int) or min_persistence < 1:
        raise ValueError("min_persistence must be a positive integer")
    if not _finite(max_gap_seconds) or float(max_gap_seconds) <= 0:
        raise ValueError("max_gap_seconds must be positive")

    all_by_contract: dict[str, list[dict]] = defaultdict(list)
    rejected = 0
    for row in rows:
        try:
            ticker = str(row.get("contract_ticker") or "")
            outcome = str(row.get("actual_outcome") or "").upper()
            payload = row.get("payload")
            remaining = float(row.get("seconds_remaining"))
            checkpoint_epoch = float(row.get("primary_checkpoint_epoch_ts"))
            checkpoint_signal = _direction(row.get("primary_checkpoint_signal"))
            if (
                not ticker.startswith("KXBTC15M") or outcome not in DIRECTIONAL
                or not isinstance(payload, dict)
                or not _finite(remaining) or not _finite(checkpoint_epoch)
                or checkpoint_epoch <= 0 or remaining < 0
                or checkpoint_signal is None
            ):
                rejected += 1
                continue
            if row.get("settlement_source") != "KALSHI_VERIFIED" or row.get("settled") not in (1, True, "1", "true", "TRUE"):
                rejected += 1
                continue

            eligibility = payload.get("input_eligibility")
            exact_epoch = (
                float(eligibility["evaluated_at_ts"])
                if isinstance(eligibility, dict) and _finite(eligibility.get("evaluated_at_ts"))
                else None
            )
            all_by_contract[ticker].append({
                **row,
                "epoch_ts": exact_epoch,
                "seconds_remaining": remaining,
                "primary_checkpoint_epoch_ts": checkpoint_epoch,
                "primary_checkpoint_signal": checkpoint_signal,
            })
        except (TypeError, ValueError, OverflowError):
            rejected += 1

    events = []
    contract_close = {}
    contract_truth = {}
    by_contract: dict[str, list[dict]] = {}
    for ticker, all_rows in all_by_contract.items():
        checkpoint_pairs = {
            (item["primary_checkpoint_epoch_ts"], item["primary_checkpoint_signal"])
            for item in all_rows
        }
        if len(checkpoint_pairs) != 1:
            rejected += len(all_rows)
            continue

        close_times = [
            float((item.get("payload") or {}).get("contract", {}).get("close_timestamp", 0) or 0)
            for item in all_rows
        ]
        valid_close_times = [value for value in close_times if _finite(value) and value > 0]
        if not valid_close_times:
            rejected += len(all_rows)
            continue

        checkpoint_epoch, checkpoint_signal = next(iter(checkpoint_pairs))
        contract_close[ticker] = max(valid_close_times)
        contract_truth[ticker] = {
            "primary_checkpoint_signal": checkpoint_signal,
            "actual_outcome": str(all_rows[0]["actual_outcome"]).upper(),
        }

        # Keep contract truth even when historical observations lack the exact
        # payload timestamp. Such rows cannot create candidates, but the
        # contract still belongs in the recall denominator as a missed event.
        rejected += sum(item["epoch_ts"] is None for item in all_rows)
        contract_rows = [
            item for item in all_rows
            if item["epoch_ts"] is not None and item["epoch_ts"] > checkpoint_epoch
        ]
        if contract_rows:
            by_contract[ticker] = contract_rows
            event = _first_candidate(contract_rows, min_persistence, float(max_gap_seconds))
            if event is not None:
                events.append(event)

    # Split the complete eligible contract population before scoring candidates.
    # Contracts without a reversal candidate remain in the split denominator.
    ordered_tickers = sorted(
        contract_close, key=lambda ticker: (contract_close[ticker], ticker)
    )
    holdout_count = max(1, math.ceil(len(ordered_tickers) * float(holdout_fraction))) if len(ordered_tickers) >= 2 else 0
    holdout_tickers = set(ordered_tickers[-holdout_count:]) if holdout_count else set()
    train_tickers = set(ordered_tickers) - holdout_tickers
    train = [event for event in events if event["contract_ticker"] in train_tickers]
    holdout = [event for event in events if event["contract_ticker"] in holdout_tickers]
    train_truth = {ticker: contract_truth[ticker] for ticker in train_tickers}
    holdout_truth = {ticker: contract_truth[ticker] for ticker in holdout_tickers}

    return {
        "evaluation_type": "PERSISTED_VERIFIED_REVERSAL_GATE_REPLAY",
        "historical_tick_replay": False,
        "diagnostic_only": True,
        "live_prediction_or_lock_effect": False,
        "accepted_contracts_with_observations": len(by_contract),
        "eligible_contracts_for_split": len(ordered_tickers),
        "contracts_with_reversal_candidate": len(events),
        "train_contracts": len(train_tickers),
        "holdout_contracts": len(holdout_tickers),
        "rejected_rows": rejected,
        "split_status": "CHRONOLOGICAL_CONTRACT_HOLDOUT" if holdout_tickers else "INSUFFICIENT_CONTRACTS_FOR_HOLDOUT",
        "holdout_fraction": float(holdout_fraction),
        "min_consecutive_brti_aligned_observations": min_persistence,
        "max_observation_gap_seconds": float(max_gap_seconds),
        "train": _metrics(train, train_truth),
        "holdout": _metrics(holdout, holdout_truth),
        "events": sorted(events, key=lambda event: (event["epoch_ts"], event["contract_ticker"])),
        "limitations": [
            "One first opposing-control event is scored per contract; repeated snapshots are not independent samples.",
            "The chronological holdout is split across all eligible contracts, including contracts with no reversal candidate.",
            "The holdout is not used to choose thresholds.",
            "This evaluates persisted snapshots, not raw ticks or unrecorded events.",
            "A suppressed event is a missed reversal when its proposed direction matches verified settlement.",
            "Only verified official Kalshi settlements and the exact persisted PRIMARY_10M checkpoint are eligible.",
            "This research evaluator does not alter live warnings, forecasts, locks, or execution.",
        ],
    }
