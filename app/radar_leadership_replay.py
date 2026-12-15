"""Research-only chronological replay of the live radar stability filter.

This evaluator consumes one-second raw radar observations joined to verified
Kalshi settlements and immutable PRIMARY_10M checkpoints. It never writes to
the database or feeds live forecast, lock, warning, or execution paths.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Iterable

from app.models import Signal
from app.radar_stability import RadarLeadershipStabilityFilter


DIRECTIONAL = {Signal.UP, Signal.DOWN}

# Final settlement scoring requires a near-close observation; this is distinct
# from the longer gap the live hysteresis filter tolerates between evaluations.
MAX_FINAL_OBSERVATION_AGE_SECONDS = 5.0


def _signal(value: Any) -> Signal:
    try:
        parsed = Signal(value)
    except (TypeError, ValueError):
        return Signal.WAIT
    return parsed if parsed in DIRECTIONAL else Signal.WAIT


def _finite(value: Any, field: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"Invalid {field} in raw radar replay row") from None
    if not math.isfinite(result):
        raise ValueError(f"Non-finite {field} in raw radar replay row")
    return result


def _score_contracts(contracts: list[dict]) -> dict:
    total = len(contracts)
    directional = [row for row in contracts if row["signal"] in ("UP", "DOWN")]
    correct = sum(row["signal"] == row["actual_outcome"] for row in directional)
    return {
        "contracts": total,
        "directional_predictions": len(directional),
        "coverage": round(len(directional) / total, 4) if total else 0.0,
        "correct": correct,
        "incorrect": len(directional) - correct,
        "accuracy_when_directional": (
            round(correct / len(directional), 4) if directional else None
        ),
        "results": contracts,
    }


def _evaluate_contract(rows: list[dict]) -> dict:
    ordered = sorted(rows, key=lambda row: _finite(row.get("epoch_ts"), "epoch_ts"))
    first = ordered[0]
    ticker = str(first.get("contract_ticker") or "")
    if not ticker:
        raise ValueError("Raw radar replay row is missing contract_ticker")

    checkpoint_epoch = _finite(
        first.get("primary_checkpoint_epoch_ts"), "primary_checkpoint_epoch_ts"
    )
    close_timestamp = _finite(first.get("close_timestamp"), "close_timestamp")
    settled_at_epoch = _finite(first.get("settled_at_epoch"), "settled_at_epoch")
    checkpoint_signal = _signal(first.get("primary_checkpoint_signal"))
    actual_outcome = _signal(first.get("actual_outcome"))
    if checkpoint_signal not in DIRECTIONAL or actual_outcome not in DIRECTIONAL:
        raise ValueError(f"{ticker}: missing verified directional checkpoint/settlement")

    for row in ordered:
        if (
            row.get("actual_outcome") != actual_outcome.value
            or row.get("primary_checkpoint_signal") != checkpoint_signal.value
            or _finite(row.get("primary_checkpoint_epoch_ts"), "checkpoint epoch")
            != checkpoint_epoch
            or _finite(row.get("close_timestamp"), "close timestamp") != close_timestamp
        ):
            raise ValueError(f"{ticker}: inconsistent checkpoint or settlement join")
        if row.get("settlement_source") != "KALSHI_VERIFIED":
            raise ValueError(f"{ticker}: replay row is not Kalshi-verified")

    filter_engine = RadarLeadershipStabilityFilter()
    first_raw_opposition = None
    first_stable_reversal = None
    final_raw = Signal.WAIT
    final_stable = Signal.WAIT
    final_snapshot = None
    samples_after_checkpoint = 0
    diagnostics = {
        "observations_after_checkpoint": 0,
        "filter_reset_events": 0,
        "long_gap_reset_events": 0,
        "input_quality_rejections": 0,
        "ready_but_below_filter_quality": 0,
        "unconfirmed_absorption_clears": 0,
        "confirmed_reversal_inputs": 0,
        "control_states": {},
        "control_state_transitions": [],
        "candidate_directions": {"UP": 0, "DOWN": 0, "WAIT": 0},
        "max_observation_gap_seconds": 0.0,
        "observations_with_gap_over_12s": 0,
    }
    previous_epoch = None
    previous_state = None
    filter_reset_gap = RadarLeadershipStabilityFilter.RESET_GAP_SECONDS

    for row in ordered:
        epoch = _finite(row.get("epoch_ts"), "epoch_ts")
        if epoch >= close_timestamp:
            continue

        # Replay pre-checkpoint observations too: the production radar filter
        # is contract-scoped and already carries state into PRIMARY_10M.
        after_checkpoint = epoch > checkpoint_epoch
        gap = None if previous_epoch is None else max(0.0, epoch - previous_epoch)
        reset_reason = (
            "INITIAL_OR_CONTRACT_RESET" if previous_epoch is None
            else "TIME_REWIND" if epoch < previous_epoch
            else "LONG_GAP" if gap is not None and gap > filter_reset_gap
            else None
        )
        if gap is not None and after_checkpoint:
            diagnostics["max_observation_gap_seconds"] = round(
                max(diagnostics["max_observation_gap_seconds"], gap), 3
            )
            if gap > filter_reset_gap:
                diagnostics["observations_with_gap_over_12s"] += 1
        if reset_reason and after_checkpoint:
            diagnostics["filter_reset_events"] += 1
            if reset_reason == "LONG_GAP":
                diagnostics["long_gap_reset_events"] += 1
        raw_control = _signal(row.get("raw_effective_control"))
        evidence_quality = _finite(row.get("evidence_quality"), "evidence_quality")
        # Match RadarLeadershipEngine._stabilize_report's production readiness
        # gate before the filter applies its own stricter control-quality floor.
        ready = (
            str(row.get("radar_status") or "").upper() == "READY"
            and evidence_quality >= 0.45
        )
        if after_checkpoint:
            diagnostics["observations_after_checkpoint"] += 1
            if not ready or evidence_quality < RadarLeadershipStabilityFilter.MIN_CONTROL_QUALITY:
                diagnostics["input_quality_rejections"] += 1
            if ready and evidence_quality < RadarLeadershipStabilityFilter.MIN_CONTROL_QUALITY:
                diagnostics["ready_but_below_filter_quality"] += 1
            if (
                ready
                and evidence_quality >= RadarLeadershipStabilityFilter.MIN_CONTROL_QUALITY
                and bool(row.get("absorption_detected"))
                and not bool(row.get("reversal_confirmed"))
            ):
                diagnostics["unconfirmed_absorption_clears"] += 1
            if (
                ready and evidence_quality >= RadarLeadershipStabilityFilter.MIN_CONTROL_QUALITY
                and bool(row.get("reversal_confirmed"))
                and _signal(row.get("reversal_direction")) in DIRECTIONAL
            ):
                diagnostics["confirmed_reversal_inputs"] += 1

        if after_checkpoint and first_raw_opposition is None and ready and raw_control == (
            Signal.DOWN if checkpoint_signal == Signal.UP else Signal.UP
        ):
            first_raw_opposition = epoch

        snapshot = filter_engine.update(
            contract_ticker=ticker,
            now=epoch,
            raw_provisional_signal=_signal(row.get("raw_provisional_leader")),
            provisional_quality=_finite(
                row.get("provisional_quality"), "provisional_quality"
            ),
            provisional_context_state=str(
                row.get("raw_leadership_state") or "UNAVAILABLE"
            ),
            raw_effective_control=raw_control,
            raw_control_margin=_finite(
                row.get("raw_control_margin"), "raw_control_margin"
            ),
            evidence_quality=evidence_quality,
            inputs_ready=ready,
            absorption_detected=bool(row.get("absorption_detected")),
            reversal_confirmed=bool(row.get("reversal_confirmed")),
            reversal_direction=_signal(row.get("reversal_direction")),
        )
        previous_epoch = epoch
        if not after_checkpoint:
            continue

        samples_after_checkpoint += 1
        state = snapshot.control_state
        diagnostics["control_states"][state] = (
            diagnostics["control_states"].get(state, 0) + 1
        )
        candidate = snapshot.control_candidate.value
        diagnostics["candidate_directions"][candidate] += 1
        if state != previous_state:
            diagnostics["control_state_transitions"].append({
                "epoch_ts": epoch,
                "from": previous_state,
                "to": state,
                "candidate": candidate,
                "raw_signal": raw_control.value,
                "raw_margin": round(_finite(row.get("raw_control_margin"), "raw_control_margin"), 3),
                "smoothed_margin": round(filter_engine._smoothed_margin, 3),
                "evidence_quality": round(evidence_quality, 4),
                "ready": ready,
                "absorption_detected": bool(row.get("absorption_detected")),
                "reversal_confirmed": bool(row.get("reversal_confirmed")),
                "gap_seconds": round(gap, 3) if gap is not None else None,
                "reset_reason": reset_reason,
            })
            previous_state = state
        final_raw = raw_control if ready else Signal.WAIT
        final_stable = snapshot.effective_control
        final_snapshot = snapshot

        opposite = Signal.DOWN if checkpoint_signal == Signal.UP else Signal.UP
        if first_stable_reversal is None and snapshot.effective_control == opposite:
            first_stable_reversal = epoch

    if samples_after_checkpoint == 0 or final_snapshot is None:
        return {
            "contract_ticker": ticker,
            "checkpoint_signal": checkpoint_signal.value,
            "actual_outcome": actual_outcome.value,
            "raw_final_signal": "WAIT",
            "stable_final_signal": "WAIT",
            "raw_final_correct": None,
            "stable_final_correct": None,
            "samples_after_checkpoint": 0,
            "diagnostics": diagnostics,
            "last_observation_age_seconds": None,
            "reversal_delay_seconds": None,
            "reversal_detected": False,
            "status": "NO_POST_CHECKPOINT_SAMPLES",
            "settled_at_epoch": settled_at_epoch,
        }

    last_epoch = _finite(
        next(
            row["epoch_ts"] for row in reversed(ordered)
            if checkpoint_epoch < float(row["epoch_ts"]) < close_timestamp
        ),
        "last epoch",
    )
    last_age = max(0.0, close_timestamp - last_epoch)
    fresh_at_close = last_age <= MAX_FINAL_OBSERVATION_AGE_SECONDS
    if not fresh_at_close:
        final_raw = Signal.WAIT
        final_stable = Signal.WAIT

    reversal_delay = None
    if first_raw_opposition is not None and first_stable_reversal is not None:
        reversal_delay = round(max(0.0, first_stable_reversal - first_raw_opposition), 3)

    return {
        "contract_ticker": ticker,
        "checkpoint_signal": checkpoint_signal.value,
        "actual_outcome": actual_outcome.value,
        "raw_final_signal": final_raw.value,
        "stable_final_signal": final_stable.value,
        "raw_final_correct": (
            final_raw.value == actual_outcome.value
            if final_raw in DIRECTIONAL else None
        ),
        "stable_final_correct": (
            final_stable.value == actual_outcome.value
            if final_stable in DIRECTIONAL else None
        ),
        "samples_after_checkpoint": samples_after_checkpoint,
        "diagnostics": diagnostics,
        "last_observation_age_seconds": round(last_age, 3),
        "reversal_delay_seconds": reversal_delay,
        "reversal_detected": first_stable_reversal is not None,
        "reversal_was_correct": (
            first_stable_reversal is not None
            and (
                Signal.DOWN if checkpoint_signal == Signal.UP else Signal.UP
            ) == actual_outcome
        ) if first_stable_reversal is not None else None,
        "status": "READY" if fresh_at_close else "STALE_FINAL_OBSERVATION",
        "settled_at_epoch": settled_at_epoch,
    }


def evaluate_radar_leadership_replay(
    rows: Iterable[dict], *, development_fraction: float = 0.70
) -> dict:
    """Compare raw and stabilized final contract directions on a chronological holdout."""
    if not 0.50 <= float(development_fraction) < 1.0:
        raise ValueError("development_fraction must be between 0.50 and 1.0")

    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Every raw radar replay row must be a dictionary")
        ticker = str(row.get("contract_ticker") or "")
        if ticker:
            grouped[ticker].append(row)

    evaluated = [_evaluate_contract(grouped[ticker]) for ticker in sorted(grouped)]
    evaluated.sort(key=lambda row: (row["settled_at_epoch"], row["contract_ticker"]))

    count = len(evaluated)
    if count <= 1:
        split_index = 0
    else:
        split_index = min(count - 1, max(1, int(math.floor(count * development_fraction))))
    development = evaluated[:split_index]
    holdout = evaluated[split_index:]

    def compare(group: list[dict]) -> dict:
        raw = _score_contracts([
            {**row, "signal": row["raw_final_signal"]}
            for row in group if row["status"] == "READY"
        ])
        stable = _score_contracts([
            {**row, "signal": row["stable_final_signal"]}
            for row in group if row["status"] == "READY"
        ])
        delays = [
            row["reversal_delay_seconds"] for row in group
            if row["reversal_delay_seconds"] is not None
        ]
        return {
            "eligible_contracts": sum(row["status"] == "READY" for row in group),
            "stale_or_missing_contracts": sum(row["status"] != "READY" for row in group),
            "raw": raw,
            "stabilized": stable,
            "confirmed_reversal_events": sum(row["reversal_detected"] for row in group),
            "reversal_events_correct": sum(row.get("reversal_was_correct") is True for row in group),
            "mean_reversal_delay_seconds": (
                round(sum(delays) / len(delays), 3) if delays else None
            ),
        }

    return {
        "research_only": True,
        "source": "ONE_SECOND_RAW_RADAR_WITH_KALSHI_VERIFIED_SETTLEMENTS",
        "split": {
            "method": "CHRONOLOGICAL_BY_SETTLEMENT_TIME",
            "development_fraction": float(development_fraction),
            "development_contracts": len(development),
            "holdout_contracts": len(holdout),
        },
        "all_contracts": len(evaluated),
        "development": compare(development),
        "holdout": compare(holdout),
        "contract_results": evaluated,
        "warning": (
            "This is historical replay, not a profitability estimate or a live accuracy guarantee. "
            "Contracts without a fresh final observation are excluded from directional scoring."
        ),
    }
