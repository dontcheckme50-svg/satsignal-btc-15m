"""Matched-cohort settlement comparison for immutable SATSIGNAL checkpoints.

Only records joined to KALSHI_VERIFIED contract outcomes are accepted.
This is descriptive, read-only research; it never changes live prediction logic.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
import re

OFFICIAL_TICKER_PATTERN = re.compile(r"^KXBTC15M-[0-9]{2}[A-Z]{3}[0-9]{6}-[0-9]{2}$")

CHECKPOINT_TYPES = (
    "PRIMARY_10M",
    "CONFIRM_7M",
    "BACKUP_5M",
    "SETTLEMENT_2M",
)
CORE_CHECKPOINT_TYPES = (
    "PRIMARY_10M",
    "CONFIRM_7M",
    "SETTLEMENT_2M",
)
MIN_DESCRIPTIVE_SAMPLE = 30


def _finite_number(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _normalise_row(raw: dict) -> dict | None:
    if not isinstance(raw, dict):
        return None

    ticker = str(raw.get("contract_ticker") or "")
    checkpoint_type = str(raw.get("checkpoint_type") or "").upper()
    signal = str(raw.get("signal") or "").upper()
    outcome = str(raw.get("actual_outcome") or "").upper()
    source = str(raw.get("settlement_source") or "").upper()

    if not OFFICIAL_TICKER_PATTERN.fullmatch(ticker):
        return None
    if checkpoint_type not in CHECKPOINT_TYPES:
        return None
    if signal not in ("UP", "DOWN", "WAIT") or outcome not in ("UP", "DOWN"):
        return None
    if source != "KALSHI_VERIFIED":
        return None

    epoch_ts = _finite_number(raw.get("epoch_ts"))
    seconds_remaining = _finite_number(raw.get("seconds_remaining"))
    confidence = _finite_number(raw.get("confidence"))
    up_probability = _finite_number(raw.get("up_prob"))
    down_probability = _finite_number(raw.get("down_prob"))

    if (
        epoch_ts is None
        or seconds_remaining is None
        or seconds_remaining < 0
        or confidence is None
        or not 0.0 <= confidence <= 100.0
        or up_probability is None
        or down_probability is None
        or not 0.0 <= up_probability <= 1.0
        or not 0.0 <= down_probability <= 1.0
        or abs(up_probability + down_probability - 1.0) > 0.02
    ):
        return None

    payload = raw.get("payload")
    if not isinstance(payload, dict):
        payload = raw.get("payload_json")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except (TypeError, ValueError):
            payload = {}
    if not isinstance(payload, dict):
        payload = {}

    two_minute_detail = payload.get("settlement_2m_evidence_v1")
    if not isinstance(two_minute_detail, dict):
        two_minute_detail = {}
    late_capture = payload.get("late_capture")
    if not isinstance(late_capture, bool):
        late_capture = two_minute_detail.get("late_capture")
    if not isinstance(late_capture, bool):
        late_capture = None

    capture_target = _finite_number(payload.get("capture_target_seconds"))
    if capture_target is None:
        capture_target = _finite_number(two_minute_detail.get("capture_target_seconds"))

    return {
        "contract_ticker": ticker,
        "checkpoint_type": checkpoint_type,
        "epoch_ts": epoch_ts,
        "seconds_remaining": seconds_remaining,
        "signal": signal,
        "confidence": confidence,
        "up_prob": up_probability,
        "down_prob": down_probability,
        "actual_outcome": outcome,
        "settlement_source": source,
        "late_capture": late_capture,
        "capture_target_seconds": capture_target,
    }


def _summarise(rows: list[dict]) -> dict:
    directional = [row for row in rows if row["signal"] in ("UP", "DOWN")]
    wins = sum(row["signal"] == row["actual_outcome"] for row in directional)
    losses = len(directional) - wins
    passes = len(rows) - len(directional)
    brier_values = [
        (row["up_prob"] - (1.0 if row["actual_outcome"] == "UP" else 0.0)) ** 2
        for row in rows
    ]
    count = len(rows)
    timing_known = [row for row in rows if row["late_capture"] is not None]
    late_count = sum(row["late_capture"] is True for row in timing_known)
    on_time_count = sum(row["late_capture"] is False for row in timing_known)
    remaining_values = [row["seconds_remaining"] for row in rows]

    return {
        "verified_records": count,
        "contracts": len({row["contract_ticker"] for row in rows}),
        "directional_calls": len(directional),
        "passes": passes,
        "wins": wins,
        "losses": losses,
        "directional_accuracy_pct": (
            round(wins / len(directional) * 100.0, 2) if directional else None
        ),
        "directional_coverage_pct": (
            round(len(directional) / count * 100.0, 2) if count else None
        ),
        "pass_rate_pct": round(passes / count * 100.0, 2) if count else None,
        "brier_score": (
            round(sum(brier_values) / len(brier_values), 6) if brier_values else None
        ),
        "mean_directional_confidence_pct": (
            round(sum(row["confidence"] for row in directional) / len(directional), 2)
            if directional else None
        ),
        "mean_seconds_remaining_at_capture": (
            round(sum(remaining_values) / len(remaining_values), 2)
            if remaining_values else None
        ),
        "on_time_captures": on_time_count,
        "late_captures": late_count,
        "capture_timing_unknown": count - len(timing_known),
        "late_capture_pct_of_known_timing": (
            round(late_count / len(timing_known) * 100.0, 2)
            if timing_known else None
        ),
        "sample_status": (
            "DESCRIPTIVE_ONLY"
            if count >= MIN_DESCRIPTIVE_SAMPLE else "LIMITED_SAMPLE"
        ),
        "minimum_descriptive_sample": MIN_DESCRIPTIVE_SAMPLE,
    }


def _matched_cohort(
    by_contract: dict[str, dict],
    required_types: tuple[str, ...],
    selected_tickers: list[str] | None = None,
) -> dict:
    candidates = selected_tickers if selected_tickers is not None else by_contract.keys()
    tickers = sorted(
        ticker
        for ticker in candidates
        if ticker in by_contract
        and all(checkpoint in by_contract[ticker] for checkpoint in required_types)
    )
    metrics = {
        checkpoint: _summarise([
            by_contract[ticker][checkpoint] for ticker in tickers
        ])
        for checkpoint in required_types
    }
    return {
        "matched_contracts": len(tickers),
        "required_checkpoint_types": list(required_types),
        "metrics": metrics,
    }


def _paired_transition(
    by_contract: dict[str, dict],
    tickers: list[str],
    earlier_type: str,
    later_type: str,
) -> dict:
    pairs = [
        (by_contract[ticker][earlier_type], by_contract[ticker][later_type])
        for ticker in tickers
        if earlier_type in by_contract[ticker] and later_type in by_contract[ticker]
    ]
    both_directional = [
        (earlier, later)
        for earlier, later in pairs
        if earlier["signal"] in ("UP", "DOWN")
        and later["signal"] in ("UP", "DOWN")
    ]

    earlier_wins = sum(
        earlier["signal"] == earlier["actual_outcome"]
        for earlier, _later in both_directional
    )
    later_wins = sum(
        later["signal"] == later["actual_outcome"]
        for _earlier, later in both_directional
    )
    flips = [
        (earlier, later)
        for earlier, later in both_directional
        if earlier["signal"] != later["signal"]
    ]
    corrected = sum(
        earlier["signal"] != earlier["actual_outcome"]
        and later["signal"] == later["actual_outcome"]
        for earlier, later in flips
    )
    harmed = sum(
        earlier["signal"] == earlier["actual_outcome"]
        and later["signal"] != later["actual_outcome"]
        for earlier, later in flips
    )

    earlier_waits = sum(earlier["signal"] == "WAIT" for earlier, _later in pairs)
    later_waits = sum(later["signal"] == "WAIT" for _earlier, later in pairs)
    paired_count = len(both_directional)

    return {
        "earlier_checkpoint": earlier_type,
        "later_checkpoint": later_type,
        "paired_contracts": len(pairs),
        "both_directional_calls": paired_count,
        "earlier_waits": earlier_waits,
        "later_waits": later_waits,
        "earlier_accuracy_on_same_directional_pairs_pct": (
            round(earlier_wins / paired_count * 100.0, 2) if paired_count else None
        ),
        "later_accuracy_on_same_directional_pairs_pct": (
            round(later_wins / paired_count * 100.0, 2) if paired_count else None
        ),
        "later_minus_earlier_accuracy_pp": (
            round((later_wins - earlier_wins) / paired_count * 100.0, 2)
            if paired_count else None
        ),
        "direction_flips": len(flips),
        "flips_corrected_earlier_wrong_to_later_right": corrected,
        "flips_harmed_earlier_right_to_later_wrong": harmed,
        "flip_correction_rate_pct": (
            round(corrected / len(flips) * 100.0, 2) if flips else None
        ),
        "note": (
            "Accuracy delta uses only the exact paired contracts where both checkpoints "
            "issued UP/DOWN. WAIT counts are reported separately and are not losses."
        ),
    }


def evaluate_checkpoint_comparison(rows: list[dict]) -> dict:
    """Compare checkpoint forecasts using verified outcomes and identical cohorts."""
    by_contract: dict[str, dict[str, dict]] = defaultdict(dict)
    rejected_rows = 0
    duplicate_rows_ignored = 0

    normalised = []
    for raw in rows:
        row = _normalise_row(raw)
        if row is None:
            rejected_rows += 1
            continue
        normalised.append(row)

    # The database enforces one immutable row per contract/checkpoint. If a
    # duplicate appears in a supplied dataset, retain the earliest persisted
    # record and disclose the duplicate instead of allowing replacement.
    normalised.sort(key=lambda row: (row["epoch_ts"], row["contract_ticker"]))
    for row in normalised:
        contract_records = by_contract[row["contract_ticker"]]
        if row["checkpoint_type"] in contract_records:
            duplicate_rows_ignored += 1
            continue
        contract_records[row["checkpoint_type"]] = row

    available_metrics = {
        checkpoint: _summarise([
            records[checkpoint]
            for records in by_contract.values()
            if checkpoint in records
        ])
        for checkpoint in CHECKPOINT_TYPES
    }

    core = _matched_cohort(by_contract, CORE_CHECKPOINT_TYPES)
    core_tickers = [
        ticker for ticker, records in by_contract.items()
        if all(checkpoint in records for checkpoint in CORE_CHECKPOINT_TYPES)
    ]
    backup = _matched_cohort(by_contract, CHECKPOINT_TYPES)
    backup_tickers = [
        ticker for ticker, records in by_contract.items()
        if all(checkpoint in records for checkpoint in CHECKPOINT_TYPES)
    ]
    core_on_time_tickers = [
        ticker for ticker in core_tickers
        if by_contract[ticker]["SETTLEMENT_2M"]["late_capture"] is False
    ]

    transitions = {
        "10m_to_2m": _paired_transition(
            by_contract, core_tickers, "PRIMARY_10M", "SETTLEMENT_2M"
        ),
        "7m_to_2m": _paired_transition(
            by_contract, core_tickers, "CONFIRM_7M", "SETTLEMENT_2M"
        ),
        "5m_backup_to_2m": _paired_transition(
            by_contract, backup_tickers, "BACKUP_5M", "SETTLEMENT_2M"
        ),
    }

    accepted_records = sum(len(records) for records in by_contract.values())
    return {
        "status": (
            "OK" if accepted_records else "NO_VERIFIED_CHECKPOINT_DATA"
        ),
        "settlement_source": "KALSHI_VERIFIED",
        "accepted_verified_records": accepted_records,
        "rejected_rows": rejected_rows,
        "duplicate_rows_ignored": duplicate_rows_ignored,
        "available_checkpoint_metrics": available_metrics,
        "matched_core_cohort": core,
        "matched_core_on_time_2m_cohort": _matched_cohort(
            by_contract, CORE_CHECKPOINT_TYPES, core_on_time_tickers
        ),
        "matched_conditional_backup_cohort": backup,
        "paired_direction_transitions": transitions,
        "on_time_2m_paired_direction_transitions": {
            "10m_to_2m": _paired_transition(
                by_contract, core_on_time_tickers, "PRIMARY_10M", "SETTLEMENT_2M"
            ),
            "7m_to_2m": _paired_transition(
                by_contract, core_on_time_tickers, "CONFIRM_7M", "SETTLEMENT_2M"
            ),
        },
        "method": (
            "Only official KXBTC15M checkpoint rows joined to KALSHI_VERIFIED outcomes "
            "are included. Each contract/checkpoint contributes at most one immutable "
            "record. The core matched cohort requires the 10m primary, 7m confirmation, "
            "and 2m settlement checkpoint on the same contracts. The 5m backup is "
            "conditional by design and is reported both on its available records and "
            "on the smaller four-checkpoint matched subset; it is not compared as if "
            "it covered every contract. The strict on-time 2m cohort includes only "
            "two-minute captures not marked late by the live capture process. Capture "
            "timing is summarized for each checkpoint type. Directional accuracy "
            "excludes WAIT, while WAIT is counted as a pass and contributes to coverage. "
            "Brier score uses stored "
            "UP probabilities for every verified record. Pairwise direction-change "
            "accuracy uses only contracts where both checkpoints issued UP/DOWN; WAIT "
            "counts are shown separately. This is descriptive historical scoring, not "
            "a live accuracy guarantee or permission to change production logic."
        ),
    }
