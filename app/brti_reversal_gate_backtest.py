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



def _middle_persistence_candidate(
    rows: list[dict],
    min_persistence: int,
    max_gap_seconds: float,
) -> dict | None:
    """Research-only BRTI persistence allowing radar WAIT, but never opposition.

    The first candidate must be a confirmed opposing radar control. Each
    subsequent observation must keep official BRTI fresh and aligned, while
    radar control may remain proposed, WAIT, or absent. An explicit return to
    the PRIMARY_10M direction (or any other non-WAIT directional state) breaks
    the run. Observations are consecutive persisted rows; gaps are bounded.
    """
    ordered = sorted(rows, key=lambda row: float(row["epoch_ts"]))
    if not ordered:
        return None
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
        if (
            not isinstance(radar, dict)
            or radar.get("reversal_confirmed") is not True
        ):
            continue
        proposed = _direction(radar.get("effective_control"))
        if proposed is None or proposed == reference:
            continue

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
            if not isinstance(follow_radar, dict):
                break

            # First row is the confirmed candidate. Later rows can be
            # uncertain/WAIT, but must never actively oppose the proposal.
            control = follow_radar.get("effective_control")
            normalized_control = str(control or "").upper()
            if persistence == 0:
                if (
                    follow_radar.get("reversal_confirmed") is not True
                    or _direction(control) != proposed
                ):
                    break
            elif normalized_control not in ("", "WAIT", proposed):
                break

            follow_brti, follow_status = _brti_direction(follow_payload, follow_epoch)
            if follow_status != "READY" or follow_brti != proposed:
                break
            persistence += 1
            previous_epoch = follow_epoch
            if persistence >= min_persistence:
                return {
                    "contract_ticker": row["contract_ticker"],
                    "reference_signal": reference,
                    "proposed_reversal": proposed,
                    "actual_outcome": row["actual_outcome"],
                    "seconds_remaining": float(row["seconds_remaining"]),
                    "epoch_ts": epoch,
                    "warning_type": "BRTI_NO_OPPOSING_RADAR",
                    "persistence_count": persistence,
                }
        # Preserve first-candidate semantics: do not skip a failed first
        # candidate and promote a later candidate from the same contract.
        return None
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




def _research_feature_profile(payload: dict, reference: str, proposed: str) -> dict:
    """Capture contemporaneous evidence disagreements for research-only breakdowns."""
    radar = payload.get("radar_leadership") or {}
    evidence = payload.get("evidence") or {}
    families = evidence.get("evidence_families") if isinstance(evidence, dict) else {}
    families = families if isinstance(families, dict) else {}

    def family_signal(name: str) -> str | None:
        family = families.get(name) or {}
        return _direction(family.get("signal")) if isinstance(family, dict) else None

    def family_score(name: str) -> float | None:
        family = families.get(name) or {}
        score = family.get("score") if isinstance(family, dict) else None
        return float(score) if _finite(score) else None

    def alignment(value: Any) -> bool | None:
        direction = _direction(value)
        return direction == proposed if direction is not None else None

    def text_value(value: Any) -> str:
        return str(value).upper() if value not in (None, "") else "UNKNOWN"

    radar_snapshot = payload.get("settlement_win_radar") or {}
    radar_snapshot = radar_snapshot if isinstance(radar_snapshot, dict) else {}
    brti_price = radar_snapshot.get("brti_price")
    strike_price = radar_snapshot.get("strike_price")
    brti_price = float(brti_price) if _finite(brti_price) else None
    strike_price = float(strike_price) if _finite(strike_price) else None
    brti_distance_usd = (
        brti_price - strike_price
        if brti_price is not None and strike_price is not None else None
    )
    brti_distance_bps = (
        brti_distance_usd / strike_price * 10000.0
        if brti_distance_usd is not None and strike_price and strike_price > 0
        else None
    )
    persistence = payload.get("early_direction_persistence") or {}
    persistence = persistence if isinstance(persistence, dict) else {}
    eligibility = payload.get("input_eligibility") or {}
    eligibility = eligibility if isinstance(eligibility, dict) else {}
    passive_liquidity_score = family_score("passive_liquidity")
    reference_sign = 1.0 if reference == "UP" else -1.0

    return {
        "radar_control_aligned": alignment(radar.get("effective_control")),
        "aggressive_flow_aligned": alignment(family_signal("aggressive_flow")),
        "price_response_aligned": alignment(family_signal("price_response")),
        "cross_venue_status": text_value(radar.get("cross_venue_status")),
        "cross_venue_signal": _direction(radar.get("cross_venue_signal")) or "WAIT",
        "kalshi_market_signal": _direction(radar.get("kalshi_market_signal")) or "WAIT",
        "leadership_state": text_value(radar.get("leadership_state")),
        "absorption_state": text_value(radar.get("absorption_state")),
        "regime": text_value((payload.get("regime") or {}).get("regime")
                             if isinstance(payload.get("regime"), dict) else None),
        "absorption_detected": bool((payload.get("weakness") or {}).get("absorption_detected", False))
                              if isinstance(payload.get("weakness") or {}, dict) else False,
        "momentum_fading": bool((payload.get("weakness") or {}).get("momentum_fading", False))
                          if isinstance(payload.get("weakness") or {}, dict) else False,
        "volume_divergence": bool((payload.get("weakness") or {}).get("volume_divergence", False))
                             if isinstance(payload.get("weakness") or {}, dict) else False,
        "official_brti_fresh": eligibility.get("official_brti_fresh") is True,
        "early_persistence_status": text_value(persistence.get("status")),
        "early_persistence_original_signal": _direction(persistence.get("original_signal")),
        "brti_price": brti_price,
        "strike_price": strike_price,
        "brti_distance_usd": brti_distance_usd,
        "brti_distance_bps": brti_distance_bps,
        "aggressive_flow_score": family_score("aggressive_flow"),
        "price_response_score": family_score("price_response"),
        "passive_liquidity_score": passive_liquidity_score,
        "passive_liquidity_score_aligned_to_checkpoint": (
            reference_sign * passive_liquidity_score
            if passive_liquidity_score is not None else None
        ),
    }


def _first_brti_opportunity(rows: list[dict]) -> dict | None:
    """Return the first fresh official-BRTI observation opposing PRIMARY_10M.

    This opportunity population includes contracts that never satisfy either
    warning rule, so feature comparisons have non-warning controls.
    """
    ordered = sorted(rows, key=lambda row: float(row["epoch_ts"]))
    if not ordered:
        return None
    checkpoint_epoch = float(ordered[0]["primary_checkpoint_epoch_ts"])
    reference = _direction(ordered[0].get("primary_checkpoint_signal"))
    if reference is None:
        return None
    for row in ordered:
        epoch = float(row["epoch_ts"])
        if epoch <= checkpoint_epoch:
            continue
        payload = row.get("payload") or {}
        if not isinstance(payload, dict):
            continue
        proposed, status = _brti_direction(payload, epoch)
        if status != "READY" or proposed == reference:
            continue
        return {
            "contract_ticker": row["contract_ticker"],
            "proposed_reversal": proposed,
            "actual_outcome": row["actual_outcome"],
            "epoch_ts": epoch,
            "feature_profile": _research_feature_profile(payload, reference, proposed),
        }
    return None


def _feature_breakdown(
    opportunities: dict[str, dict],
    warnings: dict[str, dict],
    contract_truth: dict[str, dict],
) -> dict:
    """Compare first-opportunity direction outcomes and later warning status separately."""
    dimensions = (
        "radar_control_aligned", "aggressive_flow_aligned", "price_response_aligned",
        "cross_venue_status", "cross_venue_signal", "kalshi_market_signal",
        "leadership_state", "absorption_state", "regime", "absorption_detected",
        "momentum_fading", "volume_divergence",
    )
    breakdown: dict[str, dict] = {name: {} for name in dimensions}
    alignment_cohorts: dict[str, dict] = {}

    def update(
        groups: dict,
        key: str,
        warned: bool,
        opportunity_correct: bool,
        warning_direction_matches: bool | None,
    ) -> None:
        bucket = groups.setdefault(key, {
            "opportunities": 0, "warnings": 0, "no_warning_opportunities": 0,
            "true_positives": 0, "false_positives": 0,
            "no_warning_true_reversals": 0, "no_warning_false_reversals": 0,
            "warning_direction_matches_opportunity": 0,
            "warning_direction_mismatches_opportunity": 0,
        })
        bucket["opportunities"] += 1
        if warned:
            bucket["warnings"] += 1
            bucket["true_positives" if opportunity_correct else "false_positives"] += 1
            bucket[
                "warning_direction_matches_opportunity"
                if warning_direction_matches else "warning_direction_mismatches_opportunity"
            ] += 1
        else:
            bucket["no_warning_opportunities"] += 1
            bucket[
                "no_warning_true_reversals" if opportunity_correct
                else "no_warning_false_reversals"
            ] += 1

    warning_direction_matches = 0
    warning_direction_mismatches = 0
    for ticker, opportunity in opportunities.items():
        profile = opportunity.get("feature_profile") or {}
        warning = warnings.get(ticker)
        warned = warning is not None
        # Feature outcomes always use the direction at the first fresh
        # opposing-BRTI opportunity. Whether a warning later occurs, and
        # whether its direction still matches, are separate diagnostics.
        opportunity_direction = _direction(opportunity.get("proposed_reversal"))
        opportunity_correct = (
            opportunity_direction == contract_truth[ticker]["actual_outcome"]
        )
        warning_direction_matches_opportunity = None
        if warned:
            warning_direction_matches_opportunity = (
                _direction(warning.get("proposed_reversal")) == opportunity_direction
            )
            if warning_direction_matches_opportunity:
                warning_direction_matches += 1
            else:
                warning_direction_mismatches += 1

        for dimension in dimensions:
            value = profile.get(dimension)
            key = "UNKNOWN" if value is None else str(value)
            update(
                breakdown[dimension], key, warned, opportunity_correct,
                warning_direction_matches_opportunity,
            )
        alignment_key = "/".join(
            "Y" if profile.get(name) is True else "N" if profile.get(name) is False else "?"
            for name in ("radar_control_aligned", "aggressive_flow_aligned", "price_response_aligned")
        )
        update(
            alignment_cohorts, alignment_key, warned, opportunity_correct,
            warning_direction_matches_opportunity,
        )

    for groups in (*breakdown.values(), alignment_cohorts):
        for bucket in groups.values():
            bucket["warning_rate_pct"] = round(
                bucket["warnings"] / bucket["opportunities"] * 100.0, 2
            ) if bucket["opportunities"] else None
            bucket["precision_pct"] = round(
                bucket["true_positives"] / bucket["warnings"] * 100.0
            ) if bucket["warnings"] else None

    return {
        "opportunity_population": len(opportunities),
        "opportunity_outcome_direction": "FIRST_OPPOSING_BRTI_OPPORTUNITY",
        "warning_direction_consistency": {
            "warnings_with_opportunity": warning_direction_matches + warning_direction_mismatches,
            "warnings_matching_opportunity_direction": warning_direction_matches,
            "warnings_mismatching_opportunity_direction": warning_direction_mismatches,
        },
        "by_feature": breakdown,
        "alignment_cohorts": alignment_cohorts,
    }


def _research_reversal_warning_candidates(
    rows: list[dict],
    *,
    liquidity_opposition_threshold: float = 0.0,
) -> dict[str, dict[str, dict]]:
    """Build independent strict-radar and persistence/liquidity research warnings."""
    ordered = sorted(rows, key=lambda row: float(row["epoch_ts"]))
    if not ordered:
        return {"strict_radar": {}, "persistence_liquidity": {}, "combined": {}}

    reference = _direction(ordered[0].get("primary_checkpoint_signal"))
    if reference is None:
        return {"strict_radar": {}, "persistence_liquidity": {}, "combined": {}}

    strict: dict[str, dict] = {}
    persistence_liquidity: dict[str, dict] = {}
    reference_sign = 1.0 if reference == "UP" else -1.0

    for row in ordered:
        epoch = float(row["epoch_ts"])
        if epoch <= float(row["primary_checkpoint_epoch_ts"]):
            continue
        payload = row.get("payload") or {}
        if not isinstance(payload, dict):
            continue
        brti_direction, brti_status = _brti_direction(payload, epoch)
        if brti_status != "READY" or brti_direction == reference:
            continue

        radar = payload.get("radar_leadership") or {}
        if (
            isinstance(radar, dict)
            and radar.get("reversal_confirmed") is True
            and _direction(radar.get("effective_control")) == brti_direction
            and "strict_radar" not in strict
        ):
            strict["strict_radar"] = {
                "contract_ticker": row["contract_ticker"],
                "reference_signal": reference,
                "proposed_reversal": brti_direction,
                "actual_outcome": row["actual_outcome"],
                "seconds_remaining": float(row["seconds_remaining"]),
                "epoch_ts": epoch,
                "warning_type": "STRICT_RADAR_BRTI",
                "feature_profile": _research_feature_profile(payload, reference, brti_direction),
            }

        persistence = payload.get("early_direction_persistence") or {}
        evidence = payload.get("evidence") or {}
        families = evidence.get("evidence_families") if isinstance(evidence, dict) else {}
        passive = families.get("passive_liquidity") if isinstance(families, dict) else {}
        liquidity_score = passive.get("score") if isinstance(passive, dict) else None
        if (
            isinstance(persistence, dict)
            and persistence.get("status") == "REVERSAL_RISK"
            and _direction(persistence.get("original_signal")) == reference
            and _finite(liquidity_score)
            and reference_sign * float(liquidity_score) <= liquidity_opposition_threshold
            and "persistence_liquidity" not in persistence_liquidity
        ):
            persistence_liquidity["persistence_liquidity"] = {
                "contract_ticker": row["contract_ticker"],
                "reference_signal": reference,
                "proposed_reversal": brti_direction,
                "actual_outcome": row["actual_outcome"],
                "seconds_remaining": float(row["seconds_remaining"]),
                "epoch_ts": epoch,
                "warning_type": "PERSISTENCE_BRTI_LIQUIDITY",
                "liquidity_score_aligned_to_checkpoint": reference_sign * float(liquidity_score),
                "feature_profile": _research_feature_profile(payload, reference, brti_direction),
            }

        if "strict_radar" in strict and "persistence_liquidity" in persistence_liquidity:
            break

    strict_event = strict.get("strict_radar")
    persistence_event = persistence_liquidity.get("persistence_liquidity")
    candidates = [event for event in (strict_event, persistence_event) if event is not None]
    combined = {}
    if candidates:
        # Keep the earliest actionable warning; strict radar wins exact-time ties.
        combined["combined"] = min(
            candidates,
            key=lambda event: (
                event["epoch_ts"],
                0 if event["warning_type"] == "STRICT_RADAR_BRTI" else 1,
            ),
        )
    return {
        "strict_radar": strict,
        "persistence_liquidity": persistence_liquidity,
        "combined": combined,
    }


def _research_warning_metrics(
    warnings: dict[str, dict],
    contract_truth: dict[str, dict],
    opportunities: dict[str, dict],
) -> dict:
    """Score hypothetical checkpoint reversals without changing any live decision."""
    actual_reversals = {
        ticker for ticker, truth in contract_truth.items()
        if truth["primary_checkpoint_signal"] != truth["actual_outcome"]
    }
    true_positives = {
        ticker for ticker, warning in warnings.items()
        if warning["proposed_reversal"] == contract_truth[ticker]["actual_outcome"]
    }
    false_positives = set(warnings) - true_positives
    adjusted_correct = sum(
        (
            warnings[ticker]["proposed_reversal"]
            if ticker in warnings
            else truth["primary_checkpoint_signal"]
        ) == truth["actual_outcome"]
        for ticker, truth in contract_truth.items()
    )
    baseline_correct = sum(
        truth["primary_checkpoint_signal"] == truth["actual_outcome"]
        for truth in contract_truth.values()
    )
    warning_details = []
    false_positive_details = []
    for ticker in sorted(warnings):
        warning = warnings[ticker]
        truth = contract_truth[ticker]
        detail = {
            "contract_ticker": ticker,
            "reference_signal": truth["primary_checkpoint_signal"],
            "proposed_reversal": warning.get("proposed_reversal"),
            "actual_outcome": truth["actual_outcome"],
            "is_true_positive": ticker in true_positives,
            "warning_type": warning.get("warning_type"),
            "seconds_remaining": warning.get("seconds_remaining"),
            "epoch_ts": warning.get("epoch_ts"),
            "liquidity_score_aligned_to_checkpoint": warning.get(
                "liquidity_score_aligned_to_checkpoint"
            ),
            "feature_profile": warning.get("feature_profile") or {},
        }
        warning_details.append(detail)
        if ticker in false_positives:
            false_positive_details.append(detail)

    return {
        "eligible_contracts": len(contract_truth),
        "baseline_correct": baseline_correct,
        "baseline_accuracy_pct": round(baseline_correct / len(contract_truth) * 100.0, 2)
        if contract_truth else None,
        "warnings": len(warnings),
        "true_positives": len(true_positives),
        "false_positives": len(false_positives),
        "precision_pct": round(len(true_positives) / len(warnings) * 100.0, 2)
        if warnings else None,
        "actual_checkpoint_to_settlement_reversals": len(actual_reversals),
        "recall_pct": round(len(true_positives) / len(actual_reversals) * 100.0, 2)
        if actual_reversals else None,
        "hypothetical_adjusted_correct": adjusted_correct,
        "hypothetical_adjusted_accuracy_pct": round(
            adjusted_correct / len(contract_truth) * 100.0, 2
        ) if contract_truth else None,
        "warning_details": warning_details,
        "false_positive_details": false_positive_details,
        "feature_breakdown": _feature_breakdown(opportunities, warnings, contract_truth),
    }



def _is_pre_settlement_observation(row: dict) -> bool:
    """Require the exact observation timestamp to precede contract close."""
    payload = row.get("payload") or {}
    contract = payload.get("contract") if isinstance(payload, dict) else None
    close_ts = contract.get("close_timestamp") if isinstance(contract, dict) else None
    epoch_ts = row.get("epoch_ts")
    remaining = row.get("seconds_remaining")
    return (
        _finite(close_ts)
        and _finite(epoch_ts)
        and _finite(remaining)
        and float(epoch_ts) < float(close_ts)
        and float(remaining) > 0.0
    )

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
    middle_persistence_events = []
    contract_close = {}
    contract_truth = {}
    by_contract: dict[str, list[dict]] = {}
    research_candidates: dict[str, dict[str, dict]] = {}
    feature_opportunities: dict[str, dict] = {}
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
        post_checkpoint_rows = [
            item for item in all_rows
            if item["epoch_ts"] is not None and item["epoch_ts"] > checkpoint_epoch
        ]
        # Never let a post-close or zero-time-left snapshot create a warning,
        # opportunity, or persistence run. Use the exact payload evaluation
        # timestamp against that snapshot's contract close timestamp.
        contract_rows = [
            item for item in post_checkpoint_rows
            if _is_pre_settlement_observation(item)
        ]
        rejected += len(post_checkpoint_rows) - len(contract_rows)
        if contract_rows:
            by_contract[ticker] = contract_rows
            event = _first_candidate(contract_rows, min_persistence, float(max_gap_seconds))
            if event is not None:
                events.append(event)
            middle_event = _middle_persistence_candidate(
                contract_rows, min_persistence, float(max_gap_seconds)
            )
            if middle_event is not None:
                middle_persistence_events.append(middle_event)
            opportunity = _first_brti_opportunity(contract_rows)
            if opportunity is not None:
                feature_opportunities[ticker] = opportunity
            research_candidates[ticker] = _research_reversal_warning_candidates(
                contract_rows, liquidity_opposition_threshold=0.0
            )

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
    middle_train = [
        event for event in middle_persistence_events
        if event["contract_ticker"] in train_tickers
    ]
    middle_holdout = [
        event for event in middle_persistence_events
        if event["contract_ticker"] in holdout_tickers
    ]
    train_truth = {ticker: contract_truth[ticker] for ticker in train_tickers}
    holdout_truth = {ticker: contract_truth[ticker] for ticker in holdout_tickers}

    def warnings_for(tickers: set[str], candidate_type: str) -> dict[str, dict]:
        return {
            ticker: candidate_map[candidate_type][candidate_type]
            for ticker, candidate_map in research_candidates.items()
            if ticker in tickers
            and candidate_type in candidate_map
            and candidate_type in candidate_map[candidate_type]
        }

    def opportunities_for(tickers: set[str]) -> dict[str, dict]:
        return {
            ticker: event for ticker, event in feature_opportunities.items()
            if ticker in tickers
        }

    research_comparison = {}
    for split_name, split_tickers, split_truth in (
        ("train", train_tickers, train_truth),
        ("holdout", holdout_tickers, holdout_truth),
    ):
        research_comparison[split_name] = {
            "strict_radar_brti": _research_warning_metrics(
                warnings_for(split_tickers, "strict_radar"), split_truth,
                opportunities_for(split_tickers),
            ),
            "persistence_brti_liquidity": _research_warning_metrics(
                warnings_for(split_tickers, "persistence_liquidity"), split_truth,
                opportunities_for(split_tickers),
            ),
            "combined": _research_warning_metrics(
                warnings_for(split_tickers, "combined"), split_truth,
                opportunities_for(split_tickers),
            ),
        }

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
        "research_warning_liquidity_opposition_threshold": 0.0,
        "contracts_with_first_opposing_brti_opportunity": len(feature_opportunities),
        "research_warning_comparison": research_comparison,
        "persistence_variant_comparison": {
            "rule": (
                "First confirmed opposing radar candidate plus consecutive fresh, "
                "aligned official-BRTI observations; later radar may be proposed, "
                "WAIT, or absent, but may not actively oppose the proposal."
            ),
            "train": _research_warning_metrics(
                {event["contract_ticker"]: event for event in middle_train}, train_truth,
                opportunities_for(train_tickers),
            ),
            "holdout": _research_warning_metrics(
                {event["contract_ticker"]: event for event in middle_holdout}, holdout_truth,
                opportunities_for(holdout_tickers),
            ),
        },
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
            "Feature comparisons use the first fresh opposing-BRTI opportunity per contract, including opportunities with no generated warning.",
            "Feature comparisons are descriptive and do not establish causal or out-of-sample predictive value.",
            "Feature comparisons use the first fresh opposing-BRTI opportunity per contract, including opportunities with no generated warning.",
            "Feature comparisons are descriptive and do not establish causal or out-of-sample predictive value.",
            "The combined research warning is the earliest of strict radar/BRTI confirmation and persistence-risk/BRTI-opposing/passive-liquidity evidence.",
            "The persistence/liquidity research warning requires passive-liquidity evidence not to support the PRIMARY_10M direction (aligned score <= 0).",
            "Research warning accuracy is a hypothetical checkpoint reversal, not a live system result or trading return.",
            "This research evaluator does not alter live warnings, forecasts, locks, or execution.",
        ],
    }
