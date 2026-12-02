"""Leakage-safe scoring for persisted six-engine SATSIGNAL observations.

This is a snapshot evaluator, not a raw-tick replay. It scores only snapshots
recorded before contract close and joins them to verified official outcomes.
It never fits weights or changes live decisions.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from typing import Any, Iterable


OFFICIAL_TICKER_PREFIX = "KXBTC15M"
OFFICIAL_SETTLEMENT_SOURCE = "KALSHI_VERIFIED"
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


def _normalise_observation(raw: dict) -> dict | None:
    if not isinstance(raw, dict):
        return None
    ticker = str(raw.get("contract_ticker") or "")
    if not ticker.startswith(OFFICIAL_TICKER_PREFIX):
        return None
    if raw.get("settlement_source") != OFFICIAL_SETTLEMENT_SOURCE:
        return None
    if raw.get("settled") not in (1, True, "1", "true", "TRUE"):
        return None
    outcome = str(raw.get("actual_outcome") or "").upper()
    if outcome not in ("UP", "DOWN"):
        return None
    if not all(_finite(raw.get(k)) for k in ("epoch_ts", "seconds_remaining")):
        return None
    epoch = float(raw["epoch_ts"])
    remaining = float(raw["seconds_remaining"])
    if epoch <= 0.0 or remaining < 0.0:
        return None
    payload = raw.get("payload")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except (TypeError, ValueError):
            return None
    if not isinstance(payload, dict):
        return None
    # Test/simulation lifecycle snapshots must never enter real-market scoring,
    # even if a test settlement row was accidentally persisted as verified.
    final_snapshot = payload.get("final") or {}
    if isinstance(final_snapshot, dict) and str(
        final_snapshot.get("agreement_status") or ""
    ).strip().upper() in {"TEST", "SIMULATION", "DRY_RUN"}:
        return None
    contract = payload.get("contract") or {}
    if not isinstance(contract, dict):
        return None
    if (
        contract.get("ticker") != ticker
        or contract.get("is_official_kalshi") is not True
        or contract.get("strike_source") != "KALSHI_OFFICIAL"
        or not _finite(contract.get("strike_price"))
        or not _finite(contract.get("close_timestamp"))
        or not _finite(contract.get("open_timestamp"))
    ):
        return None
    if _finite(raw.get("locked_strike_price")) and not math.isclose(
        float(contract["strike_price"]), float(raw["locked_strike_price"]),
        rel_tol=0.0, abs_tol=0.01,
    ):
        return None
    opened, closed = float(contract["open_timestamp"]), float(contract["close_timestamp"])
    if not opened <= epoch < closed:
        return None
    # Remaining time is stored rounded to one decimal; allow a small clock
    # tolerance but reject snapshots that appear to belong to another cycle.
    if abs((closed - epoch) - remaining) > 2.0:
        return None
    return {
        "contract_ticker": ticker,
        "epoch_ts": epoch,
        "seconds_remaining": remaining,
        "close_timestamp": closed,
        "actual_outcome": outcome,
        "payload": payload,
    }


def _observation_rejection_reason(raw: dict) -> str:
    """Return one stable, privacy-safe reason an observation is excluded."""
    if not isinstance(raw, dict):
        return "invalid_row"
    ticker = str(raw.get("contract_ticker") or "")
    if not ticker.startswith(OFFICIAL_TICKER_PREFIX):
        return "non_official_contract_ticker"
    if raw.get("settlement_source") != OFFICIAL_SETTLEMENT_SOURCE:
        return "unverified_settlement_source"
    if raw.get("settled") not in (1, True, "1", "true", "TRUE"):
        return "not_marked_settled"
    if str(raw.get("actual_outcome") or "").upper() not in ("UP", "DOWN"):
        return "invalid_settlement_outcome"
    if not all(_finite(raw.get(k)) for k in ("epoch_ts", "seconds_remaining")):
        return "invalid_observation_timestamp"
    epoch = float(raw["epoch_ts"])
    remaining = float(raw["seconds_remaining"])
    if epoch <= 0.0 or remaining < 0.0:
        return "invalid_observation_time_range"
    payload = raw.get("payload")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except (TypeError, ValueError):
            return "malformed_payload_json"
    if not isinstance(payload, dict):
        return "missing_or_invalid_payload"
    final_snapshot = payload.get("final") or {}
    if isinstance(final_snapshot, dict) and str(
        final_snapshot.get("agreement_status") or ""
    ).strip().upper() in {"TEST", "SIMULATION", "DRY_RUN"}:
        return "test_or_simulation_observation"
    contract = payload.get("contract") or {}
    if not isinstance(contract, dict):
        return "missing_or_invalid_contract_metadata"
    if contract.get("ticker") != ticker:
        return "contract_ticker_mismatch"
    if contract.get("is_official_kalshi") is not True:
        return "contract_not_verified_official_kalshi"
    if contract.get("strike_source") != "KALSHI_OFFICIAL":
        return "non_official_strike_source"
    if not _finite(contract.get("strike_price")):
        return "missing_or_invalid_official_strike"
    if not _finite(contract.get("close_timestamp")) or not _finite(contract.get("open_timestamp")):
        return "missing_or_invalid_contract_window"
    if _finite(raw.get("locked_strike_price")) and not math.isclose(
        float(contract["strike_price"]), float(raw["locked_strike_price"]),
        rel_tol=0.0, abs_tol=0.01,
    ):
        return "locked_strike_mismatch"
    opened, closed = float(contract["open_timestamp"]), float(contract["close_timestamp"])
    if not opened <= epoch < closed:
        return "observation_outside_contract_window"
    if abs((closed - epoch) - remaining) > 2.0:
        return "remaining_time_mismatch"
    return "accepted"


def _model_snapshot(row: dict, model: str) -> dict | None:
    payload = row["payload"]
    if model == "evidence":
        section, signal_key, probability_key = payload.get("evidence"), "signal", None
    elif model == "early":
        section, signal_key, probability_key = payload.get("early"), "signal", "up_prob"
    elif model == "final":
        section, signal_key, probability_key = payload.get("final"), "signal", "up_probability"
    elif model == "forecast":
        section, signal_key, probability_key = payload.get("forecast"), "model_signal", "up_probability"
    else:
        return None
    if not isinstance(section, dict):
        return None
    signal = str(section.get(signal_key) or "").upper()
    if signal not in ("UP", "DOWN", "WAIT"):
        return None
    probability = section.get(probability_key) if probability_key else None
    if probability_key and (
        not _finite(probability) or not 0.0 <= float(probability) <= 1.0
    ):
        probability = None
    return {"signal": signal, "up_probability": float(probability) if probability is not None else None}


def _score_model(rows: list[dict], model: str) -> dict:
    by_contract: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for row in rows:
        snapshot = _model_snapshot(row, model)
        if snapshot is not None:
            by_contract[row["contract_ticker"]].append((row, snapshot))
    contract_briers, contract_log_losses, calls, contract_accuracy = [], [], [], []
    reliability_bins = [
        {"lower": index / 5.0, "upper": (index + 1) / 5.0,
         "count": 0, "predicted_sum": 0.0, "observed_sum": 0.0}
        for index in range(5)
    ]
    observations = probability_observations = 0
    for contract_rows in by_contract.values():
        local_briers, local_log_losses, local_calls = [], [], []
        for row, snapshot in contract_rows:
            observations += 1
            actual_up = 1.0 if row["actual_outcome"] == "UP" else 0.0
            probability = snapshot["up_probability"]
            if probability is not None:
                probability_observations += 1
                score = (probability - actual_up) ** 2
                local_briers.append(score)
                clipped = min(1.0 - 1e-6, max(1e-6, probability))
                local_log_losses.append(
                    -(actual_up * math.log(clipped)
                      + (1.0 - actual_up) * math.log(1.0 - clipped))
                )
                bin_index = min(4, int(probability * 5.0))
                bucket = reliability_bins[bin_index]
                bucket["count"] += 1
                bucket["predicted_sum"] += probability
                bucket["observed_sum"] += actual_up
            if snapshot["signal"] in ("UP", "DOWN"):
                correct = int(snapshot["signal"] == row["actual_outcome"])
                calls.append(correct)
                local_calls.append(correct)
        if local_briers:
            contract_briers.append(sum(local_briers) / len(local_briers))
            contract_log_losses.append(sum(local_log_losses) / len(local_log_losses))
        if local_calls:
            contract_accuracy.append(sum(local_calls) / len(local_calls))

    total_probabilities = sum(bucket["count"] for bucket in reliability_bins)
    expected_calibration_error = 0.0
    calibration_output = []
    for bucket in reliability_bins:
        count = bucket["count"]
        mean_predicted = bucket["predicted_sum"] / count if count else None
        observed_rate = bucket["observed_sum"] / count if count else None
        gap = abs(mean_predicted - observed_rate) if count else None
        if count and total_probabilities:
            expected_calibration_error += (count / total_probabilities) * gap
        calibration_output.append({
            "lower_bound": bucket["lower"],
            "upper_bound": bucket["upper"],
            "count": count,
            "mean_predicted_up": round(mean_predicted, 4) if mean_predicted is not None else None,
            "observed_up_rate": round(observed_rate, 4) if observed_rate is not None else None,
            "absolute_calibration_gap": round(gap, 4) if gap is not None else None,
        })
    return {
        "observations": observations,
        "contracts": len(by_contract),
        "probability_observations": probability_observations,
        "brier_score": round(sum(contract_briers) / len(contract_briers), 6) if contract_briers else None,
        "log_loss": round(sum(contract_log_losses) / len(contract_log_losses), 6) if contract_log_losses else None,
        "expected_calibration_error": round(expected_calibration_error, 6)
        if total_probabilities else None,
        "calibration_bins": calibration_output,
        "directional_calls": len(calls),
        "coverage_pct": round(len(calls) / observations * 100.0, 2) if observations else None,
        "directional_accuracy_pct": round(sum(calls) / len(calls) * 100.0, 2) if calls else None,
        "contract_balanced_directional_accuracy_pct": (
            round(sum(contract_accuracy) / len(contract_accuracy) * 100.0, 2)
            if contract_accuracy else None
        ),
    }



def _score_families(rows: list[dict], min_quality: float = 0.50) -> dict:
    """Score diagnostic family directions without combining them into a vote."""
    by_family: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    qualities: dict[str, list[float]] = defaultdict(list)
    observations: dict[str, int] = defaultdict(int)
    for row in rows:
        evidence = row["payload"].get("evidence") or {}
        if not isinstance(evidence, dict):
            continue
        families = evidence.get("evidence_families") or {}
        if not isinstance(families, dict):
            continue
        weakness = row["payload"].get("weakness") or {}
        effective_quality = (
            weakness.get("family_quality") or {}
            if isinstance(weakness, dict) else {}
        )
        for name, family in families.items():
            if not isinstance(family, dict):
                continue
            if family.get("contract_ticker") != row["contract_ticker"]:
                continue
            if not _finite(family.get("quality")) or not _finite(family.get("evaluated_at")):
                continue
            if abs(float(family["evaluated_at"]) - row["epoch_ts"]) > 1.0:
                continue
            source_age = family.get("age_seconds")
            source_limits = {
                "aggressive_flow": 60.0,
                "passive_liquidity": 5.0,
                "price_response": 5.0,
                "official_settlement_location": 5.0,
            }
            if name in source_limits and (
                not _finite(source_age) or not 0.0 <= float(source_age) <= source_limits[name]
            ):
                continue
            quality = max(0.0, min(1.0, float(family["quality"])))
            if name in effective_quality and _finite(effective_quality[name]):
                quality = min(quality, max(0.0, min(1.0, float(effective_quality[name]))))
            observations[name] += 1
            qualities[name].append(quality)
            signal = str(family.get("signal") or "").upper()
            if quality >= min_quality and signal in ("UP", "DOWN"):
                by_family[name][row["contract_ticker"]].append(
                    int(signal == row["actual_outcome"])
                )
    result = {}
    for name in sorted(set(observations) | set(by_family)):
        contract_rates = [
            sum(calls) / len(calls)
            for calls in by_family[name].values() if calls
        ]
        calls = sum(len(values) for values in by_family[name].values())
        result[name] = {
            "observations": observations[name],
            "directional_calls": calls,
            "mean_quality": round(sum(qualities[name]) / len(qualities[name]), 4)
            if qualities[name] else None,
            "directional_accuracy_pct": round(
                sum(sum(values) for values in by_family[name].values()) / calls * 100.0, 2
            ) if calls else None,
            "contract_balanced_accuracy_pct": round(
                sum(contract_rates) / len(contract_rates) * 100.0, 2
            ) if contract_rates else None,
            "minimum_quality_for_scoring": min_quality,
            "is_independent_vote": False,
        }
    return result



def _score_diagnostic_component(
    rows: list[dict],
    *,
    section_name: str,
    signal_key: str,
    quality_fn,
    eligible_fn,
    probability_key: str | None = None,
    min_quality: float = 0.50,
) -> dict:
    """Score a diagnostic read independently, without declaring it a vote."""
    by_contract: dict[str, list[int]] = defaultdict(list)
    contract_briers: dict[str, list[float]] = defaultdict(list)
    qualities: list[float] = []
    observations = directional_calls = 0
    for row in rows:
        section = row["payload"].get(section_name)
        if not isinstance(section, dict):
            continue
        observations += 1
        try:
            quality = float(quality_fn(section))
        except (TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(quality):
            continue
        quality = max(0.0, min(1.0, quality))
        qualities.append(quality)
        try:
            eligible = bool(eligible_fn(section))
        except (TypeError, ValueError, OverflowError):
            eligible = False
        if quality < min_quality or not eligible:
            continue
        signal = str(section.get(signal_key) or "").upper()
        if signal not in ("UP", "DOWN"):
            continue
        directional_calls += 1
        by_contract[row["contract_ticker"]].append(
            int(signal == row["actual_outcome"])
        )
        if probability_key:
            probability = section.get(probability_key)
            if _finite(probability) and 0.0 <= float(probability) <= 1.0:
                actual_up = 1.0 if row["actual_outcome"] == "UP" else 0.0
                contract_briers[row["contract_ticker"]].append(
                    (float(probability) - actual_up) ** 2
                )
    contract_rates = [
        sum(values) / len(values) for values in by_contract.values() if values
    ]
    brier_rates = [
        sum(values) / len(values) for values in contract_briers.values() if values
    ]
    return {
        "observations": observations,
        "directional_calls": directional_calls,
        "coverage_pct": round(directional_calls / observations * 100.0, 2)
        if observations else None,
        "directional_accuracy_pct": round(
            sum(sum(values) for values in by_contract.values()) / directional_calls * 100.0, 2
        ) if directional_calls else None,
        "contract_balanced_accuracy_pct": round(
            sum(contract_rates) / len(contract_rates) * 100.0, 2
        ) if contract_rates else None,
        "brier_score": round(sum(brier_rates) / len(brier_rates), 6)
        if brier_rates else None,
        "mean_quality": round(sum(qualities) / len(qualities), 4)
        if qualities else None,
        "minimum_quality_for_scoring": min_quality,
        "is_independent_vote": False,
        "diagnostic_only": True,
    }


def _score_radar_diagnostics(rows: list[dict]) -> dict:
    """Measure radar/absorption/BRTI diagnostics without promoting them to votes."""
    return {
        "dominant_aggressor": _score_diagnostic_component(
            rows, section_name="radar_leadership", signal_key="dominant_aggressor",
            quality_fn=lambda x: x.get("evidence_quality", 0.0),
            eligible_fn=lambda x: x.get("status") == "READY",
        ),
        "provisional_leader": _score_diagnostic_component(
            rows, section_name="radar_leadership", signal_key="provisional_leader",
            quality_fn=lambda x: x.get("provisional_quality", 0.0),
            eligible_fn=lambda x: x.get("status") == "READY"
            and x.get("leadership_state") != "NO_CLEAR_LEADER",
        ),
        "confirmed_control": _score_diagnostic_component(
            rows, section_name="radar_leadership", signal_key="effective_control",
            quality_fn=lambda x: x.get("evidence_quality", 0.0),
            eligible_fn=lambda x: x.get("status") == "READY"
            and x.get("reversal_confirmed") is True,
        ),
        "cross_venue_flow": _score_diagnostic_component(
            rows, section_name="radar_leadership", signal_key="cross_venue_signal",
            quality_fn=lambda x: x.get("cross_venue_agreement_ratio", 0.0),
            eligible_fn=lambda x: x.get("cross_venue_status") == "READY"
            and int(x.get("cross_venue_venue_count") or 0) >= 2,
            min_quality=0.66,
        ),
        "kalshi_market": _score_diagnostic_component(
            rows, section_name="radar_leadership", signal_key="kalshi_market_signal",
            quality_fn=lambda x: (
                1.0 if _finite(x.get("kalshi_quote_spread"))
                and 0.0 <= float(x["kalshi_quote_spread"]) <= 0.08 else 0.0
            ),
            eligible_fn=lambda x: x.get("kalshi_market_status") == "READY",
            probability_key="kalshi_yes_probability",
        ),
        "confirmed_absorption_reversal": _score_diagnostic_component(
            rows, section_name="absorption_reversal", signal_key="reversal_signal",
            quality_fn=lambda x: x.get("trade_sample_quality", 0.0),
            eligible_fn=lambda x: x.get("reversal_confirmed") is True,
        ),
        "official_brti_settlement_radar": _score_diagnostic_component(
            rows, section_name="settlement_win_radar", signal_key="signal",
            quality_fn=lambda x: x.get("evidence_quality", 0.0),
            eligible_fn=lambda x: x.get("status") == "READY",
            probability_key="up_probability",
            min_quality=0.60,
        ),
    }




def _score_context(rows: list[dict]) -> dict:
    """Stratify final outcomes by Engine B/C context; context is not a vote."""
    by_regime: dict[str, list[dict]] = defaultdict(list)
    by_weakness: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        payload = row["payload"]
        regime = payload.get("regime") or {}
        if isinstance(regime, dict):
            regime_name = str(regime.get("regime") or "UNKNOWN")
        else:
            regime_name = "UNKNOWN"
        by_regime[regime_name].append(row)

        weakness = payload.get("weakness") or {}
        score = weakness.get("weakness_score") if isinstance(weakness, dict) else None
        if not _finite(score):
            continue
        value = float(score)
        if value < 20.0:
            band = "0-19"
        elif value < 40.0:
            band = "20-39"
        elif value < 60.0:
            band = "40-59"
        else:
            band = "60-100"
        by_weakness[band].append(row)

    def summarise(groups: dict[str, list[dict]]) -> dict:
        output = {}
        for name, subset in sorted(groups.items()):
            metrics = _score_model(subset, "final")
            output[name] = {
                "observations": metrics["observations"],
                "contracts": metrics["contracts"],
                "directional_calls": metrics["directional_calls"],
                "coverage_pct": metrics["coverage_pct"],
                "directional_accuracy_pct": metrics["directional_accuracy_pct"],
                "contract_balanced_accuracy_pct": metrics["contract_balanced_directional_accuracy_pct"],
                "brier_score": metrics["brier_score"],
                "is_directional_vote": False,
            }
        return output

    return {
        "by_regime": summarise(by_regime),
        "by_weakness_score": summarise(by_weakness),
        "diagnostic_only": True,
    }


def _first_opportunity_diagnostics(rows: list[dict]) -> dict:
    """Measure when persisted engine and control milestones first appear.

    This is retrospective instrumentation only. None of these milestones
    grants permission to predict, lock, or bypass the live arbiter.
    """
    by_contract: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_contract[row["contract_ticker"]].append(row)

    milestone_names = (
        "first_evidence_direction",
        "first_forecast_direction",
        "first_core_agreement",
        "first_official_brti_radar_ready",
        "first_confirmed_radar_control",
        "first_strong_consensus",
        "first_final_direction",
    )
    records = []
    input_gate_names = (
        "spot_fresh", "book_fresh", "book_source_matches_spot",
        "official_contract_fresh", "official_brti_fresh",
    )

    def directional(value: Any) -> str | None:
        signal = str(value or "").upper()
        return signal if signal in ("UP", "DOWN") else None

    def capture(row: dict, signal: str | None, **extra: Any) -> dict | None:
        if signal not in ("UP", "DOWN"):
            return None
        return {
            "epoch_ts": row["epoch_ts"],
            "seconds_remaining": row["seconds_remaining"],
            "signal": signal,
            "correct": signal == row["actual_outcome"],
            **extra,
        }

    for ticker, contract_rows in by_contract.items():
        ordered = sorted(contract_rows, key=lambda item: item["epoch_ts"])
        milestones: dict[str, dict | None] = {name: None for name in milestone_names}
        agreement_status_counts: dict[str, int] = defaultdict(int)
        first_agreement_status: dict[str, dict] = {}
        feed_status_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        first_feed_status: dict[str, dict] = {}
        first_feed_status_by_state: dict[str, dict[str, dict]] = defaultdict(dict)
        first_engine_inputs_fresh: dict | None = None
        first_engine_inputs_blocked: dict | None = None
        input_gate_first_seen: dict[str, dict[str, dict]] = defaultdict(dict)
        for row in ordered:
            payload = row["payload"]
            evidence = payload.get("evidence") or {}
            forecast = payload.get("forecast") or {}
            settlement = payload.get("settlement_win_radar") or {}
            radar = payload.get("radar_leadership") or {}
            final = payload.get("final") or {}
            contract = payload.get("contract") or {}
            input_eligibility = payload.get("input_eligibility") or {}
            if not isinstance(input_eligibility, dict):
                input_eligibility = {}
            if not isinstance(evidence, dict):
                evidence = {}
            if not isinstance(forecast, dict):
                forecast = {}
            if not isinstance(settlement, dict):
                settlement = {}
            if not isinstance(radar, dict):
                radar = {}
            if not isinstance(final, dict):
                final = {}
            if not isinstance(contract, dict):
                contract = {}

            # Only use explicitly persisted gate booleans. Feed labels alone
            # cannot reconstruct matching-book, official-contract, or BRTI readiness.
            for gate_name in input_gate_names:
                gate_value = input_eligibility.get(gate_name)
                gate_state = str(gate_value).lower()
                if isinstance(gate_value, bool) and gate_state not in input_gate_first_seen[gate_name]:
                    input_gate_first_seen[gate_name][gate_state] = {
                        "epoch_ts": row["epoch_ts"],
                        "seconds_remaining": row["seconds_remaining"],
                    }
            if input_eligibility and (
                first_engine_inputs_fresh is None
                and input_eligibility.get("engine_inputs_fresh") is True
            ):
                first_engine_inputs_fresh = {
                    "epoch_ts": row["epoch_ts"],
                    "seconds_remaining": row["seconds_remaining"],
                    "spot_fresh": input_eligibility.get("spot_fresh"),
                    "book_fresh": input_eligibility.get("book_fresh"),
                    "book_source_matches_spot": input_eligibility.get("book_source_matches_spot"),
                    "official_contract_fresh": input_eligibility.get("official_contract_fresh"),
                    "official_brti_fresh": input_eligibility.get("official_brti_fresh"),
                    "research_inputs_fresh": input_eligibility.get("research_inputs_fresh"),
                }
            if input_eligibility and (
                first_engine_inputs_blocked is None
                and input_eligibility.get("engine_inputs_fresh") is False
            ):
                first_engine_inputs_blocked = {
                    "epoch_ts": row["epoch_ts"],
                    "seconds_remaining": row["seconds_remaining"],
                    "spot_fresh": input_eligibility.get("spot_fresh"),
                    "book_fresh": input_eligibility.get("book_fresh"),
                    "book_source_matches_spot": input_eligibility.get("book_source_matches_spot"),
                    "official_contract_fresh": input_eligibility.get("official_contract_fresh"),
                    "official_brti_fresh": input_eligibility.get("official_brti_fresh"),
                    "research_inputs_fresh": input_eligibility.get("research_inputs_fresh"),
                }

            evidence_signal = directional(evidence.get("signal"))
            forecast_signal = directional(forecast.get("model_signal"))
            if milestones["first_evidence_direction"] is None and evidence_signal:
                milestones["first_evidence_direction"] = capture(row, evidence_signal)
            if milestones["first_forecast_direction"] is None and forecast_signal:
                milestones["first_forecast_direction"] = capture(row, forecast_signal)
            if (
                milestones["first_core_agreement"] is None
                and evidence_signal is not None
                and evidence_signal == forecast_signal
            ):
                milestones["first_core_agreement"] = capture(row, evidence_signal)

            settlement_signal = directional(settlement.get("signal"))
            settlement_probability = (
                settlement.get("up_probability") if settlement_signal == "UP"
                else settlement.get("down_probability") if settlement_signal == "DOWN"
                else None
            )
            contract_strike = contract.get("strike_price")
            settlement_strike = settlement.get("strike_price")
            same_strike = (
                _finite(contract_strike) and _finite(settlement_strike)
                and math.isclose(float(contract_strike), float(settlement_strike),
                                 rel_tol=0.0, abs_tol=0.01)
            )
            settlement_ready = (
                # A READY radar payload alone is not sufficient proof of an
                # official-BRTI opportunity in historical diagnostics. Require
                # the exact persisted official freshness gate from that cycle.
                input_eligibility.get("official_brti_fresh") is True
                and settlement.get("status") == "READY"
                and settlement_signal is not None
                and _finite(settlement.get("evidence_quality"))
                and float(settlement["evidence_quality"]) >= 0.60
                and _finite(settlement_probability)
                and float(settlement_probability) >= 0.58
                and same_strike
                and _finite(settlement.get("brti_price"))
            )
            if milestones["first_official_brti_radar_ready"] is None and settlement_ready:
                milestones["first_official_brti_radar_ready"] = capture(
                    row, settlement_signal, evidence_quality=float(settlement["evidence_quality"])
                )

            radar_signal = directional(radar.get("effective_control"))
            radar_ready = (
                radar.get("status") == "READY"
                and radar_signal is not None
                and radar.get("reversal_confirmed") is True
                and _finite(radar.get("evidence_quality"))
            )
            if milestones["first_confirmed_radar_control"] is None and radar_ready:
                milestones["first_confirmed_radar_control"] = capture(
                    row, radar_signal, evidence_quality=float(radar["evidence_quality"])
                )

            # Preserve the actual feed labels/statuses as observed. This
            # is a feed-health timeline, not proof that every arbiter input
            # (matching book, active contract refresh, BRTI age) was eligible.
            feeds = payload.get("feeds") or []
            if isinstance(feeds, list):
                for feed in feeds:
                    if not isinstance(feed, dict):
                        continue
                    feed_name = str(feed.get("name") or "UNKNOWN")
                    feed_status = str(feed.get("status") or "UNKNOWN")
                    feed_status_counts[feed_name][feed_status] += 1
                    feed_capture = {
                        "status": feed_status,
                        "epoch_ts": row["epoch_ts"],
                        "seconds_remaining": row["seconds_remaining"],
                        "age_seconds": feed.get("age_seconds"),
                    }
                    if feed_name not in first_feed_status:
                        first_feed_status[feed_name] = feed_capture
                    if feed_status not in first_feed_status_by_state[feed_name]:
                        first_feed_status_by_state[feed_name][feed_status] = feed_capture

            agreement_status = str(final.get("agreement_status") or "UNKNOWN")
            agreement_status_counts[agreement_status] += 1
            if agreement_status not in first_agreement_status:
                first_agreement_status[agreement_status] = {
                    "epoch_ts": row["epoch_ts"],
                    "seconds_remaining": row["seconds_remaining"],
                    "rationale": str(final.get("rationale") or ""),
                }
            if (
                milestones["first_strong_consensus"] is None
                and agreement_status == "STRONG_CONSENSUS"
            ):
                # Consensus is only an actionable directional milestone when
                # the final arbiter itself has issued UP or DOWN. Underlying
                # engine directions do not count while the arbiter remains WAIT.
                final_consensus_signal = directional(final.get("signal"))
                if final_consensus_signal is not None:
                    milestones["first_strong_consensus"] = capture(
                        row, final_consensus_signal, agreement_status=agreement_status
                    )
            final_signal = directional(final.get("signal"))
            if milestones["first_final_direction"] is None and final_signal:
                milestones["first_final_direction"] = capture(
                    row, final_signal, agreement_status=agreement_status
                )

        record = {
            "contract_ticker": ticker,
            "actual_outcome": ordered[0]["actual_outcome"],
            **milestones,
            "agreement_status_counts": dict(sorted(agreement_status_counts.items())),
            "first_agreement_status": first_agreement_status,
            "feed_status_counts": {
                name: dict(sorted(statuses.items()))
                for name, statuses in sorted(feed_status_counts.items())
            },
            "first_feed_status": first_feed_status,
            "first_feed_status_by_state": {
                name: statuses for name, statuses in sorted(first_feed_status_by_state.items())
            },
            "first_engine_inputs_fresh": first_engine_inputs_fresh,
            "first_engine_inputs_blocked": first_engine_inputs_blocked,
            "input_gate_first_seen": {
                name: statuses for name, statuses in sorted(input_gate_first_seen.items())
            },
        }
        for left, right in (
            ("first_core_agreement", "first_final_direction"),
            ("first_official_brti_radar_ready", "first_final_direction"),
            ("first_confirmed_radar_control", "first_final_direction"),
            ("first_strong_consensus", "first_final_direction"),
        ):
            a, b = record[left], record[right]
            record[f"{left}_to_{right}_delay_seconds"] = (
                round(b["epoch_ts"] - a["epoch_ts"], 1)
                if a is not None and b is not None else None
            )
        records.append(record)

    def summarise(key: str) -> dict:
        candidates = [item[key] for item in records if item[key] is not None]
        if not candidates:
            return {
                "contracts": 0, "accuracy_pct": None,
                "mean_seconds_remaining": None,
            }
        return {
            "contracts": len(candidates),
            "accuracy_pct": round(
                sum(bool(item["correct"]) for item in candidates) / len(candidates) * 100.0, 2
            ),
            "mean_seconds_remaining": round(
                sum(item["seconds_remaining"] for item in candidates) / len(candidates), 1
            ),
        }

    all_statuses = sorted({
        status for item in records for status in item["first_agreement_status"]
    })
    agreement_status_first_seen = {};
    feed_names = sorted({
        name for item in records for name in item["first_feed_status"]
    })
    feed_status_first_seen = {}
    feed_status_transitions_first_seen = {}
    for status in all_statuses:
        captures = [
            item["first_agreement_status"][status]
            for item in records if status in item["first_agreement_status"]
        ]
        agreement_status_first_seen[status] = {
            "contracts": len(captures),
            "mean_seconds_remaining": round(
                sum(item["seconds_remaining"] for item in captures) / len(captures), 1
            ),
        }

    for feed_name in feed_names:
        first = [item["first_feed_status"][feed_name] for item in records
                 if feed_name in item["first_feed_status"]]
        feed_status_first_seen[feed_name] = {
            "contracts": len(first),
            "statuses": dict(sorted({
                status: sum(
                    1 for item in records
                    if item["first_feed_status"].get(feed_name, {}).get("status") == status
                )
                for status in {entry["status"] for entry in first}
            }.items())),
        }
        observed_states = sorted({
            status
            for item in records
            for status in item["first_feed_status_by_state"].get(feed_name, {})
        })
        feed_status_transitions_first_seen[feed_name] = {
            status: {
                "contracts": sum(
                    1 for item in records
                    if status in item["first_feed_status_by_state"].get(feed_name, {})
                ),
                "mean_seconds_remaining": round(
                    sum(
                        item["first_feed_status_by_state"][feed_name][status]["seconds_remaining"]
                        for item in records
                        if status in item["first_feed_status_by_state"].get(feed_name, {})
                    )
                    / sum(
                        1 for item in records
                        if status in item["first_feed_status_by_state"].get(feed_name, {})
                    ),
                    1,
                ),
            }
            for status in observed_states
        }

    eligibility_first_seen = {}
    for key in ("first_engine_inputs_fresh", "first_engine_inputs_blocked"):
        captures = [item[key] for item in records if item[key] is not None]
        eligibility_first_seen[key] = {
            "contracts": len(captures),
            "mean_seconds_remaining": round(
                sum(item["seconds_remaining"] for item in captures) / len(captures), 1
            ) if captures else None,
        }

    gate_first_seen_summary = {}
    for gate_name in input_gate_names:
        gate_first_seen_summary[gate_name] = {}
        for gate_state in ("false", "true"):
            captures = [
                item["input_gate_first_seen"].get(gate_name, {}).get(gate_state)
                for item in records
            ]
            captures = [item for item in captures if item is not None]
            gate_first_seen_summary[gate_name][gate_state] = {
                "contracts": len(captures),
                "mean_seconds_remaining": round(
                    sum(item["seconds_remaining"] for item in captures) / len(captures), 1
                ) if captures else None,
            }

    delay_keys = (
        "first_core_agreement_to_first_final_direction_delay_seconds",
        "first_official_brti_radar_ready_to_first_final_direction_delay_seconds",
        "first_confirmed_radar_control_to_first_final_direction_delay_seconds",
        "first_strong_consensus_to_first_final_direction_delay_seconds",
    )
    delay_summaries = {}
    for key in delay_keys:
        values = [item[key] for item in records if item[key] is not None]
        delay_summaries[key] = {
            "contracts": len(values),
            "mean_delay_seconds": round(sum(values) / len(values), 1) if values else None,
        }

    return {
        "diagnostic_only": True,
        "not_a_prediction_or_lock_rule": True,
        "contract_count": len(records),
        "milestones": {
            name: summarise(name) for name in milestone_names
        },
        "delay_summaries": delay_summaries,
        "agreement_status_first_seen": agreement_status_first_seen,
        "feed_status_first_seen": feed_status_first_seen,
        "feed_status_transitions_first_seen": feed_status_transitions_first_seen,
        "input_eligibility_first_seen": eligibility_first_seen,
        "input_gate_first_seen": gate_first_seen_summary,
        "contracts": records,
        "interpretation": (
            "These milestones show when persisted evidence and control states first appeared. "
            "They do not reconstruct missing ticks, infer unrecorded feed freshness, or bypass "
            "the live official-contract, BRTI, volatility, confidence, consensus, or lock gates."
        ),
    }



def _early_intelligence_candidate(row: dict) -> dict | None:
    """Research-only adaptive early gate; never changes a live engine decision."""
    payload = row.get("payload") or {}
    evidence = payload.get("evidence") or {}
    early = payload.get("early") or {}
    weakness = payload.get("weakness") or {}
    radar = payload.get("radar_leadership") or {}
    if not all(isinstance(item, dict) for item in (evidence, early, weakness, radar)):
        return None
    remaining = float(row["seconds_remaining"])
    # Early window means the first five minutes of the official 15m contract.
    if not 600.0 <= remaining <= 900.0:
        return None

    # The candidate must preserve every call made by the existing Early Engine.
    # It is an additive early-opportunity test, not a replacement classifier.
    baseline_signal = str(early.get("signal") or "WAIT").upper()
    if baseline_signal in ("UP", "DOWN"):
        baseline_probability = early.get("up_prob")
        return {
            "signal": baseline_signal,
            "up_probability": float(baseline_probability) if _finite(baseline_probability) else None,
            "confidence": float(early.get("confidence")) if _finite(early.get("confidence")) else None,
            "path": "EXISTING_EARLY_ENGINE",
        }

    if radar.get("status") not in ("EARLY_READ", "READY"):
        return None
    # Match the live arbiter's minimum Radar evidence-quality gate. A strong
    # provisional label alone is insufficient when the underlying Radar
    # evidence sample is weak or missing.
    radar_evidence_quality = radar.get("evidence_quality")
    if not _finite(radar_evidence_quality) or float(radar_evidence_quality) < 0.45:
        return None

    families = evidence.get("evidence_families") or {}
    family_quality_overrides = weakness.get("family_quality") or {}
    if not isinstance(families, dict) or not isinstance(family_quality_overrides, dict):
        return None

    evaluated_at = float(row["epoch_ts"])
    source_limits = {
        "aggressive_flow": 60.0,
        "passive_liquidity": 5.0,
        "price_response": 5.0,
    }
    scores, qualities = {}, {}
    for name, source_limit in source_limits.items():
        family = families.get(name)
        usable = bool(
            isinstance(family, dict)
            and family.get("contract_ticker") == row["contract_ticker"]
            and _finite(family.get("evaluated_at"))
            and _finite(family.get("age_seconds"))
            and _finite(family.get("score"))
            and _finite(family.get("quality"))
            and 0.0 <= evaluated_at - float(family["evaluated_at"]) <= 5.0
            and 0.0 <= float(family["age_seconds"]) <= source_limit
        )
        if not usable:
            scores[name], qualities[name] = 0.0, 0.0
            continue
        quality = max(0.0, min(1.0, float(family["quality"])))
        override = family_quality_overrides.get(name)
        if _finite(override):
            quality = min(quality, max(0.0, min(1.0, float(override))))
        scores[name] = max(-1.0, min(1.0, float(family["score"])))
        qualities[name] = quality

    flow_quality = qualities["aggressive_flow"]
    flow_component = scores["aggressive_flow"] * flow_quality
    response_component = scores["price_response"] * qualities["price_response"]
    liquidity_component = scores["passive_liquidity"] * qualities["passive_liquidity"]
    # Fail closed when the persisted weakness snapshot is incomplete. A missing
    # feed-health flag or score must never be interpreted as a healthy market.
    if weakness.get("feed_degraded") is not False:
        return None
    if not _finite(weakness.get("absorption_bias_score")) or not _finite(weakness.get("weakness_score")):
        return None
    absorption_bias = float(weakness["absorption_bias_score"])
    weakness_score = max(0.0, float(weakness["weakness_score"]))

    logit = (
        0.80 * flow_component
        + 0.625 * response_component
        + 0.50 * liquidity_component
        + 0.15 * max(-1.0, min(1.0, absorption_bias))
    )
    if weakness.get("momentum_fading") is True:
        logit *= 0.70
    logit *= 1.0 - min(0.65, weakness_score / 140.0)
    up_probability = max(0.05, min(0.95, 0.5 * (1.0 + math.erf(logit / math.sqrt(2.0)))))
    confidence = max(up_probability, 1.0 - up_probability) * 100.0
    direction = "UP" if logit >= 0.36 else "DOWN" if logit <= -0.36 else "WAIT"

    if flow_quality < 0.35 or confidence < 55.0:
        direction = "WAIT"
        path = "BLOCKED_QUALITY"
    else:
        momentum_available = evidence.get("momentum_30s_available") is True
        baseline_gate_mature = momentum_available and flow_quality >= 0.50
        if baseline_gate_mature:
            # Baseline Engine D already evaluated this mature-input state and
            # returned WAIT. Do not bypass its other gates with a parallel score.
            direction = "WAIT"
            path = "BASELINE_GATE_MATURE_WAIT"
        else:
            provisional = str(radar.get("provisional_leader") or "WAIT").upper()
            provisional_quality = radar.get("provisional_quality")
            radar_confirms = (
                provisional in ("UP", "DOWN")
                and provisional == direction
                and _finite(provisional_quality)
                and float(provisional_quality) >= 0.45
            )
            if not radar_confirms:
                direction = "WAIT"
                path = "FAST_PATH_NOT_CONFIRMED"
            else:
                path = "15S_LEADERSHIP_CONFIRMED"

    return {
        "signal": direction,
        "up_probability": up_probability,
        "confidence": confidence,
        "path": path,
    }


def _score_early_intelligence_candidate(rows: list[dict]) -> dict:
    """Compare first early-window call per contract; candidate remains research-only."""
    by_contract: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_contract[row["contract_ticker"]].append(row)

    output = {}
    for model in ("baseline_early", "adaptive_candidate"):
        calls = []
        for ticker, contract_rows in by_contract.items():
            ordered = sorted(contract_rows, key=lambda item: item["seconds_remaining"], reverse=True)
            for row in ordered:
                if model == "baseline_early":
                    section = row["payload"].get("early") or {}
                    signal = str(section.get("signal") or "WAIT").upper()
                    probability = section.get("up_prob")
                    path = "EXISTING_EARLY_ENGINE"
                else:
                    candidate = _early_intelligence_candidate(row)
                    if candidate is None:
                        continue
                    signal = candidate["signal"]
                    probability = candidate["up_probability"]
                    path = candidate["path"]
                if signal not in ("UP", "DOWN"):
                    continue
                calls.append({
                    "contract_ticker": ticker,
                    "signal": signal,
                    "actual_outcome": row["actual_outcome"],
                    "correct": signal == row["actual_outcome"],
                    "seconds_remaining": row["seconds_remaining"],
                    "up_probability": float(probability) if _finite(probability) else None,
                    "path": path,
                })
                break
        count = len(calls)
        output[model] = {
            "directional_calls": count,
            "eligible_contracts": len(by_contract),
            "coverage_pct": round(100.0 * count / len(by_contract), 2) if by_contract else None,
            "directional_accuracy_pct": round(
                100.0 * sum(item["correct"] for item in calls) / count, 2
            ) if count else None,
            "mean_seconds_remaining_at_first_call": round(
                sum(item["seconds_remaining"] for item in calls) / count, 1
            ) if count else None,
            "calls": calls,
        }
    return {
        "research_only": True,
        "live_engine_changed": False,
        "description": (
            "Tests a narrowly scoped early-gate hypothesis: when the normal 30s momentum/flow "
            "gate is not mature, permit an otherwise-qualified family score only if the separate "
            "15s radar provisional leader corroborates the same direction at adequate quality. Existing "
            "scores and weights are unchanged; no live prediction or lock is affected."
        ),
        **output,
    }


def evaluate_engine_observations(rows: Iterable[dict], holdout_fraction: float = 0.20) -> dict:
    """Evaluate A/D/E/F and family diagnostics on chronological contract holdout.

    Every snapshot for a contract remains in one partition. Newest contracts
    are held out. WAIT remains in Brier scoring when a probability is present,
    but does not count as a directional call. B and C are reported as context,
    not incorrectly treated as directional predictors.
    """
    if not _finite(holdout_fraction) or not 0.0 < float(holdout_fraction) < 1.0:
        raise ValueError("holdout_fraction must be greater than 0 and less than 1")
    accepted, rejected = [], 0
    rejection_reasons: dict[str, int] = defaultdict(int)
    for raw in rows:
        row = _normalise_observation(raw)
        if row is None:
            rejected += 1
            rejection_reasons[_observation_rejection_reason(raw)] += 1
        else:
            accepted.append(row)
    by_contract: dict[str, list[dict]] = defaultdict(list)
    for row in accepted:
        by_contract[row["contract_ticker"]].append(row)
    contract_order = sorted(
        by_contract,
        key=lambda ticker: (
            by_contract[ticker][0]["close_timestamp"], ticker
        ),
    )
    if len(contract_order) >= 2:
        holdout_count = max(1, math.ceil(len(contract_order) * float(holdout_fraction)))
        holdout_contract_order = contract_order[-holdout_count:]
        train_contract_order = contract_order[:-holdout_count]
        holdout_contracts = set(holdout_contract_order)
        train_contracts = set(train_contract_order)
        split_status = "CHRONOLOGICAL_CONTRACT_HOLDOUT"
    else:
        holdout_contract_order = []
        train_contract_order = list(contract_order)
        holdout_contracts, train_contracts = set(), set(contract_order)
        split_status = "INSUFFICIENT_CONTRACTS_FOR_HOLDOUT"

    partitions = {
        "train": [r for r in accepted if r["contract_ticker"] in train_contracts],
        "holdout": [r for r in accepted if r["contract_ticker"] in holdout_contracts],
    }
    model_names = ("evidence", "early", "final", "forecast")
    walk_forward_folds = []
    walk_forward_contracts = contract_order[2:] if len(contract_order) >= 3 else []
    for index, test_ticker in enumerate(walk_forward_contracts, start=2):
        test_rows = [r for r in accepted if r["contract_ticker"] == test_ticker]
        walk_forward_folds.append({
            "fold": len(walk_forward_folds) + 1,
            "prior_contracts": contract_order[:index],
            "test_contract": test_ticker,
            "models": {
                model: _score_model(test_rows, model) for model in model_names
            },
        })
    walk_forward_rows = [
        row for row in accepted
        if row["contract_ticker"] in set(walk_forward_contracts)
    ]
    report = {
        "evaluation_type": "PERSISTED_ENGINE_OBSERVATION_SCORING",
        "historical_tick_replay": False,
        "settlement_source": OFFICIAL_SETTLEMENT_SOURCE,
        "accepted_observations": len(accepted),
        "rejected_observations": rejected,
        "rejection_diagnostics": {
            "counts": dict(sorted(rejection_reasons.items())),
            "accepted": len(accepted),
            "rejected": rejected,
            "total": len(accepted) + rejected,
            "diagnostic_only": True,
            "validation_rules_unchanged": True,
        },
        "independent_contracts": len(contract_order),
        "split_status": split_status,
        "walk_forward_status": "READY" if walk_forward_folds else "INSUFFICIENT_CONTRACTS",
        "walk_forward_folds": walk_forward_folds,
        "walk_forward_summary": {
            "prior_contracts_required": 2,
            "test_contracts": walk_forward_contracts,
            "models": {
                model: _score_model(walk_forward_rows, model)
                for model in model_names
            },
            "family_diagnostics": _score_families(walk_forward_rows),
            "radar_diagnostics": _score_radar_diagnostics(walk_forward_rows),
            "context_diagnostics": _score_context(walk_forward_rows),
        } if walk_forward_folds else None,
        "holdout_contracts": holdout_contract_order,
        "train_contracts": train_contract_order,
        "chronological_contract_order": contract_order,
        "models": {
            partition: {
                model: _score_model(partition_rows, model)
                for model in model_names
            }
            for partition, partition_rows in partitions.items()
        },
        "family_diagnostics": {
            partition: _score_families(partition_rows)
            for partition, partition_rows in partitions.items()
        },
        "radar_diagnostics": {
            partition: _score_radar_diagnostics(partition_rows)
            for partition, partition_rows in partitions.items()
        },
        "context_diagnostics": {
            partition: _score_context(partition_rows)
            for partition, partition_rows in partitions.items()
        },
        "adaptive_opportunity_diagnostics": _first_opportunity_diagnostics(accepted),
        "early_intelligence_candidate_diagnostics": {
            "train": _score_early_intelligence_candidate(partitions["train"]),
            "holdout": _score_early_intelligence_candidate(partitions["holdout"]),
            "walk_forward": _score_early_intelligence_candidate(walk_forward_rows),
        },
        "checkpoint_metrics": {},
        "context": {
            "weakness_and_regime_are_contextual_controls_not_directional_votes": True,
            "forecast_uses_model_signal_not_arbiter_overwritten_display_signal": True,
            "probability_brier_and_log_loss_are_contract_balanced": True,
            "calibration_bins_are_snapshot_weighted_descriptive_diagnostics": True,
        },
        "limitations": [
            "Repeated 15-second snapshots within a contract are correlated and are not independent samples.",
            "Calibration-bin gaps are descriptive; use contract-balanced Brier/log-loss and holdout results for model comparisons.",
            "Only persisted snapshots attached to verified official settlements are scored.",
            "This is not a raw-tick replay and cannot recreate observations that were never stored.",
            "Older observations without a persisted raw Engine F model vote are excluded from Engine F metrics.",
            "No model weights or probability calibration are fitted by this evaluator.",
            "Results are descriptive until the independent contract sample is sufficiently large.",
        ],
    }
    for checkpoint, (low, high) in CHECKPOINT_WINDOWS.items():
        subset = [r for r in accepted if low <= r["seconds_remaining"] <= high]
        report["checkpoint_metrics"][checkpoint] = {
            "models": {
                model: _score_model(subset, model) for model in model_names
            },
            "families": _score_families(subset),
            "radar": _score_radar_diagnostics(subset),
            "context": _score_context(subset),
        }
    return report
