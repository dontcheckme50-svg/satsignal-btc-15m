"""Read-only explanations for live SATSIGNAL evidence and engine disagreements.

This module deliberately does not create signals, alter scores, or influence locks.
"""
from __future__ import annotations

from typing import Any


def build_intelligence_diagnostics(snapshot: dict[str, Any]) -> dict[str, Any]:
    contract = snapshot.get("contract") or {}
    evidence = snapshot.get("evidence") or {}
    weakness = snapshot.get("weakness") or {}
    absorption = snapshot.get("absorption_reversal") or {}
    leadership = snapshot.get("radar_leadership") or {}
    final = snapshot.get("final") or {}
    forecast = snapshot.get("forecast") or {}
    win_radar = snapshot.get("settlement_win_radar") or {}

    observations: list[dict[str, str]] = []
    limitations: list[str] = []

    delta = evidence.get("trade_delta_60s")
    cvd = evidence.get("cvd_contract")
    cvd_complete = bool(evidence.get("cvd_contract_complete"))
    if delta is not None and cvd is not None:
        observations.append({
            "code": "FLOW_HORIZONS",
            "severity": "INFO",
            "detail": (
                "Trade delta is a rolling 60-second net volume; contract CVD is "
                "cumulative from contract open. They are not directly comparable."
            ),
        })
    if not cvd_complete:
        observations.append({
            "code": "CVD_PARTIAL",
            "severity": "WARNING",
            "detail": "Contract CVD history is incomplete and must remain diagnostic, not directional evidence.",
        })

    imbalance = evidence.get("orderbook_imbalance")
    if imbalance is not None:
        observations.append({
            "code": "BOOK_SNAPSHOT_ONLY",
            "severity": "INFO",
            "detail": (
                f"Current top-10 order-book imbalance is {float(imbalance):.3f}. "
                "This snapshot does not establish persistence, cancellations, or replenishment."
            ),
        })
        limitations.append(
            "No time-series book persistence/cancel/replenishment measurement is exposed in this snapshot."
        )

    weak_absorption = bool(weakness.get("absorption_detected"))
    reversal_absorption = bool(absorption.get("absorption_detected"))
    if weak_absorption != reversal_absorption:
        observations.append({
            "code": "ABSORPTION_WINDOWS_DIFFER",
            "severity": "INFO",
            "detail": (
                "WeaknessEngine uses a qualified rolling 60-second pressure/momentum proxy; "
                "AbsorptionReversalEngine uses two adjacent 15-second price/trade windows. "
                "Different labels can be valid and must not be merged as if they were the same test."
            ),
        })

    reversal_confirmed = bool(absorption.get("reversal_confirmed"))
    control = leadership.get("effective_control", "WAIT")
    control_margin = leadership.get("control_margin")
    if reversal_confirmed:
        observations.append({
            "code": "REVERSAL_VS_FINAL",
            "severity": "WARNING" if control == "WAIT" or control_margin is None else "INFO",
            "detail": (
                f"Short-window reversal detector reports {absorption.get('reversal_signal', 'WAIT')}; "
                f"radar effective control is {control} and final verdict is {final.get('signal', 'WAIT')}. "
                "The reversal detector is research-only and cannot independently force the final verdict."
            ),
        })

    radar_confidence = win_radar.get("confidence")
    if radar_confidence is not None:
        observations.append({
            "code": "WIN_RADAR_CONFIDENCE_MEANING",
            "severity": "INFO",
            "detail": (
                f"Settlement Win Radar confidence {float(radar_confidence):.1f}% represents evidence/data quality, "
                "not calibrated win probability. Read up_probability/down_probability for model probability."
            ),
        })

    locked_signal = forecast.get("locked_signal")
    live_signal = forecast.get("signal")
    if forecast.get("locked") and locked_signal:
        observations.append({
            "code": "FORECAST_LOCK_VS_LIVE",
            "severity": "INFO",
            "detail": (
                f"Engine F's stored immutable lock is {locked_signal}; its current arbitrated live verdict is "
                f"{live_signal or 'WAIT'}. The live verdict does not rewrite the historical lock."
            ),
        })

    if evidence.get("synthetic_benchmark_used"):
        observations.append({
            "code": "SYNTHETIC_IS_SEPARATE",
            "severity": "INFO",
            "detail": (
                "A qualified synthetic multi-venue reference is present as supplemental evidence; "
                "official CF Benchmarks BRTI remains the authoritative settlement reference."
            ),
        })

    return {
        "status": "READY",
        "mode": "READ_ONLY_DIAGNOSTICS",
        "contract_ticker": contract.get("ticker"),
        "seconds_remaining": contract.get("seconds_remaining"),
        "final_signal": final.get("signal", "WAIT"),
        "final_agreement": final.get("agreement_status"),
        "engine_f_signal": forecast.get("signal", "WAIT"),
        "engine_f_model_signal": forecast.get("model_signal"),
        "observations": observations,
        "limitations": limitations,
        "policy": "Diagnostics only: does not modify evidence, scores, probabilities, locks, or trade decisions.",
    }
