"""Leakage-safe supervised research for BTC 15-minute settlement forecasts.

This module trains only on persisted, point-in-time observations joined to
verified Kalshi settlements. It selects one snapshot per contract/checkpoint,
uses a chronological contract-level holdout, and never changes live decisions.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Iterable

import numpy as np

from app.engine_observation_backtest import (
    CHECKPOINT_WINDOWS,
    _normalise_observation,
)


FEATURE_NAMES = (
    "brti_distance_bps",
    "brti_spot_spread_bps",
    "brti_spot_spread_missing",
    "trade_delta_60s",
    "cvd_bias_score",
    "cvd_contract_complete",
    "momentum_score",
    "orderbook_imbalance",
    "absorption_bias_score",
    "radar_trend_60s_bps",
    "radar_trend_missing",
    "kalshi_yes_probability",
    "kalshi_probability_missing",
    "cross_venue_median_delta_ratio",
    "cross_venue_delta_missing",
    "cross_venue_agreement_ratio",
    "radar_control_score",
    "radar_control_margin",
    "radar_reversal_confirmed",
    "volatility_annualized",
)
FEATURE_GROUPS = {
    "official_price_vs_strike": ("brti_distance_bps", "brti_spot_spread_bps", "brti_spot_spread_missing"),
    "aggressive_flow_and_cvd": ("trade_delta_60s", "cvd_bias_score", "cvd_contract_complete"),
    "book_and_absorption": ("orderbook_imbalance", "absorption_bias_score"),
    "momentum_and_radar_trend": ("momentum_score", "radar_trend_60s_bps", "radar_trend_missing"),
    "kalshi_and_cross_venue": ("kalshi_yes_probability", "kalshi_probability_missing", "cross_venue_median_delta_ratio", "cross_venue_delta_missing", "cross_venue_agreement_ratio"),
    "radar_leadership": ("radar_control_score", "radar_control_margin", "radar_reversal_confirmed"),
    "volatility": ("volatility_annualized",),
}
TARGET_SECONDS = {"10m": 600.0, "7m": 420.0, "5m": 300.0, "1m": 60.0}
MIN_TRAIN_CONTRACTS = 30
MIN_HOLDOUT_CONTRACTS = 10
L2_STRENGTH = 2.0
DIRECTIONAL_THRESHOLD = 0.55


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _extract_sample(row: dict) -> dict | None:
    """Extract only values present in the saved snapshot at its own timestamp."""
    payload = row.get("payload")
    if not isinstance(payload, dict):
        return None
    eligibility = payload.get("input_eligibility") or {}
    contract = payload.get("contract") or {}
    evidence = payload.get("evidence") or {}
    weakness = payload.get("weakness") or {}
    radar = payload.get("settlement_win_radar") or {}
    leadership = payload.get("radar_leadership") or {}
    forecast = payload.get("forecast") or {}
    final = payload.get("final") or {}

    # Official BRTI is mandatory. Never replace it with Binance or a synthetic
    # benchmark, even when those feeds are available.
    if eligibility.get("official_brti_fresh") is not True or eligibility.get("engine_inputs_fresh") is not True:
        return None
    strike = contract.get("strike_price")
    brti = evidence.get("official_brti_price")
    if not (_finite(strike) and _finite(brti)):
        return None
    strike, brti = float(strike), float(brti)
    if strike <= 0.0 or brti <= 0.0:
        return None

    spread = evidence.get("brti_spot_spread_bps")
    trend = radar.get("trend_60s_bps")
    kalshi_yes = leadership.get("kalshi_yes_probability")
    cross_venue_delta = leadership.get("cross_venue_median_delta_ratio")
    spread_missing = not _finite(spread)
    trend_missing = not _finite(trend)
    kalshi_missing = not _finite(kalshi_yes)
    cross_venue_missing = not _finite(cross_venue_delta)
    control_signal = str(leadership.get("effective_control") or "WAIT").upper()
    control_score = 1.0 if control_signal == "UP" else -1.0 if control_signal == "DOWN" else 0.0

    values = {
        "brti_distance_bps": (brti - strike) / strike * 10000.0,
        "brti_spot_spread_bps": 0.0 if spread_missing else float(spread),
        "brti_spot_spread_missing": float(spread_missing),
        "trade_delta_60s": evidence.get("trade_delta_60s"),
        "cvd_bias_score": evidence.get("cvd_bias_score"),
        "cvd_contract_complete": float(evidence.get("cvd_contract_complete") is True),
        "momentum_score": evidence.get("momentum_score"),
        "orderbook_imbalance": evidence.get("orderbook_imbalance"),
        "absorption_bias_score": weakness.get("absorption_bias_score"),
        "radar_trend_60s_bps": 0.0 if trend_missing else float(trend),
        "radar_trend_missing": float(trend_missing),
        "kalshi_yes_probability": 0.5 if kalshi_missing else float(kalshi_yes),
        "kalshi_probability_missing": float(kalshi_missing),
        "cross_venue_median_delta_ratio": 0.0 if cross_venue_missing else float(cross_venue_delta),
        "cross_venue_delta_missing": float(cross_venue_missing),
        "cross_venue_agreement_ratio": leadership.get("cross_venue_agreement_ratio"),
        "radar_control_score": control_score,
        "radar_control_margin": leadership.get("control_margin"),
        "radar_reversal_confirmed": float(leadership.get("reversal_confirmed") is True),
        "volatility_annualized": evidence.get("volatility_annualized"),
    }
    features = []
    for name in FEATURE_NAMES:
        value = values[name]
        if not _finite(value):
            return None
        number = float(value)
        if name not in ("brti_spot_spread_missing", "radar_trend_missing"):
            number = max(-1_000_000.0, min(1_000_000.0, number))
        features.append(number)

    return {
        "contract_ticker": row["contract_ticker"],
        "epoch_ts": float(row["epoch_ts"]),
        "seconds_remaining": float(row["seconds_remaining"]),
        "close_timestamp": float(contract["close_timestamp"]),
        "actual_outcome": row["actual_outcome"],
        "features": features,
        "brti_side": "UP" if brti > strike else "DOWN" if brti < strike else "WAIT",
        "forecast_probability": forecast.get("up_probability"),
        "final_probability": final.get("up_probability"),
        "radar_probability": radar.get("up_probability"),
    }


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-values))


def _fit_logistic(train_rows: list[dict], feature_indices: list[int] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]] | None:
    """Fit standardized L2 logistic regression; all transforms use train only."""
    indices = feature_indices if feature_indices is not None else list(range(len(FEATURE_NAMES)))
    if not indices:
        return None
    x = np.asarray([[row["features"][i] for i in indices] for row in train_rows], dtype=float)
    y = np.asarray([1.0 if row["actual_outcome"] == "UP" else 0.0 for row in train_rows])
    if len(np.unique(y)) != 2:
        return None
    means = x.mean(axis=0)
    scales = x.std(axis=0)
    scales[scales < 1e-9] = 1.0
    z = np.clip((x - means) / scales, -8.0, 8.0)
    design = np.column_stack((np.ones(len(z)), z))
    weights = np.zeros(design.shape[1], dtype=float)
    penalty = np.eye(len(weights), dtype=float) * L2_STRENGTH
    penalty[0, 0] = 0.0

    # Damped Newton updates converge quickly for this small, regularized model.
    for _ in range(100):
        probabilities = _sigmoid(design @ weights)
        gradient = design.T @ (probabilities - y) / len(y) + penalty @ weights / len(y)
        curvature = probabilities * (1.0 - probabilities)
        hessian = (design.T * curvature) @ design / len(y) + penalty / len(y)
        hessian += np.eye(len(weights)) * 1e-8
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            return None
        weights -= step
        if float(np.linalg.norm(step)) < 1e-7:
            break
    if not np.all(np.isfinite(weights)):
        return None
    return weights, means, scales, indices


def _predict(rows: list[dict], fitted: tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]) -> list[float]:
    weights, means, scales, indices = fitted
    x = np.asarray([[row["features"][i] for i in indices] for row in rows], dtype=float)
    z = np.clip((x - means) / scales, -8.0, 8.0)
    return _sigmoid(np.column_stack((np.ones(len(z)), z)) @ weights).tolist()


def _metrics(rows: list[dict], probabilities: list[float]) -> dict:
    if not rows or len(rows) != len(probabilities):
        return {
            "contracts": 0, "brier_score": None, "log_loss": None,
            "directional_calls": 0, "directional_accuracy_pct": None,
            "coverage_pct": 0.0,
        }
    actual = np.asarray([1.0 if row["actual_outcome"] == "UP" else 0.0 for row in rows])
    predicted = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1.0 - 1e-6)
    brier = float(np.mean((predicted - actual) ** 2))
    log_loss = float(np.mean(-(actual * np.log(predicted) + (1.0 - actual) * np.log(1.0 - predicted))))
    calls = [(p >= DIRECTIONAL_THRESHOLD) or (p <= 1.0 - DIRECTIONAL_THRESHOLD) for p in predicted]
    directional = [
        int((p >= DIRECTIONAL_THRESHOLD) == bool(y))
        for p, y, called in zip(predicted, actual, calls) if called
    ]
    return {
        "contracts": len(rows),
        "brier_score": round(brier, 6),
        "log_loss": round(log_loss, 6),
        "directional_calls": len(directional),
        "directional_accuracy_pct": round(sum(directional) / len(directional) * 100.0, 2) if directional else None,
        "coverage_pct": round(len(directional) / len(rows) * 100.0, 2),
        "directional_probability_threshold": DIRECTIONAL_THRESHOLD,
    }


def _baseline_metrics(rows: list[dict], key: str) -> dict:
    selected_rows, probabilities = [], []
    for row in rows:
        value = row.get(key)
        if _finite(value) and 0.0 <= float(value) <= 1.0:
            selected_rows.append(row)
            probabilities.append(float(value))
    return _metrics(selected_rows, probabilities)


def _brti_side_metrics(rows: list[dict]) -> dict:
    calls = [row for row in rows if row["brti_side"] in ("UP", "DOWN")]
    correct = sum(row["brti_side"] == row["actual_outcome"] for row in calls)
    return {
        "contracts": len(rows),
        "directional_calls": len(calls),
        "directional_accuracy_pct": round(correct / len(calls) * 100.0, 2) if calls else None,
        "coverage_pct": round(len(calls) / len(rows) * 100.0, 2) if rows else 0.0,
    }


def _evaluate_checkpoint(rows: list[dict], checkpoint: str, holdout_fraction: float) -> dict:
    low, high = CHECKPOINT_WINDOWS[checkpoint]
    target = TARGET_SECONDS[checkpoint]
    by_contract: dict[str, list[dict]] = defaultdict(list)
    rejected_feature_rows = 0
    for raw in rows:
        normalised = _normalise_observation(raw)
        if normalised is None or not low <= normalised["seconds_remaining"] <= high:
            continue
        sample = _extract_sample(normalised)
        if sample is None:
            rejected_feature_rows += 1
            continue
        by_contract[sample["contract_ticker"]].append(sample)

    # One point-in-time row per contract/checkpoint prevents busy contracts
    # from receiving extra weight and prevents near-duplicate snapshots leaking.
    selected = []
    for ticker, samples in by_contract.items():
        selected.append(min(samples, key=lambda item: (abs(item["seconds_remaining"] - target), item["epoch_ts"])))
    selected.sort(key=lambda item: (item["close_timestamp"], item["contract_ticker"]))

    total = len(selected)
    holdout_count = max(MIN_HOLDOUT_CONTRACTS, int(math.ceil(total * holdout_fraction))) if total else 0
    train_count = total - holdout_count
    result = {
        "checkpoint": checkpoint,
        "target_seconds_remaining": target,
        "eligible_contracts": total,
        "rejected_for_missing_or_stale_features": rejected_feature_rows,
        "training_contracts": max(0, train_count),
        "holdout_contracts": min(total, holdout_count),
        "features": list(FEATURE_NAMES),
        "feature_groups": {name: list(names) for name, names in FEATURE_GROUPS.items()},
        "model_status": "NOT_FITTED_INSUFFICIENT_INDEPENDENT_CONTRACTS",
        "holdout_model": None,
        "holdout_baselines": None,
    }
    if train_count < MIN_TRAIN_CONTRACTS or holdout_count < MIN_HOLDOUT_CONTRACTS:
        return result

    train_rows = selected[:train_count]
    holdout_rows = selected[train_count:]
    fitted = _fit_logistic(train_rows)
    if fitted is None:
        result["model_status"] = "NOT_FITTED_TRAINING_OUTCOMES_OR_NUMERICS_INVALID"
        return result

    model_probabilities = _predict(holdout_rows, fitted)
    feature_indices = {name: index for index, name in enumerate(FEATURE_NAMES)}
    ablation = {}
    for group_name, group_features in FEATURE_GROUPS.items():
        omitted = {feature_indices[name] for name in group_features}
        retained = [index for index in range(len(FEATURE_NAMES)) if index not in omitted]
        ablation_fitted = _fit_logistic(train_rows, retained)
        if ablation_fitted is None:
            ablation[group_name] = {"status": "NOT_FITTED", "holdout_model": None}
        else:
            ablation[group_name] = {
                "status": "FITTED",
                "holdout_model": _metrics(holdout_rows, _predict(holdout_rows, ablation_fitted)),
            }
    result.update({
        "model_status": "FITTED_CHRONOLOGICAL_HOLDOUT",
        "holdout_model": _metrics(holdout_rows, model_probabilities),
        "constant_50_50_baseline": _metrics(holdout_rows, [0.5] * len(holdout_rows)),
        "leave_one_feature_group_out_ablation": ablation,
        "holdout_baselines": {
            "official_brti_side": _brti_side_metrics(holdout_rows),
            "settlement_win_radar": _baseline_metrics(holdout_rows, "radar_probability"),
            "forecast_engine": _baseline_metrics(holdout_rows, "forecast_probability"),
            "final_decision_engine": _baseline_metrics(holdout_rows, "final_probability"),
        },
    })
    return result


def evaluate_predictive_model(
    rows: Iterable[dict],
    holdout_fraction: float = 0.20,
) -> dict:
    """Train and evaluate a separate model per checkpoint on verified outcomes."""
    if not _finite(holdout_fraction) or not 0.0 < float(holdout_fraction) < 0.5:
        raise ValueError("holdout_fraction must be greater than 0 and less than 0.5")
    materialized = list(rows)
    checkpoints = {
        name: _evaluate_checkpoint(materialized, name, float(holdout_fraction))
        for name in ("10m", "7m", "5m", "1m")
    }
    return {
        "evaluation_type": "SUPERVISED_LOGISTIC_WALK_FORWARD",
        "settlement_source": "KALSHI_VERIFIED",
        "training_method": "L2 logistic regression; standardization fit on training contracts only",
        "split_method": "chronological by contract close; newest contracts reserved for holdout",
        "one_sample_per_contract_per_checkpoint": True,
        "minimum_training_contracts": MIN_TRAIN_CONTRACTS,
        "minimum_holdout_contracts": MIN_HOLDOUT_CONTRACTS,
        "checkpoints": checkpoints,
        "live_decisions_changed": False,
        "limitations": [
            "Uses saved 30-second engine snapshots, not a replay of raw exchange ticks.",
            "Requires fresh official CF Benchmarks BRTI in every selected snapshot.",
            "Each contract contributes at most one sample to each checkpoint.",
            "Feature-group ablations are diagnostic; small holdouts can produce unstable differences.",
            "Holdout results are research evidence, not a guarantee of future accuracy.",
            "No model is fitted at a checkpoint until both minimum contract counts are met.",
        ],
    }
