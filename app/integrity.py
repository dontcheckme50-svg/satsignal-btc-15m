"""Runtime integrity checks for SATSIGNAL's live market and prediction pipeline.

This module does not attempt unsafe self-modifying repairs. It detects known
failure modes, reports concrete causes, and keeps degraded state visible to
health consumers so invalid inputs cannot be mistaken for a healthy runtime.
"""
from __future__ import annotations

from typing import Any


class RuntimeIntegrityGuard:
    """Small deterministic watchdog for runtime invariants."""

    MAX_CYCLE_AGE_SECONDS = 5.0
    MIN_BOOK_LEVELS_WARNING = 3

    @classmethod
    def evaluate(cls, state: dict[str, Any]) -> dict[str, Any]:
        checks: list[dict[str, str]] = []
        issues: list[dict[str, str]] = []

        def check(name: str, passed: bool, detail: str, severity: str = "ERROR") -> None:
            checks.append({
                "name": name,
                "status": "PASS" if passed else "FAIL",
                "severity": severity,
                "detail": detail,
            })
            if not passed:
                issues.append({
                    "name": name,
                    "severity": severity,
                    "detail": detail,
                })

        cycle_age = state.get("cycle_age_seconds")
        cycle_ok = (
            isinstance(cycle_age, (int, float))
            and cycle_age >= 0
            and cycle_age <= cls.MAX_CYCLE_AGE_SECONDS
        )
        check(
            "prediction_cycle_freshness",
            cycle_ok,
            "Prediction cycle is current."
            if cycle_ok else
            f"Last successful prediction cycle is {cycle_age!r}s old; limit is {cls.MAX_CYCLE_AGE_SECONDS:.1f}s.",
        )

        cycle_error = state.get("last_cycle_error")
        consecutive_errors = int(state.get("consecutive_cycle_errors") or 0)
        check(
            "prediction_cycle_errors",
            not cycle_error and consecutive_errors == 0,
            "No active prediction-cycle exception is recorded."
            if not cycle_error and consecutive_errors == 0 else
            f"Cycle exception={cycle_error!r}; consecutive errors={consecutive_errors}.",
        )

        for key, label in (
            ("spot_fresh", "primary_spot_freshness"),
            ("book_fresh", "order_book_freshness"),
            ("kalshi_fresh", "kalshi_quote_freshness"),
            ("brti_fresh", "official_brti_freshness"),
            ("official_contract_active", "official_contract_active"),
        ):
            passed = bool(state.get(key))
            check(
                label, passed,
                f"{label.replace('_', ' ')} is valid." if passed else
                f"{label.replace('_', ' ')} is missing, stale, or invalid.",
            )

        source_match = bool(state.get("book_source_matches"))
        check(
            "order_book_source_alignment",
            source_match,
            "Order book belongs to the active spot source."
            if source_match else
            "Order-book source does not match the active spot-price source.",
        )

        active_source = str(state.get("active_spot_source") or "NONE")
        stream_integrity = bool(state.get("trade_stream_integrity_ok"))
        source_verified = active_source == "BINANCE_SPOT" and stream_integrity
        check(
            "trade_stream_integrity",
            source_verified,
            "Primary Binance aggregate-trade continuity is verified."
            if source_verified else
            f"Trade-flow continuity is unverified (active source={active_source}); full-contract CVD must remain diagnostic only.",
            severity="WARNING",
        )

        bid_levels = int(state.get("bid_levels") or 0)
        ask_levels = int(state.get("ask_levels") or 0)
        depth_ok = bid_levels >= cls.MIN_BOOK_LEVELS_WARNING and ask_levels >= cls.MIN_BOOK_LEVELS_WARNING
        check(
            "order_book_depth",
            depth_ok,
            f"Order book has {bid_levels} bid and {ask_levels} ask levels."
            if depth_ok else
            f"Order book is shallow ({bid_levels} bid / {ask_levels} ask levels); depth pressure is not representative.",
            severity="WARNING",
        )

        if any(issue["severity"] == "ERROR" for issue in issues):
            status = "DEGRADED"
        elif issues:
            status = "WARNING"
        else:
            status = "HEALTHY"

        return {
            "name": "SATGuard Runtime Integrity Guard",
            "status": status,
            "issue_count": len(issues),
            "issues": issues,
            "checks": checks,
            "policy": "Detect and contain known integrity failures; never invent data or auto-edit production code.",
        }
