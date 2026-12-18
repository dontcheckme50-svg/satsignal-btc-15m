#!/usr/bin/env python3
"""Read-only live SATSIGNAL Hostless readiness smoke test.

This never submits orders or changes application state. It checks the deployed
service's health, persistence, official market contract, and critical feeds.
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE = os.environ.get("HOSTLESS_BASE_URL", "").strip().rstrip("/")
if not BASE:
    print("FAIL: HOSTLESS_BASE_URL secret is not configured.")
    sys.exit(2)

TIMEOUT = 12
REQUIRED_FEEDS = ("Primary Spot Feed", "Order Book Depth", "Kalshi KXBTC15M", "CF Benchmarks BRTI")
ALLOWED_FEED_STATES = {
    "Primary Spot Feed": {"LIVE", "FALLBACK"},
    "Order Book Depth": {"LIVE", "FALLBACK"},
    "Kalshi KXBTC15M": {"LIVE"},
    "CF Benchmarks BRTI": {"LIVE"},
}


def get_json(path):
    request = urllib.request.Request(
        BASE + path,
        headers={"Accept": "application/json", "User-Agent": "SATSIGNAL-live-smoke/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            if response.status != 200:
                raise RuntimeError(f"{path}: HTTP {response.status}")
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read(500).decode("utf-8", "replace")
        raise RuntimeError(f"{path}: HTTP {exc.code}: {body}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"{path}: {type(exc).__name__}: {exc}") from exc


def check_once():
    problems = []
    health = get_json("/api/health")
    if health.get("status") != "ok":
        problems.append(f"process status={health.get('status')!r}")
    if health.get("storage_status") != "HEALTHY":
        problems.append(f"storage_status={health.get('storage_status')!r}")
    storage = health.get("storage") or {}
    database_size_bytes = storage.get("database_size_bytes")
    table_size_bytes = storage.get("table_size_bytes")
    if not isinstance(database_size_bytes, (int, float)) or database_size_bytes <= 0:
        problems.append("PostgreSQL database size measurement is unavailable")
    if not isinstance(table_size_bytes, dict) or not table_size_bytes:
        problems.append("PostgreSQL per-table storage measurements are unavailable")
    if not health.get("has_live_snapshot"):
        problems.append("no live dashboard snapshot")

    runtime = get_json("/api/orchestrator/health")
    if not runtime.get("running"):
        problems.append("orchestrator worker is not running")
    if not runtime.get("has_snapshot"):
        problems.append("orchestrator has no snapshot")
    if runtime.get("health") != "HEALTHY":
        problems.append(f"orchestrator health={runtime.get('health')!r}")
    if runtime.get("market_data_ready") is not True:
        problems.append("market_data_ready is not true")
    if runtime.get("official_contract_active") is not True:
        problems.append("no active official Kalshi BTC 15-minute contract")
    if runtime.get("official_brti_fresh") is not True:
        problems.append("official CF Benchmarks BRTI is not fresh")
    if runtime.get("order_book_source_matches_spot") is not True:
        problems.append("order book source does not match primary spot")

    # A healthy process is not proof of resource headroom. Require real
    # process and container measurements before calling Hostless ready.
    resource_metrics = runtime.get("resource_metrics") or {}
    if resource_metrics.get("available") is not True:
        problems.append("runtime CPU/RAM resource metrics are unavailable")
    process_rss = resource_metrics.get("process_rss_bytes")
    if not isinstance(process_rss, (int, float)) or process_rss <= 0:
        problems.append("process RSS measurement is unavailable")
    cgroup_memory_current = resource_metrics.get("cgroup_memory_current_bytes")
    cgroup_memory_limit = resource_metrics.get("cgroup_memory_limit_bytes")
    cgroup_memory_percent = resource_metrics.get("cgroup_memory_percent")
    if not isinstance(cgroup_memory_current, (int, float)) or cgroup_memory_current <= 0:
        problems.append("container memory usage measurement is unavailable")
    if not isinstance(cgroup_memory_limit, (int, float)) or cgroup_memory_limit <= 0:
        problems.append("container memory limit is unavailable; memory headroom cannot be verified")
    if not isinstance(cgroup_memory_percent, (int, float)):
        problems.append("container memory utilization percentage is unavailable")
    if not isinstance(resource_metrics.get("cgroup_cpu_percent_of_limit"), (int, float)):
        problems.append("container CPU utilization relative to its limit is unavailable")

    state = get_json("/api/state")
    contract = state.get("contract") or {}
    if contract.get("is_official_kalshi") is not True:
        problems.append(
            "dashboard contract is not official "
            f"({contract.get('ticker')!r})"
        )
    ticker = str(contract.get("ticker") or "")
    if not ticker.startswith("KXBTC15M"):
        problems.append(f"unexpected active contract ticker={ticker!r}")

    feeds_payload = get_json("/api/feeds")
    feeds = feeds_payload.get("feeds") or []
    feed_map = {str(item.get("name")): item for item in feeds}
    feed_summary = {}
    for name in REQUIRED_FEEDS:
        item = feed_map.get(name)
        status = item.get("status") if item else "MISSING"
        feed_summary[name] = status
        if item is None or status not in ALLOWED_FEED_STATES[name]:
            age = item.get("age_seconds") if item else None
            problems.append(f"{name} status={status!r}, age_seconds={age!r}")

    spot_feed = feed_map.get("Primary Spot Feed") or {}
    spot_worker = feed_map.get("Spot Feed Worker") or {}
    spot_feed_diagnostics = spot_feed.get("diagnostics") or {}
    spot_worker_diagnostics = spot_worker.get("diagnostics") or {}
    spot_diagnostic_keys = (
        "active_stream",
        "binance_attempts",
        "binance_failures",
        "last_binance_error",
        "last_attempt_duration_seconds",
        "binance_backoff_seconds",
        "binance_frames_received",
        "binance_subscription_acknowledged",
        "binance_subscription_streams",
        "binance_agg_trade_frames_received",
        "binance_depth_frames_received",
        "binance_last_frame_type",
        "binance_last_stream",
        "binance_last_payload_keys",
        "binance_rejected_trade_count",
        "last_valid_binance_trade_ts",
        "coinbase_attempts",
        "coinbase_failures",
        "last_coinbase_error",
        "coinbase_subscription_ack_channels",
        "coinbase_subscription_pending_channels",
        "coinbase_last_protocol_error",
        "coinbase_trade_gap_count",
        "coinbase_last_trade_gap",
        "last_valid_coinbase_trade_ts",
    )
    spot_diagnostics = {
        key: spot_feed_diagnostics.get(key, spot_worker_diagnostics.get(key))
        for key in spot_diagnostic_keys
        if key in spot_feed_diagnostics or key in spot_worker_diagnostics
    }
    # Fail closed on an old Hostless build that predates explicit Binance
    # stream subscriptions. Without these fields, the live probe cannot prove
    # whether trade and depth channels were separately acknowledged/received.
    required_binance_diagnostics = (
        "binance_subscription_acknowledged",
        "binance_subscription_streams",
        "binance_agg_trade_frames_received",
        "binance_depth_frames_received",
    )
    missing_binance_diagnostics = [
        key for key in required_binance_diagnostics if key not in spot_diagnostics
    ]
    if missing_binance_diagnostics:
        problems.append(
            "deployed Hostless backend is missing Binance subscription diagnostics: "
            + ", ".join(missing_binance_diagnostics)
        )
    diagnostics = {
        "orchestrator_health": runtime.get("health"),
        "market_data_health": runtime.get("market_data_health"),
        "market_data_block_reasons": runtime.get("market_data_block_reasons"),
        "last_cycle_age_seconds": runtime.get("last_cycle_age_seconds"),
        "last_cycle_duration_seconds": runtime.get("last_cycle_duration_seconds"),
        "ledger_call_timings": runtime.get("ledger_call_timings"),
        "radar_absorption_duration_ms": runtime.get("radar_absorption_duration_ms"),
        "radar_leadership_duration_ms": runtime.get("radar_leadership_duration_ms"),
        "radar_absorption_errors": runtime.get("radar_absorption_errors"),
        "radar_leadership_errors": runtime.get("radar_leadership_errors"),
        "resource_metrics": resource_metrics,
        "consecutive_cycle_errors": runtime.get("consecutive_cycle_errors"),
        "last_cycle_error": runtime.get("last_cycle_error"),
        "last_execution_error": runtime.get("last_execution_error"),
        "last_settlement_error": runtime.get("last_settlement_error"),
        "last_checkpoint_error": runtime.get("last_checkpoint_error"),
        "order_book_source_matches_spot": runtime.get("order_book_source_matches_spot"),
        "spot_age_seconds": runtime.get("spot_age_seconds"),
        "order_book_age_seconds": runtime.get("order_book_age_seconds"),
        "latest_trade_age_seconds": runtime.get("latest_trade_age_seconds"),
        "latest_trade_bar_age_seconds": runtime.get("latest_trade_bar_age_seconds"),
        "trade_stream_integrity_ok": runtime.get("trade_stream_integrity_ok"),
        "integrity_guard": runtime.get("integrity_guard"),
        "spot_diagnostics": spot_diagnostics,
    }
    return problems, {
        "contract": ticker,
        "market_data_ready": runtime.get("market_data_ready"),
        "official_brti_fresh": runtime.get("official_brti_fresh"),
        "storage_status": health.get("storage_status"),
        "database_size_bytes": database_size_bytes,
        "table_size_bytes": table_size_bytes,
        "feeds": feed_summary,
        "diagnostics": diagnostics,
    }


last_error = None
for attempt in range(1, 4):
    try:
        problems, summary = check_once()
        print(json.dumps({"attempt": attempt, **summary}, sort_keys=True))
        if not problems:
            print("PASS: live Hostless service, storage, official contract, and critical feeds are ready.")
            sys.exit(0)
        last_error = "; ".join(problems)
        print(f"Attempt {attempt} not ready: {last_error}", file=sys.stderr)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, RuntimeError) as exc:
        last_error = f"{type(exc).__name__}: {exc}"
        print(f"Attempt {attempt} probe error: {last_error}", file=sys.stderr)
    if attempt < 3:
        time.sleep(20)

print(f"FAIL: live Hostless readiness gate failed after 3 attempts: {last_error}", file=sys.stderr)
sys.exit(1)
