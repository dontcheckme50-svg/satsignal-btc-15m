import os
import subprocess
import sys
from pathlib import Path

from app.live_readiness import (
    binance_diagnostics_problems,
    evidence_readiness_problems,
    integrity_guard_problems,
    resource_metrics_problems,
)


def _valid_resource_metrics():
    return {
        "available": True,
        "process_rss_bytes": 120 * 1024 * 1024,
        "cgroup_memory_current_bytes": 180 * 1024 * 1024,
        "cgroup_memory_limit_bytes": 256 * 1024 * 1024,
        "cgroup_memory_percent": 70.3125,
        "cgroup_cpu_percent_of_limit": 18.0,
        "process_cpu_percent_one_core": 22.0,
    }


def test_resource_readiness_requires_real_container_memory_headroom_and_cpu():
    assert resource_metrics_problems(_valid_resource_metrics()) == []

    missing_limit = _valid_resource_metrics()
    missing_limit["cgroup_memory_limit_bytes"] = None
    assert any("cgroup_memory_limit_bytes" in item for item in resource_metrics_problems(missing_limit))

    missing_cpu = _valid_resource_metrics()
    missing_cpu["cgroup_cpu_percent_of_limit"] = None
    missing_cpu["process_cpu_percent_one_core"] = None
    assert any("CPU utilization" in item for item in resource_metrics_problems(missing_cpu))


def test_resource_readiness_fails_closed_when_metrics_are_missing():
    assert resource_metrics_problems(None) == ["runtime resource metrics are missing"]


def _valid_binance_diagnostics():
    return {
        "binance_subscription_acknowledged": True,
        "binance_subscription_streams": ["btcusdt@aggTrade", "btcusdt@depth20@100ms"],
        "binance_agg_trade_frames_received": 100,
        "binance_depth_frames_received": 1000,
        "active_stream": "BINANCE_SPOT",
        "last_valid_binance_trade_ts": 100.0,
    }


def test_binance_readiness_requires_acknowledged_fresh_trade_and_depth_streams():
    assert binance_diagnostics_problems(_valid_binance_diagnostics(), True, now=101.0) == []

    stale = _valid_binance_diagnostics()
    stale["last_valid_binance_trade_ts"] = 90.0
    assert any("stale" in item for item in binance_diagnostics_problems(stale, True, now=101.0))

    no_trades = _valid_binance_diagnostics()
    no_trades["binance_agg_trade_frames_received"] = 0
    assert any("agg_trade" in item for item in binance_diagnostics_problems(no_trades, True, now=101.0))


def test_binance_readiness_rejects_fallback_or_sequence_integrity_failure():
    diagnostics = _valid_binance_diagnostics()
    diagnostics["active_stream"] = "COINBASE_FALLBACK"
    problems = binance_diagnostics_problems(diagnostics, False, now=101.0)
    assert any("active spot stream" in item for item in problems)
    assert any("continuity" in item for item in problems)


def test_evidence_readiness_requires_complete_trade_cvd_and_volatility_history():
    complete = {
        "trade_flow_history_complete": True,
        "cvd_contract_complete": True,
        "volatility_history_sufficient": True,
    }
    assert evidence_readiness_problems(complete) == []
    incomplete = dict(complete, cvd_contract_complete=False)
    assert evidence_readiness_problems(incomplete) == ["full-contract CVD history is incomplete"]


def test_integrity_guard_must_be_clean_not_merely_non_degraded():
    assert integrity_guard_problems({"status": "HEALTHY", "issue_count": 0, "issues": []}) == []
    warning = {"status": "WARNING", "issue_count": 1, "issues": [{"name": "trade_stream_integrity"}]}
    assert "trade_stream_integrity" in integrity_guard_problems(warning)[0]


def test_live_smoke_script_imports_validator_without_calling_hostless():
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["HOSTLESS_BASE_URL"] = ""
    result = subprocess.run(
        [sys.executable, str(root / "scripts" / "live_hostless_smoke.py")],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode == 2
    assert "HOSTLESS_BASE_URL secret is not configured" in result.stdout
