"""Pure validation rules for the read-only live Hostless readiness gate."""
import math


def _finite_number(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def resource_metrics_problems(metrics):
    problems = []
    if not isinstance(metrics, dict):
        return ["runtime resource metrics are missing"]
    if metrics.get("available") is not True:
        problems.append("runtime resource metrics are unavailable")
    for field in ("process_rss_bytes", "cgroup_memory_current_bytes", "cgroup_memory_limit_bytes"):
        value = _finite_number(metrics.get(field))
        if value is None or value <= 0:
            problems.append(f"resource metric {field} is missing or invalid")
    memory_percent = _finite_number(metrics.get("cgroup_memory_percent"))
    if memory_percent is None or not 0.0 <= memory_percent <= 100.0:
        problems.append("container memory utilization percentage is unavailable or invalid")
    cpu_values = (
        _finite_number(metrics.get("cgroup_cpu_percent_of_limit")),
        _finite_number(metrics.get("process_cpu_percent_one_core")),
    )
    if not any(value is not None and value >= 0.0 for value in cpu_values):
        problems.append("CPU utilization metrics are unavailable")
    return problems


def binance_diagnostics_problems(diagnostics, trade_stream_integrity_ok, now, max_age_seconds=5.0):
    problems = []
    if not isinstance(diagnostics, dict):
        return ["Binance diagnostics are missing"]
    if diagnostics.get("binance_subscription_acknowledged") is not True:
        problems.append("Binance required stream subscription was not acknowledged")
    required_streams = {"btcusdt@aggTrade", "btcusdt@depth20@100ms"}
    streams = diagnostics.get("binance_subscription_streams")
    if not isinstance(streams, (list, tuple)) or not required_streams.issubset(set(streams)):
        problems.append("Binance aggregate-trade and depth subscriptions are not both confirmed")
    for field in ("binance_agg_trade_frames_received", "binance_depth_frames_received"):
        count = _finite_number(diagnostics.get(field))
        if count is None or count < 1:
            problems.append(f"Binance stream has no confirmed frames: {field}")
    if diagnostics.get("active_stream") != "BINANCE_SPOT":
        problems.append(f"Binance is not the active spot stream (active={diagnostics.get('active_stream')!r})")
    if trade_stream_integrity_ok is not True:
        problems.append("Binance trade-flow continuity is not verified")
    last_trade_ts = _finite_number(diagnostics.get("last_valid_binance_trade_ts"))
    current = _finite_number(now)
    max_age = _finite_number(max_age_seconds)
    if last_trade_ts is None or current is None or max_age is None or max_age <= 0:
        problems.append("last valid Binance trade timestamp is unavailable")
    else:
        age = current - last_trade_ts
        if age < -1.0 or age > max_age:
            problems.append(f"last valid Binance trade is stale or future-dated ({age:.2f}s old)")
    return problems


def evidence_readiness_problems(evidence):
    if not isinstance(evidence, dict):
        return ["dashboard evidence metrics are missing"]
    problems = []
    for field, label in (
        ("trade_flow_history_complete", "60-second trade-flow history is incomplete"),
        ("cvd_contract_complete", "full-contract CVD history is incomplete"),
        ("volatility_history_sufficient", "official-BRTI volatility history is insufficient"),
    ):
        if evidence.get(field) is not True:
            problems.append(label)
    return problems


def integrity_guard_problems(guard):
    if not isinstance(guard, dict):
        return ["SATGuard integrity report is missing"]
    if guard.get("status") != "HEALTHY" or int(guard.get("issue_count") or 0) != 0:
        issue_names = [str(item.get("name")) for item in guard.get("issues", []) if isinstance(item, dict)]
        suffix = ": " + ", ".join(issue_names) if issue_names else ""
        return [f"SATGuard is not clean (status={guard.get('status')!r}, issues={guard.get('issue_count')!r}){suffix}"]
    return []
