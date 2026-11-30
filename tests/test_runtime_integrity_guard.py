from app.integrity import RuntimeIntegrityGuard


def _healthy_runtime_state():
    return {
        "cycle_age_seconds": 0.8,
        "last_cycle_error": None,
        "consecutive_cycle_errors": 0,
        "spot_fresh": True,
        "book_fresh": True,
        "kalshi_fresh": True,
        "brti_fresh": True,
        "official_contract_active": True,
        "book_source_matches": True,
        "active_spot_source": "BINANCE_SPOT",
        "trade_stream_integrity_ok": True,
        "bid_levels": 20,
        "ask_levels": 20,
    }


def test_runtime_integrity_guard_passes_when_all_invariants_hold():
    report = RuntimeIntegrityGuard.evaluate(_healthy_runtime_state())

    assert report["name"] == "SATGuard Runtime Integrity Guard"
    assert report["status"] == "HEALTHY"
    assert report["issue_count"] == 0
    assert all(check["status"] == "PASS" for check in report["checks"])


def test_runtime_integrity_guard_flags_deque_race_and_stale_cycle():
    state = _healthy_runtime_state()
    state["cycle_age_seconds"] = 18.0
    state["last_cycle_error"] = "RuntimeError: deque mutated during iteration"
    state["consecutive_cycle_errors"] = 3

    report = RuntimeIntegrityGuard.evaluate(state)
    issue_names = {issue["name"] for issue in report["issues"]}

    assert report["status"] == "DEGRADED"
    assert "prediction_cycle_freshness" in issue_names
    assert "prediction_cycle_errors" in issue_names


def test_runtime_integrity_guard_warns_on_unverified_fallback_and_shallow_depth():
    state = _healthy_runtime_state()
    state["active_spot_source"] = "COINBASE_FALLBACK"
    state["trade_stream_integrity_ok"] = False
    state["bid_levels"] = 1
    state["ask_levels"] = 1

    report = RuntimeIntegrityGuard.evaluate(state)
    issue_names = {issue["name"] for issue in report["issues"]}

    assert report["status"] == "WARNING"
    assert "trade_stream_integrity" in issue_names
    assert "order_book_depth" in issue_names
    assert all(issue["severity"] == "WARNING" for issue in report["issues"])


def test_runtime_integrity_guard_detects_official_feed_and_book_source_failures():
    state = _healthy_runtime_state()
    state["brti_fresh"] = False
    state["book_source_matches"] = False

    report = RuntimeIntegrityGuard.evaluate(state)
    issue_names = {issue["name"] for issue in report["issues"]}

    assert report["status"] == "DEGRADED"
    assert "official_brti_freshness" in issue_names
    assert "order_book_source_alignment" in issue_names
    assert report["policy"].startswith("Detect and contain")
