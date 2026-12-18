import time
from types import SimpleNamespace

from app.models import ContractInfo
from app.orchestrator import PredictorOrchestrator


def _health_only_orchestrator():
    orchestrator = object.__new__(PredictorOrchestrator)
    orchestrator._running = True
    orchestrator.latest_snapshot = None
    orchestrator.last_cycle_started_ts = None
    orchestrator.last_cycle_success_ts = None
    orchestrator.last_cycle_duration_sec = None
    orchestrator.last_cycle_error = None
    orchestrator.consecutive_cycle_errors = 0
    orchestrator.total_cycle_errors = 0
    orchestrator.last_execution_error = None
    orchestrator.last_settlement_error = None
    orchestrator.active_contract = None
    orchestrator.hub = SimpleNamespace(
        last_spot_ts=0.0,
        last_book_ts=0.0,
        last_kalshi_ts=0.0,
        active_spot_source="BINANCE_SPOT",
        last_book_source="BINANCE_SPOT",
        brti_status="UNAVAILABLE",
        last_brti_ts=0.0,
        official_brti_price=None,
    )
    return orchestrator


def test_health_reports_warming_up_before_first_snapshot():
    orchestrator = _health_only_orchestrator()

    health = orchestrator.get_runtime_health()

    assert health["health"] == "WARMING_UP"
    assert health["has_snapshot"] is False
    assert health["last_cycle_age_seconds"] is None


def test_health_reports_degraded_when_cycles_are_failing_before_snapshot():
    orchestrator = _health_only_orchestrator()
    orchestrator.consecutive_cycle_errors = 1
    orchestrator.total_cycle_errors = 1
    orchestrator.last_cycle_error = "RuntimeError: feed failure"

    health = orchestrator.get_runtime_health()

    assert health["health"] == "DEGRADED"
    assert health["last_cycle_error"] == "RuntimeError: feed failure"


def test_health_reports_healthy_with_recent_successful_snapshot():
    orchestrator = _health_only_orchestrator()
    orchestrator.last_cycle_success_ts = time.time()
    orchestrator.latest_snapshot = object()

    health = orchestrator.get_runtime_health()

    assert health["health"] == "HEALTHY"
    assert health["has_snapshot"] is True


def test_health_reports_degraded_when_last_success_is_stale():
    orchestrator = _health_only_orchestrator()
    orchestrator.last_cycle_success_ts = time.time() - 6.0
    orchestrator.latest_snapshot = object()

    health = orchestrator.get_runtime_health()

    assert health["health"] == "DEGRADED"
    assert health["has_snapshot"] is True



def test_health_reports_stopped_when_worker_is_not_running():
    orchestrator = _health_only_orchestrator()
    orchestrator._running = False
    orchestrator.last_cycle_success_ts = time.time()
    orchestrator.latest_snapshot = object()

    health = orchestrator.get_runtime_health()

    assert health["health"] == "STOPPED"
    assert health["running"] is False



def test_health_reports_degraded_for_execution_failure_even_with_fresh_snapshot():
    orchestrator = _health_only_orchestrator()
    orchestrator.last_cycle_success_ts = time.time()
    orchestrator.latest_snapshot = object()
    orchestrator.last_execution_error = "RuntimeError: paper executor failed"

    health = orchestrator.get_runtime_health()

    assert health["health"] == "DEGRADED"
    assert health["last_execution_error"] == "RuntimeError: paper executor failed"

def test_market_data_readiness_is_separate_from_worker_health():
    orchestrator = _health_only_orchestrator()
    now = time.time()
    orchestrator.last_cycle_success_ts = now
    orchestrator.latest_snapshot = object()
    orchestrator.hub.last_spot_ts = now
    orchestrator.hub.last_book_ts = now
    orchestrator.hub.last_kalshi_ts = now
    orchestrator.hub.last_brti_ts = now
    orchestrator.hub.brti_status = "LIVE"
    orchestrator.hub.official_brti_price = 90010.0
    orchestrator.active_contract = ContractInfo(
        ticker="KXBTC15M-HEALTH",
        strike_price=90000.0,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=now - 60.0,
        close_timestamp=now + 840.0,
        seconds_remaining=840.0,
        checkpoint_seconds_remaining=120.0,
        is_official_kalshi=True,
    )

    health = orchestrator.get_runtime_health()

    assert health["health"] == "HEALTHY"
    assert health["market_data_health"] == "READY"
    assert health["market_data_ready"] is True
    # Actionable market readiness includes fresh official CF Benchmarks BRTI.
    assert health["official_brti_status"] == "LIVE"
    assert health["official_brti_fresh"] is True


def test_market_data_readiness_degrades_when_order_book_is_stale():
    orchestrator = _health_only_orchestrator()
    now = time.time()
    orchestrator.last_cycle_success_ts = now
    orchestrator.latest_snapshot = object()
    orchestrator.hub.last_spot_ts = now
    orchestrator.hub.last_book_ts = now - 60.0
    orchestrator.hub.last_kalshi_ts = now
    orchestrator.active_contract = ContractInfo(
        ticker="KXBTC15M-STALE-BOOK",
        strike_price=90000.0,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=now - 60.0,
        close_timestamp=now + 840.0,
        seconds_remaining=840.0,
        checkpoint_seconds_remaining=120.0,
        is_official_kalshi=True,
    )

    health = orchestrator.get_runtime_health()

    assert health["health"] == "HEALTHY"
    assert health["market_data_health"] == "DEGRADED"
    assert health["market_data_ready"] is False
    assert health["order_book_age_seconds"] >= 60.0

def test_market_data_readiness_degrades_when_book_source_differs_from_spot():
    orchestrator = _health_only_orchestrator()
    now = time.time()
    orchestrator.last_cycle_success_ts = now
    orchestrator.latest_snapshot = object()
    orchestrator.hub.last_spot_ts = now
    orchestrator.hub.last_book_ts = now
    orchestrator.hub.last_kalshi_ts = now
    orchestrator.hub.active_spot_source = "COINBASE_FALLBACK"
    orchestrator.hub.last_book_source = "BINANCE_SPOT"
    orchestrator.active_contract = ContractInfo(
        ticker="KXBTC15M-SOURCE-MISMATCH",
        strike_price=90000.0,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=now - 60.0,
        close_timestamp=now + 840.0,
        seconds_remaining=840.0,
        checkpoint_seconds_remaining=120.0,
        is_official_kalshi=True,
    )

    health = orchestrator.get_runtime_health()

    assert health["health"] == "HEALTHY"
    assert health["market_data_health"] == "DEGRADED"
    assert health["market_data_ready"] is False
    assert health["order_book_source_matches_spot"] is False



def test_market_data_readiness_degrades_when_official_brti_is_missing():
    orchestrator = _health_only_orchestrator()
    now = time.time()
    orchestrator.last_cycle_success_ts = now
    orchestrator.latest_snapshot = object()
    orchestrator.hub.last_spot_ts = now
    orchestrator.hub.last_book_ts = now
    orchestrator.hub.last_kalshi_ts = now
    orchestrator.hub.brti_status = "UNAVAILABLE"
    orchestrator.hub.last_brti_ts = 0.0
    orchestrator.hub.official_brti_price = None
    orchestrator.active_contract = ContractInfo(
        ticker="KXBTC15M-NO-BRTI",
        strike_price=90000.0,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=now - 60.0,
        close_timestamp=now + 840.0,
        seconds_remaining=840.0,
        checkpoint_seconds_remaining=120.0,
        is_official_kalshi=True,
    )

    health = orchestrator.get_runtime_health()

    assert health["health"] == "HEALTHY"
    assert health["market_data_health"] == "DEGRADED"
    assert health["market_data_ready"] is False
    assert health["official_brti_fresh"] is False


def test_integrity_guard_warns_on_unverified_coinbase_without_misreporting_worker_liveness():
    orchestrator = _health_only_orchestrator()
    now = time.time()
    orchestrator.last_cycle_success_ts = now
    orchestrator.latest_snapshot = object()
    orchestrator.hub.last_spot_ts = now
    orchestrator.hub.last_book_ts = now
    orchestrator.hub.last_kalshi_ts = now
    orchestrator.hub.active_spot_source = "COINBASE_FALLBACK"
    orchestrator.hub.last_book_source = "COINBASE_FALLBACK"
    orchestrator.hub.last_brti_ts = now
    orchestrator.hub.brti_status = "LIVE"
    orchestrator.hub.official_brti_price = 90010.0
    orchestrator.hub.bids = [(90009.0, 1.0)]
    orchestrator.hub.asks = [(90011.0, 1.0)]
    orchestrator.hub.trade_stream_integrity_ok = False
    orchestrator.active_contract = ContractInfo(
        ticker="KXBTC15M-COINBASE-GUARD",
        strike_price=90000.0,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=now - 60.0,
        close_timestamp=now + 840.0,
        seconds_remaining=840.0,
        checkpoint_seconds_remaining=120.0,
        is_official_kalshi=True,
    )

    health = orchestrator.get_runtime_health()
    issues = {item["name"] for item in health["integrity_guard"]["issues"]}

    # Worker liveness and market-data quality remain separate fields.
    assert health["health"] == "HEALTHY"
    assert health["market_data_ready"] is True
    assert health["integrity_guard"]["status"] == "WARNING"
    assert "trade_stream_integrity" in issues
    assert "order_book_depth" in issues

def test_runtime_health_uses_lightweight_snapshot_without_copying_histories():
    orchestrator = _health_only_orchestrator()
    now = time.time()
    orchestrator.last_cycle_success_ts = now
    orchestrator.latest_snapshot = object()
    orchestrator.active_contract = ContractInfo(
        ticker="KXBTC15M-LIGHT-HEALTH",
        strike_price=90000.0,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=now - 60.0,
        close_timestamp=now + 840.0,
        seconds_remaining=840.0,
        checkpoint_seconds_remaining=120.0,
        is_official_kalshi=True,
    )
    orchestrator.hub.snapshot_market_state = lambda: (_ for _ in ()).throw(
        AssertionError("full market history snapshot must not be used for health")
    )
    orchestrator.hub.snapshot_runtime_health = lambda: {
        "last_spot_ts": now,
        "last_book_ts": now,
        "last_book_source": "BINANCE_SPOT",
        "active_spot_source": "BINANCE_SPOT",
        "last_kalshi_ts": now,
        "last_brti_ts": now,
        "brti_status": "LIVE",
        "official_brti_price": 90010.0,
        "latest_trade_ts": now - 1.0,
        "latest_trade_bar_ts": now,
        "trade_stream_source": "BINANCE_SPOT",
        "trade_stream_integrity_ok": True,
        "bid_levels": 10,
        "ask_levels": 10,
    }

    health = orchestrator.get_runtime_health()

    assert health["health"] == "HEALTHY"
    assert health["market_data_ready"] is True
    assert health["latest_trade_age_seconds"] < 2.0
    assert health["latest_trade_bar_age_seconds"] < 2.0


def test_runtime_health_reports_trade_bar_age_and_specific_stale_reason():
    orchestrator = _health_only_orchestrator()
    now = time.time()
    orchestrator.last_cycle_success_ts = now
    orchestrator.latest_snapshot = object()
    orchestrator.hub.trades = [(now - 2.0, 90000.0, 0.01, False)]
    orchestrator.hub.bars_1s = [(int(now - 9.0), 90000.0, 0.01)]
    orchestrator.hub.last_spot_ts = now
    orchestrator.hub.last_book_ts = now
    orchestrator.hub.last_kalshi_ts = now
    orchestrator.hub.last_brti_ts = now
    orchestrator.hub.brti_status = "LIVE"
    orchestrator.hub.official_brti_price = 90010.0
    orchestrator.active_contract = ContractInfo(
        ticker="KXBTC15M-STALE-TRADE-BARS",
        strike_price=90000.0,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=now - 60.0,
        close_timestamp=now + 840.0,
        seconds_remaining=840.0,
        checkpoint_seconds_remaining=120.0,
        is_official_kalshi=True,
    )

    health = orchestrator.get_runtime_health()

    assert health["latest_trade_age_seconds"] < 5.0
    assert health["latest_trade_bar_age_seconds"] >= 5.0
    assert health["trade_bar_fresh"] is False
    assert "TRADE_BARS_STALE_OR_UNAVAILABLE" in health["market_data_block_reasons"]
    assert health["radar_input_health"]["trade_bars"]["fresh"] is False
    assert health["evidence_freshness_threshold_seconds"] == 5.0


def test_runtime_health_reports_fresh_trade_bars_independently_of_trade_stream_integrity():
    orchestrator = _health_only_orchestrator()
    now = time.time()
    orchestrator.hub.trades = [(now - 1.0, 90000.0, 0.01, False)]
    orchestrator.hub.bars_1s = [(int(now), 90000.0, 0.01)]

    health = orchestrator.get_runtime_health()

    assert health["trade_bar_fresh"] is True
    assert health["radar_input_health"]["trades"]["fresh"] is True
    assert health["trade_stream_integrity_ok"] is False



def test_runtime_health_exposes_cached_resource_metrics(monkeypatch):
    from app import orchestrator as orchestrator_module
    expected = {
        "available": True,
        "sample_interval_seconds": 5.0,
        "process_rss_bytes": 128 * 1024 * 1024,
        "cgroup_memory_current_bytes": 160 * 1024 * 1024,
        "cgroup_memory_limit_bytes": 256 * 1024 * 1024,
        "cgroup_memory_percent": 62.5,
        "cgroup_cpu_percent_of_limit": 12.0,
    }
    monkeypatch.setattr(orchestrator_module, "get_resource_metrics", lambda: expected)
    orchestrator = _health_only_orchestrator()

    health = orchestrator.get_runtime_health()

    assert health["resource_metrics"] == expected
