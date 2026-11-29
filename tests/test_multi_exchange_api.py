from fastapi.testclient import TestClient
from app.main import app


def test_multi_exchange_shadow_endpoint():
    client = TestClient(app)
    response = client.get("/api/multi-exchange")
    assert response.status_code == 200
    payload = response.json()
    assert "reference_price" in payload
    assert payload["benchmark_type"] == "SYNTHETIC_MULTI_EXCHANGE"
    assert "quality" in payload and "eligible" in payload["quality"]
    assert "venues" in payload
    assert all("status" in venue and "connected" in venue and "age_seconds" in venue for venue in payload["venues"])
    assert "reference_vs_primary_bps" in payload
    assert "reference_vs_brti_bps" in payload
    assert "reference_vs_strike_bps" in payload
    assert payload["venue_count_required"] == 2
    assert "trade_flow" in payload
    assert "15" in payload["trade_flow"]["windows"]
    assert "60" in payload["trade_flow"]["windows"]
    assert "180" in payload["trade_flow"]["windows"]
    assert "not CF Benchmarks BRTI" in payload["method"]



def test_history_api_limits_are_bounded():
    client = TestClient(app)

    assert client.get("/api/multi-exchange/history?limit=1001").status_code == 422
    assert client.get("/api/history?limit=501").status_code == 422
    assert client.get("/api/trades?limit=201").status_code == 422



def test_dashboard_exposes_individual_venue_health():
    from app.main import DASHBOARD_HTML

    assert 'id="mx-venue-health"' in DASHBOARD_HTML
    assert 'v.status' in DASHBOARD_HTML
    assert 'v.age_seconds' in DASHBOARD_HTML



def test_radar_leadership_api_exposes_absorption_and_control_diagnostics(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    import app.main as main

    class Dumpable:
        def __init__(self, payload):
            self.payload = payload

        def model_dump(self):
            return self.payload

    evidence = SimpleNamespace(
        buying_pressure_pct=62.0,
        selling_pressure_pct=38.0,
        trade_delta_60s=12.5,
        momentum_score=71.0,
        structure_bias="UP",
        orderbook_imbalance=0.24,
    )
    snapshot = SimpleNamespace(
        contract=SimpleNamespace(ticker="KXBTC15M-API-TEST", seconds_remaining=420.0),
        radar_leadership=Dumpable({"status": "READY", "effective_control": "UP"}),
        absorption_reversal=Dumpable({"status": "READY", "classification": "BUYER_ABSORPTION"}),
        evidence=evidence,
    )
    monkeypatch.setattr(main, "orchestrator", SimpleNamespace(latest_snapshot=snapshot))

    payload = asyncio.run(main.get_radar_leadership())

    assert payload["contract_ticker"] == "KXBTC15M-API-TEST"
    assert payload["leadership"]["effective_control"] == "UP"
    assert payload["absorption_reversal"]["classification"] == "BUYER_ABSORPTION"
    assert payload["aggression"]["buying_pressure_pct"] == 62.0
    assert payload["price_response"]["momentum_score"] == 71.0


def test_radar_leadership_api_reports_warming_up_without_snapshot(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    import app.main as main

    monkeypatch.setattr(main, "orchestrator", SimpleNamespace(latest_snapshot=None))

    payload = asyncio.run(main.get_radar_leadership())

    assert payload == {"status": "warming_up", "leadership": None}


def test_dashboard_renders_live_radar_leadership_fields():
    from app.main import DASHBOARD_HTML

    for element_id in (
        "radar-aggressor",
        "radar-developing-leader",
        "radar-leadership-state",
        "radar-control",
        "radar-control-scores",
        "radar-control-quality",
        "radar-control-rationale",
    ):
        assert f'id="{element_id}"' in DASHBOARD_HTML
    assert "d.radar_leadership" in DASHBOARD_HTML
    assert "leadership.provisional_leader" in DASHBOARD_HTML
    assert "d.absorption_reversal" in DASHBOARD_HTML

def test_absorption_reversal_history_api_forwards_limit_and_contract_filter(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    import app.main as main

    calls = []
    expected = [{"contract_ticker": "KXBTC15M-API-HISTORY", "payload": {"status": "READY"}}]

    def get_history(limit, contract_ticker):
        calls.append((limit, contract_ticker))
        return expected

    monkeypatch.setattr(main, "ledger", SimpleNamespace(get_absorption_reversal_history=get_history))
    payload = asyncio.run(
        main.get_absorption_reversal_history(limit=25, contract_ticker="KXBTC15M-API-HISTORY")
    )

    assert payload == {"observations": expected}
    assert calls == [(25, "KXBTC15M-API-HISTORY")]


def test_absorption_reversal_stats_api_returns_ledger_cohorts(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    import app.main as main

    expected = {
        "observations_total": 12,
        "directional_scored": 4,
        "directional_correct": 3,
        "directional_incorrect": 1,
        "directional_accuracy_pct": 75.0,
        "price_proxy_scored": 2,
        "price_proxy_correct": 1,
        "price_proxy_incorrect": 1,
        "price_proxy_accuracy_pct": 50.0,
    }
    monkeypatch.setattr(
        main,
        "ledger",
        SimpleNamespace(get_absorption_reversal_stats=lambda: expected),
    )

    payload = asyncio.run(main.get_absorption_reversal_stats())

    assert payload == expected
