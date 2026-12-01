from dataclasses import FrozenInstanceError
import pytest

from app.config import settings
from app.database import PredictionLedger
from app.feeds import MarketDataHub
from app.models import ContractInfo, FinalDecisionReport, Signal
from app.orchestrator import PredictorOrchestrator


def _contract(ticker, opened, closed, strike):
    return ContractInfo(
        ticker=ticker,
        strike_price=strike,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=opened,
        close_timestamp=closed,
        seconds_remaining=closed - opened,
        checkpoint_seconds_remaining=180.0,
        is_official_kalshi=True,
        yes_bid_dollars=0.20,
        yes_ask_dollars=0.21,
        no_bid_dollars=0.79,
        no_ask_dollars=0.80,
    )


def _healthy_hub(contract, now, price):
    hub = MarketDataHub()
    hub.live_price = price
    hub.last_spot_ts = now
    hub.active_spot_source = "TEST_LIVE"
    hub.bids = [(price - 1.0, 2.0)]
    hub.asks = [(price + 1.0, 2.0)]
    hub.last_book_ts = now
    hub.last_book_source = "TEST_LIVE"
    hub.kalshi_contract = contract
    hub.last_kalshi_ts = now
    hub.brti_status = "LIVE"
    hub.official_brti_price = price
    hub.last_brti_ts = now
    return hub


def _up_report(*args, **kwargs):
    return FinalDecisionReport(
        signal=Signal.UP,
        confidence=72.0,
        up_probability=0.72,
        down_probability=0.28,
        agreement_status="TEST",
        rationale="Deterministic rollover test",
    )


def test_delayed_kalshi_refresh_uses_non_actionable_proxy_then_adopts_new_official_contract():
    ledger = PredictionLedger()
    opened = 1_800_000_000.0
    boundary = opened + 900.0
    old = _contract("KXBTC15M-OLD", opened, boundary, 90000.0)
    first_ts = boundary - 100.0
    hub = _healthy_hub(old, first_ts, 90010.0)
    orchestrator = PredictorOrchestrator(hub, ledger)
    orchestrator.final_engine.decide = _up_report

    # Establish an old-contract candidate immediately before its close.
    first = orchestrator.evaluate_once(now=first_ts)
    assert first.contract.ticker == old.ticker
    assert orchestrator._directional_lock_candidate_ticker == old.ticker
    assert orchestrator._directional_lock_candidate_count == 1

    # Kalshi has not published/refreshed the next contract yet. The old
    # contract is expired, so the orchestrator must use a synthetic proxy
    # and must not carry old-contract confirmation into it.
    proxy_ts = boundary + 1.0
    hub.last_spot_ts = proxy_ts
    hub.last_book_ts = proxy_ts
    hub.last_brti_ts = proxy_ts
    hub.last_kalshi_ts = proxy_ts
    hub.live_price = 90120.0
    proxy = orchestrator.evaluate_once(now=proxy_ts)

    assert proxy.contract.is_official_kalshi is False
    assert proxy.contract.strike_source == "SYNTHETIC_OPEN_PROXY"
    assert proxy.contract.open_timestamp == boundary
    assert proxy.contract.close_timestamp == boundary + 900.0
    assert proxy.final.signal == Signal.WAIT
    assert orchestrator._directional_lock_candidate_ticker is None
    assert orchestrator._directional_lock_candidate_count == 0
    assert not ledger.has_official_prediction_lock(proxy.contract.ticker)
    observations = ledger.get_recent_prediction_observations(limit=10)
    assert observations
    assert {row["contract_ticker"] for row in observations} == {old.ticker}

    # When the official contract arrives late, its identity, strike and
    # timing replace the proxy. It starts with fresh confirmation state.
    new = _contract("KXBTC15M-NEW", boundary, boundary + 900.0, 90250.0)
    official_ts = boundary + 3.0
    hub.kalshi_contract = new
    hub.last_kalshi_ts = official_ts
    hub.last_spot_ts = official_ts
    hub.last_book_ts = official_ts
    hub.last_brti_ts = official_ts
    hub.official_brti_price = 90260.0
    hub.live_price = 90260.0
    adopted = orchestrator.evaluate_once(now=official_ts)

    assert adopted.contract.ticker == new.ticker
    assert adopted.contract.strike_price == 90250.0
    assert adopted.contract.open_timestamp == boundary
    assert adopted.contract.close_timestamp == boundary + 900.0
    assert adopted.contract.seconds_remaining == pytest.approx(897.0)
    assert orchestrator._directional_lock_candidate_ticker == new.ticker
    assert orchestrator._directional_lock_candidate_count == 1
    assert not ledger.has_official_prediction_lock(new.ticker)


def test_contract_rollover_does_not_reload_or_mutate_static_settings():
    # Contract clocks and feed snapshots roll; configured strategy settings do not.
    original = {
        "early_window_seconds": settings.early_window_seconds,
        "final_lockout_seconds": settings.final_lockout_seconds,
        "stale_feed_threshold_sec": settings.stale_feed_threshold_sec,
        "checkpoint_interval_sec": settings.checkpoint_interval_sec,
    }
    opened = 1_800_000_000.0
    old = _contract("KXBTC15M-SETTINGS-OLD", opened, opened + 900.0, 90000.0)
    hub = _healthy_hub(old, opened + 10.0, 90010.0)
    orchestrator = PredictorOrchestrator(hub, PredictionLedger())

    orchestrator.evaluate_once(now=opened + 10.0)
    new_open = opened + 900.0
    new = _contract("KXBTC15M-SETTINGS-NEW", new_open, new_open + 900.0, 90100.0)
    hub.kalshi_contract = new
    hub.last_kalshi_ts = new_open + 1.0
    hub.last_spot_ts = new_open + 1.0
    hub.last_book_ts = new_open + 1.0
    hub.last_brti_ts = new_open + 1.0
    hub.live_price = 90110.0
    orchestrator.evaluate_once(now=new_open + 1.0)

    assert {
        "early_window_seconds": settings.early_window_seconds,
        "final_lockout_seconds": settings.final_lockout_seconds,
        "stale_feed_threshold_sec": settings.stale_feed_threshold_sec,
        "checkpoint_interval_sec": settings.checkpoint_interval_sec,
    } == original
    with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
        settings.checkpoint_interval_sec = 60
