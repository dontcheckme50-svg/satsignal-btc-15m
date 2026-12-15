import json
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from datetime import datetime, timezone

from app.feeds import MarketDataHub
from app.multi_exchange import MultiExchangeReference


def test_kalshi_and_brti_websocket_idle_recovery_is_bounded():
    # Detect a silent stream shortly after the five-second freshness gate.
    assert MarketDataHub.KALSHI_TICKER_IDLE_TIMEOUT_SECONDS == 20.0
    assert MarketDataHub.KALSHI_TICKER_IDLE_TIMEOUT_SECONDS > 15.0  # WebSocket heartbeat interval
    assert MarketDataHub.BRTI_TICK_IDLE_TIMEOUT_SECONDS == 20.0
    assert MarketDataHub.BRTI_TICK_IDLE_TIMEOUT_SECONDS > 15.0  # WebSocket heartbeat interval

def test_brti_live_status_uses_timestamp_age_not_price_equality():
    hub = MarketDataHub()
    now = time.time()
    hub.brti_status = "LIVE"
    hub.official_brti_price = 90000.0
    hub.last_brti_ts = now
    # Coincidental equality between a source timestamp and a price is valid.
    hub._last_brti_source_ts = 90000.0
    hub._last_brti_value = 90000.0

    statuses = {item.name: item.status for item in hub.get_feed_statuses()}

    assert statuses["CF Benchmarks BRTI"] == "LIVE"


def test_coinbase_shadow_feed_requires_confirmation_of_book_trade_and_heartbeat_channels():
    confirmed = {
        "type": "subscriptions",
        "channels": [
            {"name": "level2_batch", "product_ids": ["BTC-USD"]},
            {"name": "matches", "product_ids": ["BTC-USD"]},
            {"name": "heartbeat", "product_ids": ["BTC-USD"]},
        ],
    }
    missing_heartbeat = {
        "type": "subscriptions",
        "channels": [
            {"name": "level2_batch", "product_ids": ["BTC-USD"]},
            {"name": "matches", "product_ids": ["BTC-USD"]},
        ],
    }
    missing_matches = {
        "type": "subscriptions",
        "channels": [
            {"name": "level2_batch", "product_ids": ["BTC-USD"]},
            {"name": "heartbeat", "product_ids": ["BTC-USD"]},
        ],
    }
    wrong_product = {
        "type": "subscriptions",
        "channels": [
            {"name": "level2_batch", "product_ids": ["ETH-USD"]},
            {"name": "matches", "product_ids": ["ETH-USD"]},
            {"name": "heartbeat", "product_ids": ["ETH-USD"]},
        ],
    }

    assert MultiExchangeReference._coinbase_subscription_confirmed(confirmed)
    assert not MultiExchangeReference._coinbase_subscription_confirmed(missing_heartbeat)
    assert not MultiExchangeReference._coinbase_subscription_confirmed(missing_matches)
    assert not MultiExchangeReference._coinbase_subscription_confirmed(wrong_product)
    assert not MultiExchangeReference._coinbase_subscription_confirmed({"type": "error"})


def test_brti_exception_diagnostic_includes_empty_timeout_exception_type():
    detail = MarketDataHub._kalshi_request_exception_detail(TimeoutError(), "BRTI")

    assert detail == (
        "BRTI overall request timeout or unclassified timeout error "
        "(TimeoutError): TimeoutError()"
    )


def test_brti_payload_diagnostic_reports_shape_without_exposing_prices():
    payload = {
        "data": {
            "serverTime": "2026-11-27T00:00:00Z",
            "payload": [{"value": "12345.67", "time": 1795747200000}],
        }
    }

    detail = MarketDataHub._brti_payload_shape_detail(payload)

    assert "payload_type=list" in detail
    assert "rows=1" in detail
    assert "first_row_fields=['time', 'value']" in detail
    assert "12345.67" not in detail

def test_brti_request_uses_kalshi_supported_compatibility_host_on_fallback():
    assert MarketDataHub._kalshi_rest_base_urls(
        "https://external-api.kalshi.com/trade-api/v2"
    ) == [
        "https://external-api.kalshi.com/trade-api/v2",
        "https://api.elections.kalshi.com/trade-api/v2",
    ]


def test_brti_request_fallback_order_is_reversible_for_legacy_host():
    assert MarketDataHub._kalshi_rest_base_urls(
        "https://api.elections.kalshi.com/trade-api/v2/"
    ) == [
        "https://api.elections.kalshi.com/trade-api/v2",
        "https://external-api.kalshi.com/trade-api/v2",
    ]


def test_brti_request_does_not_override_custom_host():
    assert MarketDataHub._kalshi_rest_base_urls(
        "https://custom.example/trade-api/v2"
    ) == ["https://custom.example/trade-api/v2"]

def test_parses_fresh_official_brti_5hz_message():
    now = 1_800_000_000.25
    event = {
        "type": "cfbenchmarks_value_5hz",
        "msg": {
            "index_id": "BRTI",
            "value_usd": "90123.45670000",
            "source_ts_ms": 1_800_000_000_200,
            "received_at": 1_800_000_000_220,
        },
    }

    parsed = MarketDataHub._parse_brti_5hz_message(event, now=now)

    assert parsed == (90123.4567, 1_800_000_000.2)


def test_rejects_non_brti_or_stale_5hz_events():
    now = 1_800_000_000.0
    wrong_index = {
        "type": "cfbenchmarks_value_5hz",
        "msg": {"index_id": "ETHUSD_RTI", "value_usd": "3000", "source_ts_ms": 1_800_000_000_000},
    }
    stale = {
        "type": "cfbenchmarks_value_5hz",
        "msg": {"index_id": "BRTI", "value_usd": "90000", "source_ts_ms": 1_799_999_980_000},
    }

    assert MarketDataHub._parse_brti_5hz_message(wrong_index, now=now) is None
    assert MarketDataHub._parse_brti_5hz_message(stale, now=now) is None


def test_brti_5hz_indexlist_must_explicitly_include_brti():
    valid = {
        "type": "cfbenchmarks_value_5hz_indexlist",
        "msg": {"index_ids": ["BRTI", "ETHUSD_RTI"]},
    }
    missing = {
        "type": "cfbenchmarks_value_5hz_indexlist",
        "msg": {"index_ids": ["ETHUSD_RTI"]},
    }

    assert MarketDataHub._brti_ws_indexlist_has_brti(valid, "cfbenchmarks_value_5hz") is True
    assert MarketDataHub._brti_ws_indexlist_has_brti(missing, "cfbenchmarks_value_5hz") is False
    assert MarketDataHub._brti_ws_indexlist_has_brti({"type": "other"}, "cfbenchmarks_value_5hz") is None


def test_parses_official_standard_one_second_brti_websocket_tick():
    now = 1_800_000_000.25
    event = {
        "type": "cfbenchmarks_value",
        "msg": {
            "index_id": "BRTI",
            "received_at": 1_800_000_000_220,
            "data": json.dumps({
                "type": "value",
                "id": "BRTI",
                "time": 1_800_000_000_200,
                "value": "90123.4567",
            }),
        },
    }

    assert MarketDataHub._parse_brti_ws_message(
        event, "cfbenchmarks_value", now=now
    ) == (90123.4567, 1_800_000_000.2)


@pytest.mark.asyncio
async def test_brti_websocket_verifies_indexlist_and_fails_over(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    import app.feeds as feeds

    monkeypatch.setattr(
        feeds,
        "settings",
        SimpleNamespace(
            kalshi_key_id="test-key-id",
            kalshi_private_key=None,
            kalshi_private_key_path=None,
        ),
    )
    hub = MarketDataHub()
    hub._private_key = feeds.ed25519.Ed25519PrivateKey.generate()
    hub._running = True
    calls = []
    sent_messages = []
    source_ts_ms = int(time.time() * 1000)

    class FakeFrame:
        type = feeds.aiohttp.WSMsgType.TEXT

        def __init__(self, event):
            self.data = json.dumps(event)

    class FakeWebSocket:
        def __init__(self):
            self.frames = iter([
                FakeFrame({
                    "id": 1, "type": "subscribed",
                    "msg": {"channel": "cfbenchmarks_value_5hz", "sid": 7},
                }),
                FakeFrame({
                    "id": 2, "type": "cfbenchmarks_value_5hz_indexlist",
                    "msg": {"index_ids": ["BRTI", "ETHUSD_RTI"]},
                }),
                FakeFrame({
                    "type": "cfbenchmarks_value_5hz",
                    "msg": {
                        "index_id": "BRTI",
                        "value_usd": "90123.45",
                        "source_ts_ms": source_ts_ms,
                        "received_at": source_ts_ms + 20,
                    },
                }),
            ])

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def send_json(self, value):
            sent_messages.append(value)

        async def receive(self, timeout=None):
            frame = next(self.frames)
            event = json.loads(frame.data)
            if event.get("type") == "cfbenchmarks_value_5hz":
                hub._running = False
            return frame

    class FakeConnect:
        def __init__(self, should_timeout):
            self.should_timeout = should_timeout

        async def __aenter__(self):
            if self.should_timeout:
                raise asyncio.TimeoutError()
            return FakeWebSocket()

        async def __aexit__(self, *_args):
            return False

    class FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        def ws_connect(self, url, **kwargs):
            calls.append((url, kwargs))
            return FakeConnect(should_timeout=len(calls) == 1)

    monkeypatch.setattr(feeds.aiohttp, "ClientSession", FakeSession)

    await hub._brti_websocket_loop()

    assert [item[0] for item in calls] == [
        "wss://external-api-ws.kalshi.com/trade-api/ws/v2",
        "wss://api.elections.kalshi.com/trade-api/ws/v2",
    ]
    assert calls[1][1]["headers"]["KALSHI-ACCESS-KEY"] == "test-key-id"
    assert calls[1][1]["headers"]["KALSHI-ACCESS-SIGNATURE"]
    assert sent_messages == [
        {
            "id": 1,
            "cmd": "subscribe",
            "params": {
                "channels": ["cfbenchmarks_value_5hz"],
                "index_ids": ["BRTI"],
            },
        },
        {
            "id": 2,
            "cmd": "update_subscription",
            "params": {"sid": 7, "action": "indexlist"},
        },
    ]
    assert hub.brti_status == "LIVE"
    assert hub.official_brti_price == 90123.45
    assert hub.last_brti_ts == pytest.approx(source_ts_ms / 1000.0)
    assert "5Hz" in hub.brti_detail
    assert "api.elections.kalshi.com" in hub.brti_detail

@pytest.mark.asyncio
async def test_kalshi_market_poller_fails_over_to_supported_host_after_timeout(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    import app.feeds as feeds

    monkeypatch.setattr(
        feeds,
        "settings",
        SimpleNamespace(
            kalshi_public_base_url="https://api.elections.kalshi.com/trade-api/v2",
            checkpoint_interval_sec=180,
            kalshi_key_id=None,
            kalshi_private_key=None,
            kalshi_private_key_path=None,
        ),
    )
    hub = MarketDataHub()
    hub._running = True
    now = time.time()
    calls = []
    market = {
        "ticker": "KXBTC15M-TEST-FAILOVER",
        "open_time": datetime.fromtimestamp(now - 60, timezone.utc).isoformat(),
        "close_time": datetime.fromtimestamp(now + 600, timezone.utc).isoformat(),
        "floor_strike": 90000,
        "yes_bid_dollars": 0.45,
        "yes_ask_dollars": 0.46,
        "no_bid_dollars": 0.54,
        "no_ask_dollars": 0.55,
    }

    class FakeResponse:
        status = 200

        async def json(self):
            hub._running = False
            return {"markets": [market]}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

    class FakeRequest:
        def __init__(self, should_timeout):
            self.should_timeout = should_timeout

        async def __aenter__(self):
            if self.should_timeout:
                raise asyncio.TimeoutError()
            return FakeResponse()

        async def __aexit__(self, *_args):
            return False

    class FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        def get(self, url, **_kwargs):
            calls.append(url)
            return FakeRequest(should_timeout=len(calls) == 1)

    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr(feeds.aiohttp, "ClientSession", FakeSession)
    monkeypatch.setattr(feeds.asyncio, "sleep", no_sleep)

    await hub._kalshi_market_loop()

    assert calls == [
        "https://api.elections.kalshi.com/trade-api/v2/markets",
        "https://external-api.kalshi.com/trade-api/v2/markets",
    ]
    assert hub.kalshi_contract is not None
    assert hub.kalshi_contract.ticker == "KXBTC15M-TEST-FAILOVER"
    assert hub.kalshi_contract.is_official_kalshi is True
    assert "via external-api.kalshi.com" in hub.kalshi_status_detail



@pytest.mark.asyncio
async def test_kalshi_market_poller_retries_empty_active_market_list_quickly(monkeypatch):
    from types import SimpleNamespace
    import app.feeds as feeds

    monkeypatch.setattr(
        feeds,
        "settings",
        SimpleNamespace(
            kalshi_public_base_url="https://api.elections.kalshi.com/trade-api/v2",
            checkpoint_interval_sec=180,
            kalshi_key_id=None,
            kalshi_private_key=None,
            kalshi_private_key_path=None,
        ),
    )
    hub = MarketDataHub()
    hub._running = True
    sleep_calls = []
    request_calls = []

    class FakeResponse:
        status = 200

        async def json(self):
            return {"markets": []}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

    class FakeRequest:
        async def __aenter__(self):
            return FakeResponse()

        async def __aexit__(self, *_args):
            return False

    class FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        def get(self, url, **_kwargs):
            request_calls.append(url)
            return FakeRequest()

    async def stop_after_retry_delay(seconds):
        sleep_calls.append(seconds)
        hub._running = False

    monkeypatch.setattr(feeds.aiohttp, "ClientSession", FakeSession)
    monkeypatch.setattr(feeds.asyncio, "sleep", stop_after_retry_delay)

    await hub._kalshi_market_loop()

    assert len(request_calls) == 1
    assert sleep_calls == [1.0]
    assert hub.kalshi_contract is None
    assert hub.last_kalshi_contract_ts > 0
    assert "No currently active KXBTC15M contract" in hub.kalshi_status_detail


def test_kalshi_ticker_parser_accepts_fresh_exact_market_quotes():
    now = 1_800_000_000.25
    event = {
        "type": "ticker",
        "msg": {
            "market_ticker": "KXBTC15M-TEST",
            "yes_bid_dollars": "0.94",
            "yes_ask_dollars": "0.96",
            "no_bid_dollars": "0.04",
            "no_ask_dollars": "0.06",
            "ts_ms": 1_800_000_000_200,
        },
    }

    parsed = MarketDataHub._parse_kalshi_ticker_message(
        event, "KXBTC15M-TEST", now=now
    )

    assert parsed == (
        "KXBTC15M-TEST",
        1_800_000_000.2,
        {
            "yes_bid_dollars": 0.94,
            "yes_ask_dollars": 0.96,
            "no_bid_dollars": 0.04,
            "no_ask_dollars": 0.06,
        },
    )


@pytest.mark.parametrize("event, expected_ticker", [
    ({"type": "ticker", "msg": {"market_ticker": "OTHER", "yes_bid_dollars": 0.5, "ts_ms": 1_800_000_000_000}}, "KXBTC15M-TEST"),
    ({"type": "ticker", "msg": {"market_ticker": "KXBTC15M-TEST", "yes_bid_dollars": 0.5, "ts_ms": 1_799_999_980_000}}, "KXBTC15M-TEST"),
    ({"type": "ticker_v2", "msg": {"market_ticker": "KXBTC15M-TEST", "yes_bid_dollars": 0.5, "ts_ms": 1_800_000_000_000}}, "KXBTC15M-TEST"),
])
def test_kalshi_ticker_parser_rejects_wrong_market_stale_and_unknown_channel(event, expected_ticker):
    assert MarketDataHub._parse_kalshi_ticker_message(
        event, expected_ticker, now=1_800_000_000.25
    ) is None


def test_kalshi_ticker_parser_rejects_crossed_or_invalid_quotes():
    crossed = {
        "type": "ticker",
        "msg": {
            "market_ticker": "KXBTC15M-TEST",
            "yes_bid_dollars": 0.97,
            "yes_ask_dollars": 0.96,
            "ts_ms": 1_800_000_000_000,
        },
    }
    invalid = {
        "type": "ticker",
        "msg": {
            "market_ticker": "KXBTC15M-TEST",
            "yes_bid_dollars": 97,
            "ts_ms": 1_800_000_000_000,
        },
    }

    assert MarketDataHub._parse_kalshi_ticker_message(
        crossed, "KXBTC15M-TEST", now=1_800_000_000.25
    ) is None
    assert MarketDataHub._parse_kalshi_ticker_message(
        invalid, "KXBTC15M-TEST", now=1_800_000_000.25
    ) is None




def test_official_contract_refresh_and_quote_freshness_are_independent():
    from types import SimpleNamespace
    from app.models import ContractInfo
    from app.orchestrator import PredictorOrchestrator

    now = time.time()
    hub = MarketDataHub()
    hub.kalshi_contract = ContractInfo(
        ticker="KXBTC15M-INDEPENDENT-CLOCKS",
        strike_price=90000.0,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=now - 60.0,
        close_timestamp=now + 840.0,
        seconds_remaining=840.0,
        checkpoint_seconds_remaining=120.0,
        is_official_kalshi=True,
    )
    hub.last_kalshi_contract_ts = now
    hub.last_kalshi_ts = now - 30.0

    # A fresh contract/strike refresh preserves official contract identity,
    # but stale quote data must still be reported as stale.
    fake_orchestrator = SimpleNamespace(hub=hub, active_contract=None)
    resolved = PredictorOrchestrator._resolve_active_contract(
        fake_orchestrator, now, 90010.0
    )
    statuses = {item.name: item.status for item in hub.get_feed_statuses()}

    assert resolved.is_official_kalshi is True
    assert resolved.ticker == "KXBTC15M-INDEPENDENT-CLOCKS"
    assert statuses["Kalshi KXBTC15M"] == "STALE"


def test_kalshi_websocket_heartbeat_does_not_mask_stale_quote_age(monkeypatch):
    from types import SimpleNamespace
    import app.feeds as feeds
    from app.models import ContractInfo

    monkeypatch.setattr(feeds, "settings", SimpleNamespace(stale_feed_threshold_sec=5.0, kalshi_key_id=None, kalshi_private_key=None, kalshi_private_key_path=None))
    hub = MarketDataHub()
    now = time.time()
    hub.last_kalshi_ts = now - 30.0
    hub.last_kalshi_ws_heartbeat_ts = now - 2.0
    hub._feed_runtime["Kalshi Ticker WebSocket Worker"]["state"] = "RUNNING"
    hub.kalshi_contract = ContractInfo(
        ticker="KXBTC15M-HEARTBEAT",
        strike_price=90000.0,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=now - 60.0,
        close_timestamp=now + 840.0,
        seconds_remaining=840.0,
        checkpoint_seconds_remaining=120.0,
        is_official_kalshi=True,
    )

    statuses = {item.name: item for item in hub.get_feed_statuses()}

    assert statuses["Kalshi KXBTC15M"].status == "STALE"
    assert statuses["Kalshi KXBTC15M"].age_seconds == pytest.approx(30.0, abs=0.1)
    assert "WebSocket heartbeat" in statuses["Kalshi KXBTC15M"].detail
    assert statuses["Kalshi Ticker WebSocket Worker"].status == "RUNNING"


def test_brti_latest_values_rest_parser_accepts_fresh_official_brtI_payload():
    now = 1_800_000_000.25
    payload = {
        "serverTime": "2027-01-15T08:00:00Z",
        "error": None,
        "payload": {
            "latest_values": {
                "BRTI": {
                    "time": 1_800_000_000_000,
                    "value": "90123.45",
                }
            }
        },
    }

    assert MarketDataHub._parse_brti_latest_values_payload(
        payload, now=now
    ) == (90123.45, 1_800_000_000.0)


@pytest.mark.parametrize("item", [
    {"time": 1_800_000_000_000, "value": "90123.45", "repeatOfPreviousValue": True},
    {"time": 1_799_999_980_000, "value": "90123.45"},
    {"time": 1_800_000_000_000, "value": "not-a-price"},
])
def test_brti_latest_values_rest_parser_rejects_repeated_stale_or_invalid_values(item):
    payload = {"payload": {"latest_values": {"BRTI": item}}}

    assert MarketDataHub._parse_brti_latest_values_payload(
        payload, now=1_800_000_000.25
    ) is None


def test_brti_latest_values_rest_parser_rejects_non_official_or_unexpected_shapes():
    now = 1_800_000_000.25
    wrong_index = {
        "payload": {"latest_values": {"ETHUSD_RTI": {
            "time": 1_800_000_000_000, "value": "3000"
        }}}
    }
    wrong_shape = {
        "payload": [{"time": 1_800_000_000_000, "value": "90123.45"}]
    }

    assert MarketDataHub._parse_brti_latest_values_payload(
        wrong_index, now=now
    ) is None
    assert MarketDataHub._parse_brti_latest_values_payload(
        wrong_shape, now=now
    ) is None


@pytest.mark.asyncio
async def test_brti_rest_fallback_applies_only_new_official_source_tick(monkeypatch):
    import app.feeds as feeds

    hub = MarketDataHub()
    hub._running = True
    source_ts = time.time() - 0.5
    calls = []

    class FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

    async def poll(_session):
        calls.append(True)
        hub._running = False
        return 90123.45, source_ts, "external-api.kalshi.com", []

    monkeypatch.setattr(feeds.aiohttp, "ClientSession", FakeSession)
    monkeypatch.setattr(hub, "_poll_official_brti_rest", poll)

    await hub._brti_rest_fallback_loop()

    assert calls == [True]
    assert hub.brti_status == "LIVE"
    assert hub.official_brti_price == 90123.45
    assert hub.last_brti_ts == source_ts
    assert hub.brti_history[-1] == (source_ts, 90123.45)
    assert "LIVE via external-api.kalshi.com" in hub.brti_rest_detail


def test_kalshi_feed_status_exposes_separate_quote_contract_and_websocket_diagnostics():
    from app.models import ContractInfo

    hub = MarketDataHub()
    now = time.time()
    hub.kalshi_contract = ContractInfo(
        ticker="KXBTC15M-DIAGNOSTICS",
        strike_price=90000.0,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=now - 60.0,
        close_timestamp=now + 840.0,
        seconds_remaining=840.0,
        checkpoint_seconds_remaining=120.0,
        is_official_kalshi=True,
    )
    hub.last_kalshi_contract_ts = now
    hub.last_kalshi_ts = now - 30.0
    hub.last_kalshi_ws_heartbeat_ts = now - 2.0
    hub._feed_runtime["Kalshi Ticker WebSocket Worker"].update({
        "state": "RESTARTING", "restart_count": 4,
        "last_error": "ticker update timeout",
    })

    statuses = {item.name: item for item in hub.get_feed_statuses()}
    kalshi = statuses["Kalshi KXBTC15M"]
    diagnostics = kalshi.diagnostics

    assert kalshi.status == "STALE"
    assert diagnostics["active_contract_ticker"] == "KXBTC15M-DIAGNOSTICS"
    assert diagnostics["quote_snapshot_fresh"] is False
    assert diagnostics["quote_snapshot_age_seconds"] == pytest.approx(30.0, abs=0.1)
    assert diagnostics["contract_refresh_age_seconds"] == pytest.approx(0.0, abs=0.1)
    assert diagnostics["ticker_websocket_worker_state"] == "RESTARTING"
    assert diagnostics["ticker_websocket_restart_count"] == 4
    assert diagnostics["ticker_websocket_last_error"] == "ticker update timeout"
    assert diagnostics["websocket_heartbeat_age_seconds"] == pytest.approx(2.0, abs=0.1)


def test_brti_feed_status_exposes_separate_websocket_rest_and_source_freshness_diagnostics():
    hub = MarketDataHub()
    now = time.time()
    hub.brti_status = "STALE"
    hub.official_brti_price = 90123.45
    hub.last_brti_ts = now - 30.0
    hub.brti_detail = "BRTI stream reconnecting: subscription acknowledgement timeout"
    hub.brti_rest_detail = "no fresh official BRTI: external-api.kalshi.com HTTP 403"
    hub._feed_runtime["BRTI Feed Worker"].update({
        "state": "RUNNING", "restart_count": 3, "last_error": "subscription acknowledgement timeout",
    })
    hub._feed_runtime["BRTI REST Fallback Worker"].update({
        "state": "RUNNING", "restart_count": 1, "last_error": None,
    })

    statuses = {item.name: item for item in hub.get_feed_statuses()}
    brti = statuses["CF Benchmarks BRTI"]
    diagnostics = brti.diagnostics

    assert brti.status == "STALE"
    assert diagnostics["authoritative_source"] == "CF_BENCHMARKS_BRTI"
    assert diagnostics["index_id"] == "BRTI"
    assert diagnostics["websocket_worker_state"] == "RUNNING"
    assert diagnostics["websocket_restart_count"] == 3
    assert diagnostics["rest_worker_state"] == "RUNNING"
    assert diagnostics["rest_restart_count"] == 1
    assert diagnostics["subscription_state"] == "AWAITING_ACKNOWLEDGEMENT"
    assert diagnostics["entitlement_state"] == "ACCESS_DENIED"
    assert diagnostics["official_tick_fresh"] is False
    assert diagnostics["last_official_tick_age_seconds"] == pytest.approx(30.0, abs=0.2)
    assert "HTTP 403" in diagnostics["rest_detail"]


def test_market_history_snapshots_are_safe_during_concurrent_feed_updates():
    hub = MarketDataHub()
    # Spread trades across multiple seconds so this test exercises bar appends,
    # not only the trade deque. Keep timestamps safely behind wall-clock time.
    start = time.time() - 20.0

    def write_market_history():
        for index in range(1000):
            timestamp = start + (index * 0.01)
            assert hub.ingest_trade(
                timestamp, 60000.0 + index, 0.001, bool(index % 2), "TEST_SPOT"
            )
            hub._record_official_brti_tick(90000.0 + index, timestamp)

    with ThreadPoolExecutor(max_workers=2) as pool:
        writer = pool.submit(write_market_history)
        while not writer.done():
            # Each returned list must remain a stable copy while the writer
            # continues appending to the underlying bounded deques.
            snapshots = (
                hub.snapshot_trade_history(),
                hub.snapshot_bar_history(),
                hub.snapshot_brti_history(),
            )
            assert all(isinstance(snapshot, list) for snapshot in snapshots)
            for snapshot in snapshots:
                captured_length = len(snapshot)
                time.sleep(0)
                assert len(snapshot) == captured_length
        writer.result()

    assert len(hub.snapshot_trade_history()) == 1000
    assert len(hub.snapshot_bar_history()) > 0
    assert len(hub.snapshot_brti_history()) == 1000

def test_atomic_market_snapshot_keeps_order_book_fields_from_one_update():
    hub = MarketDataHub()
    start = time.time() - 5.0

    def write_books():
        for index in range(500):
            timestamp = start + index * 0.001
            bid = 1000.0 + index
            assert hub.ingest_book(
                timestamp,
                [(bid, 2.0)],
                [(bid + 2.0, 3.0)],
                source=f"BOOK_{index}",
            )

    with ThreadPoolExecutor(max_workers=2) as pool:
        writer = pool.submit(write_books)
        while not writer.done():
            state = hub.snapshot_market_state()
            assert isinstance(state["bids"], list)
            assert isinstance(state["asks"], list)
            if state["bids"] and state["asks"]:
                bid = state["bids"][0][0]
                ask = state["asks"][0][0]
                # Every published book uses a two-point spread. A mixed
                # bid/ask generation would violate this invariant.
                assert ask - bid == pytest.approx(2.0)
                assert state["last_book_source"].startswith("BOOK_")
        writer.result()

    final_state = hub.snapshot_market_state()
    assert final_state["last_book_ts"] > 0
    assert final_state["asks"][0][0] - final_state["bids"][0][0] == pytest.approx(2.0)


def test_atomic_market_snapshot_returns_independent_history_copies():
    hub = MarketDataHub()
    now = time.time() - 1.0
    assert hub.ingest_trade(now, 60000.0, 0.01, False, "TEST_SPOT")
    hub._record_official_brti_tick(90000.0, now)

    state = hub.snapshot_market_state()
    state["trades"].clear()
    state["bars_1s"].clear()
    state["brti_history"].clear()
    state["bids"].append((1.0, 1.0))
    state["asks"].append((2.0, 1.0))

    assert len(hub.snapshot_trade_history()) == 1
    assert len(hub.snapshot_brti_history()) == 1
    assert not hub.bids
    assert not hub.asks

def test_kalshi_rest_quote_validation_requires_a_complete_non_crossed_pair():
    valid_yes = {"yes_bid_dollars": "0.42", "yes_ask_dollars": "0.47"}
    valid_no = {"no_bid_dollars": "0.53", "no_ask_dollars": "0.58"}
    assert MarketDataHub._validated_kalshi_market_quotes(valid_yes) == {
        "yes_bid_dollars": 0.42, "yes_ask_dollars": 0.47,
    }
    assert MarketDataHub._validated_kalshi_market_quotes(valid_no) == {
        "no_bid_dollars": 0.53, "no_ask_dollars": 0.58,
    }
    assert MarketDataHub._validated_kalshi_market_quotes({"yes_bid_dollars": "0.42"}) is None
    assert MarketDataHub._validated_kalshi_market_quotes({
        "yes_bid_dollars": "0.49", "yes_ask_dollars": "0.47",
    }) is None
    assert MarketDataHub._validated_kalshi_market_quotes({
        "yes_bid_dollars": "not-a-price", "yes_ask_dollars": "0.47",
    }) is None
    assert MarketDataHub._validated_kalshi_market_quotes({}) is None


def test_kalshi_incremental_ticker_event_does_not_earn_quote_freshness():
    now = 1_800_000_000.25
    partial = {
        "type": "ticker",
        "msg": {
            "market_ticker": "KXBTC15M-TEST",
            "yes_bid_dollars": 0.45,
            "ts_ms": 1_800_000_000_000,
        },
    }
    parsed = MarketDataHub._parse_kalshi_ticker_message(
        partial, "KXBTC15M-TEST", now=now
    )
    assert parsed == (
        "KXBTC15M-TEST", 1_800_000_000.0, {"yes_bid_dollars": 0.45},
    )
    prior = {
        "yes_bid_dollars": 0.42, "yes_ask_dollars": 0.47,
        "no_bid_dollars": None, "no_ask_dollars": None,
    }
    merged = {**prior, **parsed[2]}
    assert MarketDataHub._validated_kalshi_market_quotes(merged) == {
        "yes_bid_dollars": 0.45, "yes_ask_dollars": 0.47,
    }
    assert not MarketDataHub._kalshi_quote_event_is_fresh(parsed[2], merged)

    complete = {"yes_bid_dollars": 0.45, "yes_ask_dollars": 0.47}
    assert MarketDataHub._kalshi_quote_event_is_fresh(complete, complete)


def test_kalshi_crossed_merged_incremental_update_is_rejected():
    existing = {
        "yes_bid_dollars": 0.45, "yes_ask_dollars": 0.47,
        "no_bid_dollars": None, "no_ask_dollars": None,
    }
    candidate = {**existing, "yes_ask_dollars": 0.44}
    assert MarketDataHub._validated_kalshi_market_quotes(candidate) is None


@pytest.mark.asyncio
async def test_kalshi_contract_rollover_without_quotes_resets_quote_clock_and_old_quotes(monkeypatch):
    from types import SimpleNamespace
    import app.feeds as feeds
    from app.models import ContractInfo

    monkeypatch.setattr(
        feeds, "settings",
        SimpleNamespace(
            kalshi_public_base_url="https://api.elections.kalshi.com/trade-api/v2",
            checkpoint_interval_sec=180,
            stale_feed_threshold_sec=5.0,
            kalshi_key_id=None,
            kalshi_private_key=None,
            kalshi_private_key_path=None,
        ),
    )
    hub = MarketDataHub()
    now = time.time()
    hub._running = True
    hub.last_kalshi_ts = now - 1.0
    hub.kalshi_contract = ContractInfo(
        ticker="KXBTC15M-OLD",
        strike_price=89900.0,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=now - 900.0,
        close_timestamp=now - 1.0,
        seconds_remaining=0.0,
        checkpoint_seconds_remaining=0.0,
        is_official_kalshi=True,
        yes_bid_dollars=0.42,
        yes_ask_dollars=0.47,
    )
    market = {
        "ticker": "KXBTC15M-NEW",
        "open_time": datetime.fromtimestamp(now - 30, timezone.utc).isoformat(),
        "close_time": datetime.fromtimestamp(now + 870, timezone.utc).isoformat(),
        "floor_strike": 90000,
    }

    class FakeResponse:
        status = 200
        async def json(self):
            hub._running = False
            return {"markets": [market]}
        async def __aenter__(self):
            return self
        async def __aexit__(self, *_args):
            return False

    class FakeRequest:
        async def __aenter__(self):
            return FakeResponse()
        async def __aexit__(self, *_args):
            return False

    class FakeSession:
        async def __aenter__(self):
            return self
        async def __aexit__(self, *_args):
            return False
        def get(self, *_args, **_kwargs):
            return FakeRequest()

    monkeypatch.setattr(feeds.aiohttp, "ClientSession", FakeSession)
    await hub._kalshi_market_loop()

    assert hub.kalshi_contract.ticker == "KXBTC15M-NEW"
    assert hub.last_kalshi_contract_ts >= now
    assert hub.last_kalshi_ts == 0.0
    assert hub.kalshi_contract.yes_bid_dollars is None
    assert hub.kalshi_contract.yes_ask_dollars is None
    statuses = {item.name: item for item in hub.get_feed_statuses()}
    assert statuses["Kalshi KXBTC15M"].diagnostics["quote_snapshot_fresh"] is False


@pytest.mark.asyncio
async def test_same_contract_quote_less_rest_refresh_preserves_quotes_without_refreshing_quote_clock(monkeypatch):
    from types import SimpleNamespace
    import app.feeds as feeds
    from app.models import ContractInfo

    monkeypatch.setattr(
        feeds, "settings",
        SimpleNamespace(
            kalshi_public_base_url="https://api.elections.kalshi.com/trade-api/v2",
            checkpoint_interval_sec=180,
            stale_feed_threshold_sec=5.0,
            kalshi_key_id=None,
            kalshi_private_key=None,
            kalshi_private_key_path=None,
        ),
    )
    hub = MarketDataHub()
    now = time.time()
    hub._running = True
    old_quote_ts = now - 30.0
    hub.last_kalshi_ts = old_quote_ts
    hub.kalshi_contract = ContractInfo(
        ticker="KXBTC15M-SAME",
        strike_price=90000.0,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=now - 60.0,
        close_timestamp=now + 840.0,
        seconds_remaining=840.0,
        checkpoint_seconds_remaining=120.0,
        is_official_kalshi=True,
        yes_bid_dollars=0.42,
        yes_ask_dollars=0.47,
    )
    market = {
        "ticker": "KXBTC15M-SAME",
        "open_time": datetime.fromtimestamp(now - 60, timezone.utc).isoformat(),
        "close_time": datetime.fromtimestamp(now + 840, timezone.utc).isoformat(),
        "floor_strike": 90000,
    }

    class FakeResponse:
        status = 200
        async def json(self):
            hub._running = False
            return {"markets": [market]}
        async def __aenter__(self):
            return self
        async def __aexit__(self, *_args):
            return False

    class FakeRequest:
        async def __aenter__(self):
            return FakeResponse()
        async def __aexit__(self, *_args):
            return False

    class FakeSession:
        async def __aenter__(self):
            return self
        async def __aexit__(self, *_args):
            return False
        def get(self, *_args, **_kwargs):
            return FakeRequest()

    monkeypatch.setattr(feeds.aiohttp, "ClientSession", FakeSession)
    await hub._kalshi_market_loop()

    assert hub.kalshi_contract.ticker == "KXBTC15M-SAME"
    assert hub.kalshi_contract.yes_bid_dollars == pytest.approx(0.42)
    assert hub.kalshi_contract.yes_ask_dollars == pytest.approx(0.47)
    assert hub.last_kalshi_ts == pytest.approx(old_quote_ts)

@pytest.mark.asyncio
async def test_kalshi_websocket_one_sided_event_updates_display_but_not_freshness(monkeypatch):
    from types import SimpleNamespace
    import app.feeds as feeds
    from app.models import ContractInfo

    monkeypatch.setattr(
        feeds, "settings",
        SimpleNamespace(
            kalshi_key_id="test-key",
            kalshi_private_key=None,
            kalshi_private_key_path=None,
            stale_feed_threshold_sec=5.0,
        ),
    )
    hub = MarketDataHub()
    now = time.time()
    hub._running = True
    old_quote_ts = now - 30.0
    hub.last_kalshi_ts = old_quote_ts
    hub.kalshi_contract = ContractInfo(
        ticker="KXBTC15M-PARTIAL-WS",
        strike_price=90000.0,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=now - 60.0,
        close_timestamp=now + 840.0,
        seconds_remaining=840.0,
        checkpoint_seconds_remaining=120.0,
        is_official_kalshi=True,
        yes_bid_dollars=0.42,
        yes_ask_dollars=0.47,
    )
    hub.sign_kalshi = lambda *_args: "test-signature"
    monkeypatch.setattr(hub, "_kalshi_ws_urls", lambda: ["wss://test.invalid/ws"])

    partial_event = {
        "type": "ticker",
        "msg": {
            "market_ticker": "KXBTC15M-PARTIAL-WS",
            "yes_bid_dollars": 0.45,
            "ts_ms": int(now * 1000),
        },
    }

    class FakeFrame:
        type = feeds.aiohttp.WSMsgType.TEXT
        def __init__(self, event):
            self.data = json.dumps(event)

    class FakeWebSocket:
        def __init__(self):
            self.frames = iter([
                FakeFrame({"type": "subscribed", "msg": {"channel": "ticker"}}),
                FakeFrame(partial_event),
                FakeFrame({"type": "unrelated"}),
            ])
        async def __aenter__(self):
            return self
        async def __aexit__(self, *_args):
            return False
        async def send_json(self, _value):
            return None
        async def receive(self, timeout=None):
            event_frame = next(self.frames)
            if json.loads(event_frame.data).get("type") == "unrelated":
                # The previous partial update has been processed by the loop.
                assert hub.last_kalshi_ts == pytest.approx(old_quote_ts)
                hub._running = False
            return event_frame

    class FakeSession:
        async def __aenter__(self):
            return self
        async def __aexit__(self, *_args):
            return False
        def ws_connect(self, *_args, **_kwargs):
            return FakeWebSocket()

    monkeypatch.setattr(feeds.aiohttp, "ClientSession", FakeSession)
    await hub._kalshi_ticker_websocket_loop()

    assert hub.kalshi_contract.yes_bid_dollars == pytest.approx(0.45)
    assert hub.kalshi_contract.yes_ask_dollars == pytest.approx(0.47)
    assert hub.last_kalshi_ts == pytest.approx(old_quote_ts)
    assert "no complete valid quote pair" in hub.kalshi_status_detail

