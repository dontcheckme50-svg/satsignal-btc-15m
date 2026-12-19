import asyncio
import json
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

import app.feeds as feeds_module
from app.feeds import MarketDataHub


@pytest.mark.parametrize(
    "message",
    [
        "Binance did not return the active subscription list",
        "Binance did not return a valid active subscription list",
    ],
)
def test_binance_subscription_list_silence_tries_alternate_endpoint(message):
    assert MarketDataHub._is_binance_silent_stream_error(RuntimeError(message))


def test_binance_endpoint_candidates_use_both_documented_ports():
    primary_443 = "wss://stream.binance.com:443/stream?streams=btcusdt@aggTrade/btcusdt@depth20@100ms"
    primary_9443 = "wss://stream.binance.com:9443/stream?streams=btcusdt@aggTrade/btcusdt@depth20@100ms"

    assert MarketDataHub._binance_ws_endpoint_candidates(primary_443) == [
        primary_443, primary_9443
    ]
    assert MarketDataHub._binance_ws_endpoint_candidates(primary_9443) == [
        primary_9443, primary_443
    ]
    assert MarketDataHub._binance_ws_endpoint_candidates("wss://custom.example/feed") == [
        "wss://custom.example/feed"
    ]


def test_binance_connection_uses_explicit_combined_stream_subscription():
    configured = (
        "wss://stream.binance.com:443/stream?"
        "streams=btcusdt@aggTrade/btcusdt@depth20@100ms"
    )
    assert MarketDataHub._binance_ws_connection_endpoint(configured) == (
        "wss://stream.binance.com:443/stream"
    )
    assert MarketDataHub._binance_subscription_request() == {
        "method": "SUBSCRIBE",
        "params": ["btcusdt@aggTrade", "btcusdt@depth20@100ms"],
        "id": 1,
    }


def test_binance_subscription_requires_successful_ack_for_both_streams():
    assert MarketDataHub._binance_subscription_acknowledged(
        {"result": None, "id": 1}
    )
    assert not MarketDataHub._binance_subscription_acknowledged(
        {"code": 2, "msg": "Invalid request", "id": 1}
    )
    assert not MarketDataHub._binance_subscription_acknowledged(
        {"result": None, "id": 2}
    )
    assert not MarketDataHub._binance_subscription_acknowledged(
        {"id": 1}
    )


def test_binance_list_subscriptions_requires_both_expected_streams():
    required = {"btcusdt@aggTrade", "btcusdt@depth20@100ms"}
    assert MarketDataHub._binance_listed_subscriptions(
        {"result": sorted(required), "id": 2}
    ) == required
    assert MarketDataHub._binance_listed_subscriptions(
        {"result": ["btcusdt@depth20@100ms"], "id": 2}
    ) == {"btcusdt@depth20@100ms"}
    assert MarketDataHub._binance_listed_subscriptions(
        {"result": ["btcusdt@depth20@100ms"], "id": 1}
    ) is None
    assert MarketDataHub._binance_listed_subscriptions(
        {"code": 2, "msg": "Invalid request", "id": 2}
    ) is None


@pytest.mark.asyncio
async def test_binance_socket_rejects_partial_active_subscription_list(monkeypatch):
    hub = MarketDataHub()
    hub._running = True
    frames = [
        {"result": None, "id": 1},
        {"result": ["btcusdt@depth20@100ms"], "id": 2},
    ]

    class FakeWebSocket:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def send(self, _value):
            return None

        async def recv(self):
            return json.dumps(frames.pop(0))

    monkeypatch.setattr(
        feeds_module, "settings",
        SimpleNamespace(
            binance_ws_url="wss://stream.binance.com:443/stream",
            stale_feed_threshold_sec=5.0,
        ),
    )
    monkeypatch.setattr(
        feeds_module.websockets, "connect",
        lambda *args, **kwargs: FakeWebSocket(),
    )

    with pytest.raises(RuntimeError, match="do not include both required streams"):
        await hub._run_binance_ws()

    diagnostics = hub._spot_diagnostics_snapshot()
    assert diagnostics["binance_listed_subscription_streams"] == [
        "btcusdt@depth20@100ms"
    ]
    assert hub.trade_stream_source == "NONE"


@pytest.mark.asyncio
async def test_binance_socket_subscribes_and_ingests_trade_and_depth(monkeypatch):
    hub = MarketDataHub()
    hub._running = True
    now = time.time()
    sent = []
    connected_urls = []
    frames = [
        {"result": None, "id": 1},
        {"result": ["btcusdt@aggTrade", "btcusdt@depth20@100ms"], "id": 2},
        {
            "stream": "btcusdt@aggTrade",
            "data": {
                "e": "aggTrade", "a": 101, "p": "60000.5", "q": "0.25",
                "T": int(now * 1000), "m": False,
            },
        },
        {
            "stream": "btcusdt@depth20@100ms",
            "data": {
                "lastUpdateId": 500,
                "bids": [["60000", "1.0"], ["59999", "2.0"]],
                "asks": [["60001", "1.5"], ["60002", "2.5"]],
            },
        },
    ]

    class FakeWebSocket:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def send(self, value):
            sent.append(json.loads(value))

        async def recv(self):
            message = frames.pop(0)
            if message.get("stream", "").endswith("depth20@100ms"):
                hub._running = False
            return json.dumps(message)

    def fake_connect(url, **_kwargs):
        connected_urls.append(url)
        return FakeWebSocket()

    monkeypatch.setattr(
        feeds_module, "settings",
        SimpleNamespace(
            binance_ws_url=(
                "wss://stream.binance.com:443/stream?"
                "streams=btcusdt@aggTrade/btcusdt@depth20@100ms"
            ),
            stale_feed_threshold_sec=5.0,
        ),
    )
    monkeypatch.setattr(feeds_module.websockets, "connect", fake_connect)

    await hub._run_binance_ws()

    state = hub.snapshot_market_state()
    diagnostics = hub._spot_diagnostics_snapshot()
    assert connected_urls == ["wss://stream.binance.com:443/stream"]
    assert sent == [
        MarketDataHub._binance_subscription_request(),
        {"method": "LIST_SUBSCRIPTIONS", "id": 2},
    ]
    assert len(state["trades"]) == 1
    assert state["live_price"] == pytest.approx(60000.5)
    assert state["last_book_source"] == "BINANCE_SPOT"
    assert len(state["bids"]) == 2
    assert len(state["asks"]) == 2
    assert diagnostics["binance_subscription_acknowledged"] is True
    assert diagnostics["binance_subscription_streams"] == [
        "btcusdt@aggTrade", "btcusdt@depth20@100ms"
    ]
    assert diagnostics["binance_listed_subscription_streams"] == [
        "btcusdt@aggTrade", "btcusdt@depth20@100ms"
    ]
    assert diagnostics["binance_agg_trade_frames_received"] == 1
    assert diagnostics["binance_depth_frames_received"] == 1
    assert diagnostics["binance_last_agg_trade_frame_received_ts"] is not None
    assert diagnostics["binance_last_agg_trade_frame_type"] == "aggTrade"
    assert diagnostics["binance_last_agg_trade_payload_keys"] == [
        "T", "a", "e", "m", "p", "q"
    ]
    assert diagnostics["binance_last_depth_frame_received_ts"] is not None
    assert diagnostics["binance_last_depth_frame_type"] is None
    assert diagnostics["binance_last_depth_payload_keys"] == [
        "asks", "bids", "lastUpdateId"
    ]


@pytest.mark.asyncio
async def test_binance_socket_preserves_market_frames_before_list_subscriptions_reply(monkeypatch):
    hub = MarketDataHub()
    hub._running = True
    now = time.time()
    frames = [
        {
            "stream": "btcusdt@depth20@100ms",
            "data": {
                "lastUpdateId": 500,
                "bids": [["60000", "1.0"]],
                "asks": [["60001", "1.5"]],
            },
        },
        {"result": None, "id": 1},
        {"result": ["btcusdt@aggTrade", "btcusdt@depth20@100ms"], "id": 2},
        {
            "stream": "btcusdt@aggTrade",
            "data": {
                "e": "aggTrade", "a": 101, "p": "60000.5", "q": "0.25",
                "T": int(now * 1000), "m": False,
            },
        },
    ]

    class FakeWebSocket:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def send(self, _value):
            return None

        async def recv(self):
            message = frames.pop(0)
            if message.get("stream") == "btcusdt@aggTrade":
                hub._running = False
            return json.dumps(message)

    monkeypatch.setattr(
        feeds_module, "settings",
        SimpleNamespace(
            binance_ws_url="wss://stream.binance.com:443/stream",
            stale_feed_threshold_sec=5.0,
        ),
    )
    monkeypatch.setattr(
        feeds_module.websockets, "connect",
        lambda *args, **kwargs: FakeWebSocket(),
    )

    await hub._run_binance_ws()

    state = hub.snapshot_market_state()
    diagnostics = hub._spot_diagnostics_snapshot()
    assert state["last_book_source"] == "BINANCE_SPOT"
    assert state["bids"] == [(60000.0, 1.0)]
    assert state["asks"] == [(60001.0, 1.5)]
    assert state["live_price"] == pytest.approx(60000.5)
    assert diagnostics["binance_depth_frames_received"] == 1
    assert diagnostics["binance_agg_trade_frames_received"] == 1
    assert diagnostics["binance_subscription_acknowledged"] is True


@pytest.mark.parametrize(
    "message",
    [
        "Binance WebSocket produced no frames before the feed-silence deadline",
        "Binance aggregate-trade stream is silent/stale (5.03s without a valid trade)",
        "Binance did not acknowledge the explicit aggTrade and depth subscriptions",
        "Binance rejected or failed to acknowledge required streams (response={'code': 2})",
    ],
)
def test_binance_trade_or_frame_silence_qualifies_for_alternate_endpoint(message):
    assert MarketDataHub._is_binance_silent_stream_error(RuntimeError(message))


def test_binance_unrelated_runtime_error_does_not_qualify_as_silence():
    assert not MarketDataHub._is_binance_silent_stream_error(
        RuntimeError("invalid Binance aggregate-trade payload")
    )


def test_coinbase_level2_snapshot_parser_keeps_real_book_depth():
    message = {
        "type": "snapshot",
        "product_id": "BTC-USD",
        "bids": [["60000", "1.2"], ["59999", "2.3"], ["59998", "3.4"]],
        "asks": [["60001", "1.1"], ["60002", "2.2"], ["60003", "3.3"]],
    }

    parsed = MarketDataHub._parse_coinbase_level2_snapshot(message)

    assert parsed is not None
    bids, asks = parsed
    assert len(bids) == 3
    assert len(asks) == 3
    assert max(bids) < min(asks)


def test_coinbase_level2_snapshot_rejects_crossed_or_empty_books():
    crossed = {
        "type": "snapshot",
        "product_id": "BTC-USD",
        "bids": [["60002", "1"]],
        "asks": [["60001", "1"]],
    }
    empty = {
        "type": "snapshot",
        "product_id": "BTC-USD",
        "bids": [],
        "asks": [["60001", "1"]],
    }

    assert MarketDataHub._parse_coinbase_level2_snapshot(crossed) is None
    assert MarketDataHub._parse_coinbase_level2_snapshot(empty) is None


def test_coinbase_level2_incremental_updates_are_validated_and_atomic():
    bids = {60000.0: 1.0, 59999.0: 2.0}
    asks = {60002.0: 1.5, 60003.0: 2.5}
    message = {
        "type": "l2update",
        "product_id": "BTC-USD",
        "changes": [
            ["buy", "60000", "3.0"],
            ["buy", "59999", "0"],
            ["sell", "60001", "1.0"],
        ],
    }

    updated = MarketDataHub._apply_coinbase_level2_changes(bids, asks, message)

    assert updated is not None
    next_bids, next_asks = updated
    assert next_bids == {60000.0: 3.0}
    assert next_asks == {60001.0: 1.0, 60002.0: 1.5, 60003.0: 2.5}
    # Input snapshots are not mutated in place.
    assert bids == {60000.0: 1.0, 59999.0: 2.0}
    assert asks == {60002.0: 1.5, 60003.0: 2.5}


def test_coinbase_fallback_requires_level2_matches_and_heartbeat_acknowledgement():
    confirmed = {
        "type": "subscriptions",
        "channels": [
            {"name": "level2_batch", "product_ids": ["BTC-USD"]},
            {"name": "matches", "product_ids": ["BTC-USD"]},
            {"name": "heartbeat", "product_ids": ["BTC-USD"]},
        ],
    }
    incomplete = {
        "type": "subscriptions",
        "channels": [
            {"name": "ticker", "product_ids": ["BTC-USD"]},
            {"name": "matches", "product_ids": ["BTC-USD"]},
        ],
    }

    assert MarketDataHub._coinbase_subscription_confirmed(confirmed)
    assert not MarketDataHub._coinbase_subscription_confirmed(incomplete)

    # Coinbase can answer a level2_batch request with its legacy level2_50
    # acknowledgement name. It must normalize to the same public channel.
    legacy_ack = {
        "type": "subscriptions",
        "channels": [
            {"name": "level2_50", "product_ids": ["BTC-USD"]},
            {"name": "matches", "product_ids": ["BTC-USD"]},
            {"name": "heartbeat", "product_ids": ["BTC-USD"]},
        ],
    }
    assert MarketDataHub._coinbase_subscription_confirmed(legacy_ack)
    assert MarketDataHub._coinbase_acknowledged_channels(legacy_ack) == {
        "level2_batch", "matches", "heartbeat"
    }

    # The Exchange API returns a subscriptions acknowledgement containing
    # the requested channels when sent in one documented subscribe message.
    assert MarketDataHub._coinbase_acknowledged_channels({
        "type": "subscriptions",
        "channels": [
            {"name": "level2_batch", "product_ids": ["BTC-USD"]},
            {"name": "matches", "product_ids": ["BTC-USD"]},
            {"name": "heartbeat", "product_ids": ["BTC-USD"]},
        ],
    }) == {"level2_batch", "matches", "heartbeat"}


@pytest.mark.asyncio
async def test_coinbase_fallback_uses_level2_snapshot_updates_and_match_flow(monkeypatch):
    hub = MarketDataHub()
    hub._running = True
    now = time.time()
    trade_time = datetime.fromtimestamp(now, timezone.utc).isoformat()
    sent = []
    frames = [
        {
            "type": "subscriptions",
            "channels": [
                {"name": "level2_50", "product_ids": ["BTC-USD"]},
                {"name": "matches", "product_ids": ["BTC-USD"]},
                {"name": "heartbeat", "product_ids": ["BTC-USD"]},
            ],
        },
        {
            "type": "snapshot",
            "product_id": "BTC-USD",
            "bids": [["60000", "1.2"], ["59999", "2.3"], ["59998", "3.4"]],
            "asks": [["60001", "1.1"], ["60002", "2.2"], ["60003", "3.3"]],
        },
        {
            "type": "l2update",
            "product_id": "BTC-USD",
            "time": trade_time,
            "changes": [["buy", "60000", "4.2"], ["sell", "60004", "5.1"]],
        },
        {
            "type": "match",
            "product_id": "BTC-USD",
            "time": trade_time,
            "price": "60000.5",
            "size": "0.25",
            "side": "sell",
            "trade_id": 101,
        },
        {
            "type": "heartbeat",
            "product_id": "BTC-USD",
            "sequence": 1,
            "last_trade_id": 101,
        },
    ]

    class FakeWebSocket:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def send(self, value):
            sent.append(json.loads(value))

        async def recv(self):
            message = frames.pop(0)
            if message.get("type") == "heartbeat":
                hub._running = False
            return json.dumps(message)

    monkeypatch.setattr(
        feeds_module,
        "settings",
        SimpleNamespace(coinbase_ws_url="wss://coinbase.test"),
    )
    monkeypatch.setattr(
        feeds_module.websockets,
        "connect",
        lambda *args, **kwargs: FakeWebSocket(),
    )

    await hub._run_coinbase_ws()

    state = hub.snapshot_market_state()
    diagnostics = hub._spot_diagnostics_snapshot()

    assert sent == [
        {
            "type": "subscribe",
            "product_ids": ["BTC-USD"],
            "channels": ["level2_batch", "matches", "heartbeat"],
        }
    ]
    assert state["active_spot_source"] == "COINBASE_FALLBACK"
    assert state["last_book_source"] == "COINBASE_FALLBACK"
    assert len(state["bids"]) == 3
    assert len(state["asks"]) == 4
    assert dict(state["bids"])[60000.0] == pytest.approx(4.2)
    assert dict(state["asks"])[60004.0] == pytest.approx(5.1)
    assert state["live_price"] == pytest.approx(60000.5)
    assert diagnostics["coinbase_level2_bid_levels"] == 3
    assert diagnostics["coinbase_level2_ask_levels"] == 4
    assert diagnostics["coinbase_level2_update_count"] == 1
    assert diagnostics["coinbase_subscription_ack_channels"] == ["heartbeat", "level2_batch", "matches"]
    assert diagnostics["coinbase_subscription_pending_channels"] == []
    assert diagnostics["last_valid_coinbase_trade_ts"] is not None
    # Coinbase fallback remains visible market data, but is not falsely marked
    # as Binance-sequence-verified full-contract CVD.
    assert state["trade_stream_integrity_ok"] is False


@pytest.mark.asyncio
async def test_spot_worker_preserves_binance_failure_reason_and_failover_count(monkeypatch):
    hub = MarketDataHub()
    hub._running = True
    sleeps = []

    async def fail_binance():
        raise RuntimeError("test: aggregate-trade stream is silent/stale")

    async def stop_coinbase():
        hub._running = False

    async def no_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(hub, "_run_binance_ws", fail_binance)
    monkeypatch.setattr(hub, "_run_coinbase_ws", stop_coinbase)
    monkeypatch.setattr(feeds_module.asyncio, "sleep", no_sleep)

    await hub._spot_stream_loop()

    diagnostics = hub._spot_diagnostics_snapshot()
    assert diagnostics["binance_attempts"] == 1
    assert diagnostics["binance_failures"] == 1
    assert diagnostics["last_binance_error"].endswith(
        "test: aggregate-trade stream is silent/stale"
    )
    assert diagnostics["source_switches"] == 1
    assert diagnostics["active_stream"] == "COINBASE_FALLBACK"
    assert sleeps == [1.5]
    assert diagnostics["binance_backoff_seconds"] >= 8.5
    assert diagnostics["spot_retry_in_seconds"] == 0.0


def test_spot_source_switch_clears_order_book_from_previous_source():
    hub = MarketDataHub()
    now = time.time()

    assert hub.ingest_trade(now - 1.0, 60000.0, 0.1, False, "BINANCE_SPOT")
    assert hub.ingest_book(
        now - 1.0,
        [(59999.0, 1.0), (59998.0, 2.0)],
        [(60001.0, 1.0), (60002.0, 2.0)],
        "BINANCE_SPOT",
    )
    before = hub.snapshot_market_state()
    assert before["last_book_source"] == "BINANCE_SPOT"
    assert before["bids"] and before["asks"]

    # A valid trade from the fallback changes the active spot source.
    assert hub.ingest_trade(now, 60000.5, 0.2, False, "COINBASE_FALLBACK")
    after = hub.snapshot_market_state()

    assert after["active_spot_source"] == "COINBASE_FALLBACK"
    assert after["bids"] == []
    assert after["asks"] == []
    assert after["last_book_ts"] == 0.0
    assert after["last_book_source"] is None

    # If Coinbase's valid snapshot arrives before its first trade, the first
    # Coinbase trade must preserve that new-source book.
    assert hub.ingest_book(
        now + 0.1,
        [(60000.0, 1.0), (59999.0, 2.0)],
        [(60002.0, 1.0), (60003.0, 2.0)],
        "COINBASE_FALLBACK",
    )
    assert hub.ingest_trade(now + 0.2, 60001.0, 0.1, False, "BINANCE_SPOT")
    assert hub.snapshot_market_state()["last_book_source"] is None
    assert hub.ingest_book(
        now + 0.3,
        [(60000.0, 1.0), (59999.0, 2.0)],
        [(60002.0, 1.0), (60003.0, 2.0)],
        "COINBASE_FALLBACK",
    )
    assert hub.ingest_trade(now + 0.4, 60001.0, 0.1, False, "COINBASE_FALLBACK")
    preserved = hub.snapshot_market_state()
    assert preserved["last_book_source"] == "COINBASE_FALLBACK"
    assert len(preserved["bids"]) == 2
    assert len(preserved["asks"]) == 2


def test_spot_and_depth_feed_statuses_expose_source_and_integrity_diagnostics():
    hub = MarketDataHub()
    now = time.time()
    hub.ingest_trade(now, 60000.0, 0.1, False, "COINBASE_FALLBACK")
    hub.ingest_book(
        now, [(59999.0, 1.0), (59998.0, 2.0), (59997.0, 3.0)],
        [(60001.0, 1.0), (60002.0, 2.0), (60003.0, 3.0)],
        "COINBASE_FALLBACK",
    )
    hub._spot_diagnostics.update({
        "active_stream": "COINBASE_FALLBACK",
        "binance_failures": 2,
        "last_binance_error": "RuntimeError: aggregate-trade timeout",
    })
    hub._feed_runtime["Spot Feed Worker"]["state"] = "RUNNING"

    statuses = {status.name: status for status in hub.get_feed_statuses()}

    assert statuses["Primary Spot Feed"].status == "FALLBACK"
    assert statuses["Primary Spot Feed"].diagnostics["trade_stream_integrity_ok"] is False
    assert statuses["Order Book Depth"].diagnostics["bid_levels"] == 3
    assert statuses["Order Book Depth"].diagnostics["ask_levels"] == 3
    assert statuses["Spot Feed Worker"].diagnostics["binance_failures"] == 2
    assert "aggregate-trade timeout" in statuses["Spot Feed Worker"].diagnostics["last_binance_error"]


@pytest.mark.asyncio
async def test_spot_stream_circuit_breaker_prevents_rapid_source_flapping(monkeypatch):
    hub = MarketDataHub()
    hub._running = True
    clock = 0.0
    attempts = []
    attempt_times = []

    async def fail_binance():
        attempts.append("binance")
        attempt_times.append(clock)
        raise RuntimeError("simulated silent Binance stream")

    async def fail_then_stop_coinbase():
        attempts.append("coinbase")
        attempt_times.append(clock)
        if attempts.count("coinbase") == 1:
            raise RuntimeError("simulated Coinbase subscription rejection")
        hub._running = False

    async def advance(seconds):
        nonlocal clock
        clock += seconds

    monkeypatch.setattr(feeds_module.time, "monotonic", lambda: clock)
    monkeypatch.setattr(feeds_module.asyncio, "sleep", advance)
    monkeypatch.setattr(hub, "_run_binance_ws", fail_binance)
    monkeypatch.setattr(hub, "_run_coinbase_ws", fail_then_stop_coinbase)

    await hub._spot_stream_loop()

    assert attempts == ["binance", "coinbase", "binance", "coinbase"]
    # Both failed sources receive a 10-second first cooldown. The loop waits
    # for that cooldown instead of retrying either source every 1.5 seconds.
    assert attempt_times[2] - attempt_times[0] >= 10.0
    diagnostics = hub._spot_diagnostics_snapshot()
    assert diagnostics["binance_failures"] == 2
    assert diagnostics["coinbase_failures"] == 1
    assert diagnostics["binance_backoff_seconds"] >= 0.0
    assert diagnostics["coinbase_backoff_seconds"] >= 0.0


@pytest.mark.parametrize(
    ("snapshot", "expected_reason"),
    [
        ({"type": "snapshot", "product_id": "BTC-USD", "bids": [], "asks": [["60001", "1"]]},
         "no_valid_bid_levels"),
        ({"type": "snapshot", "product_id": "BTC-USD", "bids": [["60000", "1"]], "asks": []},
         "no_valid_ask_levels"),
        ({"type": "snapshot", "product_id": "BTC-USD", "bids": [["60002", "1"]], "asks": [["60001", "1"]]},
         "crossed_book"),
        ({"type": "snapshot", "product_id": "BTC-USD", "bids": "invalid", "asks": []},
         "bids_not_list"),
        ({"type": "snapshot", "product_id": "ETH-USD", "bids": [], "asks": []},
         "unexpected_product"),
    ],
)
def test_coinbase_snapshot_rejection_diagnostics_identify_exact_failure(snapshot, expected_reason):
    reason = MarketDataHub._coinbase_level2_snapshot_rejection_reason(snapshot)

    assert reason["reason"] == expected_reason
    assert MarketDataHub._parse_coinbase_level2_snapshot(snapshot) is None


def test_coinbase_snapshot_rejection_diagnostics_clear_for_valid_book():
    snapshot = {
        "type": "snapshot",
        "product_id": "BTC-USD",
        "bids": [["60000", "1.2"], ["59999", "2.3"]],
        "asks": [["60001", "1.1"], ["60002", "2.2"]],
    }

    assert MarketDataHub._coinbase_level2_snapshot_rejection_reason(snapshot) is None
    assert MarketDataHub._parse_coinbase_level2_snapshot(snapshot) is not None

@pytest.mark.asyncio
async def test_coinbase_websocket_records_snapshot_rejection_details(monkeypatch):
    hub = MarketDataHub()
    hub._running = True
    frames = [
        {
            "type": "subscriptions",
            "channels": [
                {"name": "level2_batch", "product_ids": ["BTC-USD"]},
                {"name": "matches", "product_ids": ["BTC-USD"]},
                {"name": "heartbeat", "product_ids": ["BTC-USD"]},
            ],
        },
        {
            "type": "snapshot",
            "product_id": "BTC-USD",
            "bids": [["60002", "1"]],
            "asks": [["60001", "1"]],
        },
    ]

    class FakeWebSocket:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def send(self, _value):
            return None

        async def recv(self):
            return json.dumps(frames.pop(0))

    monkeypatch.setattr(
        feeds_module,
        "settings",
        SimpleNamespace(coinbase_ws_url="wss://coinbase.test"),
    )
    monkeypatch.setattr(
        feeds_module.websockets,
        "connect",
        lambda *args, **kwargs: FakeWebSocket(),
    )

    with pytest.raises(RuntimeError, match="reason=crossed_book"):
        await hub._run_coinbase_ws()

    diagnostics = hub._spot_diagnostics_snapshot()
    rejection = diagnostics["coinbase_last_snapshot_rejection"]
    assert rejection["reason"] == "crossed_book"
    assert rejection["best_bid"] == pytest.approx(60002.0)
    assert rejection["best_ask"] == pytest.approx(60001.0)
    assert rejection["valid_bid_levels"] == 1
    assert rejection["valid_ask_levels"] == 1
