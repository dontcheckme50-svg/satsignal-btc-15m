import json
import time
from datetime import datetime, timezone
from decimal import Decimal
import pytest

import app.multi_exchange as multi_exchange_module
from app.multi_exchange import MultiExchangeReference, VenueBook


def _book(venue, bid, ask, qty=2.0):
    venue.bids = {float(bid): qty, float(bid) - 1: qty}
    venue.asks = {float(ask): qty, float(ask) + 1: qty}
    venue.last_book_ts = time.time()
    venue.connected = True


def test_venue_snapshot_calculates_mid_spread_and_imbalance():
    venue = VenueBook("TEST", "USD")
    now = time.time()
    _book(venue, 100.0, 102.0, 3.0)
    snapshot = venue.snapshot(now)

    assert snapshot["status"] == "LIVE"
    assert snapshot["mid"] == 101.0
    assert snapshot["spread"] == 2.0
    assert snapshot["spread_bps"] > 0
    assert snapshot["imbalance"] == 0.0


def test_venue_heartbeat_confirms_quiet_book_without_faking_book_update_time():
    venue = VenueBook("COINBASE", "USD")
    now = time.time()
    _book(venue, 90000.0, 90010.0, 3.0)
    venue.book_snapshot_ready = True
    venue.last_book_ts = now - 12.0
    venue.last_book_health_ts = now
    venue.last_message_ts = now
    snapshot = venue.snapshot(now)

    assert snapshot["status"] == "LIVE"
    assert snapshot["freshness_source"] == "HEARTBEAT"
    assert snapshot["age_seconds"] == 0.0
    assert snapshot["book_update_age_seconds"] == 12.0


def test_disconnected_quiet_book_does_not_use_old_heartbeat_as_freshness():
    venue = VenueBook("COINBASE", "USD")
    now = time.time()
    _book(venue, 90000.0, 90010.0, 3.0)
    venue.book_snapshot_ready = True
    venue.last_book_ts = now - 12.0
    venue.last_book_health_ts = now
    venue.connected = False

    snapshot = venue.snapshot(now)

    assert snapshot["status"] == "STALE"
    assert snapshot["freshness_source"] == "BOOK_UPDATE"
    assert snapshot["book_update_age_seconds"] == 12.0


def test_coinbase_subscription_requires_public_level2_batch_matches_and_heartbeat():
    reference = MultiExchangeReference()
    complete = {
        "type": "subscriptions",
        "channels": [
            {"name": "level2_batch", "product_ids": ["BTC-USD"]},
            {"name": "matches", "product_ids": ["BTC-USD"]},
            {"name": "heartbeat", "product_ids": ["BTC-USD"]},
        ],
    }
    without_heartbeat = {
        "type": "subscriptions",
        "channels": [
            {"name": "level2_batch", "product_ids": ["BTC-USD"]},
            {"name": "matches", "product_ids": ["BTC-USD"]},
        ],
    }

    assert reference._coinbase_subscription_confirmed(complete) is True
    assert reference._coinbase_subscription_confirmed(without_heartbeat) is False
    assert reference._coinbase_subscription_channels(without_heartbeat) == {"level2_batch", "matches"}

    legacy_level2_ack = {
        "type": "subscriptions",
        "channels": [
            {"name": "level2_50", "product_ids": ["BTC-USD"]},
            {"name": "matches", "product_ids": ["BTC-USD"]},
            {"name": "heartbeat", "product_ids": ["BTC-USD"]},
        ],
    }
    assert reference._coinbase_subscription_confirmed(legacy_level2_ack) is True
    assert reference._coinbase_subscription_channels(legacy_level2_ack) == {
        "level2_batch", "matches", "heartbeat"
    }

    later_heartbeat_ack = {
        "type": "subscriptions",
        "channels": [{"name": "heartbeat", "product_ids": ["BTC-USD"]}],
    }
    accumulated = reference._coinbase_subscription_channels(without_heartbeat)
    accumulated.update(reference._coinbase_subscription_channels(later_heartbeat_ack))
    assert {"level2_batch", "matches", "heartbeat"}.issubset(accumulated)


def test_fresh_coinbase_book_without_full_subscription_is_not_reference_eligible():
    reference = MultiExchangeReference()
    now = time.time()
    _book(reference.coinbase, 90000.0, 90010.0, 5.0)
    reference.coinbase.update_state(
        connected=False,
        last_error="Awaiting Coinbase BTC-USD subscription confirmations: level2_batch",
    )
    _book(reference.kraken, 90002.0, 90012.0, 3.0)

    snapshot = reference.get_snapshot(now)
    coinbase = next(v for v in snapshot["venues"] if v["venue"] == "COINBASE")

    assert coinbase["status"] == "UNAVAILABLE"
    assert "COINBASE" not in snapshot["included_venues"]
    assert snapshot["status"] == "PARTIAL"
    assert snapshot["quality"]["eligible"] is False


def test_multi_exchange_reference_requires_two_live_venues():
    reference = MultiExchangeReference()
    _book(reference.coinbase, 90000, 90010, 5.0)
    _book(reference.binance, 92000, 92010, 8.0)
    snapshot = reference.get_snapshot()

    assert snapshot["status"] == "PARTIAL"
    assert snapshot["venue_count_live"] == 2
    assert snapshot["usd_venue_count_live"] == 1
    assert snapshot["reference_price"] is None


def test_multi_exchange_reference_aggregates_and_filters_outlier():
    reference = MultiExchangeReference()
    _book(reference.coinbase, 90000, 90010, 4.0)
    _book(reference.kraken, 90002, 90012, 3.0)
    _book(reference.bitstamp, 92000, 92010, 8.0)
    _book(reference.binance, 92000, 92010, 8.0)

    snapshot = reference.get_snapshot()

    assert snapshot["status"] == "LIVE"
    assert snapshot["venue_count_live"] == 4
    assert snapshot["reference_price"] is not None
    assert set(snapshot["included_venues"]) == {"COINBASE", "KRAKEN"}
    assert "BITSTAMP" in snapshot["outlier_venues"]
    assert "BINANCE" not in snapshot["included_venues" ]
    assert snapshot["consolidated_imbalance"] is not None
    assert "not CF Benchmarks BRTI" in snapshot["method"]


def test_stale_book_is_not_counted_as_live():
    venue = VenueBook("TEST", "USD")
    venue.bids = {100.0: 1.0}
    venue.asks = {101.0: 1.0}
    venue.last_book_ts = time.time() - 8.0

    snapshot = venue.snapshot()

    assert snapshot["status"] == "STALE"
    assert snapshot["mid"] is None


def test_reference_uses_only_usd_venues_for_composite():
    reference = MultiExchangeReference()
    _book(reference.coinbase, 90000, 90010, 5.0)
    _book(reference.kraken, 90002, 90012, 3.0)
    _book(reference.bitstamp, 90003, 90013, 2.0)
    _book(reference.binance, 92000, 92010, 10.0)

    snapshot = reference.get_snapshot()

    assert snapshot["status"] == "LIVE"
    assert snapshot["usd_venue_count_live"] == 3
    assert snapshot["venue_count_live"] == 4
    assert set(snapshot["included_venues"]) == {"COINBASE", "KRAKEN", "BITSTAMP"}
    assert snapshot["reference_age_seconds"] is not None
    assert snapshot["reference_timestamp"] is not None

def test_near_market_depth_imbalance_uses_25bps_window():
    venue = VenueBook("TEST", "USD")
    venue.bids = {100.0: 2.0, 99.0: 10.0}
    venue.asks = {100.2: 1.0, 101.2: 10.0}
    venue.last_book_ts = time.time()

    snapshot = venue.snapshot()

    assert snapshot["bid_depth_25bps"] == 200.0
    assert snapshot["ask_depth_25bps"] == 100.2
    assert snapshot["imbalance"] > 0.0


def test_bitstamp_polling_dependency_is_imported():
    # Catch startup-time NameErrors before the Bitstamp background task is launched.
    assert multi_exchange_module.aiohttp.ClientSession is not None





def test_trade_flow_snapshot_handles_large_history_without_changing_window_results():
    venue = VenueBook("TEST", "USD")
    now = 10_000.0
    # Most retained records are outside the 180-second calculation horizon.
    venue.trades.extend(
        (now - 500.0 - index, 100.0, 0.01, "buy")
        for index in range(49_990)
    )
    venue.trades.extend([
        (now - 10.0, 100.0, 0.4, "buy"),
        (now - 20.0, 100.0, 0.2, "sell"),
        (now - 40.0, 100.0, 0.1, "unknown"),
    ])
    venue.last_trade_ts = now - 40.0

    flow = venue.trade_flow_snapshot(now)

    assert flow["windows"]["15"]["trade_count"] == 1
    assert flow["windows"]["15"]["buy_volume_btc"] == 0.4
    assert flow["windows"]["15"]["sell_volume_btc"] == 0.0
    assert flow["windows"]["60"]["trade_count"] == 3
    assert flow["windows"]["60"]["buy_volume_btc"] == 0.4
    assert flow["windows"]["60"]["sell_volume_btc"] == 0.2
    assert flow["windows"]["60"]["unknown_volume_btc"] == 0.1
    assert flow["windows"]["180"]["trade_count"] == 3

def test_venue_trade_history_discards_records_outside_flow_horizon():
    venue = VenueBook("TEST", "USD")
    now = time.time()
    venue.trades.extend([
        (now - 300.0, 100.0, 0.5, "buy"),
        (now - 184.0, 100.0, 0.2, "sell"),
    ])

    assert venue.ingest_trade(now, 100.0, 0.1, "buy") is True

    retained = list(venue.trades)
    assert len(retained) == 2
    assert retained[0][0] == now - 184.0
    assert retained[-1][0] == now


def test_trade_flow_uses_rolling_windows_and_aggressor_delta():
    venue = VenueBook("TEST", "USD")
    now = 1000.0
    venue.trades.extend([
        (now - 5, 100.0, 0.8, "buy"),
        (now - 3, 100.0, 0.3, "sell"),
        (now - 20, 100.0, 0.5, "sell"),
        (now - 70, 100.0, 0.1, "buy"),
        (now - 200, 100.0, 1.0, "buy"),
    ])
    venue.last_trade_ts = now - 3

    flow = venue.trade_flow_snapshot(now)

    assert flow["windows"]["15"]["buy_volume_btc"] == 0.8
    assert flow["windows"]["15"]["sell_volume_btc"] == 0.3
    assert flow["windows"]["15"]["buy_trade_count"] == 1
    assert flow["windows"]["15"]["sell_trade_count"] == 1
    assert flow["windows"]["15"]["classified_trade_count"] == 2
    assert flow["windows"]["15"]["delta_btc"] == 0.5
    assert flow["windows"]["60"]["delta_btc"] == 0.0
    assert flow["windows"]["180"]["buy_volume_btc"] == 0.9
    assert flow["windows"]["15"]["status"] == "ACTIVE"


def test_unknown_trade_side_is_not_misclassified_as_buy_or_sell():
    venue = VenueBook("TEST", "USD")
    venue.trades.append((100.0, 100.0, 0.25, "unknown"))

    flow = venue.trade_flow_snapshot(100.0)

    assert flow["windows"]["15"]["unknown_volume_btc"] == 0.25
    assert flow["windows"]["15"]["classified_trade_count"] == 0
    assert flow["windows"]["15"]["buy_volume_btc"] == 0.0
    assert flow["windows"]["15"]["sell_volume_btc"] == 0.0
    assert flow["windows"]["15"]["delta_ratio"] is None
    assert flow["windows"]["15"]["status"] == "UNCLASSIFIED"


def test_aggregate_cross_venue_flow_sums_btc_delta():
    reference = MultiExchangeReference()
    reference.coinbase.trades.append((100.0, 100.0, 0.4, "buy"))
    reference.kraken.trades.append((100.0, 100.0, 0.2, "sell"))

    snapshot = reference.get_snapshot(now=100.0)

    assert snapshot["trade_flow"]["windows"]["15"]["buy_volume_btc"] == 0.4
    assert snapshot["trade_flow"]["windows"]["15"]["sell_volume_btc"] == 0.2
    assert snapshot["trade_flow"]["windows"]["15"]["delta_btc"] == 0.2
    assert snapshot["trade_flow"]["windows"]["15"]["delta_ratio"] == 0.333333
    assert snapshot["trade_flow"]["windows"]["15"]["source_venues"] == ["COINBASE", "KRAKEN"]



def test_coinbase_maker_side_is_inverted_to_aggressor_side():
    reference = MultiExchangeReference()

    assert reference._coinbase_aggressor_side("buy") == "sell"
    assert reference._coinbase_aggressor_side("sell") == "buy"
    assert reference._coinbase_aggressor_side(None) == "unknown"



def test_binance_aggressor_side_from_aggtrade_maker_flag():
    reference = MultiExchangeReference()

    assert reference._binance_aggressor_side(True) == "sell"
    assert reference._binance_aggressor_side(False) == "buy"
    assert reference._binance_aggressor_side(None) == "unknown"


@pytest.mark.asyncio
async def test_binance_is_started_as_independent_shadow_worker(monkeypatch):
    reference = MultiExchangeReference()
    created = []

    async def fake_worker():
        return None

    monkeypatch.setattr(reference, "_binance_loop", fake_worker)
    monkeypatch.setattr(reference, "_coinbase_loop", fake_worker)
    monkeypatch.setattr(reference, "_kraken_loop", fake_worker)
    monkeypatch.setattr(reference, "_bitstamp_poll_loop", fake_worker)

    await reference.start()
    names = {task.get_name() for task in reference._tasks}
    assert "multi-binance" in names
    assert len(reference._tasks) == 4
    await reference.stop()


def test_crossed_book_is_not_reported_live():
    venue = VenueBook("TEST", "USD")
    venue.bids = {102.0: 1.0}
    venue.asks = {101.0: 1.0}
    venue.last_book_ts = time.time()

    snapshot = venue.snapshot()

    assert snapshot["status"] == "INVALID"
    assert snapshot["mid"] is None


def test_two_venues_with_excessive_pairwise_disagreement_do_not_form_live_composite():
    reference = MultiExchangeReference()
    _book(reference.coinbase, 90000, 90010, 3.0)
    _book(reference.kraken, 90600, 90610, 3.0)

    snapshot = reference.get_snapshot()

    assert snapshot["status"] == "PARTIAL"
    assert snapshot["reference_price"] is None
    assert snapshot["included_venues"] == []
    assert set(snapshot["outlier_venues"]) == {"COINBASE", "KRAKEN"}


def test_non_finite_order_book_levels_are_ignored():
    venue = VenueBook("TEST", "USD")
    venue.update_level("bid", float("nan"), 1.0)
    venue.update_level("bid", 100.0, float("inf"))
    venue.update_level("bid", 100.0, 2.0)
    venue.update_level("ask", 101.0, 2.0)
    venue.last_book_ts = time.time()

    snapshot = venue.snapshot()

    assert snapshot["status"] == "LIVE"
    assert snapshot["bid"] == 100.0
    assert snapshot["bid_depth"] == 200.0



def test_future_book_timestamp_is_not_treated_as_fresh():
    venue = VenueBook("TEST", "USD")
    venue.bids = {100.0: 1.0}
    venue.asks = {101.0: 1.0}
    venue.last_book_ts = 1005.0

    snapshot = venue.snapshot(now=1000.0)

    assert snapshot["status"] == "FUTURE_TIMESTAMP"
    assert snapshot["mid"] is None
    assert snapshot["age_seconds"] is None


def test_future_trades_are_excluded_from_rolling_flow():
    venue = VenueBook("TEST", "USD")
    venue.trades.extend([
        (995.0, 100.0, 0.5, "buy"),
        (1001.0, 100.0, 10.0, "sell"),
    ])

    flow = venue.trade_flow_snapshot(now=1000.0)

    assert flow["windows"]["15"]["buy_volume_btc"] == 0.5
    assert flow["windows"]["15"]["sell_volume_btc"] == 0.0
    assert flow["windows"]["15"]["trade_count"] == 1


def test_bitstamp_ticker_poll_does_not_claim_trade_freshness():
    venue = VenueBook("BITSTAMP", "USD")
    venue.last_trade_price = 100.0
    venue.last_ticker_ts = 995.0

    snapshot = venue.snapshot(now=1000.0)

    assert snapshot["last_trade_age_seconds"] is None
    assert snapshot["last_ticker_age_seconds"] == 5.0



def test_invalid_order_book_side_is_ignored():
    venue = VenueBook("TEST", "USD")
    venue.update_level("mystery", 100.0, 1.0)

    assert venue.bids == {}
    assert venue.asks == {}


def test_future_trade_timestamp_is_not_reported_as_zero_age():
    venue = VenueBook("TEST", "USD")
    venue.last_trade_ts = 1005.0

    flow = venue.trade_flow_snapshot(now=1000.0)

    assert flow["latest_trade_age_seconds"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_name,venue_name", [
    ("_binance_loop", "binance"),
    ("_coinbase_loop", "coinbase"),
    ("_kraken_loop", "kraken"),
])
async def test_clean_websocket_close_marks_venue_disconnected_and_backoffs(monkeypatch, worker_name, venue_name):
    reference = MultiExchangeReference()
    reference._running = True

    class FakeWebSocket:
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            return None
        async def send(self, _message):
            return None
        async def recv(self):
            return None
        def __aiter__(self):
            async def empty():
                if False:
                    yield None
            return empty()

    monkeypatch.setattr(multi_exchange_module.websockets, "connect", lambda *args, **kwargs: FakeWebSocket())

    async def stop_on_backoff(_seconds):
        reference._running = False

    monkeypatch.setattr(multi_exchange_module.asyncio, "sleep", stop_on_backoff)
    await getattr(reference, worker_name)()

    venue = getattr(reference, venue_name)
    assert venue.connected is False
    assert venue.reconnects == 1
    assert "closed cleanly" in venue.last_error



@pytest.mark.asyncio
async def test_coinbase_level2_snapshot_and_heartbeat_keep_quiet_usd_book_live(monkeypatch):
    reference = MultiExchangeReference()
    reference._running = True
    messages = [
        {
            "type": "subscriptions",
            "channels": [
                {"name": "level2_50", "product_ids": ["BTC-USD"]},
                {"name": "matches", "product_ids": ["BTC-USD"]},
            ],
        },
        {
            "type": "snapshot",
            "product_id": "BTC-USD",
            "bids": [["90000", "1.2"], ["89999", "2.0"]],
            "asks": [["90010", "1.4"], ["90011", "2.0"]],
        },
        {
            "type": "subscriptions",
            "channels": [{"name": "heartbeat", "product_ids": ["BTC-USD"]}],
        },
        {
            "type": "l2update", "product_id": "BTC-USD",
            "time": datetime.fromtimestamp(time.time() - 0.20, tz=timezone.utc).isoformat(),
            "changes": [["buy", "90000", "1.3"]],
        },
        {
            "type": "match", "product_id": "BTC-USD", "price": "90005",
            "size": "0.1", "side": "sell",
            "time": datetime.fromtimestamp(time.time() - 0.15, tz=timezone.utc).isoformat(),
        },
        {"type": "heartbeat", "product_id": "BTC-USD", "sequence": 10, "last_trade_id": 100},
    ]

    class FakeWebSocket:
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            return None
        async def send(self, _message):
            return None
        async def recv(self):
            message = messages.pop(0)
            if not messages:
                reference._running = False
            return json.dumps(message)

    monkeypatch.setattr(
        multi_exchange_module.websockets,
        "connect",
        lambda *args, **kwargs: FakeWebSocket(),
    )

    await reference._coinbase_loop()

    snapshot = reference.coinbase.snapshot(time.time())
    assert reference.coinbase.connected is True
    assert reference.coinbase.book_snapshot_ready is True
    assert snapshot["status"] == "LIVE"
    assert snapshot["freshness_source"] == "HEARTBEAT"
    assert snapshot["mid"] == 90005.0
    assert snapshot["last_book_event_source"] == "COINBASE_LEVEL2_BATCH_TIME"
    assert 0 <= snapshot["last_book_event_age_seconds"] < 2
    assert snapshot["last_exchange_event_source"] == "COINBASE_MATCH_TIME"
    assert 0 <= snapshot["last_exchange_event_age_seconds"] < 2


@pytest.mark.asyncio
async def test_kraken_book_subscription_ack_snapshot_and_heartbeat_keep_usd_venue_live(monkeypatch):
    reference = MultiExchangeReference()
    reference._running = True
    now = time.time()
    snapshot_bids = {Decimal("90000.0"): Decimal("2.0")}
    snapshot_asks = {Decimal("90010.0"): Decimal("3.0")}
    snapshot_checksum = MultiExchangeReference._kraken_book_checksum(snapshot_bids, snapshot_asks)
    updated_bids = {Decimal("90000.0"): Decimal("4.0")}
    update_checksum = MultiExchangeReference._kraken_book_checksum(updated_bids, snapshot_asks)
    messages = [
        {
            "method": "subscribe",
            "result": {"channel": "book", "symbol": "BTC/USD", "depth": 10},
            "success": True,
            "req_id": 1001,
        },
        {
            "method": "subscribe",
            "result": {"channel": "trade", "symbol": "BTC/USD"},
            "success": True,
            "req_id": 1002,
        },
        {
            "channel": "book",
            "type": "snapshot",
            "data": [{
                "symbol": "BTC/USD",
                "timestamp": datetime.fromtimestamp(time.time() - 0.20, tz=timezone.utc).isoformat(),
                "bids": [{"price": 90000.0, "qty": 2.0}],
                "asks": [{"price": 90010.0, "qty": 3.0}],
                "checksum": snapshot_checksum,
            }],
        },
        {
            "channel": "book",
            "type": "update",
            "data": [{
                "symbol": "BTC/USD",
                "timestamp": datetime.fromtimestamp(time.time() - 0.18, tz=timezone.utc).isoformat(),
                "bids": [{"price": 90000.0, "qty": 4.0}],
                "asks": [],
                "checksum": update_checksum,
            }],
        },
        {
            "channel": "trade",
            "data": [{
                "symbol": "BTC/USD", "price": 90005.0, "qty": 0.1, "side": "buy",
                "timestamp": datetime.fromtimestamp(time.time() - 0.15, tz=timezone.utc).isoformat(),
            }],
        },
        {"channel": "heartbeat"},
    ]

    class FakeWebSocket:
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            return None
        async def send(self, _message):
            return None
        async def recv(self):
            message = messages.pop(0)
            if not messages:
                reference._running = False
            return json.dumps(message)

    monkeypatch.setattr(
        multi_exchange_module.websockets,
        "connect",
        lambda *args, **kwargs: FakeWebSocket(),
    )

    await reference._kraken_loop()

    snap = reference.kraken.snapshot(time.time())
    assert reference.kraken.connected is True
    assert reference.kraken.book_snapshot_ready is True
    assert snap["status"] == "LIVE"
    assert snap["freshness_source"] == "HEARTBEAT"
    assert snap["mid"] == 90005.0
    assert snap["bid_depth"] == 360000.0
    assert snap["last_book_event_source"] == "KRAKEN_BOOK_TIMESTAMP"
    assert 0 <= snap["last_book_event_age_seconds"] < 2
    assert snap["last_exchange_event_source"] == "KRAKEN_TRADE_TIMESTAMP"
    assert 0 <= snap["last_exchange_event_age_seconds"] < 2
    assert snap["trade_subscription_required"] is True
    assert snap["trade_subscription_confirmed"] is True
    assert snap["trade_subscription_error"] is None
    assert snap["trade_messages_received"] == 1
    assert snap["trade_status"] == "LIVE"


def test_bitstamp_book_timestamp_prefers_microseconds_and_rejects_stale_missing_or_future():
    now = time.time()
    parsed = MultiExchangeReference._bitstamp_book_event_timestamp(
        {"timestamp": str(int(now - 4)), "microtimestamp": str(int((now - 0.25) * 1_000_000))},
        now=now,
    )
    assert abs(parsed - (now - 0.25)) < 0.01

    with pytest.raises(ValueError, match="stale"):
        MultiExchangeReference._bitstamp_book_event_timestamp(
            {"timestamp": str(int(now - 6))}, now=now,
        )
    with pytest.raises(ValueError, match="missing a valid exchange timestamp"):
        MultiExchangeReference._bitstamp_book_event_timestamp(
            {"bids": [], "asks": []}, now=now,
        )
    with pytest.raises(ValueError, match="in the future"):
        MultiExchangeReference._bitstamp_book_event_timestamp(
            {"microtimestamp": str(int((now + 2) * 1_000_000))}, now=now,
        )


@pytest.mark.asyncio
async def test_bitstamp_order_book_survives_independent_ticker_endpoint_failure(monkeypatch):
    reference = MultiExchangeReference()
    reference._running = True
    requests = []

    class FakeResponse:
        def __init__(self, payload=None, error=None):
            self.payload = payload
            self.error = error
        async def __aenter__(self):
            if self.error:
                raise self.error
            return self
        async def __aexit__(self, *args):
            return None
        def raise_for_status(self):
            return None
        async def json(self):
            return self.payload

    class FakeSession:
        def __init__(self, timeout=None):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            return None
        def get(self, url):
            requests.append(url)
            if "order_book" in url:
                return FakeResponse({
                    "timestamp": str(int(time.time())),
                    "bids": [["90000", "1.2"], ["89999", "2.0"]],
                    "asks": [["90010", "1.4"], ["90011", "2.0"]],
                })
            return FakeResponse(error=RuntimeError("ticker endpoint temporarily unavailable"))

    monkeypatch.setattr(multi_exchange_module.aiohttp, "ClientSession", FakeSession)

    async def stop_after_first_poll(_seconds):
        reference._running = False

    monkeypatch.setattr(multi_exchange_module.asyncio, "sleep", stop_after_first_poll)
    await reference._bitstamp_poll_loop()

    snapshot = reference.bitstamp.snapshot()
    assert any("order_book" in url for url in requests)
    assert any("ticker" in url for url in requests)
    assert reference.bitstamp.connected is True
    assert snapshot["status"] == "LIVE"
    assert snapshot["mid"] == 90005.0
    assert "ticker endpoint temporarily unavailable" in reference.bitstamp.last_error


def test_usd_composite_remains_live_on_heartbeat_confirmed_unchanged_coinbase_and_kraken_books():
    reference = MultiExchangeReference()
    now = time.time()
    _book(reference.coinbase, 90000.0, 90010.0, 4.0)
    _book(reference.kraken, 90002.0, 90012.0, 3.0)

    for venue in (reference.coinbase, reference.kraken):
        venue.book_snapshot_ready = True
        venue.last_book_ts = now - 9.0
        venue.last_book_health_ts = now
        venue.last_message_ts = now
        venue.connected = True

    snapshot = reference.get_snapshot(now)

    assert snapshot["status"] == "LIVE"
    assert snapshot["usd_venue_count_live"] == 2
    assert set(snapshot["included_venues"]) == {"COINBASE", "KRAKEN"}
    assert snapshot["reference_price"] is not None


def test_shadow_trade_ingestion_rejects_nonfinite_and_invalid_values():
    venue = VenueBook("TEST", "USD")
    now = time.time()

    assert venue.ingest_trade(now, 100.0, 0.5, "buy") is True
    baseline = (len(venue.trades), venue.last_trade_price, venue.last_trade_ts)
    assert venue.ingest_trade(now, float("inf"), 0.5, "buy") is False
    assert venue.ingest_trade(now, 100.0, float("nan"), "sell") is False
    assert venue.ingest_trade(now + 5.0, 100.0, 1.0, "buy") is False
    assert venue.ingest_trade(now, 0.0, 1.0, "buy") is False

    assert (len(venue.trades), venue.last_trade_price, venue.last_trade_ts) == baseline


def test_trade_flow_snapshot_ignores_malformed_records():
    venue = VenueBook("TEST", "USD")
    now = 1000.0
    venue.trades.extend([
        (995.0, 100.0, 0.5, "buy"),
        (996.0, 100.0, float("inf"), "sell"),
        ("bad", 100.0, 1.0, "buy"),
        (1001.0, 100.0, 10.0, "sell"),
    ])

    flow = venue.trade_flow_snapshot(now)

    assert flow["windows"]["15"]["buy_volume_btc"] == 0.5
    assert flow["windows"]["15"]["sell_volume_btc"] == 0.0
    assert flow["windows"]["15"]["trade_count"] == 1



@pytest.mark.parametrize(
    "venue_name,worker_name",
    [("coinbase", "_coinbase_loop"), ("kraken", "_kraken_loop")],
)
def test_websocket_heartbeat_expiry_makes_quiet_book_stale(venue_name, worker_name):
    reference = MultiExchangeReference()
    venue = getattr(reference, venue_name)
    now = time.time()
    _book(venue, 90000.0, 90010.0, 2.0)
    venue.book_snapshot_ready = True
    venue.last_book_ts = now - 1.0
    venue.last_book_health_ts = now - 6.0
    venue.last_message_ts = now - 6.0
    venue.connected = True

    snapshot = venue.snapshot(now)

    assert snapshot["status"] == "STALE"
    assert snapshot["age_seconds"] == 6.0
    assert snapshot["book_update_age_seconds"] == 1.0
    assert snapshot["mid"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "venue_name,worker_name",
    [("coinbase", "_coinbase_loop"), ("kraken", "_kraken_loop")],
)
async def test_websocket_receive_timeout_invalidates_old_book_and_reconnects(
    monkeypatch, venue_name, worker_name
):
    reference = MultiExchangeReference()
    reference._running = True
    venue = getattr(reference, venue_name)
    _book(venue, 90000.0, 90010.0, 2.0)
    venue.book_snapshot_ready = True
    venue.last_book_health_ts = time.time()
    venue.connected = True

    class SilentWebSocket:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def send(self, _message):
            return None

        async def recv(self):
            raise asyncio.TimeoutError("heartbeat/data receive deadline exceeded")

    import asyncio

    monkeypatch.setattr(
        multi_exchange_module.websockets,
        "connect",
        lambda *args, **kwargs: SilentWebSocket(),
    )

    async def stop_on_backoff(_seconds):
        reference._running = False

    monkeypatch.setattr(multi_exchange_module.asyncio, "sleep", stop_on_backoff)
    await getattr(reference, worker_name)()

    assert venue.connected is False
    assert venue.book_snapshot_ready is False
    assert venue.last_book_health_ts == 0.0
    assert venue.reconnects == 1
    assert "TimeoutError" in venue.last_error



@pytest.mark.asyncio
async def test_bitstamp_order_book_recovers_after_transient_poll_failure(monkeypatch):
    reference = MultiExchangeReference()
    reference._running = True
    book_attempts = 0
    poll_sleeps = 0

    class FakeResponse:
        def __init__(self, payload=None, error=None):
            self.payload = payload
            self.error = error

        async def __aenter__(self):
            if self.error:
                raise self.error
            return self

        async def __aexit__(self, *args):
            return None

        def raise_for_status(self):
            return None

        async def json(self):
            return self.payload

    class FakeSession:
        def __init__(self, timeout=None):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        def get(self, url):
            nonlocal book_attempts
            if "order_book" in url:
                book_attempts += 1
                if book_attempts == 1:
                    return FakeResponse(error=RuntimeError("temporary order-book outage"))
                return FakeResponse({
                    "timestamp": str(int(time.time())),
                    "microtimestamp": str(int(time.time() * 1_000_000)),
                    "bids": [["90000", "1.2"], ["89999", "2.0"]],
                    "asks": [["90010", "1.4"], ["90011", "2.0"]],
                })
            return FakeResponse({"last": "90005.0"})

    monkeypatch.setattr(multi_exchange_module.aiohttp, "ClientSession", FakeSession)

    async def stop_after_recovery(_seconds):
        nonlocal poll_sleeps
        poll_sleeps += 1
        if poll_sleeps >= 2:
            reference._running = False

    monkeypatch.setattr(multi_exchange_module.asyncio, "sleep", stop_after_recovery)
    await reference._bitstamp_poll_loop()

    snapshot = reference.bitstamp.snapshot()
    assert book_attempts == 2
    assert reference.bitstamp.connected is True
    assert reference.bitstamp.book_snapshot_ready is True
    assert snapshot["status"] == "LIVE"
    assert snapshot["mid"] == 90005.0
    assert reference.bitstamp.last_error is None


def test_exchange_event_timestamp_parser_accepts_iso8601_and_milliseconds():
    now = time.time()
    iso_value = __import__("datetime").datetime.fromtimestamp(
        now - 0.25, tz=__import__("datetime").timezone.utc
    ).isoformat().replace("+00:00", "Z")

    parsed_iso = VenueBook.parse_exchange_timestamp(iso_value)
    parsed_ms = VenueBook.parse_exchange_timestamp(
        int((now - 0.5) * 1000), numeric_unit="milliseconds"
    )

    assert parsed_iso is not None
    assert abs(parsed_iso - (now - 0.25)) < 0.01
    assert parsed_ms is not None
    assert abs(parsed_ms - (now - 0.5)) < 0.01


def test_exchange_event_timestamp_parser_rejects_missing_naive_future_and_nonfinite_values():
    now = time.time()

    assert VenueBook.parse_exchange_timestamp(None) is None
    assert VenueBook.parse_exchange_timestamp("2026-12-10T12:00:00") is None
    assert VenueBook.parse_exchange_timestamp(now + 5.0) is None
    assert VenueBook.parse_exchange_timestamp(float("nan")) is None
    assert VenueBook.parse_exchange_timestamp("not-a-timestamp") is None


def test_trade_event_timestamp_is_diagnostic_and_does_not_replace_receive_time():
    venue = VenueBook("COINBASE", "USD")
    now = time.time()
    event_ts = now - 0.2
    _book(venue, 90000, 90010, 2.0)

    accepted = venue.ingest_trade(
        now, 90005.0, 0.1, "buy",
        event_ts=event_ts, event_source="COINBASE_MATCH_TIME",
    )
    snapshot = venue.snapshot(now)

    assert accepted is True
    assert venue.trades[-1][0] == now
    assert venue.last_trade_ts == now
    assert snapshot["last_exchange_event_source"] == "COINBASE_MATCH_TIME"
    assert snapshot["last_exchange_event_age_seconds"] == 0.2
    assert snapshot["trade_flow"]["windows"]["15"]["buy_volume_btc"] == 0.1


def test_binance_trade_and_event_timestamps_keep_distinct_provenance():
    venue = VenueBook("BINANCE", "USDT")
    now = time.time()
    _book(venue, 90000.0, 90010.0, 2.0)
    trade_ts = now - 0.30
    event_ts = now - 0.25

    accepted = venue.ingest_trade(
        now, 90000.0, 0.1, "buy",
        event_ts=trade_ts, event_source="BINANCE_TRADE_TIME",
        dispatch_ts=event_ts, dispatch_source="BINANCE_EVENT_TIME",
    )
    snapshot = venue.snapshot(now)

    assert accepted is True
    assert venue.last_trade_ts == now
    assert snapshot["last_exchange_event_source"] == "BINANCE_TRADE_TIME"
    assert snapshot["last_exchange_event_age_seconds"] == 0.3
    assert snapshot["last_exchange_dispatch_source"] == "BINANCE_EVENT_TIME"
    assert snapshot["last_exchange_dispatch_age_seconds"] == 0.25
    assert snapshot["status"] == "LIVE"


def test_invalid_binance_dispatch_timestamp_does_not_create_dispatch_provenance():
    venue = VenueBook("BINANCE", "USDT")
    now = time.time()

    assert venue.ingest_trade(
        now, 90000.0, 0.1, "sell",
        event_ts=now - 0.1, event_source="BINANCE_TRADE_TIME",
        dispatch_ts=now + 10.0, dispatch_source="BINANCE_EVENT_TIME",
    ) is True
    assert venue.last_exchange_event_source == "BINANCE_TRADE_TIME"
    assert venue.last_exchange_dispatch_ts == 0.0
    assert venue.last_exchange_dispatch_source is None


def test_invalid_exchange_event_timestamp_does_not_create_provenance():
    venue = VenueBook("BINANCE", "USDT")
    now = time.time()

    assert venue.ingest_trade(
        now, 90000.0, 0.1, "sell",
        event_ts=now + 10.0, event_source="BINANCE_TRADE_TIME",
    ) is True
    assert venue.last_exchange_event_ts == 0.0
    assert venue.last_exchange_event_source is None


def test_order_book_event_timestamp_is_diagnostic_and_keeps_receive_freshness():
    venue = VenueBook("KRAKEN", "USD")
    now = time.time()
    event_ts = now - 0.125
    venue.update_book(
        {90000.0: 1.0}, {90010.0: 1.2}, now,
        health_ts=now, event_ts=event_ts, event_source="KRAKEN_BOOK_TIMESTAMP",
    )

    snapshot = venue.snapshot(now)

    assert venue.last_book_ts == now
    assert venue.last_book_health_ts == now
    assert snapshot["status"] == "LIVE"
    assert snapshot["book_update_age_seconds"] == 0.0
    assert snapshot["last_book_event_age_seconds"] == 0.125
    assert snapshot["last_book_event_source"] == "KRAKEN_BOOK_TIMESTAMP"


def test_order_book_event_timestamp_rejects_future_and_missing_values():
    venue = VenueBook("COINBASE", "USD")
    now = time.time()
    venue.update_book(
        {90000.0: 1.0}, {90010.0: 1.2}, now,
        health_ts=now, event_ts=now + 5.0, event_source="COINBASE_LEVEL2_BATCH_TIME",
    )

    snapshot = venue.snapshot(now)

    assert venue.last_book_ts == now
    assert venue.last_book_event_ts == 0.0
    assert snapshot["last_book_event_age_seconds"] is None
    assert snapshot["last_book_event_source"] is None

    venue.update_book({90000.0: 1.0}, {90010.0: 1.2}, now, health_ts=now)
    snapshot = venue.snapshot(now)
    assert snapshot["last_book_event_age_seconds"] is None
    assert snapshot["last_book_event_source"] is None


def test_order_book_event_timestamp_rejects_malformed_direct_input():
    venue = VenueBook("COINBASE", "USD")
    now = time.time()
    venue.update_book(
        {90000.0: 1.0}, {90010.0: 1.2}, now,
        health_ts=now, event_ts="not-a-timestamp", event_source="COINBASE_LEVEL2_BATCH_TIME",
    )

    snapshot = venue.snapshot(now)

    assert snapshot["status"] == "LIVE"
    assert snapshot["last_book_event_age_seconds"] is None
    assert snapshot["last_book_event_source"] is None


@pytest.mark.asyncio
async def test_binance_worker_uses_aggregate_trade_T_and_E_as_distinct_timestamps(monkeypatch):
    reference = MultiExchangeReference()
    reference._running = True
    now = time.time()
    trade_time_ms = int((now - 0.30) * 1000)
    event_time_ms = int((now - 0.20) * 1000)
    messages = [
        {
            "stream": "btcusdt@depth20@100ms",
            "data": {
                "lastUpdateId": 123,
                "bids": [["90000.0", "1.0"]],
                "asks": [["90010.0", "1.5"]],
            },
        },
        {
            "stream": "btcusdt@aggTrade",
            "data": {
                "e": "aggTrade",
                "E": event_time_ms,
                "T": trade_time_ms,
                "s": "BTCUSDT",
                "p": "90005.0",
                "q": "0.1",
                "m": False,
            },
        },
    ]

    class FakeWebSocket:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        def __aiter__(self):
            async def messages_iter():
                for message in messages:
                    yield json.dumps(message)
                reference._running = False
            return messages_iter()

    monkeypatch.setattr(
        multi_exchange_module.websockets,
        "connect",
        lambda *args, **kwargs: FakeWebSocket(),
    )

    await reference._binance_loop()

    snapshot = reference.binance.snapshot(time.time())
    assert reference.binance.connected is True
    assert snapshot["status"] == "LIVE"
    assert reference.binance.last_trade_price == 90005.0
    assert reference.binance.last_trade_ts >= now
    assert snapshot["last_exchange_event_source"] == "BINANCE_TRADE_TIME"
    assert snapshot["last_exchange_dispatch_source"] == "BINANCE_EVENT_TIME"
    assert snapshot["last_exchange_event_age_seconds"] is not None
    assert snapshot["last_exchange_dispatch_age_seconds"] is not None
    assert snapshot["last_exchange_event_age_seconds"] > snapshot["last_exchange_dispatch_age_seconds"]
    assert snapshot["trade_flow"]["windows"]["15"]["buy_volume_btc"] == 0.1


@pytest.mark.asyncio
async def test_binance_worker_does_not_invent_dispatch_timestamp_when_E_is_missing(monkeypatch):
    reference = MultiExchangeReference()
    reference._running = True
    now = time.time()
    messages = [
        {
            "stream": "btcusdt@aggTrade",
            "data": {
                "e": "aggTrade",
                "T": int((now - 0.25) * 1000),
                "s": "BTCUSDT",
                "p": "90005.0",
                "q": "0.2",
                "m": True,
            },
        },
    ]

    class FakeWebSocket:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        def __aiter__(self):
            async def messages_iter():
                for message in messages:
                    yield json.dumps(message)
                reference._running = False
            return messages_iter()

    monkeypatch.setattr(
        multi_exchange_module.websockets,
        "connect",
        lambda *args, **kwargs: FakeWebSocket(),
    )

    await reference._binance_loop()

    snapshot = reference.binance.snapshot(time.time())
    assert reference.binance.last_trade_price == 90005.0
    assert snapshot["last_exchange_event_source"] == "BINANCE_TRADE_TIME"
    assert snapshot["last_exchange_event_age_seconds"] is not None
    assert reference.binance.last_exchange_dispatch_ts == 0.0
    assert snapshot["last_exchange_dispatch_source"] is None
    assert snapshot["last_exchange_dispatch_age_seconds"] is None
    assert snapshot["trade_flow"]["windows"]["15"]["sell_volume_btc"] == 0.2


def test_multi_exchange_snapshot_preserves_per_venue_timestamp_provenance():
    reference = MultiExchangeReference()
    now = time.time()
    _book(reference.binance, 90000.0, 90010.0, 2.0)
    reference.binance.ingest_trade(
        now, 90005.0, 0.1, "buy",
        event_ts=now - 0.30, event_source="BINANCE_TRADE_TIME",
        dispatch_ts=now - 0.20, dispatch_source="BINANCE_EVENT_TIME",
    )

    snapshot = reference.get_snapshot(now)
    binance = next(v for v in snapshot["venues"] if v["venue"] == "BINANCE")

    assert binance["last_exchange_event_source"] == "BINANCE_TRADE_TIME"
    assert binance["last_exchange_dispatch_source"] == "BINANCE_EVENT_TIME"
    assert binance["last_exchange_event_age_seconds"] == 0.3
    assert binance["last_exchange_dispatch_age_seconds"] == 0.2
    assert snapshot["trade_flow"]["windows"]["15"]["buy_volume_btc"] >= 0.1



@pytest.mark.parametrize("invalid_timestamp", [True, False])
def test_order_book_event_timestamp_rejects_boolean_values(invalid_timestamp):
    venue = VenueBook("COINBASE", "USD")
    now = time.time()

    venue.update_book(
        {90000.0: 1.0}, {90010.0: 1.2}, now,
        health_ts=now, event_ts=invalid_timestamp,
        event_source="COINBASE_LEVEL2_BATCH_TIME",
    )

    snapshot = venue.snapshot(now)
    assert snapshot["status"] == "LIVE"
    assert venue.last_book_ts == now
    assert venue.last_book_event_ts == 0.0
    assert snapshot["last_book_event_age_seconds"] is None
    assert snapshot["last_book_event_source"] is None


@pytest.mark.parametrize("timestamp_field", ["event_ts", "dispatch_ts"])
@pytest.mark.parametrize("invalid_timestamp", [True, False])
def test_trade_ingestion_rejects_boolean_exchange_timestamps(timestamp_field, invalid_timestamp):
    venue = VenueBook("BINANCE", "USDT")
    now = time.time()
    timestamp_kwargs = {
        "event_ts": now - 0.2,
        "event_source": "BINANCE_TRADE_TIME",
        "dispatch_ts": now - 0.1,
        "dispatch_source": "BINANCE_EVENT_TIME",
    }
    timestamp_kwargs[timestamp_field] = invalid_timestamp

    accepted = venue.ingest_trade(
        now, 90000.0, 0.1, "buy", **timestamp_kwargs,
    )

    assert accepted is True
    assert len(venue.trades) == 1
    assert venue.last_trade_ts == now
    assert venue.trades[-1] == (now, 90000.0, 0.1, "buy")
    if timestamp_field == "event_ts":
        assert venue.last_exchange_event_ts == 0.0
        assert venue.last_exchange_event_source is None
        assert venue.last_exchange_dispatch_ts == now - 0.1
        assert venue.last_exchange_dispatch_source == "BINANCE_EVENT_TIME"
    else:
        assert venue.last_exchange_event_ts == now - 0.2
        assert venue.last_exchange_event_source == "BINANCE_TRADE_TIME"
        assert venue.last_exchange_dispatch_ts == 0.0
        assert venue.last_exchange_dispatch_source is None


@pytest.mark.parametrize("timestamp_field", ["event_ts", "dispatch_ts"])
@pytest.mark.parametrize("invalid_timestamp", ["bad-timestamp", object(), float("nan"), float("inf")])
def test_trade_ingestion_ignores_malformed_optional_exchange_timestamps(timestamp_field, invalid_timestamp):
    venue = VenueBook("BINANCE", "USDT")
    now = time.time()
    timestamp_kwargs = {
        "event_ts": now - 0.2,
        "event_source": "BINANCE_TRADE_TIME",
        "dispatch_ts": now - 0.1,
        "dispatch_source": "BINANCE_EVENT_TIME",
    }
    timestamp_kwargs[timestamp_field] = invalid_timestamp

    accepted = venue.ingest_trade(
        now, 90000.0, 0.1, "buy", **timestamp_kwargs,
    )

    assert accepted is True
    assert len(venue.trades) == 1
    assert venue.last_trade_ts == now
    assert venue.trades[-1] == (now, 90000.0, 0.1, "buy")
    if timestamp_field == "event_ts":
        assert venue.last_exchange_event_ts == 0.0
        assert venue.last_exchange_event_source is None
        assert venue.last_exchange_dispatch_ts == now - 0.1
        assert venue.last_exchange_dispatch_source == "BINANCE_EVENT_TIME"
    else:
        assert venue.last_exchange_event_ts == now - 0.2
        assert venue.last_exchange_event_source == "BINANCE_TRADE_TIME"
        assert venue.last_exchange_dispatch_ts == 0.0
        assert venue.last_exchange_dispatch_source is None


def test_order_book_update_clears_previous_event_provenance_when_timestamp_missing_or_invalid():
    venue = VenueBook("COINBASE", "USD")
    now = time.time()
    venue.update_book(
        {90000.0: 1.0}, {90010.0: 1.2}, now,
        health_ts=now, event_ts=now - 0.2,
        event_source="COINBASE_LEVEL2_BATCH_TIME",
    )
    assert venue.last_book_event_source == "COINBASE_LEVEL2_BATCH_TIME"

    venue.update_book(
        {90001.0: 1.0}, {90011.0: 1.2}, now + 0.01,
        health_ts=now + 0.01, event_ts="malformed",
        event_source="COINBASE_LEVEL2_BATCH_TIME",
    )

    snapshot = venue.snapshot(now + 0.01)
    assert snapshot["status"] == "LIVE"
    assert venue.last_book_event_ts == 0.0
    assert snapshot["last_book_event_age_seconds"] is None
    assert snapshot["last_book_event_source"] is None


def test_trade_ingestion_clears_previous_event_provenance_when_new_trade_timestamps_missing_or_invalid():
    venue = VenueBook("BINANCE", "USDT")
    now = time.time()
    assert venue.ingest_trade(
        now, 90000.0, 0.1, "buy",
        event_ts=now - 0.2, event_source="BINANCE_TRADE_TIME",
        dispatch_ts=now - 0.1, dispatch_source="BINANCE_EVENT_TIME",
    )
    assert venue.last_exchange_event_source == "BINANCE_TRADE_TIME"
    assert venue.last_exchange_dispatch_source == "BINANCE_EVENT_TIME"

    assert venue.ingest_trade(
        now + 0.01, 90001.0, 0.2, "sell",
        event_ts="malformed", event_source="BINANCE_TRADE_TIME",
        dispatch_ts=None, dispatch_source="BINANCE_EVENT_TIME",
    )

    snapshot = venue.snapshot(now + 0.01)
    assert snapshot["last_trade_price"] == 90001.0
    assert snapshot["last_exchange_event_age_seconds"] is None
    assert snapshot["last_exchange_event_source"] is None
    assert snapshot["last_exchange_dispatch_age_seconds"] is None
    assert snapshot["last_exchange_dispatch_source"] is None
    assert snapshot["trade_flow"]["windows"]["15"]["sell_volume_btc"] == 0.2


@pytest.mark.parametrize("clear_method", ["clear_book", "record_failure"])
def test_clearing_order_book_clears_event_timestamp_provenance(clear_method):
    venue = VenueBook("KRAKEN", "USD")
    now = time.time()
    venue.update_book(
        {90000.0: 1.0}, {90010.0: 1.2}, now,
        health_ts=now, event_ts=now - 0.2,
        event_source="KRAKEN_BOOK_TIMESTAMP",
    )
    assert venue.last_book_event_source == "KRAKEN_BOOK_TIMESTAMP"

    if clear_method == "clear_book":
        venue.clear_book(error="test clear")
    else:
        venue.record_failure("test failure", clear_book=True)

    snapshot = venue.snapshot(now + 0.1)
    assert venue.last_book_event_ts == 0.0
    assert snapshot["last_book_event_age_seconds"] is None
    assert snapshot["last_book_event_source"] is None



def test_venue_reliability_diagnostics_are_observational_and_exclude_usdt_from_reference():
    reference = MultiExchangeReference()
    _book(reference.coinbase, 90000, 90010, 4.0)
    _book(reference.kraken, 90002, 90012, 3.0)
    _book(reference.bitstamp, 92000, 92010, 8.0)
    _book(reference.binance, 90001, 90011, 5.0)

    snapshot = reference.get_snapshot()
    diagnostics = {item["venue"]: item for item in snapshot["venue_reliability"]}

    assert diagnostics["COINBASE"]["status"] == "LIVE"
    assert diagnostics["COINBASE"]["reference_eligible"] is True
    assert diagnostics["KRAKEN"]["reference_eligible"] is True
    assert diagnostics["BITSTAMP"]["reference_eligible"] is False
    assert diagnostics["BINANCE"]["quote"] == "USDT"
    assert diagnostics["BINANCE"]["reference_eligible"] is False
    assert diagnostics["COINBASE"]["spread_bps"] > 0
    assert diagnostics["COINBASE"]["top_bid_depth_share"] is not None
    assert diagnostics["COINBASE"]["reconnects"] == 0

    assert snapshot["status"] == "LIVE"
    assert snapshot["included_venues"] == ["COINBASE", "KRAKEN"]
    assert snapshot["reference_price"] is not None


def test_kraken_checksum_matches_official_decimal_precision_example():
    bids = {
        Decimal("45283.5"): Decimal("0.10000000"),
        Decimal("45283.4"): Decimal("1.54582015"),
        Decimal("45282.1"): Decimal("0.10000000"),
        Decimal("45281.0"): Decimal("0.10000000"),
        Decimal("45280.3"): Decimal("1.54592586"),
        Decimal("45279.0"): Decimal("0.07990000"),
        Decimal("45277.6"): Decimal("0.03310103"),
        Decimal("45277.5"): Decimal("0.30000000"),
        Decimal("45277.3"): Decimal("1.54602737"),
        Decimal("45276.6"): Decimal("0.15445238"),
    }
    asks = {
        Decimal("45285.2"): Decimal("0.00100000"),
        Decimal("45286.4"): Decimal("1.54571953"),
        Decimal("45286.6"): Decimal("1.54571109"),
        Decimal("45289.6"): Decimal("1.54560911"),
        Decimal("45290.2"): Decimal("0.15890660"),
        Decimal("45291.8"): Decimal("1.54553491"),
        Decimal("45294.7"): Decimal("0.04454749"),
        Decimal("45296.1"): Decimal("0.35380000"),
        Decimal("45297.5"): Decimal("0.09945542"),
        Decimal("45299.5"): Decimal("0.18772827"),
    }
    assert MultiExchangeReference._kraken_book_checksum(bids, asks) == 3310070434


def test_kraken_book_apply_preserves_decimal_scale_trims_depth_and_checks_update():
    bids = {Decimal("100.00"): Decimal("1.0000"), Decimal("99.00"): Decimal("2.0000")}
    asks = {Decimal("101.00"): Decimal("1.0000"), Decimal("102.00"): Decimal("2.0000")}
    updated_bids = {Decimal("100.00"): Decimal("1.0000"), Decimal("99.00"): Decimal("2.0000"), Decimal("98.00"): Decimal("3.0000")}
    updated_asks = dict(asks)
    updated_bids.pop(Decimal("100.00"))
    updated_bids[Decimal("100.50")] = Decimal("0.5000")
    # Kraken trims to the subscribed depth before computing the checksum.
    updated_bids = dict(sorted(updated_bids.items(), reverse=True)[:2])
    checksum = MultiExchangeReference._kraken_book_checksum(updated_bids, updated_asks)
    row = {
        "bids": [
            {"price": Decimal("100.50"), "qty": Decimal("0.5000")},
            {"price": Decimal("100.00"), "qty": Decimal("0")},
        ],
        "asks": [],
        "checksum": Decimal(checksum),
    }
    actual_bids, actual_asks = MultiExchangeReference._kraken_apply_book_row(
        bids, asks, row, is_snapshot=False, depth=2,
    )
    assert actual_bids == {Decimal("100.50"): Decimal("0.5000"), Decimal("99.00"): Decimal("2.0000")}
    assert actual_asks == asks


def test_kraken_book_apply_rejects_missing_or_mismatched_checksum():
    row = {
        "bids": [{"price": Decimal("100.0"), "qty": Decimal("1.0")}],
        "asks": [{"price": Decimal("101.0"), "qty": Decimal("1.0")}],
        "checksum": Decimal(123),
    }
    with pytest.raises(ValueError, match="checksum mismatch"):
        MultiExchangeReference._kraken_apply_book_row({}, {}, row, is_snapshot=True)
    row.pop("checksum")
    with pytest.raises(ValueError, match="missing a valid uint32 checksum"):
        MultiExchangeReference._kraken_apply_book_row({}, {}, row, is_snapshot=True)



def test_kraken_trade_health_is_independent_of_live_order_book():
    reference = MultiExchangeReference()
    now = time.time()
    _book(reference.kraken, 90000.0, 90010.0, 3.0)
    reference.kraken.require_trade_subscription = True

    unconfirmed = reference.kraken.snapshot(now)
    assert unconfirmed["status"] == "LIVE"
    assert unconfirmed["trade_status"] == "UNCONFIRMED"
    assert unconfirmed["trade_subscription_confirmed"] is False

    reference.kraken.update_state(
        trade_subscription_confirmed=True,
        trade_subscription_error=None,
    )
    awaiting = reference.kraken.snapshot(now)
    assert awaiting["status"] == "LIVE"
    assert awaiting["trade_status"] == "AWAITING_DATA"

    reference.kraken.update_state(trade_subscription_error="Kraken trade subscription rejected")
    rejected = reference.kraken.snapshot(now)
    assert rejected["status"] == "LIVE"
    assert rejected["trade_status"] == "AWAITING_DATA"
    assert rejected["trade_subscription_error"] == "Kraken trade subscription rejected"



@pytest.mark.asyncio
async def test_kraken_trade_subscription_rejection_does_not_fake_trade_health(monkeypatch):
    reference = MultiExchangeReference()
    reference._running = True
    bids = {Decimal("90000.0"): Decimal("2.0")}
    asks = {Decimal("90010.0"): Decimal("3.0")}
    checksum = MultiExchangeReference._kraken_book_checksum(bids, asks)
    messages = [
        {"method": "subscribe", "result": {"channel": "book", "symbol": "BTC/USD", "depth": 10}, "success": True, "req_id": 1001},
        {"method": "subscribe", "result": {"channel": "trade", "symbol": "BTC/USD"}, "success": False, "error": "trade channel unavailable", "req_id": 1002},
        {"channel": "book", "type": "snapshot", "data": [{
            "symbol": "BTC/USD",
            "timestamp": datetime.fromtimestamp(time.time() - 0.1, tz=timezone.utc).isoformat(),
            "bids": [{"price": 90000.0, "qty": 2.0}],
            "asks": [{"price": 90010.0, "qty": 3.0}],
            "checksum": checksum,
        }]},
        {"channel": "heartbeat"},
    ]

    class FakeWebSocket:
        async def __aenter__(self): return self
        async def __aexit__(self, *args): return None
        async def send(self, _message): return None
        async def recv(self):
            message = messages.pop(0)
            if not messages:
                reference._running = False
            return json.dumps(message)

    monkeypatch.setattr(
        multi_exchange_module.websockets, "connect",
        lambda *args, **kwargs: FakeWebSocket(),
    )
    await reference._kraken_loop()

    snap = reference.kraken.snapshot(time.time())
    assert snap["status"] == "LIVE"
    assert snap["trade_subscription_required"] is True
    assert snap["trade_subscription_confirmed"] is False
    assert snap["trade_status"] == "UNCONFIRMED"
    assert snap["trade_subscription_error"] == "Kraken trade subscription rejected: trade channel unavailable"
    assert snap["trade_messages_received"] == 0



def test_kraken_trade_subscription_ack_without_trade_data_becomes_stale():
    reference = MultiExchangeReference()
    now = time.time()
    _book(reference.kraken, 90000.0, 90010.0, 3.0)
    reference.kraken.update_state(
        trade_subscription_confirmed=True,
        trade_subscription_confirmed_ts=now - 6.0,
    )

    snapshot = reference.kraken.snapshot(now)

    assert snapshot["status"] == "LIVE"
    assert snapshot["trade_status"] == "STALE"
    assert snapshot["trade_messages_received"] == 0
    assert snapshot["trade_subscription_confirmed_age_seconds"] == 6.0
