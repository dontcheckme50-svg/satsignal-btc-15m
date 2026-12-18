import asyncio
import aiohttp
import json
import math
import time
import zlib
from datetime import datetime
from decimal import Decimal
from collections import deque
from threading import RLock
from typing import Dict, List, Optional, Tuple

import websockets


class VenueBook:
    def __init__(self, name: str, quote: str):
        self.name = name
        self.quote = quote
        self.bids: Dict[float, float] = {}
        self.asks: Dict[float, float] = {}
        self.last_book_ts: float = 0.0
        self.last_book_health_ts: float = 0.0
        self.last_book_event_ts: float = 0.0
        self.last_book_event_source: Optional[str] = None
        self.last_message_ts: float = 0.0
        self.book_snapshot_ready: bool = False
        self.require_trade_subscription: bool = False
        self.trade_subscription_confirmed: bool = False
        self.trade_subscription_confirmed_ts: float = 0.0
        self.trade_subscription_error: Optional[str] = None
        self.trade_messages_received: int = 0
        self.last_trade_ts: float = 0.0
        self.last_ticker_ts: float = 0.0
        self.last_trade_price: Optional[float] = None
        self.last_exchange_event_ts: float = 0.0
        self.last_exchange_event_source: Optional[str] = None
        self.last_exchange_dispatch_ts: float = 0.0
        self.last_exchange_dispatch_source: Optional[str] = None
        # Cross-venue flow is calculated over 15/60/180-second windows only.
        # Retain a small boundary buffer rather than an entire 50k-trade history;
        # this keeps per-venue memory bounded by recent activity, not uptime.
        self.trade_history_retention_seconds = 185.0
        self.trades = deque(maxlen=50000)
        # Multi-exchange WebSocket workers append while the orchestrator reads
        # cross-venue flow in a worker thread. Protect the deque and its
        # associated latest-trade metadata, and iterate only copied snapshots.
        self._state_lock = RLock()
        self._trades_lock = self._state_lock
        self.connected = False
        # Coinbase must not qualify for the USD reference until its complete
        # public depth/trades/heartbeat subscription is confirmed.
        self.require_connected_for_live: bool = False
        self.last_error: Optional[str] = None
        self.reconnects = 0

    def update_state(self, **values) -> None:
        """Apply a group of venue metadata changes atomically."""
        allowed = {
            "last_book_ts", "last_book_health_ts", "last_book_event_ts", "last_book_event_source", "last_message_ts",
            "book_snapshot_ready", "require_trade_subscription", "trade_subscription_confirmed",
            "trade_subscription_confirmed_ts", "trade_subscription_error", "trade_messages_received", "last_trade_ts", "last_ticker_ts",
            "last_trade_price", "last_exchange_event_ts", "last_exchange_event_source",
            "last_exchange_dispatch_ts", "last_exchange_dispatch_source",
            "connected", "last_error", "reconnects",
        }
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unsupported VenueBook state fields: {sorted(unknown)}")
        with self._state_lock:
            for key, value in values.items():
                setattr(self, key, value)

    def update_book(
        self, bids: Dict[float, float], asks: Dict[float, float], ts: float,
        *, health_ts: Optional[float] = None,
        snapshot_ready: bool = True, connected: bool = True,
        event_ts: Optional[float] = None, event_source: Optional[str] = None,
    ) -> None:
        """Replace both book sides and freshness metadata atomically."""
        try:
            parsed_event_ts = (
                None if isinstance(event_ts, bool)
                else float(event_ts) if event_ts is not None
                else None
            )
        except (TypeError, ValueError, OverflowError):
            parsed_event_ts = None
        if parsed_event_ts is not None and (
            not math.isfinite(parsed_event_ts)
            or parsed_event_ts <= 0
            or parsed_event_ts > time.time() + 0.5
        ):
            parsed_event_ts = None
        with self._state_lock:
            self.bids = dict(bids)
            self.asks = dict(asks)
            self.last_book_ts = float(ts)
            self.last_book_health_ts = float(health_ts if health_ts is not None else ts)
            # Provenance belongs to this exact book update; never carry an
            # older event timestamp forward when the current update lacks one.
            self.last_book_event_ts = parsed_event_ts or 0.0
            self.last_book_event_source = (
                str(event_source or "EXCHANGE_BOOK_EVENT")
                if parsed_event_ts is not None else None
            )
            self.book_snapshot_ready = bool(snapshot_ready)
            self.connected = bool(connected)

    def clear_book(self, *, error: Optional[str] = None, connected: bool = False) -> None:
        with self._state_lock:
            self.bids.clear()
            self.asks.clear()
            self.book_snapshot_ready = False
            self.last_book_health_ts = 0.0
            self.last_book_event_ts = 0.0
            self.last_book_event_source = None
            self.connected = bool(connected)
            if error is not None:
                self.last_error = error

    def record_failure(self, error: str, *, clear_book: bool = False) -> None:
        with self._state_lock:
            self.connected = False
            self.last_error = str(error)
            self.reconnects += 1
            if clear_book:
                self.bids.clear()
                self.asks.clear()
                self.book_snapshot_ready = False
                self.last_book_health_ts = 0.0
                self.last_book_event_ts = 0.0
                self.last_book_event_source = None

    def copy_book(self):
        with self._state_lock:
            return dict(self.bids), dict(self.asks), self.book_snapshot_ready

    def update_level(self, side: str, price: float, qty: float) -> None:
        try:
            price, qty = float(price), float(qty)
        except (TypeError, ValueError, OverflowError):
            return
        if not math.isfinite(price) or price <= 0 or not math.isfinite(qty):
            return
        normalized_side = str(side or "").lower()
        if normalized_side not in ("buy", "bid", "b", "sell", "ask", "a"):
            return
        with self._state_lock:
            book = self.bids if normalized_side in ("buy", "bid", "b") else self.asks
            if qty <= 0:
                book.pop(price, None)
            else:
                book[price] = qty

    @staticmethod
    def parse_exchange_timestamp(
        value, *, numeric_unit: str = "seconds", allow_future: bool = False,
    ) -> Optional[float]:
        """Parse a source-provided event timestamp without substituting local receive time."""
        try:
            if isinstance(value, bool) or value is None:
                return None
            if isinstance(value, (int, float)):
                parsed = float(value)
                if numeric_unit == "milliseconds":
                    parsed /= 1000.0
                elif numeric_unit == "microseconds":
                    parsed /= 1_000_000.0
            elif isinstance(value, str):
                raw = value.strip()
                if not raw:
                    return None
                try:
                    parsed = float(raw)
                    if numeric_unit == "milliseconds":
                        parsed /= 1000.0
                    elif numeric_unit == "microseconds":
                        parsed /= 1_000_000.0
                except ValueError:
                    parsed_dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                    if parsed_dt.tzinfo is None:
                        return None
                    parsed = parsed_dt.timestamp()
            else:
                return None
        except (TypeError, ValueError, OverflowError, OSError):
            return None
        now = time.time()
        if not math.isfinite(parsed) or parsed <= 0:
            return None
        if not allow_future and parsed > now + 0.5:
            return None
        return parsed

    def ingest_trade(
        self, ts: float, price: float, qty: float, side: str,
        *, event_ts: Optional[float] = None, event_source: Optional[str] = None,
        dispatch_ts: Optional[float] = None, dispatch_source: Optional[str] = None,
    ) -> bool:
        try:
            ts, price, qty = float(ts), float(price), float(qty)
        except (TypeError, ValueError, OverflowError):
            return False

        def optional_timestamp(value):
            if value is None or isinstance(value, bool):
                return None
            try:
                parsed = float(value)
            except (TypeError, ValueError, OverflowError):
                return None
            return parsed if math.isfinite(parsed) and parsed > 0 else None

        event_ts = optional_timestamp(event_ts)
        dispatch_ts = optional_timestamp(dispatch_ts)
        side = str(side or "unknown").lower()
        now = time.time()
        if not all(math.isfinite(v) for v in (ts, price, qty)) or ts <= 0 or price <= 0 or qty <= 0 or ts > now + 0.5:
            return False
        if event_ts is not None and (
            not math.isfinite(event_ts) or event_ts <= 0 or event_ts > now + 0.5
        ):
            event_ts = None
            event_source = None
        if dispatch_ts is not None and (
            not math.isfinite(dispatch_ts) or dispatch_ts <= 0 or dispatch_ts > now + 0.5
        ):
            dispatch_ts = None
            dispatch_source = None
        if side not in ("buy", "sell", "unknown"):
            side = "unknown"
        with self._trades_lock:
            # `ts` is local receive time, so deque order is monotonic even when
            # exchange event timestamps arrive out of order. All consumers of
            # this venue tape use at most a 180-second window.
            cutoff = ts - self.trade_history_retention_seconds
            while self.trades and self.trades[0][0] < cutoff:
                self.trades.popleft()
            self.trades.append((ts, price, qty, side))
            self.last_trade_price, self.last_trade_ts = price, ts
            # Timestamp provenance describes this latest trade only.
            self.last_exchange_event_ts = event_ts or 0.0
            self.last_exchange_event_source = (
                str(event_source or "EXCHANGE_EVENT") if event_ts is not None else None
            )
            self.last_exchange_dispatch_ts = dispatch_ts or 0.0
            self.last_exchange_dispatch_source = (
                str(dispatch_source or "EXCHANGE_DISPATCH_EVENT")
                if dispatch_ts is not None else None
            )
        return True

    def trade_flow_snapshot(self, now: Optional[float] = None, windows=(15, 60, 180)) -> dict:
        now = time.time() if now is None else now
        # Take one bounded snapshot under the lock, then do all validation and
        # aggregation outside it. Exchange event timestamps can arrive out of
        # order, so never stop scanning based on deque position.
        window_specs = [(window, str(window)) for window in windows]
        max_window = max((window for window, _ in window_specs), default=0)
        with self._trades_lock:
            trades = list(self.trades)
            last_trade_ts = self.last_trade_ts

        totals = {
            key: {
                "trade_count": 0,
                "buy_trade_count": 0,
                "sell_trade_count": 0,
                "buy_volume": 0.0,
                "sell_volume": 0.0,
                "unknown_volume": 0.0,
            }
            for _, key in window_specs
        }
        cutoff = now - max_window
        for trade in trades:
            try:
                ts, price, qty, side = trade
                ts, price, qty = float(ts), float(price), float(qty)
            except (TypeError, ValueError):
                continue
            if (
                not all(math.isfinite(v) for v in (ts, price, qty))
                or price <= 0 or qty <= 0 or ts > now or ts < cutoff
            ):
                continue
            for window, key in window_specs:
                if ts < now - window:
                    continue
                bucket = totals[key]
                bucket["trade_count"] += 1
                if side == "buy":
                    bucket["buy_trade_count"] += 1
                    bucket["buy_volume"] += qty
                elif side == "sell":
                    bucket["sell_trade_count"] += 1
                    bucket["sell_volume"] += qty
                else:
                    bucket["unknown_volume"] += qty

        latest_trade_age = (now - last_trade_ts) if last_trade_ts and now >= last_trade_ts else None
        result = {
            "latest_trade_age_seconds": round(latest_trade_age, 3) if latest_trade_age is not None else None,
            "windows": {},
        }
        for window, key in window_specs:
            bucket = totals[key]
            buy_volume = bucket["buy_volume"]
            sell_volume = bucket["sell_volume"]
            unknown_volume = bucket["unknown_volume"]
            classified_trade_count = bucket["buy_trade_count"] + bucket["sell_trade_count"]
            classified_volume = buy_volume + sell_volume
            delta = buy_volume - sell_volume
            result["windows"][key] = {
                "trade_count": bucket["trade_count"],
                "buy_trade_count": bucket["buy_trade_count"],
                "sell_trade_count": bucket["sell_trade_count"],
                "classified_trade_count": classified_trade_count,
                "buy_volume_btc": round(buy_volume, 8),
                "sell_volume_btc": round(sell_volume, 8),
                "unknown_volume_btc": round(unknown_volume, 8),
                "delta_btc": round(delta, 8),
                "delta_ratio": round(delta / classified_volume, 6) if classified_volume else None,
                "classified_volume_btc": round(classified_volume, 8),
                "status": "ACTIVE" if classified_volume > 0 else ("UNCLASSIFIED" if unknown_volume > 0 else "QUIET"),
            }
        return result

    def snapshot(self, now: Optional[float] = None, max_levels: int = 20) -> dict:
        now = time.time() if now is None else now
        # Capture the complete mutable venue state in one critical section.
        # The orchestrator reads in a worker thread while websocket tasks write.
        with self._state_lock:
            raw_bids, raw_asks = dict(self.bids), dict(self.asks)
            last_book_ts = self.last_book_ts
            last_book_health_ts = self.last_book_health_ts
            book_snapshot_ready = self.book_snapshot_ready
            connected = self.connected
            last_message_ts = self.last_message_ts
            last_ticker_ts = self.last_ticker_ts
            last_book_event_ts = self.last_book_event_ts
            last_book_event_source = self.last_book_event_source
            require_trade_subscription = self.require_trade_subscription
            trade_subscription_confirmed = self.trade_subscription_confirmed
            trade_subscription_confirmed_ts = self.trade_subscription_confirmed_ts
            trade_subscription_error = self.trade_subscription_error
            trade_messages_received = self.trade_messages_received
        # Trade-flow and trade timestamp provenance are mutated together
        # under _trades_lock by ingest_trade; capture them under that lock.
        with self._trades_lock:
            last_trade_price = self.last_trade_price
            last_trade_ts = self.last_trade_ts
            last_exchange_event_ts = self.last_exchange_event_ts
            last_exchange_event_source = self.last_exchange_event_source
            last_exchange_dispatch_ts = self.last_exchange_dispatch_ts
            last_exchange_dispatch_source = self.last_exchange_dispatch_source
            last_error = self.last_error
            reconnects = self.reconnects
        bids = sorted(
            ((p, q) for p, q in raw_bids.items() if math.isfinite(p) and p > 0 and math.isfinite(q) and q > 0),
            reverse=True,
        )[:max_levels]
        asks = sorted(
            ((p, q) for p, q in raw_asks.items() if math.isfinite(p) and p > 0 and math.isfinite(q) and q > 0),
        )[:max_levels]
        trade_age = (now - last_trade_ts) if last_trade_ts else None
        if not require_trade_subscription:
            trade_status = "NOT_TRACKED"
        elif not trade_subscription_confirmed:
            trade_status = "UNCONFIRMED"
        elif trade_age is None:
            ack_age = now - trade_subscription_confirmed_ts if trade_subscription_confirmed_ts else None
            trade_status = "AWAITING_DATA" if ack_age is None or 0.0 <= ack_age <= 5.0 else "STALE"
        elif 0.0 <= trade_age <= 5.0:
            trade_status = "LIVE"
        else:
            trade_status = "STALE"
        raw_age = (now - last_book_ts) if last_book_ts else None
        book_update_age = max(0.0, raw_age) if raw_age is not None and raw_age >= -0.5 else None
        health_ts = (
            last_book_health_ts
            if connected and book_snapshot_ready and last_book_health_ts
            else last_book_ts
        )
        raw_health_age = (now - health_ts) if health_ts else None
        age = max(0.0, raw_health_age) if raw_health_age is not None and raw_health_age >= -0.5 else None
        book_valid = bool(bids and asks and bids[0][0] > 0 and asks[0][0] > 0 and bids[0][1] > 0 and asks[0][1] > 0 and bids[0][0] < asks[0][0])
        future_timestamp = raw_health_age is not None and raw_health_age < -0.5
        if (
            not book_valid
            or age is None
            or age > 5.0
            or (self.require_connected_for_live and not connected)
        ):
            invalid_status = (
                "FUTURE_TIMESTAMP" if future_timestamp
                else "INVALID" if not book_valid and bids and asks and age is not None and age <= 5.0
                else "STALE" if age is not None and age > 5.0
                else "UNAVAILABLE"
            )
            return {
                "venue": self.name, "quote": self.quote, "status": invalid_status,
                "age_seconds": round(age, 3) if age is not None else None,
                "book_update_age_seconds": round(book_update_age, 3) if book_update_age is not None else None,
                "freshness_source": "HEARTBEAT" if last_book_health_ts > last_book_ts and connected and book_snapshot_ready else "BOOK_UPDATE",
                "last_message_age_seconds": round(now - last_message_ts, 3) if last_message_ts and now >= last_message_ts else None,
                "last_trade_price": last_trade_price,
                "trade_subscription_required": require_trade_subscription,
                "trade_subscription_confirmed": trade_subscription_confirmed,
                "trade_subscription_confirmed_age_seconds": (
                    round(max(0.0, now - trade_subscription_confirmed_ts), 3)
                    if trade_subscription_confirmed_ts and now >= trade_subscription_confirmed_ts else None
                ),
                "trade_subscription_error": trade_subscription_error,
                "trade_messages_received": trade_messages_received,
                "trade_status": trade_status,
                "last_trade_age_seconds": round(trade_age, 3) if trade_age is not None and trade_age >= 0 else None,
                "last_exchange_event_age_seconds": round(now - last_exchange_event_ts, 3) if last_exchange_event_ts and now >= last_exchange_event_ts else None,
                "last_exchange_event_source": last_exchange_event_source,
                "last_exchange_dispatch_age_seconds": round(now - last_exchange_dispatch_ts, 3) if last_exchange_dispatch_ts and now >= last_exchange_dispatch_ts else None,
                "last_exchange_dispatch_source": last_exchange_dispatch_source,
                "last_book_event_age_seconds": round(now - last_book_event_ts, 3) if last_book_event_ts and now >= last_book_event_ts else None,
                "last_book_event_source": last_book_event_source,
                "last_ticker_age_seconds": round(now - last_ticker_ts, 3) if last_ticker_ts and now >= last_ticker_ts else None,
                "connected": connected, "book_snapshot_ready": book_snapshot_ready,
                "bid": None, "ask": None, "mid": None, "spread": None, "spread_bps": None,
                "bid_depth": 0.0, "ask_depth": 0.0, "bid_depth_25bps": 0.0, "ask_depth_25bps": 0.0, "imbalance": None, "levels": 0,
                "last_error": last_error, "reconnects": reconnects,
                "trade_flow": self.trade_flow_snapshot(now),
            }
        bid, bid_qty = bids[0]
        ask, ask_qty = asks[0]
        mid = (bid + ask) / 2.0
        bid_depth = sum(p * q for p, q in bids)
        ask_depth = sum(p * q for p, q in asks)
        bid_depth_25bps = sum(p * q for p, q in bids if p >= mid * 0.9975)
        ask_depth_25bps = sum(p * q for p, q in asks if p <= mid * 1.0025)
        imbalance = (bid_depth_25bps - ask_depth_25bps) / (bid_depth_25bps + ask_depth_25bps) if bid_depth_25bps + ask_depth_25bps else 0.0
        return {
            "venue": self.name, "quote": self.quote, "status": "LIVE", "age_seconds": round(age, 3),
            "book_update_age_seconds": round(book_update_age, 3) if book_update_age is not None else None,
            "freshness_source": "HEARTBEAT" if last_book_health_ts > last_book_ts and connected and book_snapshot_ready else "BOOK_UPDATE",
            "last_message_age_seconds": round(now - last_message_ts, 3) if last_message_ts and now >= last_message_ts else None,
            "last_trade_price": last_trade_price,
            "trade_subscription_required": require_trade_subscription,
            "trade_subscription_confirmed": trade_subscription_confirmed,
            "trade_subscription_confirmed_age_seconds": (
                round(max(0.0, now - trade_subscription_confirmed_ts), 3)
                if trade_subscription_confirmed_ts and now >= trade_subscription_confirmed_ts else None
            ),
            "trade_subscription_error": trade_subscription_error,
            "trade_messages_received": trade_messages_received,
            "trade_status": trade_status,
            "last_trade_age_seconds": round(trade_age, 3) if trade_age is not None and trade_age >= 0 else None,
            "last_exchange_event_age_seconds": round(now - last_exchange_event_ts, 3) if last_exchange_event_ts and now >= last_exchange_event_ts else None,
            "last_exchange_event_source": last_exchange_event_source,
            "last_exchange_dispatch_age_seconds": round(now - last_exchange_dispatch_ts, 3) if last_exchange_dispatch_ts and now >= last_exchange_dispatch_ts else None,
            "last_exchange_dispatch_source": last_exchange_dispatch_source,
            "last_book_event_age_seconds": round(now - last_book_event_ts, 3) if last_book_event_ts and now >= last_book_event_ts else None,
            "last_book_event_source": last_book_event_source,
            "last_ticker_age_seconds": round(now - last_ticker_ts, 3) if last_ticker_ts and now >= last_ticker_ts else None,
            "connected": connected, "book_snapshot_ready": book_snapshot_ready,
            "bid": bid, "ask": ask, "mid": mid, "spread": ask - bid,
            "spread_bps": ((ask - bid) / mid * 10000.0) if mid else None,
            "bid_depth": bid_depth, "ask_depth": ask_depth, "bid_depth_25bps": bid_depth_25bps, "ask_depth_25bps": ask_depth_25bps, "imbalance": imbalance,
            "top_bid_qty": bid_qty, "top_ask_qty": ask_qty, "levels": min(len(bids), len(asks)),
            "last_error": last_error, "reconnects": reconnects,
            "trade_flow": self.trade_flow_snapshot(now),
        }


class MultiExchangeReference:
    """Read-only shadow reference from independent public USD venues."""

    @staticmethod
    def _bitstamp_book_event_timestamp(payload: dict, *, now: Optional[float] = None, max_age: float = 5.0) -> float:
        """Require a fresh exchange timestamp for a Bitstamp REST book snapshot."""
        if not isinstance(payload, dict) or not math.isfinite(max_age) or max_age <= 0:
            raise ValueError("Malformed Bitstamp book timestamp input")
        now = time.time() if now is None else float(now)
        event_ts = None
        microtimestamp = payload.get("microtimestamp")
        if microtimestamp is not None:
            event_ts = VenueBook.parse_exchange_timestamp(
                microtimestamp, numeric_unit="microseconds", allow_future=True,
            )
        if event_ts is None:
            event_ts = VenueBook.parse_exchange_timestamp(
                payload.get("timestamp"), allow_future=True,
            )
        if event_ts is None:
            raise ValueError("Bitstamp order book is missing a valid exchange timestamp")
        age = now - event_ts
        if age < -0.5:
            raise ValueError("Bitstamp order book timestamp is in the future")
        if age > max_age:
            raise ValueError(f"Bitstamp order book snapshot is stale ({age:.3f}s old)")
        return event_ts

    def __init__(self):
        self.coinbase = VenueBook("COINBASE", "USD")
        self.coinbase.require_connected_for_live = True
        self.kraken = VenueBook("KRAKEN", "USD")
        self.kraken.require_trade_subscription = True
        self.bitstamp = VenueBook("BITSTAMP", "USD")
        self.binance = VenueBook("BINANCE", "USDT")
        self._running = False
        self._tasks = []

    @staticmethod
    def _coinbase_subscription_channels(message: dict) -> set:
        """Extract BTC-USD channels from one Coinbase subscription acknowledgement."""
        if not isinstance(message, dict) or message.get("type") != "subscriptions":
            return set()
        channels = message.get("channels")
        if not isinstance(channels, list):
            return set()
        confirmed = set()
        for channel in channels:
            product_ids = channel.get("product_ids") if isinstance(channel, dict) else None
            if not isinstance(product_ids, list) or "BTC-USD" not in product_ids:
                continue
            name = channel.get("name")
            if name == "level2_50":
                name = "level2_batch"
            if isinstance(name, str) and name:
                confirmed.add(name)
        return confirmed

    @staticmethod
    def _coinbase_subscription_confirmed(message: dict) -> bool:
        """Return true only when one acknowledgement confirms all required BTC-USD channels."""
        required = {"level2_batch", "matches", "heartbeat"}
        return required.issubset(MultiExchangeReference._coinbase_subscription_channels(message))

    @staticmethod
    def _coinbase_aggressor_side(maker_side: str) -> str:
        maker_side = str(maker_side or "").lower()
        if maker_side == "buy":
            return "sell"
        if maker_side == "sell":
            return "buy"
        return "unknown"

    async def start(self):
        if self._running:
            return
        self._running = True
        self._tasks = [
            asyncio.create_task(self._coinbase_loop(), name="multi-coinbase"),
            asyncio.create_task(self._kraken_loop(), name="multi-kraken"),
            asyncio.create_task(self._bitstamp_poll_loop(), name="multi-bitstamp"),
            asyncio.create_task(self._binance_loop(), name="multi-binance"),
        ]

    async def stop(self):
        self._running = False
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

    def ingest_binance(self, price: Optional[float], bids: List[Tuple[float, float]], asks: List[Tuple[float, float]], ts: float):
        if price and price > 0:
            self.binance.update_state(last_trade_price=float(price), last_trade_ts=ts)
        if bids and asks:
            next_bids = {float(p): float(q) for p, q in bids if float(q) > 0}
            next_asks = {float(p): float(q) for p, q in asks if float(q) > 0}
            self.binance.update_book(next_bids, next_asks, ts)

    @staticmethod
    def _binance_aggressor_side(buyer_is_maker) -> str:
        # Binance aggTrade m=true means buyer was maker; aggressive taker sold.
        if buyer_is_maker is True:
            return "sell"
        if buyer_is_maker is False:
            return "buy"
        return "unknown"

    async def _binance_loop(self):
        url = "wss://stream.binance.com:9443/stream?streams=btcusdt@depth20@100ms/btcusdt@aggTrade"
        while self._running:
            try:
                async with websockets.connect(url, ping_interval=20, open_timeout=10, close_timeout=5) as ws:
                    self.binance.update_state(connected=True, last_error=None)
                    async for raw in ws:
                        if not self._running:
                            break
                        envelope = json.loads(raw)
                        msg = envelope.get("data", envelope)
                        stream = str(envelope.get("stream", ""))
                        now = time.time()
                        if "depth20" in stream or ("bids" in msg and "asks" in msg):
                            bids = [(float(p), float(q)) for p, q in msg.get("bids", []) if float(p) > 0 and float(q) > 0]
                            asks = [(float(p), float(q)) for p, q in msg.get("asks", []) if float(p) > 0 and float(q) > 0]
                            if bids and asks and max(p for p, _ in bids) < min(p for p, _ in asks):
                                self.binance.update_book(dict(bids), dict(asks), now)
                        elif "aggTrade" in stream or msg.get("e") == "aggTrade":
                            price, qty = float(msg["p"]), float(msg["q"])
                            if price > 0 and qty > 0:
                                side = self._binance_aggressor_side(msg.get("m"))
                                event_ts = self.binance.parse_exchange_timestamp(msg.get("T"), numeric_unit="milliseconds")
                                dispatch_ts = self.binance.parse_exchange_timestamp(msg.get("E"), numeric_unit="milliseconds")
                                self.binance.ingest_trade(
                                    now, price, qty, side,
                                    event_ts=event_ts, event_source="BINANCE_TRADE_TIME",
                                    dispatch_ts=dispatch_ts, dispatch_source="BINANCE_EVENT_TIME",
                                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.binance.record_failure(f"{type(exc).__name__}: {exc}")
                await asyncio.sleep(1.5)
            else:
                if self._running:
                    self.binance.record_failure("WebSocket closed cleanly; reconnecting")
                    await asyncio.sleep(1.5)

    async def _coinbase_loop(self):
        url = "wss://ws-feed.exchange.coinbase.com"
        subscribe = {"type": "subscribe", "product_ids": ["BTC-USD"], "channels": ["level2_batch", "matches", "heartbeat"]}
        while self._running:
            try:
                async with websockets.connect(url, ping_interval=20, open_timeout=10, close_timeout=5) as ws:
                    await ws.send(json.dumps(subscribe))
                    self.coinbase.clear_book(
                        error="Awaiting Coinbase level2_batch/matches/heartbeat subscription confirmation",
                        connected=False,
                    )
                    subscription_confirmed_at = None
                    confirmed_channels = set()
                    required_channels = {"level2_batch", "matches", "heartbeat"}
                    loop = asyncio.get_running_loop()
                    subscription_started_at = loop.time()
                    while self._running:
                        raw = await asyncio.wait_for(ws.recv(), timeout=7.0)
                        if raw is None:
                            raise RuntimeError("WebSocket closed cleanly; reconnecting")
                        msg = json.loads(raw)
                        now = time.time()
                        self.coinbase.update_state(last_message_ts=now)
                        typ = msg.get("type")
                        if typ == "subscriptions":
                            # Coinbase may acknowledge subscription additions in more than
                            # one message. Accumulate only explicit BTC-USD confirmations;
                            # never mark the venue ready on a partial acknowledgement.
                            confirmed_channels.update(self._coinbase_subscription_channels(msg))
                            missing_channels = sorted(required_channels - confirmed_channels)
                            if missing_channels:
                                self.coinbase.update_state(
                                    connected=False,
                                    last_error="Awaiting Coinbase BTC-USD subscription confirmations: " + ", ".join(missing_channels),
                                )
                            else:
                                self.coinbase.update_state(connected=True, last_error=None)
                                subscription_confirmed_at = loop.time()
                        elif typ == "error":
                            raise RuntimeError(f"Coinbase protocol error: {msg.get('message') or msg}; reason={msg.get('reason') or 'not provided'}")
                        elif typ == "heartbeat" and msg.get("product_id") == "BTC-USD":
                            if self.coinbase.connected and self.coinbase.book_snapshot_ready:
                                self.coinbase.update_state(last_book_health_ts=now)
                        elif typ == "snapshot" and msg.get("product_id") == "BTC-USD":
                            bids, asks = {}, {}
                            for price, qty in msg.get("bids", []):
                                try:
                                    p, q = float(price), float(qty)
                                except (TypeError, ValueError, OverflowError):
                                    continue
                                if math.isfinite(p) and p > 0 and math.isfinite(q) and q > 0:
                                    bids[p] = q
                            for price, qty in msg.get("asks", []):
                                try:
                                    p, q = float(price), float(qty)
                                except (TypeError, ValueError, OverflowError):
                                    continue
                                if math.isfinite(p) and p > 0 and math.isfinite(q) and q > 0:
                                    asks[p] = q
                            if bids and asks and max(bids) < min(asks):
                                self.coinbase.update_book(
                                    bids, asks, now, health_ts=now,
                                    connected=required_channels.issubset(confirmed_channels),
                                )
                            else:
                                self.coinbase.update_state(last_error="Coinbase returned a missing/malformed/crossed BTC-USD snapshot")
                                raise RuntimeError(self.coinbase.last_error)
                        elif typ == "l2update" and msg.get("product_id") == "BTC-USD":
                            current_bids, current_asks, snapshot_ready = self.coinbase.copy_book()
                            if not snapshot_ready:
                                detail = "Received Coinbase l2update before BTC-USD level2 snapshot"
                                self.coinbase.update_state(last_error=detail)
                                raise RuntimeError(detail)
                            next_bids = current_bids
                            next_asks = current_asks
                            valid_changes = 0
                            for change in msg.get("changes", []):
                                if not isinstance(change, (list, tuple)) or len(change) != 3:
                                    continue
                                side, price, qty = change
                                try:
                                    price, qty = float(price), float(qty)
                                except (TypeError, ValueError, OverflowError):
                                    continue
                                normalized_side = str(side or "").lower()
                                if normalized_side not in ("buy", "sell") or not math.isfinite(price) or price <= 0 or not math.isfinite(qty):
                                    continue
                                target = next_bids if normalized_side == "buy" else next_asks
                                if qty <= 0:
                                    target.pop(price, None)
                                else:
                                    target[price] = qty
                                valid_changes += 1
                            if valid_changes:
                                if next_bids and next_asks and max(next_bids) < min(next_asks):
                                    event_ts = self.coinbase.parse_exchange_timestamp(msg.get("time"))
                                    self.coinbase.update_book(
                                        next_bids, next_asks, now, health_ts=now,
                                        connected=required_channels.issubset(confirmed_channels),
                                        event_ts=event_ts, event_source="COINBASE_LEVEL2_BATCH_TIME",
                                    )
                                else:
                                    detail = "Coinbase level2 update produced an invalid/crossed book; awaiting a new snapshot"
                                    self.coinbase.update_state(last_error=detail)
                                    raise RuntimeError(detail)
                        elif typ == "match" and msg.get("product_id") == "BTC-USD":
                            try:
                                p, q = float(msg["price"]), float(msg["size"])
                            except (KeyError, TypeError, ValueError, OverflowError):
                                continue
                            # Coinbase match side is maker-side; invert to aggressor side.
                            aggressor_side = self._coinbase_aggressor_side(msg.get("side"))
                            event_ts = self.coinbase.parse_exchange_timestamp(msg.get("time"))
                            self.coinbase.ingest_trade(now, p, q, aggressor_side, event_ts=event_ts, event_source="COINBASE_MATCH_TIME")
                        if (
                            confirmed_channels
                            and required_channels - confirmed_channels
                            and loop.time() - subscription_started_at > 8.0
                        ):
                            raise RuntimeError(
                                "Coinbase BTC-USD subscription confirmation incomplete; missing "
                                + ", ".join(sorted(required_channels - confirmed_channels))
                            )
                        if (
                            subscription_confirmed_at is not None
                            and not self.coinbase.book_snapshot_ready
                            and loop.time() - subscription_confirmed_at > 8.0
                        ):
                            raise RuntimeError("Coinbase subscription acknowledged but no initial BTC-USD level2 snapshot arrived within 8 seconds")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.coinbase.record_failure(f"{type(exc).__name__}: {exc}", clear_book=True)
                await asyncio.sleep(1.5)
            else:
                if self._running:
                    self.coinbase.record_failure("WebSocket closed cleanly; reconnecting", clear_book=True)
                    await asyncio.sleep(1.5)

    @staticmethod
    def _kraken_checksum_digits(value: Decimal) -> str:
        """Render a Kraken JSON decimal exactly as sent, without exponent notation."""
        if not isinstance(value, Decimal) or not value.is_finite() or value <= 0:
            raise ValueError("Kraken checksum values must be positive finite Decimals")
        return format(value, "f").replace(".", "").lstrip("0")

    @classmethod
    def _kraken_book_checksum(cls, bids: dict, asks: dict, *, checksum_depth: int = 10) -> int:
        """Calculate Kraken v2 CRC32 over top asks (ascending) then bids (descending)."""
        if checksum_depth < 1:
            raise ValueError("Kraken checksum depth must be positive")
        top_asks = sorted(asks.items(), key=lambda item: item[0])[:checksum_depth]
        top_bids = sorted(bids.items(), key=lambda item: item[0], reverse=True)[:checksum_depth]
        payload = "".join(
            cls._kraken_checksum_digits(price) + cls._kraken_checksum_digits(qty)
            for price, qty in [*top_asks, *top_bids]
        )
        return zlib.crc32(payload.encode("ascii")) & 0xFFFFFFFF

    @staticmethod
    def _kraken_apply_book_row(bids: dict, asks: dict, row: dict, *, is_snapshot: bool, depth: int = 10) -> tuple:
        """Apply one Kraken book row in wire order, trim depth, and verify its checksum."""
        if not isinstance(row, dict) or depth < 1:
            raise ValueError("Malformed Kraken book row or depth")
        next_bids = {} if is_snapshot else dict(bids)
        next_asks = {} if is_snapshot else dict(asks)
        for side_key, target in (("bids", next_bids), ("asks", next_asks)):
            levels = row.get(side_key, [])
            if not isinstance(levels, list):
                raise ValueError(f"Malformed Kraken {side_key} levels")
            for level in levels:
                if not isinstance(level, dict):
                    raise ValueError(f"Malformed Kraken {side_key} level")
                price, qty = level.get("price"), level.get("qty")
                if (not isinstance(price, Decimal) or not price.is_finite() or price <= 0
                    or not isinstance(qty, Decimal) or not qty.is_finite() or qty < 0):
                    raise ValueError(f"Invalid Kraken {side_key} price/quantity")
                if is_snapshot and qty == 0:
                    raise ValueError("Kraken snapshot contains a zero-quantity level")
                if qty == 0:
                    target.pop(price, None)
                else:
                    target[price] = qty
        next_bids = dict(sorted(next_bids.items(), key=lambda item: item[0], reverse=True)[:depth])
        next_asks = dict(sorted(next_asks.items(), key=lambda item: item[0])[:depth])
        if not next_bids or not next_asks or max(next_bids) >= min(next_asks):
            raise ValueError("Kraken book is missing a side or is crossed/locked")
        checksum = row.get("checksum")
        if (not isinstance(checksum, Decimal) or not checksum.is_finite()
            or checksum != checksum.to_integral_value() or checksum < 0 or checksum > 0xFFFFFFFF):
            raise ValueError("Kraken book message is missing a valid uint32 checksum")
        actual = MultiExchangeReference._kraken_book_checksum(next_bids, next_asks, checksum_depth=10)
        if actual != int(checksum):
            raise ValueError(f"Kraken book checksum mismatch: expected {int(checksum)}, calculated {actual}")
        return next_bids, next_asks
    async def _kraken_loop(self):
        url = "wss://ws.kraken.com/v2"
        subscribe_book = {
            "method": "subscribe",
            "params": {"channel": "book", "symbol": ["BTC/USD"], "depth": 10},
            "req_id": 1001,
        }
        subscribe_trades = {
            "method": "subscribe",
            "params": {"channel": "trade", "symbol": ["BTC/USD"]},
            "req_id": 1002,
        }
        while self._running:
            try:
                async with websockets.connect(url, ping_interval=20, open_timeout=10, close_timeout=5) as ws:
                    self.kraken.clear_book(
                        error="Awaiting Kraken BTC/USD book subscription and snapshot",
                        connected=False,
                    )
                    self.kraken.update_state(
                        trade_subscription_confirmed=False,
                        trade_subscription_confirmed_ts=0.0,
                        trade_subscription_error=None,
                        trade_messages_received=0,
                    )
                    await ws.send(json.dumps(subscribe_book))
                    await ws.send(json.dumps(subscribe_trades))
                    book_subscribed = False
                    book_subscription_confirmed_at = None
                    # Keep exact exchange decimals for checksum reconstruction.
                    raw_bids = {}
                    raw_asks = {}
                    loop = asyncio.get_running_loop()
                    while self._running:
                        raw = await asyncio.wait_for(ws.recv(), timeout=8.0)
                        if raw is None:
                            raise RuntimeError("WebSocket closed cleanly; reconnecting")
                        # Kraken CRC32 depends on original JSON decimal scale and trailing zeroes.
                        msg = json.loads(raw, parse_float=Decimal, parse_int=Decimal)
                        now = time.time()
                        self.kraken.update_state(last_message_ts=now)
                        if msg.get("method") == "subscribe":
                            result = msg.get("result") if isinstance(msg.get("result"), dict) else {}
                            channel = result.get("channel")
                            if msg.get("success") is False:
                                detail = f"Kraken {channel or 'subscription'} rejected: {msg.get('error') or 'unspecified subscription error'}"
                                if msg.get("req_id") == 1001 or channel == "book":
                                    raise RuntimeError(detail)
                                if msg.get("req_id") == 1002 or channel == "trade":
                                    self.kraken.update_state(
                                        trade_subscription_confirmed=False,
                                        trade_subscription_error=detail,
                                    )
                                continue
                            if msg.get("success") is True and channel == "trade" and result.get("symbol") == "BTC/USD":
                                self.kraken.update_state(
                                    trade_subscription_confirmed=True,
                                    trade_subscription_confirmed_ts=now,
                                    trade_subscription_error=None,
                                )
                            if msg.get("success") is True and channel == "book" and result.get("symbol") == "BTC/USD":
                                book_subscribed = True
                                book_subscription_confirmed_at = loop.time()
                                self.kraken.update_state(connected=True, last_error=None)
                            continue
                        channel = msg.get("channel")
                        if channel == "heartbeat":
                            if self.kraken.connected and self.kraken.book_snapshot_ready:
                                self.kraken.update_state(last_book_health_ts=now)
                            continue
                        data_rows = msg.get("data", [])
                        if not isinstance(data_rows, list):
                            continue
                        if channel == "book":
                            is_snapshot = msg.get("type") == "snapshot"
                            if msg.get("type") not in ("snapshot", "update"):
                                raise RuntimeError("Kraken sent an unsupported book message type")
                            if not is_snapshot and not self.kraken.book_snapshot_ready:
                                raise RuntimeError("Kraken sent a book update before a checksum-verified snapshot")
                            for row in data_rows:
                                if not isinstance(row, dict) or row.get("symbol") != "BTC/USD":
                                    continue
                                try:
                                    next_bids, next_asks = self._kraken_apply_book_row(
                                        raw_bids, raw_asks, row, is_snapshot=is_snapshot, depth=10,
                                    )
                                except (KeyError, TypeError, ValueError, OverflowError) as exc:
                                    detail = f"Kraken BTC/USD book integrity failure: {exc}"
                                    self.kraken.clear_book(error=detail, connected=False)
                                    raise RuntimeError(detail) from exc
                                # Commit only after the exchange checksum validates.
                                raw_bids, raw_asks = next_bids, next_asks
                                event_ts = self.kraken.parse_exchange_timestamp(row.get("timestamp"))
                                self.kraken.update_book(
                                    {float(price): float(qty) for price, qty in raw_bids.items()},
                                    {float(price): float(qty) for price, qty in raw_asks.items()},
                                    now, health_ts=now, event_ts=event_ts,
                                    event_source="KRAKEN_BOOK_TIMESTAMP",
                                )
                        elif channel == "trade":
                            for trade in data_rows:
                                if not isinstance(trade, dict):
                                    continue
                                try:
                                    price, qty = float(trade["price"]), float(trade["qty"])
                                except (KeyError, TypeError, ValueError, OverflowError):
                                    continue
                                event_ts = self.kraken.parse_exchange_timestamp(trade.get("timestamp"))
                                accepted = self.kraken.ingest_trade(
                                    now, price, qty, str(trade.get("side", "")).lower(),
                                    event_ts=event_ts, event_source="KRAKEN_TRADE_TIMESTAMP",
                                )
                                if accepted:
                                    with self.kraken._state_lock:
                                        self.kraken.trade_messages_received += 1
                        if (
                            book_subscription_confirmed_at is not None
                            and not self.kraken.book_snapshot_ready
                            and loop.time() - book_subscription_confirmed_at > 8.0
                        ):
                            raise RuntimeError("Kraken book subscription acknowledged but no initial BTC/USD snapshot arrived within 8 seconds")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.kraken.update_state(
                    trade_subscription_confirmed=False,
                    trade_subscription_confirmed_ts=0.0,
                    trade_subscription_error=f"Connection unavailable: {type(exc).__name__}: {exc}",
                )
                self.kraken.record_failure(f"{type(exc).__name__}: {exc}", clear_book=True)
                await asyncio.sleep(1.5)
            else:
                if self._running:
                    self.kraken.update_state(
                        trade_subscription_confirmed=False,
                        trade_subscription_confirmed_ts=0.0,
                        trade_subscription_error="WebSocket closed cleanly; reconnecting",
                    )
                    self.kraken.record_failure("WebSocket closed cleanly; reconnecting", clear_book=True)
                    await asyncio.sleep(1.5)
    async def _bitstamp_poll_loop(self):
        while self._running:
            try:
                await self._bitstamp_poll_session_loop()
                if self._running:
                    raise RuntimeError("Bitstamp polling session returned unexpectedly")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.bitstamp.record_failure(f"{type(exc).__name__}: {exc}")
                await asyncio.sleep(1.5)

    async def _bitstamp_poll_session_loop(self):
        book_url = "https://www.bitstamp.net/api/v2/order_book/btcusd/?group=1"
        ticker_url = "https://www.bitstamp.net/api/v2/ticker/btcusd/"
        timeout = aiohttp.ClientTimeout(total=4.0, connect=2.0, sock_connect=2.0, sock_read=3.0)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            while self._running:
                try:
                    async def get_json(url):
                        async with session.get(url) as response:
                            response.raise_for_status()
                            return await response.json()

                    # The book determines composite eligibility. A ticker failure
                    # must not discard a successful order-book snapshot.
                    book_result, ticker_result = await asyncio.gather(
                        get_json(book_url), get_json(ticker_url), return_exceptions=True
                    )
                    now = time.time()
                    errors = []

                    if isinstance(book_result, Exception):
                        self.bitstamp.update_state(connected=False)
                        errors.append(f"order_book: {type(book_result).__name__}: {book_result}")
                    elif isinstance(book_result, dict):
                        try:
                            book_event_ts = self._bitstamp_book_event_timestamp(book_result, now=now)
                        except (TypeError, ValueError, OverflowError) as exc:
                            self.bitstamp.clear_book(error=f"order_book: {exc}", connected=False)
                            errors.append(f"order_book: {exc}")
                            book_event_ts = None
                        bids, asks = {}, {}
                        for raw in book_result.get("bids", []):
                            if not isinstance(raw, (list, tuple)) or len(raw) < 2:
                                continue
                            try:
                                price, qty = float(raw[0]), float(raw[1])
                            except (TypeError, ValueError, OverflowError):
                                continue
                            if math.isfinite(price) and price > 0 and math.isfinite(qty) and qty > 0:
                                bids[price] = qty
                        for raw in book_result.get("asks", []):
                            if not isinstance(raw, (list, tuple)) or len(raw) < 2:
                                continue
                            try:
                                price, qty = float(raw[0]), float(raw[1])
                            except (TypeError, ValueError, OverflowError):
                                continue
                            if math.isfinite(price) and price > 0 and math.isfinite(qty) and qty > 0:
                                asks[price] = qty
                        if book_event_ts is not None and bids and asks and max(bids) < min(asks):
                            # Base freshness on the exchange snapshot time, not local receipt time.
                            self.bitstamp.update_book(
                                bids, asks, book_event_ts,
                                event_ts=book_event_ts, event_source="BITSTAMP_BOOK_TIMESTAMP",
                            )
                        elif book_event_ts is not None:
                            self.bitstamp.clear_book(
                                error="order_book: missing, malformed, or crossed BTC/USD book",
                                connected=False,
                            )
                            errors.append("order_book: missing, malformed, or crossed BTC/USD book")
                    else:
                        self.bitstamp.update_state(connected=False)
                        errors.append("order_book: unexpected response type")

                    if isinstance(ticker_result, Exception):
                        errors.append(f"ticker: {type(ticker_result).__name__}: {ticker_result}")
                    elif isinstance(ticker_result, dict):
                        try:
                            last = float(ticker_result.get("last"))
                        except (TypeError, ValueError, OverflowError):
                            last = None
                        if last is not None and math.isfinite(last) and last > 0:
                            # A REST ticker is not an execution stream.
                            self.bitstamp.update_state(last_trade_price=last, last_ticker_ts=now)
                        else:
                            errors.append("ticker: missing/invalid last price")
                    else:
                        errors.append("ticker: unexpected response type")

                    self.bitstamp.update_state(
                        last_message_ts=now,
                        last_error="; ".join(errors) if errors else None,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self.bitstamp.record_failure(f"{type(exc).__name__}: {exc}")
                await asyncio.sleep(2.0)
    @staticmethod
    def _aggregate_trade_flow(venues: List[dict], windows=(15, 60, 180)) -> dict:
        aggregate = {"windows": {}}
        for window in windows:
            buy = sum(v.get("trade_flow", {}).get("windows", {}).get(str(window), {}).get("buy_volume_btc", 0.0) for v in venues)
            sell = sum(v.get("trade_flow", {}).get("windows", {}).get(str(window), {}).get("sell_volume_btc", 0.0) for v in venues)
            unknown = sum(v.get("trade_flow", {}).get("windows", {}).get(str(window), {}).get("unknown_volume_btc", 0.0) for v in venues)
            count = sum(v.get("trade_flow", {}).get("windows", {}).get(str(window), {}).get("trade_count", 0) for v in venues)
            classified = buy + sell
            delta = buy - sell
            source_venues = sorted(
                v.get("venue", "UNKNOWN")
                for v in venues
                if v.get("trade_flow", {}).get("windows", {}).get(str(window), {}).get("classified_volume_btc", 0.0) > 0
            )
            aggregate["windows"][str(window)] = {
                "trade_count": count,
                "source_venues": source_venues,
                "buy_volume_btc": round(buy, 8),
                "sell_volume_btc": round(sell, 8),
                "unknown_volume_btc": round(unknown, 8),
                "delta_btc": round(delta, 8),
                "delta_ratio": round(delta / classified, 6) if classified else None,
                "classified_volume_btc": round(classified, 8),
                "status": "ACTIVE" if classified > 0 else ("UNCLASSIFIED" if unknown > 0 else "QUIET"),
            }
        return aggregate

    def get_snapshot(self, now: Optional[float] = None) -> dict:
        now = time.time() if now is None else now
        venues = [self.coinbase.snapshot(now), self.kraken.snapshot(now), self.bitstamp.snapshot(now), self.binance.snapshot(now)]
        live = [v for v in venues if v["status"] == "LIVE" and v["mid"] is not None]
        usd_live = [v for v in live if v["quote"] == "USD"]
        prices = [v["mid"] for v in usd_live]
        composite = None
        excluded = []
        accepted = []
        if prices:
            sorted_prices = sorted(prices)
            median = sorted_prices[len(sorted_prices) // 2] if len(sorted_prices) % 2 else sum(sorted_prices[len(sorted_prices)//2-1:len(sorted_prices)//2+1]) / 2
            accepted = [v for v in usd_live if abs(v["mid"] - median) / median <= 0.0035]
            # Prevent two venues from both passing a median filter while still
            # disagreeing with each other beyond the intended consensus tolerance.
            if len(accepted) >= 2:
                accepted_prices = [v["mid"] for v in accepted]
                pairwise_spread = (max(accepted_prices) - min(accepted_prices)) / median
                if pairwise_spread > 0.0035:
                    accepted = []
            excluded = [v["venue"] for v in usd_live if v not in accepted]
            weights = [max(1.0, min(v["bid_depth_25bps"] + v["ask_depth_25bps"], 2_000_000.0)) for v in accepted]
            if len(accepted) >= 2:
                composite = sum(v["mid"] * w for v, w in zip(accepted, weights)) / sum(weights)
        accepted_names = {v["venue"] for v in accepted}
        venue_reliability = []
        for venue in venues:
            bid_depth = venue.get("bid_depth_25bps") or 0.0
            ask_depth = venue.get("ask_depth_25bps") or 0.0
            top_bid_usd = (venue.get("bid") or 0.0) * (venue.get("top_bid_qty") or 0.0)
            top_ask_usd = (venue.get("ask") or 0.0) * (venue.get("top_ask_qty") or 0.0)
            venue_reliability.append({
                "venue": venue["venue"],
                "quote": venue["quote"],
                "status": venue["status"],
                "reference_eligible": venue["venue"] in accepted_names,
                "book_health_age_seconds": venue.get("age_seconds"),
                "book_update_age_seconds": venue.get("book_update_age_seconds"),
                "freshness_source": venue.get("freshness_source"),
                "spread_bps": venue.get("spread_bps"),
                "bid_depth_usd_within_25bps": bid_depth,
                "ask_depth_usd_within_25bps": ask_depth,
                "top_bid_depth_share": round(top_bid_usd / bid_depth, 6) if bid_depth > 0 else None,
                "top_ask_depth_share": round(top_ask_usd / ask_depth, 6) if ask_depth > 0 else None,
                "reconnects": venue.get("reconnects", 0),
                "last_error": venue.get("last_error"),
            })
        total_bid_depth = sum(v["bid_depth_25bps"] for v in accepted)
        total_ask_depth = sum(v["ask_depth_25bps"] for v in accepted)
        imbalance = (total_bid_depth - total_ask_depth) / (total_bid_depth + total_ask_depth) if total_bid_depth + total_ask_depth else None
        return {
            "timestamp": now,
            "reference_age_seconds": max((v["age_seconds"] for v in accepted), default=None),
            "reference_timestamp": now - max((v["age_seconds"] for v in accepted), default=0.0) if accepted else None,
            "status": "LIVE" if len(accepted) >= 2 and composite is not None else ("PARTIAL" if usd_live else "UNAVAILABLE"),
            "reference_price": composite,
            "venue_count_live": len(live),
            "usd_venue_count_live": len(usd_live),
            "venue_count_required": 2,
            "included_venues": [v["venue"] for v in accepted],
            "outlier_venues": excluded,
            "venues": venues,
            "venue_reliability": venue_reliability,
            "trade_flow": self._aggregate_trade_flow(venues),
            "consolidated_bid_depth_usd_within_25bps": total_bid_depth,
            "consolidated_ask_depth_usd_within_25bps": total_ask_depth,
            "consolidated_imbalance": imbalance,
            "quality": {
                "eligible": len(accepted) >= 2 and composite is not None,
                "minimum_venues_met": len(accepted) >= 2,
                "freshness_max_seconds": 5.0,
                "agreement_tolerance_pct": 0.35,
                "accepted_venue_count": len(accepted),
                "accepted_venue_spread_bps": round((max(v["mid"] for v in accepted) - min(v["mid"] for v in accepted)) / median * 10000.0, 4) if len(accepted) >= 2 and median > 0 else None,
                "reason": "PASS" if len(accepted) >= 2 and composite is not None else ("INSUFFICIENT_AGREEMENT" if usd_live else "NO_FRESH_USD_VENUES"),
            },
            "benchmark_type": "SYNTHETIC_MULTI_EXCHANGE",
            "method": "Synthetic USD-venue reference: median outlier filter (0.35%), then capped depth-weighted mid-price; not CF Benchmarks BRTI. Cross-venue trade-flow volumes are summed observations and may duplicate activity across venues; they are not unique global volume.",
        }
