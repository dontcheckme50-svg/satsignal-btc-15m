import asyncio, base64, json, logging, math, re, time, random
from collections import deque
from threading import RLock
from datetime import datetime, timezone
from typing import Deque, List, Optional, Tuple
import aiohttp, websockets
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, padding, rsa
from app.config import settings
from app.models import ContractInfo, FeedStatus
from app.multi_exchange import MultiExchangeReference

logger = logging.getLogger(__name__)

def normalize_kalshi_private_key_text(value: str) -> str:
    """Normalize common environment-secret encodings without logging key material."""
    text = value.lstrip("\ufeff").strip()

    # Secret managers may serialize newline escapes more than once.
    for _ in range(4):
        previous = text
        text = (
            text.replace(r"\\r\\n", r"\r\n")
                .replace(r"\\n", r"\n")
                .replace(r"\\r", r"\r")
                .replace(r"\u000d\u000a", r"\r\n")
                .replace(r"\u000a", r"\n")
                .replace(r"\u000d", r"\r")
        )
        if text == previous:
            break

    # Remove repeated matching quote wrappers left by JSON/secret UIs.
    for _ in range(3):
        text = text.strip()
        if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
            text = text[1:-1].strip()
        else:
            break

    text = (
        text.replace(r"\r\n", "\n")
            .replace(r"\n", "\n")
            .replace(r"\r", "\n")
            .replace("\r\n", "\n")
            .replace("\r", "\n")
    ).strip()

    # Some secret stores expose the complete PEM as a base64 string.
    if "-----BEGIN " not in text:
        try:
            decoded = base64.b64decode(text, validate=True).decode("utf-8")
        except Exception:
            decoded = ""
        if "-----BEGIN " in decoded:
            text = decoded.strip()

    # Rebuild PEM line wrapping if a host flattened all line breaks.
    # Preserve traditional encrypted-PEM metadata blocks untouched.
    match = re.fullmatch(
        r"\s*-----BEGIN ([A-Z0-9 ]*PRIVATE KEY)-----\s*(.*?)\s*-----END \1-----\s*",
        text,
        flags=re.DOTALL,
    )
    if match:
        label, body = match.groups()
        if not body.lstrip().startswith(("Proc-Type:", "DEK-Info:")):
            compact_body = re.sub(r"\s+", "", body)
            if (
                compact_body
                and len(compact_body) % 4 == 0
                and re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", compact_body)
            ):
                wrapped = "\n".join(
                    compact_body[index:index + 64]
                    for index in range(0, len(compact_body), 64)
                )
                text = f"-----BEGIN {label}-----\n{wrapped}\n-----END {label}-----\n"

    return text


def _safe_key_input_summary(source: str, raw: str, normalized: str) -> str:
    """Return key-format diagnostics only; never include secret content."""
    raw_header = bool(re.search(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----", raw))
    raw_footer = bool(re.search(r"-----END [A-Z0-9 ]*PRIVATE KEY-----", raw))
    norm_header = bool(re.search(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----", normalized))
    norm_footer = bool(re.search(r"-----END [A-Z0-9 ]*PRIVATE KEY-----", normalized))
    raw_newlines = raw.count(chr(10)) + raw.count(chr(13))
    escaped_newlines = raw.count("\\n") + raw.count("\\r")
    return (
        f"{source}: chars={len(raw)}, raw_header={raw_header}, raw_footer={raw_footer}, "
        f"normalized_header={norm_header}, normalized_footer={norm_footer}, "
        f"raw_newlines={raw_newlines}, escaped_newlines={escaped_newlines}, "
        f"normalized_lines={len(normalized.splitlines())}"
    )


def iso_now(ts: Optional[float] = None) -> str:
    t = ts if ts is not None else time.time()
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def safe_age_seconds(timestamp: Optional[float], now: Optional[float] = None) -> Optional[float]:
    """Return a non-negative age in seconds, or None when no valid timestamp exists."""
    if timestamp is None:
        return None
    try:
        ts = float(timestamp)
        current = time.time() if now is None else float(now)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(ts) or ts <= 0 or not math.isfinite(current) or ts > current + 0.5:
        return None
    return max(0.0, current - ts)

class MarketDataHub:
    # Keep silent-stream recovery aligned with the five-second feed freshness gate.
    KALSHI_TICKER_IDLE_TIMEOUT_SECONDS = 20.0
    BRTI_TICK_IDLE_TIMEOUT_SECONDS = 20.0

    def __init__(self):
        self.live_price: Optional[float] = None
        self.active_spot_source: str = "NONE"
        self.last_spot_ts: float = 0.0
        # The orchestrator evaluates in a worker thread while async feed tasks mutate these buffers.
        # Guard every mutation and snapshot so deque iteration cannot race with append/clear.
        self._history_lock = RLock()
        self.trades: Deque[Tuple[float, float, float, bool]] = deque(maxlen=50000)
        # CVD is complete only when one uninterrupted trade stream has been
        # connected since before the active contract opened. A process restart
        # or Binance/Coinbase reconnect makes the current contract's CVD partial.
        self.trade_stream_source: str = "NONE"
        self.trade_stream_connected_since_ts: Optional[float] = None
        self.trade_stream_integrity_ok: bool = False
        self._last_binance_aggregate_trade_id: Optional[int] = None
        self._first_binance_aggregate_trade_ts: Optional[float] = None
        self.trade_stream_baseline_ts: Optional[float] = None
        self.active_spot_source_since_ts: Optional[float] = None
        self.bars_1s: Deque[Tuple[int, float, float]] = deque(maxlen=3600)
        self._current_sec: int = 0
        self._current_sec_vol: float = 0.0
        self._current_sec_last_price: Optional[float] = None
        self.bids: List[Tuple[float, float]] = []
        self.asks: List[Tuple[float, float]] = []
        self.last_book_ts: float = 0.0
        # Track which venue supplied the latest order book so the orchestrator
        # can reject book data that does not match the active spot feed.
        self.last_book_source: str = "NONE"
        self.kalshi_contract: Optional[ContractInfo] = None
        self.last_kalshi_ts: float = 0.0  # Latest quote snapshot/ticker source timestamp.
        self.last_kalshi_contract_ts: float = 0.0  # Latest official market/strike refresh receipt time.
        self.last_kalshi_ws_heartbeat_ts: float = 0.0
        self.kalshi_status_detail: str = "Initializing..."
        self.official_brti_price: Optional[float] = None
        self.last_brti_ts: float = 0.0  # Official source timestamp, not local receipt time.
        self.last_brti_received_ts: float = 0.0  # Local wall-clock time when the source tick was accepted.
        # Timestamped official BRTI-only history; never populated from spot proxies.
        self.brti_history: Deque[Tuple[float, float]] = deque(maxlen=12000)
        self.brti_status: str = "UNAVAILABLE"
        self.brti_detail: str = "No Kalshi/CFB BRTI entitlement configured"
        self.brti_rest_detail: str = "REST fallback has not attempted a request"
        self._running = False
        self._tasks = []
        self._private_key = self._load_kalshi_key()
        self.multi_exchange = MultiExchangeReference()
        self._feed_runtime = {
            name: {"state": "STOPPED", "restart_count": 0, "last_error": None, "started_ts": None}
            for name in ("Spot Feed Worker", "Kalshi Feed Worker", "Kalshi Ticker WebSocket Worker", "BRTI Feed Worker", "BRTI REST Fallback Worker", "Multi-Exchange Worker")
        }
        self._last_brti_value = None
        self._last_brti_source_ts = None
        self._settlement_diagnostics_lock = RLock()
        self._settlement_diagnostics = {
            "attempts": 0,
            "verified": 0,
            "unresolved": 0,
            "errors": 0,
            "last_attempt_ts": None,
            "last_ticker": None,
            "last_http_status": None,
            "last_market_status": None,
            "last_market_result": None,
            "last_reason": "NEVER_ATTEMPTED",
            "last_error": None,
        }
        self._spot_diagnostics_lock = RLock()
        self._spot_diagnostics = {
            "active_stream": "NONE",
            "binance_attempts": 0,
            "coinbase_attempts": 0,
            "binance_failures": 0,
            "coinbase_failures": 0,
            "source_switches": 0,
            "last_switch_ts": None,
            "last_binance_error": None,
            "last_coinbase_error": None,
            "last_attempt_duration_seconds": None,
            "binance_backoff_seconds": 0.0,
            "coinbase_backoff_seconds": 0.0,
            "spot_retry_in_seconds": 0.0,
            "last_valid_binance_trade_ts": None,
            "binance_subscription_acknowledged": False,
            "binance_subscription_streams": [],
            "binance_listed_subscription_streams": [],
            "binance_agg_trade_frames_received": 0,
            "binance_depth_frames_received": 0,
            "binance_last_agg_trade_frame_received_ts": None,
            "binance_last_agg_trade_frame_type": None,
            "binance_last_agg_trade_payload_keys": [],
            "binance_last_depth_frame_received_ts": None,
            "binance_last_depth_frame_type": None,
            "binance_last_depth_payload_keys": [],
            "binance_frames_received": 0,
            "binance_last_frame_type": None,
            "binance_last_stream": None,
            "binance_last_payload_keys": [],
            "binance_rejected_trade_count": 0,
            "coinbase_subscription_ack_channels": [],
            "coinbase_subscription_pending_channels": ["level2_batch", "matches", "heartbeat"],
            "coinbase_last_protocol_error": None,
            "binance_book_bid_levels": 0,
            "binance_book_ask_levels": 0,
            "last_valid_binance_book_ts": None,
            "last_valid_coinbase_trade_ts": None,
            "coinbase_last_heartbeat_ts": None,
            "coinbase_last_heartbeat_sequence": None,
            "coinbase_last_trade_id": None,
            "coinbase_last_match_received_ts": None,
            "coinbase_trade_gap_count": 0,
            "coinbase_last_trade_gap": None,
            "coinbase_level2_snapshot_ts": None,
            "coinbase_last_snapshot_rejection": None,
            "coinbase_level2_bid_levels": 0,
            "coinbase_level2_ask_levels": 0,
            "coinbase_level2_update_count": 0,
            "coinbase_rejected_trade_count": 0,
        }

    def _update_settlement_diagnostics(self, **values) -> None:
        with self._settlement_diagnostics_lock:
            if values.pop("_attempt", False):
                self._settlement_diagnostics["attempts"] += 1
            if values.pop("_verified", False):
                self._settlement_diagnostics["verified"] += 1
            if values.pop("_unresolved", False):
                self._settlement_diagnostics["unresolved"] += 1
            if values.pop("_error", False):
                self._settlement_diagnostics["errors"] += 1
            self._settlement_diagnostics.update(values)

    def get_settlement_diagnostics(self) -> dict:
        with self._settlement_diagnostics_lock:
            return dict(self._settlement_diagnostics)

    def _update_spot_diagnostics(self, **values) -> None:
        with self._spot_diagnostics_lock:
            self._spot_diagnostics.update(values)

    def _spot_diagnostics_snapshot(self) -> dict:
        with self._spot_diagnostics_lock:
            return dict(self._spot_diagnostics)

    def snapshot_trade_history(self):
        with self._history_lock:
            return list(self.trades)

    def snapshot_bar_history(self):
        with self._history_lock:
            return list(self.bars_1s)

    def snapshot_brti_history(self):
        with self._history_lock:
            return list(self.brti_history)

    def snapshot_market_state(self) -> dict:
        """Capture one internally consistent view of mutable market inputs."""
        with self._history_lock:
            return {
                "live_price": self.live_price,
                "active_spot_source": self.active_spot_source,
                "last_spot_ts": self.last_spot_ts,
                "trades": list(self.trades),
                "bars_1s": list(self.bars_1s),
                "brti_history": list(self.brti_history),
                "bids": list(self.bids),
                "asks": list(self.asks),
                "last_book_ts": self.last_book_ts,
                "last_book_source": self.last_book_source,
                "kalshi_contract": self.kalshi_contract,
                "last_kalshi_ts": self.last_kalshi_ts,
                "last_kalshi_contract_ts": self.last_kalshi_contract_ts,
                "last_kalshi_ws_heartbeat_ts": self.last_kalshi_ws_heartbeat_ts,
                "official_brti_price": self.official_brti_price,
                "last_brti_ts": self.last_brti_ts,
                "last_brti_received_ts": self.last_brti_received_ts,
                "brti_status": self.brti_status,
                "trade_stream_source": self.trade_stream_source,
                "trade_stream_connected_since_ts": self.trade_stream_connected_since_ts,
                "trade_stream_integrity_ok": self.trade_stream_integrity_ok,
                "last_binance_aggregate_trade_id": self._last_binance_aggregate_trade_id,
                "active_spot_source_since_ts": self.active_spot_source_since_ts,
                "first_binance_aggregate_trade_ts": self._first_binance_aggregate_trade_ts,
                "trade_stream_baseline_ts": self.trade_stream_baseline_ts,
            }

    def snapshot_runtime_health(self) -> dict:
        """Return health inputs without copying retained market histories or book levels."""
        with self._history_lock:
            latest_trade_ts = self.trades[-1][0] if self.trades else None
            latest_trade_bar_ts = self.bars_1s[-1][0] if self.bars_1s else None
            return {
                "active_spot_source": self.active_spot_source,
                "last_spot_ts": self.last_spot_ts,
                "latest_trade_ts": latest_trade_ts,
                "latest_trade_bar_ts": latest_trade_bar_ts,
                "last_book_ts": self.last_book_ts,
                "last_book_source": self.last_book_source,
                "last_kalshi_ts": self.last_kalshi_ts,
                "last_brti_ts": self.last_brti_ts,
                "brti_status": self.brti_status,
                "official_brti_price": self.official_brti_price,
                "trade_stream_source": self.trade_stream_source,
                "trade_stream_integrity_ok": self.trade_stream_integrity_ok,
                "bid_levels": len(self.bids),
                "ask_levels": len(self.asks),
            }

    def _record_official_brti_tick(self, value: float, source_ts: float) -> None:
        value, source_ts = float(value), float(source_ts)
        if not math.isfinite(value) or value <= 0 or not math.isfinite(source_ts) or source_ts <= 0:
            return
        with self._history_lock:
            if self.brti_history and source_ts <= self.brti_history[-1][0]:
                return
            self.brti_history.append((source_ts, value))

    def _load_kalshi_key(self):
        """Load a Kalshi RSA or Ed25519 key from either supported secret source.

        Prefer KALSHI_PRIVATE_KEY when valid, but fall back to
        KALSHI_PRIVATE_KEY_PATH if the inline value is absent or malformed.
        This is important when a stale/placeholder inline secret coexists with
        a valid mounted PEM file.
        """
        if not settings.kalshi_key_id:
            self.brti_detail = "KALSHI_KEY_ID is not configured"
            return None

        candidates = []
        direct_value = settings.kalshi_private_key
        if isinstance(direct_value, str) and direct_value.strip():
            normalized = normalize_kalshi_private_key_text(direct_value)
            candidates.append(("KALSHI_PRIVATE_KEY", normalized.encode("utf-8")))

        key_path = settings.kalshi_private_key_path
        if isinstance(key_path, str) and key_path.strip():
            try:
                with open(key_path.strip(), "rb") as key_file:
                    candidates.append(("KALSHI_PRIVATE_KEY_PATH", key_file.read()))
            except Exception as exc:
                candidates.append((
                    "KALSHI_PRIVATE_KEY_PATH",
                    None,
                ))
                path_error = f"{type(exc).__name__}: {exc}"
            else:
                path_error = None
        else:
            path_error = None

        if not candidates:
            self.brti_detail = (
                "Kalshi private key is not configured; set KALSHI_PRIVATE_KEY "
                "or KALSHI_PRIVATE_KEY_PATH"
            )
            return None

        errors = []
        if path_error:
            errors.append(f"KALSHI_PRIVATE_KEY_PATH: {path_error}")

        for source, pem_data in candidates:
            if pem_data is None:
                continue
            try:
                if b"-----BEGIN OPENSSH PRIVATE KEY-----" in pem_data:
                    key = serialization.load_ssh_private_key(pem_data, password=None)
                else:
                    key = serialization.load_pem_private_key(pem_data, password=None)
                if not isinstance(key, (ed25519.Ed25519PrivateKey, rsa.RSAPrivateKey)):
                    raise TypeError("unsupported key type; expected Ed25519 or RSA")
                self.brti_detail = f"Kalshi private key loaded from {source}"
                return key
            except Exception as exc:
                # Do not include key material in diagnostics. Source and parser
                # error are sufficient to diagnose format/algorithm failures.
                raw_value = direct_value if source == "KALSHI_PRIVATE_KEY" else ""
                summary = (
                    _safe_key_input_summary(source, raw_value, normalized)
                    if raw_value else source
                )
                # Parser diagnostics disclose only structure, never key bytes.
                errors.append(f"{summary}: {type(exc).__name__}: {str(exc)[:180]}")

        self.brti_detail = "Kalshi private key could not be loaded: " + " | ".join(errors)
        return None

    def sign_kalshi(self, ts_ms: str, method: str, path: str) -> str:
        msg = f"{ts_ms}{method.upper()}{path.split('?')[0]}".encode("utf-8")
        if isinstance(self._private_key, ed25519.Ed25519PrivateKey):
            sig = self._private_key.sign(msg)
        else:
            sig = self._private_key.sign(msg, padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH), hashes.SHA256())
        return base64.b64encode(sig).decode("utf-8")

    def mark_trade_stream_connected(self, source: str, now: Optional[float] = None) -> None:
        with self._history_lock:
            self.trade_stream_source = str(source or "NONE")
            self.trade_stream_connected_since_ts = time.time() if now is None else float(now)
            # Binance IDs are validated from the first aggregate-trade frame;
            # Coinbase stays unverified until its initial last_match/heartbeat baseline.
            self.trade_stream_integrity_ok = self.trade_stream_source == "BINANCE_SPOT"
            self.trade_stream_baseline_ts = None
            self._last_binance_aggregate_trade_id = None
            self._first_binance_aggregate_trade_ts = None

    def mark_trade_stream_baseline_verified(self, source: str, baseline_ts: Optional[float] = None) -> bool:
        """Mark a source continuous only after its sequence baseline is received."""
        try:
            candidate = time.time() if baseline_ts is None else float(baseline_ts)
        except (TypeError, ValueError, OverflowError):
            return False
        if not math.isfinite(candidate) or candidate <= 0:
            return False
        with self._history_lock:
            if self.trade_stream_source != source or self.trade_stream_connected_since_ts is None:
                return False
            if self.trade_stream_baseline_ts is None:
                self.trade_stream_baseline_ts = candidate
            self.trade_stream_integrity_ok = True
            return True

    def mark_trade_stream_incomplete(self, source: str) -> None:
        with self._history_lock:
            if self.trade_stream_source == source:
                self.trade_stream_integrity_ok = False

    def observe_binance_aggregate_trade_id(self, trade_id, trade_ts: Optional[float] = None) -> bool:
        with self._history_lock:
            if isinstance(trade_id, bool) or not isinstance(trade_id, int) or trade_id < 0:
                self.mark_trade_stream_incomplete("BINANCE_SPOT")
                return False
            previous = self._last_binance_aggregate_trade_id
            if previous is not None and trade_id != previous + 1:
                self.mark_trade_stream_incomplete("BINANCE_SPOT")
            self._last_binance_aggregate_trade_id = trade_id
            if self._first_binance_aggregate_trade_ts is None and trade_ts is not None:
                try:
                    candidate = float(trade_ts)
                except (TypeError, ValueError, OverflowError):
                    candidate = None
                if candidate is not None and math.isfinite(candidate) and candidate > 0:
                    self._first_binance_aggregate_trade_ts = candidate
                    self.trade_stream_baseline_ts = candidate
            return self.trade_stream_integrity_ok

    def mark_trade_stream_disconnected(self, source: str) -> None:
        with self._history_lock:
            if self.trade_stream_source == source:
                self.trade_stream_source = "NONE"
                self.trade_stream_connected_since_ts = None
                self.trade_stream_integrity_ok = False
                self._last_binance_aggregate_trade_id = None
                self._first_binance_aggregate_trade_ts = None
                self.trade_stream_baseline_ts = None

    def is_trade_flow_window_complete(
        self, window_seconds: float = 60.0, now: Optional[float] = None,
        market_state: Optional[dict] = None,
    ) -> bool:
        """Whether aggressor-flow samples cover an uninterrupted, fresh Binance window."""
        try:
            current = time.time() if now is None else float(now)
            duration = float(window_seconds)
        except (TypeError, ValueError, OverflowError):
            return False
        if not math.isfinite(current) or not math.isfinite(duration) or duration <= 0:
            return False
        window_start = current - duration
        state = market_state if market_state is not None else self.snapshot_market_state()
        trades = state["trades"]
        connected_since = state["trade_stream_connected_since_ts"]
        source_since = state["active_spot_source_since_ts"]
        first_trade_ts = state["first_binance_aggregate_trade_ts"]
        if (
            state["trade_stream_source"] != "BINANCE_SPOT"
            or state["active_spot_source"] != "BINANCE_SPOT"
            or not state["trade_stream_integrity_ok"]
            or state["last_binance_aggregate_trade_id"] is None
            or first_trade_ts is None
            or not math.isfinite(float(first_trade_ts))
            or float(first_trade_ts) > window_start
            or connected_since is None
            or not math.isfinite(float(connected_since))
            or float(connected_since) > window_start
            or source_since is None
            or not math.isfinite(float(source_since))
            or float(source_since) > window_start
        ):
            return False
        spot_age = safe_age_seconds(state["last_spot_ts"], current)
        if spot_age is None or not 0.0 <= spot_age <= settings.stale_feed_threshold_sec:
            return False
        if (
            self.trades.maxlen is not None
            and len(trades) >= self.trades.maxlen
            and trades
            and trades[0][0] > window_start
        ):
            return False
        return True

    def is_contract_cvd_history_complete(
        self, contract_open_ts: float, now: Optional[float] = None,
        market_state: Optional[dict] = None,
    ) -> bool:
        """Whether the in-memory trade tape can represent the full active-contract CVD."""
        try:
            opened = float(contract_open_ts)
            current = time.time() if now is None else float(now)
        except (TypeError, ValueError, OverflowError):
            return False
        if not math.isfinite(opened) or opened <= 0 or not math.isfinite(current):
            return False
        state = market_state if market_state is not None else self.snapshot_market_state()
        trades = state["trades"]
        connected_since = state["trade_stream_connected_since_ts"]
        source_since = state["active_spot_source_since_ts"]
        first_trade_ts = state["first_binance_aggregate_trade_ts"]
        baseline_ts = state.get("trade_stream_baseline_ts")
        required_baseline_ts = first_trade_ts if state["trade_stream_source"] == "BINANCE_SPOT" else baseline_ts
        if (
            connected_since is None
            or not math.isfinite(float(connected_since))
            or float(connected_since) > opened
            or not state["trade_stream_integrity_ok"]
            or state["trade_stream_source"] != state["active_spot_source"]
            or source_since is None
            or not math.isfinite(float(source_since))
            or float(source_since) > opened
            or required_baseline_ts is None
            or not math.isfinite(float(required_baseline_ts))
            or float(required_baseline_ts) > opened
        ):
            return False
        spot_age = safe_age_seconds(state["last_spot_ts"], current)
        if spot_age is None or spot_age > settings.stale_feed_threshold_sec:
            return False
        if (
            self.trades.maxlen is not None
            and len(trades) >= self.trades.maxlen
            and trades
            and trades[0][0] > opened
        ):
            return False
        return True

    def ingest_trade(self, ts: float, price: float, qty: float, is_buyer_maker: bool, source: str) -> bool:
        """Accept and publish a trade atomically with its source and candle state."""
        try:
            ts, price, qty = float(ts), float(price), float(qty)
        except (TypeError, ValueError, OverflowError):
            return False
        now = time.time()
        if (not all(math.isfinite(v) for v in (ts, price, qty)) or ts <= 0 or price <= 0 or qty <= 0
                or ts > now + 0.5 or not isinstance(is_buyer_maker, bool)):
            return False
        source = str(source or "UNKNOWN")
        sec = int(ts)
        with self._history_lock:
            source_changed = source != self.active_spot_source
            if source == self.active_spot_source and self.last_spot_ts and ts < self.last_spot_ts:
                return False
            if source_changed:
                self.trades.clear()
                self.bars_1s.clear()
                # An order book belongs to the feed source that produced it.
                # Never carry Binance depth forward as if it represented the
                # Coinbase fallback (or vice versa) during a source handoff.
                if self.last_book_source != source:
                    self.bids.clear()
                    self.asks.clear()
                    self.last_book_ts = 0.0
                    self.last_book_source = None
                self._current_sec = 0
                self._current_sec_vol = 0.0
                self._current_sec_last_price = None
                self.active_spot_source_since_ts = ts
            if sec < self._current_sec and not source_changed:
                return False
            self.live_price = price
            self.last_spot_ts = ts
            self.active_spot_source = source
            self.trades.append((ts, price, qty, is_buyer_maker))
            if self._current_sec == 0:
                self._current_sec = sec
                self._current_sec_last_price = price
                self._current_sec_vol = qty
            elif sec > self._current_sec:
                self.bars_1s.append((self._current_sec, self._current_sec_last_price, self._current_sec_vol))
                self._current_sec = sec
                self._current_sec_last_price = price
                self._current_sec_vol = qty
            elif sec == self._current_sec:
                self._current_sec_last_price = price
                self._current_sec_vol += qty
            else:
                return True
        return True

    def ingest_book(
        self,
        ts: float,
        bids: List[Tuple[float, float]],
        asks: List[Tuple[float, float]],
        source: Optional[str] = None,
    ) -> bool:
        try:
            ts = float(ts)
            parsed_bids = [(float(p), float(q)) for p, q in bids]
            parsed_asks = [(float(p), float(q)) for p, q in asks]
        except (TypeError, ValueError, OverflowError):
            return False
        now = time.time()
        if not math.isfinite(ts) or ts <= 0 or ts > now + 0.5 or not parsed_bids or not parsed_asks:
            return False
        if any(not math.isfinite(p) or not math.isfinite(q) or p <= 0 or q <= 0 for p, q in parsed_bids + parsed_asks):
            return False
        bids_sorted = sorted(parsed_bids, key=lambda x: x[0], reverse=True)[:20]
        asks_sorted = sorted(parsed_asks, key=lambda x: x[0])[:20]
        if bids_sorted[0][0] >= asks_sorted[0][0]:
            return False
        with self._history_lock:
            resolved_source = str(source or self.active_spot_source or "UNKNOWN")
            if resolved_source == self.last_book_source and self.last_book_ts and ts < self.last_book_ts:
                return False
            self.bids = bids_sorted
            self.asks = asks_sorted
            self.last_book_ts = ts
            self.last_book_source = resolved_source
        return True

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        workers = [
            ("Spot Feed Worker", self._spot_stream_loop),
            ("Kalshi Feed Worker", self._kalshi_market_loop),
        ]
        if self._private_key and settings.kalshi_key_id:
            workers.append(("Kalshi Ticker WebSocket Worker", self._kalshi_ticker_websocket_loop))
            workers.append(("BRTI Feed Worker", self._brti_websocket_loop))
            workers.append(("BRTI REST Fallback Worker", self._brti_rest_fallback_loop))
        workers.append(("Multi-Exchange Worker", self._run_multi_exchange_worker))
        self._tasks = [
            asyncio.create_task(self._run_supervised_feed(name, worker), name=name)
            for name, worker in workers
        ]

    async def stop(self) -> None:
        self._running = False
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        try:
            await self.multi_exchange.stop()
        except Exception:
            pass

    async def _run_multi_exchange_worker(self) -> None:
        await self.multi_exchange.start()
        try:
            while self._running:
                await asyncio.sleep(1.0)
        finally:
            await self.multi_exchange.stop()

    async def _run_supervised_feed(self, name: str, worker, retry_delay: float = 1.5) -> None:
        runtime = self._feed_runtime.setdefault(name, {"state": "STOPPED", "restart_count": 0, "last_error": None, "started_ts": None})
        while self._running:
            runtime["state"] = "RUNNING"
            runtime["started_ts"] = time.time()
            try:
                await worker()
                if self._running:
                    runtime["state"] = "RESTARTING"
                    runtime["last_error"] = "Worker returned unexpectedly"
                    runtime["restart_count"] += 1
                    await asyncio.sleep(retry_delay)
                else:
                    runtime["state"] = "STOPPED"
                    return
            except asyncio.CancelledError:
                runtime["state"] = "STOPPED"
                raise
            except Exception as exc:
                runtime["last_error"] = f"{type(exc).__name__}: {exc}"
                runtime["restart_count"] += 1
                runtime["state"] = "RESTARTING" if self._running else "STOPPED"
                if self._running:
                    await asyncio.sleep(retry_delay)
        runtime["state"] = "STOPPED"

    @staticmethod
    def _parse_exchange_timestamp(value, fallback: Optional[float] = None) -> Optional[float]:
        if value is None or value == "":
            return fallback
        try:
            if isinstance(value, (int, float)) or (isinstance(value, str) and value.strip().replace(".", "", 1).isdigit()):
                number = float(value)
                if not math.isfinite(number) or number <= 0:
                    return fallback
                return number / 1000.0 if number > 100_000_000_000 else number
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            result = parsed.timestamp()
            return result if math.isfinite(result) and result > 0 else fallback
        except (TypeError, ValueError, OverflowError):
            return fallback

    @staticmethod
    def _coinbase_is_buyer_maker(side):
        # The Exchange "match" message's side is the maker side.
        normalized = str(side or "").strip().lower()
        if normalized == "buy":
            return True
        if normalized == "sell":
            return False
        return None

    @staticmethod
    def _coinbase_positive_int(value) -> Optional[int]:
        """Parse a positive integer identifier without accepting booleans/floats."""
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value if value > 0 else None
        if isinstance(value, str) and value.isdigit():
            parsed = int(value)
            return parsed if parsed > 0 else None
        return None

    @classmethod
    def _coinbase_trade_id(cls, message) -> Optional[int]:
        if not isinstance(message, dict) or message.get("type") not in {"match", "last_match"}:
            return None
        return cls._coinbase_positive_int(message.get("trade_id"))

    @staticmethod
    def _coinbase_trade_id_status(previous: Optional[int], current: int) -> str:
        if previous is None:
            return "BASELINE"
        if current <= previous:
            return "DUPLICATE"
        if current == previous + 1:
            return "NEXT"
        return "GAP"

    @staticmethod
    def _coinbase_heartbeat_gap_state(
        last_match_trade_id: Optional[int],
        heartbeat_trade_id: int,
        pending_heartbeat_trade_id: Optional[int],
    ):
        """Allow one heartbeat for cross-channel delivery; fail on a persistent gap."""
        if last_match_trade_id is None:
            return None, False
        # The trade and heartbeat channels can be delivered out of order.
        # If the match stream has caught up to this heartbeat (or passed it),
        # there is no outstanding gap to confirm.
        if heartbeat_trade_id <= last_match_trade_id:
            return None, False
        # A prior heartbeat's lead is resolved once matches reach its trade ID.
        # A newer heartbeat may then establish a fresh one-heartbeat grace window.
        if (
            pending_heartbeat_trade_id is None
            or last_match_trade_id >= pending_heartbeat_trade_id
        ):
            return heartbeat_trade_id, False
        # The previous heartbeat was still ahead of the match stream when this
        # heartbeat arrived: the missing trade is now confirmed.
        return pending_heartbeat_trade_id, True

    @classmethod
    def _coinbase_heartbeat_state(cls, message):
        if not isinstance(message, dict) or message.get("type") != "heartbeat":
            return None
        sequence = cls._coinbase_positive_int(message.get("sequence"))
        last_trade_id = cls._coinbase_positive_int(message.get("last_trade_id"))
        if sequence is None or last_trade_id is None:
            return None
        return sequence, last_trade_id

    @classmethod
    def _parse_coinbase_match(cls, msg, now: Optional[float] = None):
        if not isinstance(msg, dict) or msg.get("type") != "match":
            return None
        buyer_is_maker = cls._coinbase_is_buyer_maker(msg.get("side"))
        if buyer_is_maker is None:
            return None
        current = time.time() if now is None else float(now)
        try:
            price, qty = float(msg["price"]), float(msg["size"])
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
        ts = cls._parse_exchange_timestamp(msg.get("time"))
        if (
            ts is None or not math.isfinite(ts) or ts <= 0
            or ts > current + 0.5 or current - ts > 10.0
            or not math.isfinite(price) or price <= 0
            or not math.isfinite(qty) or qty <= 0
        ):
            return None
        return ts, price, qty, buyer_is_maker

    @classmethod
    def _parse_binance_agg_trade(cls, data, now: Optional[float] = None):
        if not isinstance(data, dict) or not isinstance(data.get("m"), bool):
            return None
        current = time.time() if now is None else float(now)
        try:
            price, qty = float(data["p"]), float(data["q"])
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
        # Binance's aggTrade schema provides T as the actual trade time and
        # E as the event-publication time. Do not substitute E for T when
        # assigning a trade to a contract or calculating contract flow.
        if "T" not in data:
            return None
        if isinstance(data.get("a"), bool) or not isinstance(data.get("a"), int):
            return None
        ts = cls._parse_exchange_timestamp(data.get("T"))
        if (
            ts is None or not math.isfinite(ts) or ts <= 0
            or ts > current + 0.5 or current - ts > 10.0
            or not math.isfinite(price) or price <= 0
            or not math.isfinite(qty) or qty <= 0
        ):
            return None
        return ts, price, qty, data["m"]

    @classmethod
    def _parse_binance_depth(
        cls, data, received_at: Optional[float] = None
    ):
        """Parse Binance partial depth snapshots.

        Binance's partial-book stream (the configured @depth20 stream) carries
        lastUpdateId, bids, and asks, but no exchange event timestamp. For that
        payload only, use the local WebSocket receive time as the freshness
        timestamp. If an exchange E/T timestamp is present, validate and use
        it instead; never replace a malformed supplied timestamp with receipt
        time.
        """
        if not isinstance(data, dict):
            return None
        raw_timestamp = data.get("E", data.get("T"))
        if raw_timestamp is None:
            update_id = data.get("lastUpdateId")
            if (
                isinstance(update_id, bool)
                or not isinstance(update_id, int)
                or update_id < 0
            ):
                return None
            ts = cls._parse_exchange_timestamp(received_at)
        else:
            ts = cls._parse_exchange_timestamp(raw_timestamp)
        if ts is None:
            return None
        try:
            bids = [(float(price), float(size)) for price, size in data["bids"]]
            asks = [(float(price), float(size)) for price, size in data["asks"]]
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
        if not bids or not asks:
            return None
        values = [v for level in bids + asks for v in level]
        if not all(math.isfinite(v) and v > 0 for v in values):
            return None
        if max(price for price, _ in bids) >= min(price for price, _ in asks):
            return None
        return ts, bids, asks

    @staticmethod
    def _coinbase_ticker_book(msg):
        try:
            bid, ask = float(msg["best_bid"]), float(msg["best_ask"])
            bid_size, ask_size = float(msg["best_bid_size"]), float(msg["best_ask_size"])
            values = (bid, ask, bid_size, ask_size)
            if not all(math.isfinite(v) and v > 0 for v in values) or bid >= ask:
                return None
            return ([(bid, bid_size)], [(ask, ask_size)])
        except (KeyError, TypeError, ValueError, OverflowError):
            return None

    @staticmethod
    def _parse_brti_value(value):
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return number if math.isfinite(number) and number > 0 else None

    @classmethod
    def _parse_brti_payload(cls, payload, now: Optional[float] = None):
        now = time.time() if now is None else float(now)
        if not isinstance(payload, dict):
            return None
        data = payload.get("data", payload)
        if isinstance(data, dict) and "payload" in data:
            data = data["payload"]
        rows = data if isinstance(data, list) else [data] if isinstance(data, dict) else []
        for item in reversed(rows):
            if not isinstance(item, dict) or item.get("repeatOfPreviousValue") is True:
                continue
            value = cls._parse_brti_value(item.get("value"))
            ts = cls._parse_exchange_timestamp(item.get("time", item.get("timestamp")))
            if value is None or ts is None or ts > now + 0.5 or now - ts > 10.0:
                continue
            return value, ts
        return None

    @classmethod
    def _parse_brti_latest_values_payload(
        cls, payload, now: Optional[float] = None
    ):
        """Parse Kalshi's compact CF Benchmarks latest_values passthrough response."""
        now = time.time() if now is None else float(now)
        if not isinstance(payload, dict):
            return None
        data = payload.get("data", payload)
        if not isinstance(data, dict):
            return None
        if data.get("error"):
            return None
        body = data.get("payload", data)
        if not isinstance(body, dict):
            return None
        latest_values = body.get("latest_values")
        if not isinstance(latest_values, dict):
            return None
        item = latest_values.get("BRTI")
        if not isinstance(item, dict) or item.get("repeatOfPreviousValue") is True:
            return None
        value = cls._parse_brti_value(item.get("value"))
        source_ts = cls._parse_exchange_timestamp(item.get("time"))
        if (
            value is None
            or source_ts is None
            or source_ts > now + 0.5
            or now - source_ts > 10.0
        ):
            return None
        return value, source_ts

    def get_multi_exchange_snapshot(
        self, now: Optional[float] = None, market_state: Optional[dict] = None
    ) -> dict:
        now = time.time() if now is None else float(now)
        state = market_state if market_state is not None else self.snapshot_market_state()
        snapshot = self.multi_exchange.get_snapshot(now)
        spot_age = safe_age_seconds(state["last_spot_ts"], now)
        brti_age = safe_age_seconds(state["last_brti_ts"], now)
        spot_fresh = spot_age is not None and spot_age <= settings.stale_feed_threshold_sec
        brti_fresh = (
            state["brti_status"] == "LIVE"
            and brti_age is not None
            and brti_age <= settings.stale_feed_threshold_sec
        )
        snapshot["primary_spot_price"] = state["live_price"] if spot_fresh else None
        snapshot["primary_spot_source"] = state["active_spot_source"]
        snapshot["primary_spot_age_seconds"] = round(spot_age, 3) if spot_age is not None else None
        snapshot["official_brti_price"] = state["official_brti_price"] if brti_fresh else None
        snapshot["official_brti_age_seconds"] = round(brti_age, 3) if brti_age is not None else None
        reference_price = snapshot.get("reference_price")
        primary_price = snapshot["primary_spot_price"]
        brti_price = snapshot["official_brti_price"]
        snapshot["reference_vs_primary_bps"] = (
            round((float(reference_price) - float(primary_price)) / float(primary_price) * 10000.0, 4)
            if reference_price is not None and primary_price is not None and primary_price > 0 else None
        )
        snapshot["reference_vs_brti_bps"] = (
            round((float(reference_price) - float(brti_price)) / float(brti_price) * 10000.0, 4)
            if reference_price is not None and brti_price is not None and brti_price > 0 else None
        )
        return snapshot

    @staticmethod
    def _parse_verified_kalshi_settlement(payload, ticker: str) -> Optional[Tuple[str, Optional[float]]]:
        if not isinstance(payload, dict):
            return None
        market = payload.get("market", {})
        # Never attribute a settlement response for a different market to the
        # requested contract, even if the API returns a valid settled result.
        if not isinstance(market, dict) or market.get("ticker") != ticker:
            return None
        # Kalshi final market responses use "finalized"; keep legacy "settled".
        # "determined" may precede final payout and is not accepted.
        if market.get("status") not in ("finalized", "settled") or market.get("result") not in ("yes", "no"):
            return None
        outcome = "UP" if market["result"] == "yes" else "DOWN"
        # The official yes/no outcome remains authoritative if Kalshi omits or
        # malforms expiration_value. A missing price must never discard a
        # verified outcome or trigger a later-contract spot-price substitute.
        settlement_price = None
        raw_price = market.get("expiration_value")
        if raw_price is not None:
            try:
                candidate = float(raw_price)
                if math.isfinite(candidate) and candidate > 0:
                    settlement_price = candidate
            except (TypeError, ValueError, OverflowError):
                pass
        return outcome, settlement_price

    async def fetch_verified_kalshi_settlement(self, ticker: str) -> Optional[Tuple[str, Optional[float]]]:
        if not ticker.startswith("KXBTC15M"):
            return None
        self._update_settlement_diagnostics(
            _attempt=True,
            last_attempt_ts=time.time(),
            last_ticker=ticker,
            last_http_status=None,
            last_market_status=None,
            last_market_result=None,
            last_reason="REQUESTING",
            last_error=None,
        )
        url = f"{settings.kalshi_public_base_url}/markets/{ticker}"
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, timeout=6) as resp:
                    if resp.status != 200:
                        self._update_settlement_diagnostics(
                            _unresolved=True,
                            _error=True,
                            last_http_status=resp.status,
                            last_reason="HTTP_ERROR",
                            last_error=f"HTTP {resp.status}",
                        )
                        return None
                    payload = await resp.json()
                    market = payload.get("market", {}) if isinstance(payload, dict) else {}
                    market = market if isinstance(market, dict) else {}
                    verified = self._parse_verified_kalshi_settlement(payload, ticker)
                    if verified is None:
                        response_ticker = market.get("ticker")
                        market_status = market.get("status")
                        market_result = market.get("result")
                        if response_ticker != ticker:
                            reason = "TICKER_MISMATCH"
                        elif market_status not in ("finalized", "settled"):
                            reason = "MARKET_NOT_FINAL"
                        elif market_result not in ("yes", "no"):
                            reason = "RESULT_MISSING_OR_INVALID"
                        else:
                            reason = "INVALID_SETTLEMENT_PAYLOAD"
                        self._update_settlement_diagnostics(
                            _unresolved=True,
                            last_http_status=resp.status,
                            last_market_status=market_status,
                            last_market_result=market_result,
                            last_reason=reason,
                        )
                        return None
                    self._update_settlement_diagnostics(
                        _verified=True,
                        last_http_status=resp.status,
                        last_market_status=market.get("status"),
                        last_market_result=market.get("result"),
                        last_reason="VERIFIED",
                    )
                    return verified
        except Exception as exc:
            self._update_settlement_diagnostics(
                _unresolved=True,
                _error=True,
                last_reason="REQUEST_EXCEPTION",
                last_error=f"{type(exc).__name__}: {exc}"[:300],
            )
            logger.warning("Kalshi settlement lookup failed for %s: %s", ticker, exc)
            return None

    async def _spot_stream_loop(self) -> None:
        # Circuit-break each source independently. A silent/invalid stream must
        # not cause rapid Binance <-> Coinbase flapping; after a failure, give
        # that source time to recover while trying the other source.
        use_coinbase = False
        source_names = ("BINANCE_SPOT", "COINBASE_FALLBACK")
        failure_streak = {name: 0 for name in source_names}
        retry_at = {name: 0.0 for name in source_names}
        base_backoff_seconds = 10.0
        max_backoff_seconds = 120.0

        while self._running:
            now_mono = time.monotonic()
            source = "COINBASE_FALLBACK" if use_coinbase else "BINANCE_SPOT"

            # If the selected source is cooling down, use the other source if
            # it is eligible. If both are cooling down, sleep until the next
            # retry instead of reconnecting every 1.5 seconds.
            if retry_at[source] > now_mono:
                other = "BINANCE_SPOT" if source == "COINBASE_FALLBACK" else "COINBASE_FALLBACK"
                if retry_at[other] <= now_mono:
                    use_coinbase = other == "COINBASE_FALLBACK"
                    source = other
                else:
                    wait_seconds = max(0.25, min(retry_at.values()) - now_mono)
                    self._update_spot_diagnostics(
                        spot_retry_in_seconds=round(wait_seconds, 2),
                        binance_backoff_seconds=round(max(0.0, retry_at["BINANCE_SPOT"] - now_mono), 2),
                        coinbase_backoff_seconds=round(max(0.0, retry_at["COINBASE_FALLBACK"] - now_mono), 2),
                    )
                    await asyncio.sleep(wait_seconds)
                    continue

            started = time.monotonic()
            with self._spot_diagnostics_lock:
                self._spot_diagnostics["active_stream"] = source
                key = "coinbase_attempts" if use_coinbase else "binance_attempts"
                self._spot_diagnostics[key] += 1
                self._spot_diagnostics["spot_retry_in_seconds"] = 0.0
                self._spot_diagnostics["binance_backoff_seconds"] = round(
                    max(0.0, retry_at["BINANCE_SPOT"] - started), 2
                )
                self._spot_diagnostics["coinbase_backoff_seconds"] = round(
                    max(0.0, retry_at["COINBASE_FALLBACK"] - started), 2
                )

            try:
                if use_coinbase:
                    await self._run_coinbase_ws()
                    if self._running:
                        raise RuntimeError("Coinbase WebSocket closed without a shutdown request")
                else:
                    await self._run_binance_ws()
                    if self._running:
                        raise RuntimeError("Binance WebSocket closed without a shutdown request")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                elapsed = round(time.monotonic() - started, 3)
                message = f"{type(exc).__name__}: {exc}"
                # A connection that ran for at least 30 seconds demonstrated
                # some stability; restart its exponential backoff at level 1.
                if elapsed >= 30.0:
                    failure_streak[source] = 0
                failure_streak[source] += 1
                delay = min(
                    base_backoff_seconds * (2 ** (failure_streak[source] - 1)),
                    max_backoff_seconds,
                )
                retry_at[source] = time.monotonic() + delay

                with self._spot_diagnostics_lock:
                    self._spot_diagnostics["last_attempt_duration_seconds"] = elapsed
                    if use_coinbase:
                        self._spot_diagnostics["coinbase_failures"] += 1
                        self._spot_diagnostics["last_coinbase_error"] = message
                    else:
                        self._spot_diagnostics["binance_failures"] += 1
                        self._spot_diagnostics["last_binance_error"] = message

                other = "BINANCE_SPOT" if source == "COINBASE_FALLBACK" else "COINBASE_FALLBACK"
                now_after_failure = time.monotonic()
                if retry_at[other] <= now_after_failure:
                    next_source = other
                else:
                    next_source = min(source_names, key=lambda name: retry_at[name])
                use_coinbase = next_source == "COINBASE_FALLBACK"

                with self._spot_diagnostics_lock:
                    self._spot_diagnostics["source_switches"] += int(next_source != source)
                    if next_source != source:
                        self._spot_diagnostics["last_switch_ts"] = time.time()
                    self._spot_diagnostics["active_stream"] = next_source
                    self._spot_diagnostics["binance_backoff_seconds"] = round(
                        max(0.0, retry_at["BINANCE_SPOT"] - now_after_failure), 2
                    )
                    self._spot_diagnostics["coinbase_backoff_seconds"] = round(
                        max(0.0, retry_at["COINBASE_FALLBACK"] - now_after_failure), 2
                    )
                    self._spot_diagnostics["spot_retry_in_seconds"] = round(
                        max(0.0, retry_at[next_source] - now_after_failure), 2
                    )

                logger.warning(
                    "SATSignal spot stream %s failed; next source %s; retry after %.1fs: %s",
                    source, next_source, delay, message,
                )
                await asyncio.sleep(1.5)

    @staticmethod
    def _is_binance_silent_stream_error(exc: Exception) -> bool:
        """Identify silence failures that warrant trying the alternate TLS port."""
        message = str(exc).lower()
        return (
            "no frames before the feed-silence deadline" in message
            or "aggregate-trade stream is silent/stale" in message
            or "did not acknowledge the explicit aggtrade and depth subscriptions" in message
            or "rejected or failed to acknowledge required streams" in message
            or "did not return the active subscription list" in message
            or "did not return a valid active subscription list" in message
        )

    @staticmethod
    def _binance_ws_endpoint_candidates(url: str) -> list:
        """Return Binance's documented TLS endpoints in preferred order."""
        candidates = [url]
        if "stream.binance.com:443/" in url:
            candidates.append(url.replace("stream.binance.com:443/", "stream.binance.com:9443/", 1))
        elif "stream.binance.com:9443/" in url:
            candidates.append(url.replace("stream.binance.com:9443/", "stream.binance.com:443/", 1))
        return list(dict.fromkeys(candidates))

    @staticmethod
    def _binance_ws_connection_endpoint(url: str) -> str:
        """Use the combined endpoint, then explicitly subscribe to required streams."""
        return str(url).split("?", 1)[0]

    @staticmethod
    def _binance_subscription_request() -> dict:
        return {
            "method": "SUBSCRIBE",
            "params": ["btcusdt@aggTrade", "btcusdt@depth20@100ms"],
            "id": 1,
        }

    @staticmethod
    def _binance_subscription_acknowledged(message, request_id: int = 1) -> bool:
        return (
            isinstance(message, dict)
            and message.get("id") == request_id
            and "code" not in message
            and "msg" not in message
            and "result" in message
            and message.get("result") is None
        )

    @staticmethod
    def _binance_listed_subscriptions(message, request_id: int = 2):
        """Return the exact active stream set from Binance LIST_SUBSCRIPTIONS."""
        if (
            not isinstance(message, dict)
            or message.get("id") != request_id
            or "code" in message
            or "msg" in message
            or not isinstance(message.get("result"), list)
            or any(not isinstance(item, str) for item in message["result"])
        ):
            return None
        return set(message["result"])

    async def _run_binance_ws(self) -> None:
        # Binance documents both 443 and 9443. If one connection is accepted
        # but stays silent, try the alternate official endpoint before marking
        # the primary feed failed and entering the longer source cooldown.
        endpoints = self._binance_ws_endpoint_candidates(settings.binance_ws_url)
        for endpoint_index, endpoint in enumerate(endpoints):
            try:
                connection_endpoint = self._binance_ws_connection_endpoint(endpoint)
                self._update_spot_diagnostics(
                    binance_subscription_acknowledged=False,
                    binance_subscription_streams=[],
                    binance_listed_subscription_streams=[],
                    binance_agg_trade_frames_received=0,
                    binance_depth_frames_received=0,
                    binance_last_agg_trade_frame_received_ts=None,
                    binance_last_agg_trade_frame_type=None,
                    binance_last_agg_trade_payload_keys=[],
                    binance_last_depth_frame_received_ts=None,
                    binance_last_depth_frame_type=None,
                    binance_last_depth_payload_keys=[],
                )
                async with websockets.connect(connection_endpoint, ping_interval=20, open_timeout=8) as ws:
                    request = self._binance_subscription_request()
                    await ws.send(json.dumps(request))
                    # Combined market-data frames can arrive while either control
                    # response is in flight. Queue them until both subscription
                    # acknowledgement and active-list verification are complete.
                    pending_binance_frames = deque()
                    ack_deadline = asyncio.get_running_loop().time() + 8.0
                    acknowledgement = None
                    while True:
                        remaining = ack_deadline - asyncio.get_running_loop().time()
                        if remaining <= 0:
                            raise RuntimeError(
                                "Binance did not acknowledge the explicit aggTrade and depth subscriptions"
                            )
                        try:
                            raw_ack = await asyncio.wait_for(ws.recv(), timeout=remaining)
                            acknowledgement = json.loads(raw_ack) if raw_ack is not None else None
                        except (asyncio.TimeoutError, json.JSONDecodeError, TypeError) as exc:
                            raise RuntimeError(
                                "Binance did not return a valid subscription acknowledgement"
                            ) from exc
                        if self._binance_subscription_acknowledged(acknowledgement, request["id"]):
                            break
                        if (
                            isinstance(acknowledgement, dict)
                            and isinstance(acknowledgement.get("stream"), str)
                            and isinstance(acknowledgement.get("data"), dict)
                        ):
                            pending_binance_frames.append(raw_ack)
                            continue
                        raise RuntimeError(
                            "Binance rejected or failed to acknowledge required streams "
                            f"(response={acknowledgement!r})"
                        )
                    # A successful SUBSCRIBE acknowledgement confirms the
                    # request was accepted. Independently ask the server for its
                    # active stream list so a partial/misrouted subscription cannot
                    # be mistaken for a healthy two-stream feed.
                    await ws.send(json.dumps({"method": "LIST_SUBSCRIPTIONS", "id": 2}))
                    # Preserve any queued frames and wait specifically for id=2.
                    list_deadline = asyncio.get_running_loop().time() + 8.0
                    listed_streams = None
                    while True:
                        remaining = list_deadline - asyncio.get_running_loop().time()
                        if remaining <= 0:
                            raise RuntimeError(
                                "Binance did not return the active subscription list"
                            )
                        try:
                            raw_list = await asyncio.wait_for(ws.recv(), timeout=remaining)
                            listed_response = json.loads(raw_list) if raw_list is not None else None
                        except (asyncio.TimeoutError, json.JSONDecodeError, TypeError) as exc:
                            raise RuntimeError(
                                "Binance did not return a valid active subscription list"
                            ) from exc
                        listed_streams = self._binance_listed_subscriptions(listed_response)
                        if listed_streams is not None:
                            break
                        if (
                            isinstance(listed_response, dict)
                            and isinstance(listed_response.get("stream"), str)
                            and isinstance(listed_response.get("data"), dict)
                        ):
                            pending_binance_frames.append(raw_list)
                            continue
                        raise RuntimeError(
                            "Binance returned an unexpected frame while verifying active subscriptions "
                            f"(response={listed_response!r})"
                        )
                    required_streams = set(request["params"])
                    self._update_spot_diagnostics(
                        binance_listed_subscription_streams=sorted(listed_streams or []),
                    )
                    if listed_streams is None or not required_streams.issubset(listed_streams):
                        raise RuntimeError(
                            "Binance active subscriptions do not include both required streams "
                            f"(listed={sorted(listed_streams) if listed_streams is not None else None!r})"
                        )
                    self._update_spot_diagnostics(
                        binance_subscription_acknowledged=True,
                        binance_subscription_streams=list(request["params"]),
                    )
                    self.mark_trade_stream_connected("BINANCE_SPOT")
                    loop = asyncio.get_running_loop()
                    last_valid_trade_mono = loop.time()
                    silence_limit = max(1.0, float(settings.stale_feed_threshold_sec))
                    try:
                        while self._running:
                            try:
                                if pending_binance_frames:
                                    raw = pending_binance_frames.popleft()
                                else:
                                    raw = await asyncio.wait_for(
                                        ws.recv(), timeout=silence_limit
                                    )
                            except asyncio.TimeoutError as exc:
                                raise RuntimeError(
                                    "Binance WebSocket produced no frames before the feed-silence deadline"
                                ) from exc
                            if raw is None:
                                raise RuntimeError("Binance WebSocket closed")
                            payload = json.loads(raw)
                            if not isinstance(payload, dict):
                                raise RuntimeError(
                                    f"Binance returned a non-object frame: {type(payload).__name__}"
                                )
                            stream, data, now = payload.get("stream", ""), payload.get("data", {}), time.time()
                            self._update_spot_diagnostics(
                                binance_frames_received=self._spot_diagnostics_snapshot().get("binance_frames_received", 0) + 1,
                                binance_last_frame_type=data.get("e") if isinstance(data, dict) else None,
                                binance_last_stream=stream or None,
                                binance_last_payload_keys=sorted(data.keys()) if isinstance(data, dict) else [],
                            )
                            if not stream or not isinstance(data, dict):
                                raise RuntimeError(
                                    f"Binance frame missing combined-stream fields (stream={stream!r}, data_type={type(data).__name__})"
                                )
                            if "aggTrade" in stream:
                                diagnostics = self._spot_diagnostics_snapshot()
                                self._update_spot_diagnostics(
                                    binance_agg_trade_frames_received=(
                                        diagnostics.get("binance_agg_trade_frames_received", 0) + 1
                                    ),
                                    binance_last_agg_trade_frame_received_ts=now,
                                    binance_last_agg_trade_frame_type=data.get("e"),
                                    binance_last_agg_trade_payload_keys=sorted(data.keys()),
                                )
                                trade = self._parse_binance_agg_trade(data, now)
                                if trade is None:
                                    self.mark_trade_stream_incomplete("BINANCE_SPOT")
                                    with self._spot_diagnostics_lock:
                                        self._spot_diagnostics["binance_rejected_trade_count"] = (
                                            self._spot_diagnostics.get("binance_rejected_trade_count", 0) + 1
                                        )
                                else:
                                    trade_ts, price, qty, buyer_is_maker = trade
                                    self.observe_binance_aggregate_trade_id(data.get("a"), trade_ts)
                                    accepted = self.ingest_trade(
                                        trade_ts, price, qty, buyer_is_maker, "BINANCE_SPOT"
                                    )
                                    if accepted:
                                        last_valid_trade_mono = loop.time()
                                        self._update_spot_diagnostics(last_valid_binance_trade_ts=trade_ts)
                                    else:
                                        self.mark_trade_stream_incomplete("BINANCE_SPOT")
                                        with self._spot_diagnostics_lock:
                                            self._spot_diagnostics["binance_rejected_trade_count"] = (
                                                self._spot_diagnostics.get("binance_rejected_trade_count", 0) + 1
                                            )
                            elif "depth20" in stream:
                                diagnostics = self._spot_diagnostics_snapshot()
                                self._update_spot_diagnostics(
                                    binance_depth_frames_received=(
                                        diagnostics.get("binance_depth_frames_received", 0) + 1
                                    ),
                                    binance_last_depth_frame_received_ts=now,
                                    binance_last_depth_frame_type=data.get("e"),
                                    binance_last_depth_payload_keys=sorted(data.keys()),
                                )
                                book = self._parse_binance_depth(data, received_at=now)
                                if book is not None:
                                    book_ts, bids, asks = book
                                    if self.ingest_book(book_ts, bids, asks, "BINANCE_SPOT"):
                                        self._update_spot_diagnostics(
                                            binance_book_bid_levels=len(bids),
                                            binance_book_ask_levels=len(asks),
                                            last_valid_binance_book_ts=book_ts,
                                        )
        
                            # A depth-only connection is not a healthy primary spot
                            # feed. If the book is still moving but valid aggregate
                            # trades stop arriving, close this socket so the existing
                            # Coinbase fallback can take over instead of leaving the
                            # displayed spot price stale indefinitely.
                            trade_silence = loop.time() - last_valid_trade_mono
                            if trade_silence > silence_limit:
                                self.mark_trade_stream_incomplete("BINANCE_SPOT")
                                raise RuntimeError(
                                    "Binance aggregate-trade stream is silent/stale "
                                    f"({trade_silence:.2f}s without a valid trade)"
                                )
                    finally:
                        self.mark_trade_stream_disconnected("BINANCE_SPOT")
                # A deliberate service shutdown must not open the alternate
                # endpoint after the active socket has been closed.
                if not self._running:
                    return
        
            except Exception as exc:
                is_connection_failure = isinstance(
                    exc,
                    (OSError, asyncio.TimeoutError, websockets.exceptions.WebSocketException),
                )
                is_silent_stream = self._is_binance_silent_stream_error(exc)
                if endpoint_index + 1 < len(endpoints) and (is_connection_failure or is_silent_stream):
                    logger.warning(
                        "Binance endpoint %s failed (%s); trying documented alternate endpoint %s",
                        endpoint, type(exc).__name__, endpoints[endpoint_index + 1],
                    )
                    continue
                raise

    @staticmethod
    def _coinbase_acknowledged_channels(message: dict) -> set:
        if not isinstance(message, dict) or message.get("type") != "subscriptions":
            return set()
        channels = message.get("channels")
        if not isinstance(channels, list):
            return set()
        confirmed = set()
        for channel in channels:
            if not isinstance(channel, dict):
                continue
            product_ids = channel.get("product_ids")
            name = channel.get("name")
            # Coinbase may acknowledge a level2_batch request using the
            # legacy level2_50 channel name. Normalize the alias before
            # enforcing the complete three-channel subscription.
            if name == "level2_50":
                name = "level2_batch"
            if isinstance(product_ids, list) and "BTC-USD" in product_ids and name in {
                "level2_batch", "matches", "heartbeat"
            }:
                confirmed.add(name)
        return confirmed

    @classmethod
    def _coinbase_subscription_confirmed(cls, message: dict) -> bool:
        return {"level2_batch", "matches", "heartbeat"}.issubset(
            cls._coinbase_acknowledged_channels(message)
        )

    @staticmethod
    def _coinbase_level2_snapshot_rejection_reason(message: dict):
        """Return a safe, structured reason when a Coinbase L2 snapshot is unusable."""
        if not isinstance(message, dict):
            return {"reason": "not_object", "payload_type": type(message).__name__}
        if message.get("type") != "snapshot":
            return {
                "reason": "unexpected_message_type",
                "message_type": message.get("type"),
                "product_id": message.get("product_id"),
                "payload_keys": sorted(message.keys()),
            }
        if message.get("product_id") != "BTC-USD":
            return {
                "reason": "unexpected_product",
                "message_type": message.get("type"),
                "product_id": message.get("product_id"),
                "payload_keys": sorted(message.keys()),
            }

        parsed_sides = {}
        for side in ("bids", "asks"):
            levels = message.get(side)
            if not isinstance(levels, list):
                return {
                    "reason": f"{side}_not_list",
                    "message_type": message.get("type"),
                    "product_id": message.get("product_id"),
                    "payload_keys": sorted(message.keys()),
                    f"{side}_payload_type": type(levels).__name__,
                }
            parsed = {}
            for level in levels:
                if not isinstance(level, (list, tuple)) or len(level) < 2:
                    continue
                try:
                    price, qty = float(level[0]), float(level[1])
                except (TypeError, ValueError, OverflowError):
                    continue
                if math.isfinite(price) and price > 0 and math.isfinite(qty) and qty > 0:
                    parsed[price] = qty
            parsed_sides[side] = parsed

        bids, asks = parsed_sides["bids"], parsed_sides["asks"]
        details = {
            "message_type": message.get("type"),
            "product_id": message.get("product_id"),
            "payload_keys": sorted(message.keys()),
            "bid_entries": len(message.get("bids", [])),
            "ask_entries": len(message.get("asks", [])),
            "valid_bid_levels": len(bids),
            "valid_ask_levels": len(asks),
            "best_bid": max(bids) if bids else None,
            "best_ask": min(asks) if asks else None,
        }
        if not bids:
            return {"reason": "no_valid_bid_levels", **details}
        if not asks:
            return {"reason": "no_valid_ask_levels", **details}
        if max(bids) >= min(asks):
            return {"reason": "crossed_book", **details}
        return None

    @staticmethod
    def _parse_coinbase_level2_snapshot(message: dict):
        if MarketDataHub._coinbase_level2_snapshot_rejection_reason(message) is not None:
            return None
        bids, asks = {}, {}
        for raw_side, target in (("bids", bids), ("asks", asks)):
            for level in message[raw_side]:
                if not isinstance(level, (list, tuple)) or len(level) < 2:
                    continue
                try:
                    price, qty = float(level[0]), float(level[1])
                except (TypeError, ValueError, OverflowError):
                    continue
                if math.isfinite(price) and price > 0 and math.isfinite(qty) and qty > 0:
                    target[price] = qty
        return bids, asks

    @staticmethod
    def _apply_coinbase_level2_changes(bids: dict, asks: dict, message: dict):
        if not isinstance(message, dict) or message.get("type") != "l2update" or message.get("product_id") != "BTC-USD":
            return None
        next_bids, next_asks = dict(bids), dict(asks)
        changes = message.get("changes")
        if not isinstance(changes, list):
            return None
        applied = 0
        for change in changes:
            if not isinstance(change, (list, tuple)) or len(change) != 3:
                continue
            side, raw_price, raw_qty = change
            try:
                price, qty = float(raw_price), float(raw_qty)
            except (TypeError, ValueError, OverflowError):
                continue
            side = str(side or "").lower()
            if side not in ("buy", "sell") or not math.isfinite(price) or price <= 0 or not math.isfinite(qty):
                continue
            target = next_bids if side == "buy" else next_asks
            if qty <= 0:
                target.pop(price, None)
            else:
                target[price] = qty
            applied += 1
        if not applied or not next_bids or not next_asks or max(next_bids) >= min(next_asks):
            return None
        return next_bids, next_asks

    async def _run_coinbase_ws(self) -> None:
        # Use real Level 2 depth, not the one-level ticker channel. Matches
        # supplies aggressor flow; heartbeat confirms the subscribed stream
        # remains connected and checks match-ID continuity.
        required_channels = ("level2_batch", "matches", "heartbeat")
        async with websockets.connect(settings.coinbase_ws_url, ping_interval=20, open_timeout=8) as ws:
            try:
                # Coinbase's documented Exchange protocol accepts all
                # requested product/channel pairs in one subscribe message.
                await ws.send(json.dumps({
                    "type": "subscribe",
                    "product_ids": ["BTC-USD"],
                    "channels": list(required_channels),
                }))
                acknowledged = set()
                subscribed = False
                book_ready = False
                last_trade_id = None
                last_heartbeat_sequence = None
                pending_heartbeat_trade_id = None
                self._update_spot_diagnostics(
                    coinbase_subscription_ack_channels=[],
                    coinbase_subscription_pending_channels=list(required_channels),
                    coinbase_last_protocol_error=None,
                )
                while self._running:
                    raw = await asyncio.wait_for(ws.recv(), timeout=7.0)
                    if raw is None:
                        raise RuntimeError("Coinbase WebSocket closed cleanly")
                    msg, now = json.loads(raw), time.time()
                    typ = msg.get("type")
                    if typ == "error":
                        # Retain the full exchange error envelope. Logging only
                        # msg["message"] can discard the Coinbase error type,
                        # reason, and rejected subscription details needed to
                        # repair a fallback subscription safely.
                        error_text = json.dumps(
                            msg, sort_keys=True, separators=(",", ":"), default=str
                        )
                        if len(error_text) > 1200:
                            error_text = error_text[:1200] + "...[truncated]"
                        self._update_spot_diagnostics(
                            coinbase_last_protocol_error=error_text
                        )
                        raise RuntimeError(f"Coinbase protocol error: {error_text}")
                    if typ == "subscriptions":
                        acknowledged.update(self._coinbase_acknowledged_channels(msg))
                        pending = sorted(set(required_channels) - acknowledged)
                        self._update_spot_diagnostics(
                            coinbase_subscription_ack_channels=sorted(acknowledged),
                            coinbase_subscription_pending_channels=pending,
                        )
                        if not pending:
                            subscribed = True
                            self.mark_trade_stream_connected("COINBASE_FALLBACK")
                            self._update_spot_diagnostics(active_stream="COINBASE_FALLBACK")
                        continue
                    if not subscribed or msg.get("product_id") != "BTC-USD":
                        continue
                    if typ == "heartbeat":
                        heartbeat = self._coinbase_heartbeat_state(msg)
                        if heartbeat is None:
                            self.mark_trade_stream_incomplete("COINBASE_FALLBACK")
                            raise RuntimeError("Coinbase heartbeat omitted a valid sequence or last_trade_id")
                        heartbeat_sequence, heartbeat_trade_id = heartbeat
                        if (
                            last_heartbeat_sequence is not None
                            and heartbeat_sequence <= last_heartbeat_sequence
                        ):
                            self.mark_trade_stream_incomplete("COINBASE_FALLBACK")
                            raise RuntimeError(
                                "Coinbase heartbeat sequence did not advance "
                                f"(previous={last_heartbeat_sequence}, current={heartbeat_sequence})"
                            )
                        if last_trade_id is None:
                            # Heartbeat's last_trade_id is a sequence baseline.
                            last_trade_id = heartbeat_trade_id
                            self.mark_trade_stream_baseline_verified(
                                "COINBASE_FALLBACK", baseline_ts=now
                            )
                        else:
                            pending_heartbeat_trade_id, gap_confirmed = (
                                self._coinbase_heartbeat_gap_state(
                                    last_trade_id,
                                    heartbeat_trade_id,
                                    pending_heartbeat_trade_id,
                                )
                            )
                            if gap_confirmed:
                                self.mark_trade_stream_incomplete("COINBASE_FALLBACK")
                                self._update_spot_diagnostics(
                                    coinbase_trade_gap_count=self._spot_diagnostics_snapshot().get("coinbase_trade_gap_count", 0) + 1,
                                    coinbase_last_trade_gap={
                                        "last_match_trade_id": last_trade_id,
                                        "heartbeat_last_trade_id": heartbeat_trade_id,
                                        "pending_heartbeat_trade_id": pending_heartbeat_trade_id,
                                    },
                                )
                                raise RuntimeError(
                                    "Coinbase heartbeat confirmed missing match messages "
                                    f"(last_match_trade_id={last_trade_id}, "
                                    f"heartbeat_last_trade_id={heartbeat_trade_id})"
                                )
                        last_heartbeat_sequence = heartbeat_sequence
                        self._update_spot_diagnostics(
                            coinbase_last_heartbeat_ts=now,
                            coinbase_last_heartbeat_sequence=heartbeat_sequence,
                            coinbase_last_trade_id=heartbeat_trade_id,
                        )
                        continue
                    if typ == "last_match":
                        baseline_trade_id = self._coinbase_trade_id(msg)
                        if baseline_trade_id is None:
                            self.mark_trade_stream_incomplete("COINBASE_FALLBACK")
                            raise RuntimeError("Coinbase last_match message omitted a valid trade_id")
                        if last_trade_id is None:
                            last_trade_id = baseline_trade_id
                            self.mark_trade_stream_baseline_verified(
                                "COINBASE_FALLBACK", baseline_ts=now
                            )
                        elif baseline_trade_id > last_trade_id:
                            last_trade_id = baseline_trade_id
                        self._update_spot_diagnostics(
                            coinbase_last_trade_id=last_trade_id,
                            coinbase_last_match_received_ts=now,
                        )
                        continue
                    if typ == "snapshot":
                        parsed = self._parse_coinbase_level2_snapshot(msg)
                        if parsed is None:
                            rejection = self._coinbase_level2_snapshot_rejection_reason(msg)
                            self._update_spot_diagnostics(
                                coinbase_last_snapshot_rejection=rejection
                            )
                            reason = rejection.get("reason", "unknown") if rejection else "unknown"
                            raise RuntimeError(
                                "Coinbase returned an unusable BTC-USD Level 2 snapshot "
                                f"(reason={reason})"
                            )
                        bids, asks = parsed
                        self._update_spot_diagnostics(
                            coinbase_last_snapshot_rejection=None
                        )
                        if not self.ingest_book(
                            now, list(bids.items()), list(asks.items()), "COINBASE_FALLBACK"
                        ):
                            raise RuntimeError("Coinbase Level 2 snapshot was rejected by market-state validation")
                        book_ready = True
                        self._update_spot_diagnostics(
                            coinbase_level2_snapshot_ts=now,
                            coinbase_level2_bid_levels=len(bids),
                            coinbase_level2_ask_levels=len(asks),
                        )
                        continue
                    if typ == "l2update":
                        if not book_ready:
                            raise RuntimeError("Coinbase Level 2 update arrived before its initial snapshot")
                        state = self.snapshot_market_state()
                        bids = dict(state["bids"])
                        asks = dict(state["asks"])
                        updated = self._apply_coinbase_level2_changes(bids, asks, msg)
                        if updated is None:
                            raise RuntimeError("Coinbase Level 2 update was malformed or produced a crossed/empty book")
                        next_bids, next_asks = updated
                        if not self.ingest_book(
                            now, list(next_bids.items()), list(next_asks.items()), "COINBASE_FALLBACK"
                        ):
                            raise RuntimeError("Coinbase Level 2 update was rejected by market-state validation")
                        self._update_spot_diagnostics(
                            coinbase_level2_update_count=self._spot_diagnostics_snapshot()["coinbase_level2_update_count"] + 1,
                            coinbase_level2_bid_levels=len(next_bids),
                            coinbase_level2_ask_levels=len(next_asks),
                        )
                        continue
                    if typ == "match":
                        match_trade_id = self._coinbase_trade_id(msg)
                        if match_trade_id is None:
                            self.mark_trade_stream_incomplete("COINBASE_FALLBACK")
                            raise RuntimeError("Coinbase match message omitted a valid trade_id")
                        trade_id_status = self._coinbase_trade_id_status(last_trade_id, match_trade_id)
                        if trade_id_status == "DUPLICATE":
                            # Ignore a replayed/duplicate match, but never add
                            # its volume to CVD a second time.
                            continue
                        if trade_id_status == "GAP":
                            self.mark_trade_stream_incomplete("COINBASE_FALLBACK")
                            self._update_spot_diagnostics(
                                coinbase_trade_gap_count=self._spot_diagnostics_snapshot().get("coinbase_trade_gap_count", 0) + 1,
                                coinbase_last_trade_gap={
                                    "last_match_trade_id": last_trade_id,
                                    "received_match_trade_id": match_trade_id,
                                },
                            )
                            raise RuntimeError(
                                "Coinbase match trade_id gap detected "
                                f"(previous={last_trade_id}, current={match_trade_id})"
                            )
                        trade = self._parse_coinbase_match(msg, now)
                        if trade is None:
                            self.mark_trade_stream_incomplete("COINBASE_FALLBACK")
                            with self._spot_diagnostics_lock:
                                self._spot_diagnostics["coinbase_rejected_trade_count"] += 1
                            continue
                        trade_ts, price, qty, buyer_is_maker = trade
                        if self.ingest_trade(trade_ts, price, qty, buyer_is_maker, "COINBASE_FALLBACK"):
                            last_trade_id = match_trade_id
                            if (
                                pending_heartbeat_trade_id is not None
                                and last_trade_id >= pending_heartbeat_trade_id
                            ):
                                pending_heartbeat_trade_id = None
                            self._update_spot_diagnostics(
                                last_valid_coinbase_trade_ts=trade_ts,
                                coinbase_last_trade_id=last_trade_id,
                            )
                        else:
                            self.mark_trade_stream_incomplete("COINBASE_FALLBACK")
                            with self._spot_diagnostics_lock:
                                self._spot_diagnostics["coinbase_rejected_trade_count"] += 1
                if self._running and not book_ready:
                    raise RuntimeError("Coinbase stream ended before a valid Level 2 snapshot")
            finally:
                self.mark_trade_stream_disconnected("COINBASE_FALLBACK")

    @staticmethod
    def _parse_kalshi_time(value: str) -> float:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()

    @staticmethod
    def _quote_dollars(value):
        if value in (None, ""):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if 0.0 <= number <= 1.0 else None

    @classmethod
    def _validated_kalshi_market_quotes(cls, market):
        """Return usable quote fields from a REST row or merged snapshot, or None."""
        if not isinstance(market, dict):
            return None
        fields = ("yes_bid_dollars", "yes_ask_dollars", "no_bid_dollars", "no_ask_dollars")
        quotes = {}
        for field in fields:
            if field not in market or market.get(field) in (None, ""):
                continue
            value = cls._quote_dollars(market.get(field))
            if value is None:
                return None
            quotes[field] = value
        has_yes_pair = {"yes_bid_dollars", "yes_ask_dollars"}.issubset(quotes)
        has_no_pair = {"no_bid_dollars", "no_ask_dollars"}.issubset(quotes)
        if not (has_yes_pair or has_no_pair):
            return None
        if has_yes_pair and quotes["yes_bid_dollars"] > quotes["yes_ask_dollars"]:
            return None
        if has_no_pair and quotes["no_bid_dollars"] > quotes["no_ask_dollars"]:
            return None
        return quotes

    @classmethod
    def _kalshi_quote_event_is_fresh(cls, event_quotes, merged_quotes) -> bool:
        """Only a complete valid pair in this exact event may refresh quote age."""
        return (
            cls._validated_kalshi_market_quotes(event_quotes) is not None
            and cls._validated_kalshi_market_quotes(merged_quotes) is not None
        )

    async def _kalshi_market_loop(self) -> None:
        params = {"series_ticker": "KXBTC15M", "status": "open", "limit": 100}
        request_timeout = aiohttp.ClientTimeout(
            total=8.0, connect=3.0, sock_connect=3.0, sock_read=5.0
        )
        async with aiohttp.ClientSession() as session:
            while self._running:
                market_response_ok = False
                active_contract_found = False
                try:
                    bases = self._kalshi_rest_base_urls(settings.kalshi_public_base_url)
                    attempt_details = []
                    response_received = False
                    for base_index, base_url in enumerate(bases):
                        url = f"{base_url}/markets"
                        host = base_url.split("://", 1)[-1].split("/", 1)[0]
                        started = asyncio.get_running_loop().time()
                        try:
                            async with session.get(
                                url, params=params, timeout=request_timeout
                            ) as resp:
                                elapsed = asyncio.get_running_loop().time() - started
                                if resp.status == 200:
                                    market_response_ok = True
                                    markets = (await resp.json()).get("markets", [])
                                    now = time.time()
                                    candidates = []
                                    for market in markets:
                                        try:
                                            open_ts = self._parse_kalshi_time(market["open_time"])
                                            close_ts = self._parse_kalshi_time(market["close_time"])
                                            raw_strike = market.get("floor_strike")
                                            strike = float(raw_strike)
                                        except (KeyError, TypeError, ValueError):
                                            continue
                                        if not (open_ts <= now < close_ts):
                                            continue
                                        if (
                                            not math.isfinite(strike)
                                            or strike <= 0
                                            or not str(market.get("ticker", "")).startswith("KXBTC15M")
                                        ):
                                            continue
                                        candidates.append((close_ts, open_ts, strike, market))

                                    active_contract_found = bool(candidates)
                                    with self._history_lock:
                                        self.last_kalshi_contract_ts = now
                                        if candidates:
                                            close_ts, open_ts, strike, market = min(
                                                candidates, key=lambda item: item[0]
                                            )
                                            ticker = market["ticker"]
                                            previous = self.kalshi_contract
                                            same_contract = previous is not None and previous.ticker == ticker
                                            quotes = self._validated_kalshi_market_quotes(market)
                                            if not same_contract:
                                                # Quote age belongs to one exact ticker. Never carry it
                                                # across a 15-minute contract rollover.
                                                self.last_kalshi_ts = 0.0
                                            if quotes is not None:
                                                self.last_kalshi_ts = now
                                            quote_values = {
                                                field: getattr(previous, field) if same_contract else None
                                                for field in (
                                                    "yes_bid_dollars", "yes_ask_dollars",
                                                    "no_bid_dollars", "no_ask_dollars",
                                                )
                                            }
                                            if quotes is not None:
                                                quote_values.update(quotes)
                                            rem = close_ts - now
                                            self.kalshi_contract = ContractInfo(
                                                ticker=ticker,
                                                strike_price=strike,
                                                strike_source="KALSHI_OFFICIAL",
                                                open_timestamp=open_ts,
                                                close_timestamp=close_ts,
                                                seconds_remaining=rem,
                                                checkpoint_seconds_remaining=rem % settings.checkpoint_interval_sec,
                                                is_official_kalshi=True,
                                                **quote_values,
                                            )
                                            self.kalshi_status_detail = (
                                                f"Active official contract: {ticker} via {host}"
                                            )
                                        else:
                                            self.kalshi_contract = None
                                            self.kalshi_status_detail = (
                                                "No currently active KXBTC15M contract with an official strike"
                                            )
                                    response_received = True
                                    break

                                try:
                                    body = (await resp.text())[:200]
                                except Exception:
                                    body = ""
                                suffix = f": {body}" if body else ""
                                attempt_details.append(
                                    f"{host} HTTP {resp.status} after {elapsed:.2f}s{suffix}"
                                )
                                # Public market-data errors may be host-specific. Try
                                # the supported alternate host before marking it stale.
                                retryable = resp.status in (
                                    401, 403, 408, 429, 500, 502, 503, 504
                                )
                                if not retryable or base_index == len(bases) - 1:
                                    self.kalshi_status_detail = (
                                        "Kalshi market request failed: " + " | ".join(attempt_details)
                                    )
                                    response_received = True
                                    break
                        except asyncio.CancelledError:
                            raise
                        except (asyncio.TimeoutError, aiohttp.ClientError) as exc:
                            elapsed = asyncio.get_running_loop().time() - started
                            detail = self._kalshi_request_exception_detail(exc, 'Kalshi market')
                            attempt_details.append(
                                f"{host} after {elapsed:.2f}s: {detail}"
                            )
                            if base_index == len(bases) - 1:
                                self.kalshi_status_detail = (
                                    "Kalshi market request failed on all supported hosts: "
                                    + " | ".join(attempt_details)
                                )
                        except Exception as exc:
                            elapsed = asyncio.get_running_loop().time() - started
                            self.kalshi_status_detail = (
                                f"{host} after {elapsed:.2f}s: {self._kalshi_request_exception_detail(exc, 'Kalshi market')}"
                            )
                            response_received = True
                            break
                    if not response_received and not attempt_details:
                        self.kalshi_status_detail = "Kalshi market request did not receive a response"
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self.kalshi_status_detail = self._kalshi_request_exception_detail(exc, 'Kalshi market')
                # During a 15-minute boundary Kalshi can briefly return an
                # empty active-market list before publishing the next contract.
                # Retry successful empty responses promptly so the orchestrator
                # spends less time on its non-actionable synthetic placeholder.
                # Keep the normal cadence (and error backoff) when a contract is
                # present or the request itself failed.
                poll_delay = 1.0 if market_response_ok and not active_contract_found else 3.0
                await asyncio.sleep(poll_delay)
    @classmethod
    def _parse_kalshi_ticker_message(cls, event, expected_ticker: str, now: Optional[float] = None):
        """Parse a fresh ticker-channel update for the exact active official market."""
        if not isinstance(event, dict) or event.get("type") != "ticker":
            return None
        msg = event.get("msg")
        if not isinstance(msg, dict) or msg.get("market_ticker") != expected_ticker:
            return None
        current = time.time() if now is None else float(now)
        source_ts = cls._parse_exchange_timestamp(msg.get("ts_ms"))
        if source_ts is None or source_ts > current + 0.5 or current - source_ts > 10.0:
            return None
        quotes = {}
        for field in ("yes_bid_dollars", "yes_ask_dollars", "no_bid_dollars", "no_ask_dollars"):
            if field in msg:
                value = cls._quote_dollars(msg.get(field))
                if value is None:
                    return None
                quotes[field] = value
        if not quotes:
            return None
        supplied_fields = {key for key, value in quotes.items() if value is not None}
        has_complete_pair = (
            {"yes_bid_dollars", "yes_ask_dollars"}.issubset(supplied_fields)
            or {"no_bid_dollars", "no_ask_dollars"}.issubset(supplied_fields)
        )
        if has_complete_pair and cls._validated_kalshi_market_quotes(quotes) is None:
            return None
        return expected_ticker, source_ts, quotes

    async def _kalshi_ticker_websocket_loop(self) -> None:
        """Keep active KXBTC15M quotes fresh over Kalshi's authenticated ticker stream."""
        urls = self._kalshi_ws_urls()
        backoff_seconds = 1.0
        async with aiohttp.ClientSession() as session:
            while self._running:
                contract = self.kalshi_contract
                now = time.time()
                if (
                    contract is None or not contract.is_official_kalshi
                    or contract.strike_source != "KALSHI_OFFICIAL"
                    or contract.close_timestamp <= now
                ):
                    await asyncio.sleep(0.5)
                    continue

                connected = False
                attempt_details = []
                for url in urls:
                    if not self._running:
                        return
                    host = url.split("://", 1)[-1].split("/", 1)[0]
                    ts_ms = str(int(time.time() * 1000))
                    headers = {
                        "KALSHI-ACCESS-KEY": settings.kalshi_key_id or "",
                        "KALSHI-ACCESS-SIGNATURE": self.sign_kalshi(ts_ms, "GET", "/trade-api/ws/v2"),
                        "KALSHI-ACCESS-TIMESTAMP": ts_ms,
                    }
                    stage = "WebSocket handshake"
                    try:
                        async with session.ws_connect(
                            url, headers=headers, heartbeat=15.0,
                            receive_timeout=25.0, timeout=10.0, autoping=False,
                        ) as ws:
                            stage = "ticker subscription acknowledgement"
                            await ws.send_json({
                                "id": 1, "cmd": "subscribe",
                                "params": {
                                    "channels": ["ticker"],
                                    "market_tickers": [contract.ticker],
                                    "send_initial_snapshot": True,
                                },
                            })
                            acknowledged = False
                            last_tick_mono = None
                            while self._running:
                                current = self.kalshi_contract
                                if (
                                    current is None or current.ticker != contract.ticker
                                    or current.close_timestamp <= time.time()
                                ):
                                    break
                                timeout = 5.0 if not acknowledged else self.KALSHI_TICKER_IDLE_TIMEOUT_SECONDS
                                stage = "ticker subscription acknowledgement" if not acknowledged else "ticker update"
                                frame = await ws.receive(timeout=timeout)
                                if frame.type == aiohttp.WSMsgType.PING:
                                    await ws.pong(frame.data)
                                    self.last_kalshi_ws_heartbeat_ts = time.time()
                                    continue
                                if frame.type == aiohttp.WSMsgType.PONG:
                                    self.last_kalshi_ws_heartbeat_ts = time.time()
                                    continue
                                if frame.type == aiohttp.WSMsgType.TEXT:
                                    self.last_kalshi_ws_heartbeat_ts = time.time()
                                    try:
                                        event = json.loads(frame.data)
                                    except (TypeError, ValueError):
                                        continue
                                    if not isinstance(event, dict):
                                        continue
                                    event_type = event.get("type")
                                    if event_type == "error":
                                        raise RuntimeError(f"Kalshi ticker subscription error: {str(event.get('msg'))[:180]}")
                                    if event_type == "subscribed":
                                        msg = event.get("msg") if isinstance(event.get("msg"), dict) else {}
                                        if msg.get("channel") != "ticker":
                                            continue
                                        acknowledged = True
                                        self._feed_runtime["Kalshi Ticker WebSocket Worker"]["last_error"] = None
                                        continue
                                    parsed = self._parse_kalshi_ticker_message(
                                        event, contract.ticker, now=time.time()
                                    )
                                    if parsed is None:
                                        continue
                                    _, source_ts, quotes = parsed
                                    with self._history_lock:
                                        current = self.kalshi_contract
                                        if current is None or current.ticker != contract.ticker:
                                            break
                                        updates = current.model_dump()
                                        candidate_quotes = {
                                            field: updates.get(field)
                                            for field in (
                                                "yes_bid_dollars", "yes_ask_dollars",
                                                "no_bid_dollars", "no_ask_dollars",
                                            )
                                        }
                                        candidate_quotes.update(quotes)
                                        validated_quotes = self._validated_kalshi_market_quotes(candidate_quotes)
                                        event_refreshes_freshness = self._kalshi_quote_event_is_fresh(
                                            quotes, candidate_quotes
                                        )
                                        has_complete_pair = (
                                            {"yes_bid_dollars", "yes_ask_dollars"}.issubset(
                                                key for key, value in candidate_quotes.items() if value is not None
                                            )
                                            or {"no_bid_dollars", "no_ask_dollars"}.issubset(
                                                key for key, value in candidate_quotes.items() if value is not None
                                            )
                                        )
                                        # Do not overwrite a last-good quote with a crossed merged pair.
                                        if has_complete_pair and validated_quotes is None:
                                            continue
                                        updates.update(quotes)
                                        self.kalshi_contract = ContractInfo(**updates)
                                        if event_refreshes_freshness:
                                            self.last_kalshi_ts = source_ts
                                            self.kalshi_status_detail = (
                                                f"Active official contract: {contract.ticker}; live ticker WebSocket via {host}"
                                            )
                                        else:
                                            self.kalshi_status_detail = (
                                                f"Active official contract: {contract.ticker}; "
                                                "ticker update received but no complete valid quote pair yet"
                                            )
                                    last_tick_mono = asyncio.get_running_loop().time()
                                    backoff_seconds = 1.0
                                elif frame.type == aiohttp.WSMsgType.ERROR:
                                    raise ws.exception() or RuntimeError("Kalshi ticker WebSocket frame error")
                                elif frame.type in (
                                    aiohttp.WSMsgType.CLOSE,
                                    aiohttp.WSMsgType.CLOSED,
                                    aiohttp.WSMsgType.CLOSING,
                                ):
                                    raise RuntimeError(f"Kalshi ticker WebSocket closed during {stage}")
                                else:
                                    continue
                            if not self._running:
                                return
                            connected = True
                            break
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        detail = self._kalshi_request_exception_detail(exc, f"Kalshi ticker {stage}")
                        attempt_details.append(f"{host}: {detail}")
                        runtime = self._feed_runtime["Kalshi Ticker WebSocket Worker"]
                        runtime["last_error"] = " | ".join(attempt_details)
                        runtime["restart_count"] += 1
                if self._running and not connected:
                    delay = min(backoff_seconds, 20.0) + random.uniform(0.0, min(1.0, backoff_seconds * 0.25))
                    await asyncio.sleep(delay)
                    backoff_seconds = min(backoff_seconds * 2.0, 20.0)
                elif self._running:
                    await asyncio.sleep(0.25)

    @staticmethod
    def _kalshi_rest_base_urls(configured_base_url: str) -> List[str]:
        """Return the configured production host plus Kalshi's supported compatibility host."""
        primary = str(configured_base_url or "").strip().rstrip("/")
        if not primary:
            primary = "https://external-api.kalshi.com/trade-api/v2"
        host = primary.split("://", 1)[-1].split("/", 1)[0].lower()
        alternates = {
            "external-api.kalshi.com": "https://api.elections.kalshi.com/trade-api/v2",
            "api.elections.kalshi.com": "https://external-api.kalshi.com/trade-api/v2",
        }
        alternate = alternates.get(host)
        return [primary, alternate] if alternate and alternate != primary else [primary]
    @staticmethod
    def _kalshi_ws_urls() -> List[str]:
        """Recommended production WebSocket host followed by the supported legacy host."""
        return [
            "wss://external-api-ws.kalshi.com/trade-api/ws/v2",
            "wss://api.elections.kalshi.com/trade-api/ws/v2",
        ]

    @classmethod
    def _parse_brti_5hz_message(cls, event, now: Optional[float] = None):
        """Parse one official Kalshi 5Hz BRTI event and reject invalid/stale source ticks."""
        now = time.time() if now is None else float(now)
        if not isinstance(event, dict) or event.get("type") != "cfbenchmarks_value_5hz":
            return None
        msg = event.get("msg")
        if not isinstance(msg, dict) or msg.get("index_id") != "BRTI":
            return None
        value = cls._parse_brti_value(msg.get("value_usd"))
        source_ts = cls._parse_exchange_timestamp(msg.get("source_ts_ms"))
        if value is None or source_ts is None:
            return None
        if source_ts > now + 0.5 or now - source_ts > 10.0:
            return None
        return value, source_ts
    @staticmethod
    def _brti_ws_indexlist_has_brti(event, channel: str) -> Optional[bool]:
        """Return whether an indexlist response advertises BRTI; None means not an indexlist."""
        if not isinstance(event, dict) or event.get("type") != f"{channel}_indexlist":
            return None
        msg = event.get("msg")
        if not isinstance(msg, dict):
            return False
        index_ids = msg.get("index_ids")
        return isinstance(index_ids, list) and "BRTI" in index_ids

    @classmethod
    def _parse_brti_ws_message(cls, event, channel: str, now: Optional[float] = None):
        """Parse official BRTI ticks from either the 5Hz or standard value channel."""
        if not isinstance(event, dict) or event.get("type") != channel:
            return None
        if channel == "cfbenchmarks_value_5hz":
            return cls._parse_brti_5hz_message(event, now=now)
        if channel != "cfbenchmarks_value":
            return None
        msg = event.get("msg")
        if not isinstance(msg, dict) or msg.get("index_id") != "BRTI":
            return None
        raw = msg.get("data")
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except (TypeError, ValueError):
                return None
        if not isinstance(raw, dict) or raw.get("id") != "BRTI":
            return None
        value = cls._parse_brti_value(raw.get("value"))
        source_ts = cls._parse_exchange_timestamp(raw.get("time"))
        current = time.time() if now is None else float(now)
        if value is None or source_ts is None:
            return None
        if source_ts > current + 0.5 or current - source_ts > 10.0:
            return None
        return value, source_ts
    @staticmethod
    def _kalshi_request_exception_detail(exc: Exception, source: str) -> str:
        """Preserve timeout phase and exception type without exposing credentials."""
        exception_name = type(exc).__name__
        if exception_name == "ConnectionTimeoutError":
            phase = "connection establishment"
        elif exception_name == "SocketTimeoutError":
            phase = "socket read"
        elif isinstance(exc, asyncio.TimeoutError):
            phase = "overall request timeout or unclassified timeout"
        elif isinstance(exc, aiohttp.ClientConnectorError):
            phase = "DNS/TCP/TLS connection"
        else:
            phase = "request"
        message = str(exc).strip() or repr(exc)
        return f"{source} {phase} error ({exception_name}): {message[:240]}"

    @staticmethod
    def _brti_payload_shape_detail(payload) -> str:
        """Summarize response structure without logging index values or credentials."""
        if not isinstance(payload, dict):
            return f"BRTI HTTP 200 but unexpected response type: {type(payload).__name__}"
        data = payload.get("data", payload)
        inner = data.get("payload", data) if isinstance(data, dict) else data
        rows = inner if isinstance(inner, list) else ([inner] if isinstance(inner, dict) else [])
        first_keys = sorted(str(key) for key in rows[0].keys()) if rows and isinstance(rows[0], dict) else []
        outer_keys = sorted(str(key) for key in payload.keys())
        data_keys = sorted(str(key) for key in data.keys()) if isinstance(data, dict) else []
        return (
            "BRTI HTTP 200 but no fresh valid value; "
            f"outer_keys={outer_keys}, data_keys={data_keys}, "
            f"payload_type={type(inner).__name__}, rows={len(rows)}, "
            f"first_row_fields={first_keys}"
        )

    async def _poll_official_brti_rest(self, session):
        """Read the official CF Benchmarks BRTI passthrough if its WebSocket is down.

        This is an authenticated Kalshi endpoint and is used only as a recovery
        path for the same official BRTI index. It never substitutes spot or a
        synthetic benchmark. The upstream source timestamp, not HTTP receipt
        time, determines freshness.
        """
        signed_path = "/trade-api/v2/cfbenchmarks/latest_values"
        timeout = aiohttp.ClientTimeout(
            total=4.0, connect=2.0, sock_connect=2.0, sock_read=3.0
        )
        attempts = []
        for base_url in self._kalshi_rest_base_urls(settings.kalshi_public_base_url):
            host = base_url.split("://", 1)[-1].split("/", 1)[0]
            ts_ms = str(int(time.time() * 1000))
            headers = {
                "KALSHI-ACCESS-KEY": settings.kalshi_key_id or "",
                "KALSHI-ACCESS-SIGNATURE": self.sign_kalshi(
                    ts_ms, "GET", signed_path
                ),
                "KALSHI-ACCESS-TIMESTAMP": ts_ms,
            }
            try:
                async with session.get(
                    f"{base_url}/cfbenchmarks/latest_values",
                    params={"id": "BRTI"},
                    headers=headers,
                    timeout=timeout,
                ) as response:
                    if response.status != 200:
                        body = (await response.text())[:180]
                        attempts.append(
                            f"{host} HTTP {response.status}"
                            + (f": {body}" if body else "")
                        )
                        continue
                    payload = await response.json()
                    now = time.time()
                    parsed = self._parse_brti_latest_values_payload(payload, now=now)
                    if parsed is None:
                        attempts.append(
                            f"{host}: {self._brti_payload_shape_detail(payload)}"
                        )
                        continue
                    value, source_ts = parsed
                    age = now - source_ts
                    if not 0.0 <= age <= settings.stale_feed_threshold_sec:
                        attempts.append(
                            f"{host}: official BRTI source tick is not fresh "
                            f"(age={age:.3f}s)"
                        )
                        continue
                    return value, source_ts, host, attempts
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                attempts.append(
                    f"{host}: {self._kalshi_request_exception_detail(exc, 'BRTI REST passthrough')}"
                )
        return None, None, None, attempts
    async def _brti_rest_fallback_loop(self) -> None:
        """Continuously poll compact official BRTI latest_values only while WS data is stale."""
        async with aiohttp.ClientSession() as session:
            while self._running:
                age = safe_age_seconds(self.last_brti_ts)
                if (
                    self.brti_status == "LIVE"
                    and age is not None
                    and age <= settings.stale_feed_threshold_sec
                ):
                    self.brti_rest_detail = (
                        f"standby; official WebSocket tick fresh ({age:.2f}s old)"
                    )
                    await asyncio.sleep(2.0)
                    continue

                value, source_ts, host, attempts = (
                    await self._poll_official_brti_rest(session)
                )
                now = time.time()
                if value is not None and source_ts is not None:
                    source_age = max(0.0, now - source_ts)
                    if (
                        self._last_brti_source_ts is None
                        or source_ts > self._last_brti_source_ts
                    ):
                        with self._history_lock:
                            if self._last_brti_source_ts is not None and source_ts <= self._last_brti_source_ts:
                                continue
                            self.official_brti_price = value
                            self.last_brti_ts = source_ts
                            self.last_brti_received_ts = now
                            self._record_official_brti_tick(value, source_ts)
                            self.brti_status = "LIVE"
                            self._last_brti_source_ts = source_ts
                            self._last_brti_value = value
                        self.brti_rest_detail = (
                            f"LIVE via {host}; latest official source tick "
                            f"{source_age:.2f}s old"
                        )
                    elif source_age <= settings.stale_feed_threshold_sec:
                        self.brti_rest_detail = (
                            f"LIVE via {host}; latest official source tick "
                            f"already applied ({source_age:.2f}s old)"
                        )
                    else:
                        self.brti_rest_detail = (
                            f"not fresh via {host}; latest source tick "
                            f"{source_age:.2f}s old"
                        )
                elif attempts:
                    self.brti_rest_detail = "no fresh official BRTI: " + " | ".join(attempts)
                else:
                    self.brti_rest_detail = "no fresh official BRTI value returned"

                diagnostic = self.brti_rest_detail.lower()
                delay = (
                    15.0
                    if "http 401" in diagnostic
                    or "http 403" in diagnostic
                    or "entitlement" in diagnostic
                    else 2.0
                )
                await asyncio.sleep(delay)

    async def _brti_websocket_loop(self) -> None:
        """Stream official BRTI; verify subscription/index availability before waiting for ticks."""
        signed_path = "/trade-api/ws/v2"
        urls = self._kalshi_ws_urls()
        # Keep 5Hz as the primary official BRTI source; use the authenticated
        # standard one-second CF Benchmarks channel only if 5Hz is unavailable.
        channels = ("cfbenchmarks_value_5hz", "cfbenchmarks_value")
        backoff_seconds = 1.0
        async with aiohttp.ClientSession() as session:
            while self._running:
                attempt_details = []
                connected_to_tick_stream = False
                for channel in channels:
                    for url in urls:
                        if not self._running:
                            return
                        host = url.split("://", 1)[-1].split("/", 1)[0]
                        ts_ms = str(int(time.time() * 1000))
                        headers = {
                            "KALSHI-ACCESS-KEY": settings.kalshi_key_id or "",
                            "KALSHI-ACCESS-SIGNATURE": self.sign_kalshi(ts_ms, "GET", signed_path),
                            "KALSHI-ACCESS-TIMESTAMP": ts_ms,
                        }
                        stage = "WebSocket handshake"
                        try:
                            async with session.ws_connect(
                                url, headers=headers, heartbeat=15.0,
                                receive_timeout=15.0, timeout=10.0, autoping=True,
                            ) as ws:
                                stage = "subscription acknowledgement"
                                self.brti_detail = f"Connected to Kalshi {channel} via {host}; awaiting subscription acknowledgement"
                                await ws.send_json({
                                    "id": 1, "cmd": "subscribe",
                                    "params": {"channels": [channel], "index_ids": ["BRTI"]},
                                })
                                subscribed_sid = None
                                indexlist_confirmed = False
                                last_tick_mono = None
                                while self._running:
                                    if subscribed_sid is None:
                                        timeout = 4.0
                                        stage = "subscription acknowledgement"
                                    elif not indexlist_confirmed:
                                        timeout = 4.0
                                        stage = "BRTI indexlist response"
                                    elif last_tick_mono is None:
                                        timeout = 6.0 if channel == "cfbenchmarks_value" else 4.0
                                        stage = "first BRTI source tick"
                                    else:
                                        timeout = self.BRTI_TICK_IDLE_TIMEOUT_SECONDS
                                        stage = "next BRTI source tick"
                                    frame = await ws.receive(timeout=timeout)
                                    if frame.type == aiohttp.WSMsgType.TEXT:
                                        try:
                                            event = json.loads(frame.data)
                                        except (TypeError, ValueError):
                                            continue
                                        event_type = event.get("type") if isinstance(event, dict) else None
                                        if event_type == "error":
                                            error_msg = event.get("msg")
                                            raise RuntimeError(f"Kalshi {channel} subscription error: {str(error_msg)[:200]}")
                                        if event_type == "subscribed":
                                            msg = event.get("msg") if isinstance(event.get("msg"), dict) else {}
                                            if msg.get("channel") != channel:
                                                continue
                                            subscribed_sid = msg.get("sid", event.get("sid"))
                                            if subscribed_sid is None:
                                                raise RuntimeError(f"Kalshi acknowledged {channel} without a subscription ID")
                                            stage = "BRTI indexlist request"
                                            self.brti_detail = f"Subscribed to {channel} via {host}; verifying BRTI availability"
                                            await ws.send_json({
                                                "id": 2, "cmd": "update_subscription",
                                                "params": {"sid": subscribed_sid, "action": "indexlist"},
                                            })
                                            continue
                                        has_brti = self._brti_ws_indexlist_has_brti(event, channel)
                                        if has_brti is not None:
                                            if not has_brti:
                                                raise RuntimeError(f"Kalshi {channel} indexlist does not currently include BRTI")
                                            indexlist_confirmed = True
                                            stage = "first BRTI source tick"
                                            self.brti_detail = f"BRTI confirmed in {channel} indexlist via {host}; waiting for first tick"
                                            continue
                                        parsed = self._parse_brti_ws_message(event, channel)
                                        if parsed is None:
                                            continue
                                        value, source_ts = parsed
                                        if self._last_brti_source_ts is not None and source_ts <= self._last_brti_source_ts:
                                            continue
                                        with self._history_lock:
                                            if self._last_brti_source_ts is not None and source_ts <= self._last_brti_source_ts:
                                                continue
                                            self.official_brti_price = value
                                            self.last_brti_ts = source_ts
                                            self.last_brti_received_ts = time.time()
                                            self._record_official_brti_tick(value, source_ts)
                                            self.brti_status = "LIVE"
                                            label = "5Hz" if channel == "cfbenchmarks_value_5hz" else "1Hz fallback"
                                            self.brti_detail = f"Official CF Benchmarks BRTI {label} via {host}"
                                            self._last_brti_source_ts = source_ts
                                            self._last_brti_value = value
                                        last_tick_mono = asyncio.get_running_loop().time()
                                        backoff_seconds = 1.0
                                    elif frame.type == aiohttp.WSMsgType.ERROR:
                                        raise ws.exception() or RuntimeError(f"Kalshi {channel} WebSocket frame error")
                                    elif frame.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.CLOSING):
                                        raise RuntimeError(f"Kalshi {channel} WebSocket closed during {stage}")
                                    else:
                                        continue
                                if not self._running:
                                    return
                                raise RuntimeError(f"BRTI worker stopped during {stage}")
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            detail = self._kalshi_request_exception_detail(exc, f"BRTI {channel} {stage}")
                            attempt_details.append(f"{host}: {detail}")
                            self.brti_detail = "BRTI stream reconnecting: " + " | ".join(attempt_details)
                            if self.official_brti_price is None:
                                with self._history_lock:
                                    self.brti_status = "UNAVAILABLE"
                            # Do not mark a connected-but-unsubscribed socket LIVE.
                            # A prior official tick is downgraded by source-age checks.
                if self._running:
                    # The independent REST fallback worker continues checking
                    # latest_values while this worker reconnects the WebSocket.
                    self.brti_detail = (
                        "BRTI WebSocket reconnecting; REST latest-values worker active; "
                        + " | ".join(attempt_details)
                        + f"; retrying WebSocket in {backoff_seconds:.0f}s"
                    )
                    delay = min(backoff_seconds, 20.0) + random.uniform(
                        0.0, min(1.0, backoff_seconds * 0.25)
                    )
                    await asyncio.sleep(delay)
                    backoff_seconds = min(backoff_seconds * 2.0, 20.0)
    def get_feed_statuses(self) -> List[FeedStatus]:
        now = time.time()
        market_state = self.snapshot_market_state()
        active_spot_source = market_state["active_spot_source"]
        last_spot_ts = market_state["last_spot_ts"]
        last_book_ts = market_state["last_book_ts"]
        last_book_source = market_state["last_book_source"]
        last_kalshi_ts = market_state["last_kalshi_ts"]
        last_brti_ts = market_state["last_brti_ts"]
        kalshi_contract = market_state["kalshi_contract"]
        brti_price = market_state["official_brti_price"]
        current_brti_status = market_state["brti_status"]

        def status_for(ts):
            if not ts:
                return "UNAVAILABLE", None
            age = now - ts
            if age < -0.5:
                return "FUTURE_TIMESTAMP", age
            if age > settings.stale_feed_threshold_sec:
                return "STALE", age
            return "LIVE", age

        spot_status, spot_age = status_for(last_spot_ts)
        if spot_status == "LIVE" and active_spot_source != "BINANCE_SPOT":
            spot_status = "FALLBACK"
        spot_diagnostics = self._spot_diagnostics_snapshot()
        trade_integrity = {
            "trade_stream_source": market_state["trade_stream_source"],
            "trade_stream_connected_since_ts": market_state["trade_stream_connected_since_ts"],
            "trade_stream_integrity_ok": market_state["trade_stream_integrity_ok"],
            "active_spot_source_since_ts": market_state["active_spot_source_since_ts"],
        }
        book_levels = {
            "bid_levels": len(market_state["bids"]),
            "ask_levels": len(market_state["asks"]),
            "book_source": last_book_source,
            "active_spot_source": active_spot_source,
        }
        book_status, book_age = status_for(last_book_ts)
        if book_status in ("LIVE", "FALLBACK") and active_spot_source and last_book_source != active_spot_source:
            book_status = "SOURCE_MISMATCH"
        kalshi_status, kalshi_age = status_for(last_kalshi_ts)
        ws_heartbeat_age = safe_age_seconds(market_state["last_kalshi_ws_heartbeat_ts"], now)
        if kalshi_status == "LIVE" and (kalshi_contract is None or kalshi_contract.close_timestamp <= now):
            kalshi_status = "UNAVAILABLE"
        brti_status, brti_age = status_for(last_brti_ts)
        if current_brti_status == "UNAVAILABLE" or brti_price is None or not last_brti_ts:
            brti_status = "UNAVAILABLE"
        elif brti_status == "LIVE" and current_brti_status != "LIVE":
            brti_status = current_brti_status

        brti_detail = self.brti_detail
        if self.brti_rest_detail:
            brti_detail += f"; REST latest-values fallback: {self.brti_rest_detail}"
        if "reconnect" in brti_detail.lower() or "waiting for first tick" in brti_detail.lower():
            if last_brti_ts > 0 and brti_price is not None:
                cached_age = safe_age_seconds(last_brti_ts, now)
                if cached_age is not None:
                    brti_detail += (
                        f"; cached official BRTI value={brti_price:.2f}; "
                        f"last tick age={cached_age:.2f}s (not a new tick)"
                    )
            else:
                brti_detail += "; no prior official BRTI tick cached"

        kalshi_ws_runtime = self._feed_runtime.get("Kalshi Ticker WebSocket Worker", {})
        kalshi_diagnostics = {
            "active_contract_ticker": kalshi_contract.ticker if kalshi_contract else None,
            "contract_refresh_age_seconds": round(now - market_state["last_kalshi_contract_ts"], 2)
            if market_state["last_kalshi_contract_ts"] > 0 else None,
            "quote_snapshot_age_seconds": round(kalshi_age, 2) if kalshi_age is not None else None,
            "quote_snapshot_fresh": kalshi_status == "LIVE",
            "ticker_websocket_worker_state": kalshi_ws_runtime.get("state", "STOPPED"),
            "ticker_websocket_restart_count": int(kalshi_ws_runtime.get("restart_count", 0)),
            "ticker_websocket_last_error": kalshi_ws_runtime.get("last_error"),
            "websocket_heartbeat_age_seconds": round(ws_heartbeat_age, 2) if ws_heartbeat_age is not None else None,
            "auth_configured": bool(settings.kalshi_key_id and self._private_key is not None),
        }
        brti_ws_runtime = self._feed_runtime.get("BRTI Feed Worker", {})
        brti_rest_runtime = self._feed_runtime.get("BRTI REST Fallback Worker", {})
        brti_diagnostic_text = f"{brti_detail}; {self.brti_rest_detail}".lower()
        if "http 401" in brti_diagnostic_text or "http 403" in brti_diagnostic_text or "entitlement" in brti_diagnostic_text:
            entitlement_state = "ACCESS_DENIED"
        elif "indexlist does not currently include brti" in brti_diagnostic_text:
            entitlement_state = "INDEX_UNAVAILABLE"
        elif "subscription error" in brti_diagnostic_text:
            entitlement_state = "SUBSCRIPTION_REJECTED"
        elif self._private_key is None or not settings.kalshi_key_id:
            entitlement_state = "NOT_CONFIGURED"
        elif current_brti_status == "LIVE":
            entitlement_state = "AVAILABLE"
        else:
            entitlement_state = "UNCONFIRMED"
        if "subscription acknowledgement" in brti_diagnostic_text:
            subscription_state = "AWAITING_ACKNOWLEDGEMENT"
        elif "subscribed to" in brti_diagnostic_text or "confirmed in" in brti_diagnostic_text:
            subscription_state = "ACKNOWLEDGED"
        elif "subscription error" in brti_diagnostic_text:
            subscription_state = "REJECTED"
        else:
            subscription_state = "UNKNOWN"
        brti_diagnostics = {
            "authoritative_source": "CF_BENCHMARKS_BRTI",
            "index_id": "BRTI",
            "websocket_worker_state": brti_ws_runtime.get("state", "STOPPED"),
            "websocket_restart_count": int(brti_ws_runtime.get("restart_count", 0)),
            "websocket_last_error": brti_ws_runtime.get("last_error"),
            "websocket_detail": self.brti_detail,
            "subscription_state": subscription_state,
            "entitlement_state": entitlement_state,
            "rest_worker_state": brti_rest_runtime.get("state", "STOPPED"),
            "rest_restart_count": int(brti_rest_runtime.get("restart_count", 0)),
            "rest_last_error": brti_rest_runtime.get("last_error"),
            "rest_detail": self.brti_rest_detail,
            "last_official_tick_epoch": last_brti_ts or None,
            "last_official_tick_age_seconds": round(brti_age, 2) if brti_age is not None else None,
            "official_tick_fresh": brti_status == "LIVE" and current_brti_status == "LIVE",
            "auth_configured": bool(settings.kalshi_key_id and self._private_key is not None),
        }
        statuses = [
            FeedStatus(
                name="Primary Spot Feed", status=spot_status,
                last_updated_iso=iso_now(last_spot_ts) if last_spot_ts > 0 else None,
                age_seconds=round(spot_age, 2) if spot_age is not None else None,
                detail=f"{active_spot_source}; trade stream={trade_integrity['trade_stream_source']}; integrity={'VERIFIED' if trade_integrity['trade_stream_integrity_ok'] else 'UNVERIFIED'}",
                diagnostics={**spot_diagnostics, **trade_integrity},
            ),
            FeedStatus(
                name="Order Book Depth", status=book_status,
                last_updated_iso=iso_now(last_book_ts) if last_book_ts > 0 else None,
                age_seconds=round(book_age, 2) if book_age is not None else None,
                detail=f"{book_levels['bid_levels']} bid / {book_levels['ask_levels']} ask levels; source={book_levels['book_source']}",
                diagnostics=book_levels,
            ),
            FeedStatus(
                name="Kalshi KXBTC15M", status=kalshi_status,
                last_updated_iso=iso_now(last_kalshi_ts) if last_kalshi_ts > 0 else None,
                age_seconds=round(kalshi_age, 2) if kalshi_age is not None else None,
                detail=(
                    self.kalshi_status_detail
                    + (f"; WebSocket heartbeat {ws_heartbeat_age:.1f}s ago"
                       if ws_heartbeat_age is not None and ws_heartbeat_age <= 25.0 else "")
                ),
                diagnostics=kalshi_diagnostics,
            ),
            FeedStatus(
                name="CF Benchmarks BRTI", status=brti_status,
                last_updated_iso=iso_now(last_brti_ts) if last_brti_ts > 0 else None,
                age_seconds=round(brti_age, 2) if brti_age is not None else None,
                detail=brti_detail,
                diagnostics=brti_diagnostics,
            ),
        ]
        for name, runtime in self._feed_runtime.items():
            if runtime.get("restart_count", 0) or runtime.get("state") not in (None, "STOPPED"):
                age = safe_age_seconds(runtime.get("started_ts"), now)
                detail = (
                    f"worker state={runtime.get('state')}; worker uptime={age:.2f}s"
                    if age is not None
                    else f"worker state={runtime.get('state')}; uptime unavailable"
                )
                detail += f"; restarts={runtime.get('restart_count', 0)}"
                if runtime.get("last_error"):
                    detail += f"; last_error={runtime['last_error']}"
                statuses.append(FeedStatus(
                    name=name, status=runtime.get("state", "STOPPED"),
                    last_updated_iso=None, age_seconds=None, detail=detail,
                    diagnostics=spot_diagnostics if name == "Spot Feed Worker" else {},
                ))
        return statuses
