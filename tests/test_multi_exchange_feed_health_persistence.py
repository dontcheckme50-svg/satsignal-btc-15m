import json
from contextlib import contextmanager

from app.database import PredictionLedger


class _Cursor:
    lastrowid = 17


class _Connection:
    def __init__(self):
        self.calls = []

    def execute(self, sql, params):
        self.calls.append((sql, params))
        return _Cursor()


class _Ledger(PredictionLedger):
    def __init__(self):
        self.connection = _Connection()

    @contextmanager
    def _connection(self):
        yield self.connection


def test_multi_exchange_reference_persists_feed_health_and_trade_flow():
    ledger = _Ledger()
    snapshot = {
        "reference_price": 100.0,
        "status": "PARTIAL",
        "usd_venue_count_live": 1,
        "included_venues": ["KRAKEN"],
        "outlier_venues": [],
        "venues": [{
            "venue": "COINBASE",
            "quote": "USD",
            "status": "UNAVAILABLE",
            "connected": False,
            "book_snapshot_ready": False,
            "age_seconds": None,
            "book_update_age_seconds": None,
            "freshness_source": "BOOK_UPDATE",
            "last_message_age_seconds": 2.5,
            "last_trade_age_seconds": None,
            "last_exchange_event_age_seconds": None,
            "last_exchange_event_source": None,
            "last_exchange_dispatch_age_seconds": None,
            "last_exchange_dispatch_source": None,
            "last_book_event_age_seconds": None,
            "last_book_event_source": None,
            "last_ticker_age_seconds": None,
            "reconnects": 9,
            "last_error": "subscription acknowledgement missing",
            "trade_flow": {
                "latest_trade_age_seconds": None,
                "windows": {"15": {"status": "QUIET", "trade_count": 0}},
            },
        }],
    }

    row_id = ledger.record_multi_exchange_reference(
        1_800_000_000.0, "KXBTC15M-TEST", 100.0, 100.1, 99.9, snapshot
    )

    assert row_id == 17
    params = ledger.connection.calls[0][1]
    venues = json.loads(params[12])
    coinbase = venues[0]
    assert coinbase["connected"] is False
    assert coinbase["book_snapshot_ready"] is False
    assert coinbase["last_message_age_seconds"] == 2.5
    assert coinbase["reconnects"] == 9
    assert coinbase["last_error"] == "subscription acknowledgement missing"
    assert coinbase["trade_flow"]["windows"]["15"]["status"] == "QUIET"


def test_multi_exchange_reference_bounds_persisted_error_text():
    ledger = _Ledger()
    snapshot = {
        "venues": [{
            "venue": "COINBASE",
            "last_error": "x" * 900,
        }]
    }

    ledger.record_multi_exchange_reference(
        1_800_000_000.0, "KXBTC15M-TEST", None, None, None, snapshot
    )

    coinbase = json.loads(ledger.connection.calls[0][1][12])[0]
    assert coinbase["last_error"] == "x" * 500
