import time
from types import SimpleNamespace

from app.orchestrator import _LedgerTimingProxy


def test_ledger_timing_proxy_preserves_return_value_and_records_latency():
    ledger = SimpleNamespace(read_value=lambda value: value + 7)
    proxy = _LedgerTimingProxy(ledger)

    assert proxy.read_value(5) == 12

    timings = proxy.snapshot_timings()
    assert timings["read_value"]["calls"] == 1
    assert timings["read_value"]["last_ms"] >= 0.0
    assert timings["read_value"]["max_ms"] >= timings["read_value"]["last_ms"]


def test_ledger_timing_proxy_records_failed_calls_without_swallowing_errors():
    def fail():
        raise RuntimeError("database unavailable")

    proxy = _LedgerTimingProxy(SimpleNamespace(write_value=fail))

    try:
        proxy.write_value()
    except RuntimeError as exc:
        assert str(exc) == "database unavailable"
    else:
        raise AssertionError("ledger exception should propagate")

    assert proxy.snapshot_timings()["write_value"]["calls"] == 1
