from collections import deque
from types import SimpleNamespace

from app.models import (
    AbsorptionReversalReport,
    ContractInfo,
    RadarLeadershipReport,
    Signal,
)
from app.orchestrator import PredictorOrchestrator


class _AbsorptionEngine:
    WINDOW_SECONDS = 15.0

    def __init__(self, error=None):
        self.error = error
        self.received_trades = None
        self.received_bars = None

    def analyze(self, **kwargs):
        self.received_trades = kwargs["trades"]
        self.received_bars = kwargs["bars_1s"]
        if self.error:
            raise self.error
        return AbsorptionReversalReport(status="READY", classification="FLOW_ALIGNED")


class _LeadershipEngine:
    def __init__(self, error=None):
        self.error = error
        self.received_absorption = None

    def analyze(self, evidence, absorption, contract, **kwargs):
        self.received_absorption = absorption
        if self.error:
            raise self.error
        return RadarLeadershipReport(status="READY", effective_control=Signal.UP)


def _diagnostic_orchestrator(absorption_error=None, leadership_error=None):
    orchestrator = object.__new__(PredictorOrchestrator)
    hub = SimpleNamespace(trades=deque(
        [(ts, 100000.0, 0.01, False) for ts in range(960, 1001)],
        maxlen=50000,
    ))
    # Match the production snapshot interface while keeping this lightweight
    # diagnostic fixture independent of MarketDataHub and its database setup.
    hub.snapshot_trade_history = lambda: list(hub.trades)
    orchestrator.hub = hub
    orchestrator.absorption_reversal_engine = _AbsorptionEngine(absorption_error)
    orchestrator.radar_leadership_engine = _LeadershipEngine(leadership_error)
    orchestrator.radar_absorption_errors = 0
    orchestrator.radar_leadership_errors = 0
    return orchestrator


def _inputs():
    contract = ContractInfo(
        ticker="KXBTC15M-DIAGNOSTIC",
        strike_price=100000.0,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=900.0,
        close_timestamp=1800.0,
        seconds_remaining=800.0,
        checkpoint_seconds_remaining=80.0,
        is_official_kalshi=True,
    )
    evidence = SimpleNamespace(signal=Signal.UP)
    bars = [(ts, 100000.0, 1.0) for ts in range(970, 1001)]
    return contract, evidence, bars


def test_radar_diagnostics_only_scan_the_required_30_second_trade_window():
    orchestrator = _diagnostic_orchestrator()
    # Older records simulate a full, busy 50k trade buffer.
    orchestrator.hub.trades = deque(
        [(ts, 100000.0, 0.01, False) for ts in range(1, 1001)],
        maxlen=50000,
    )
    contract, evidence, bars = _inputs()

    absorption, leadership = orchestrator._analyze_radar_diagnostics(
        1000.0, contract, 0.1, bars, evidence
    )

    assert absorption.status == "READY"
    assert leadership.status == "READY"
    assert len(orchestrator.absorption_reversal_engine.received_trades) == 31
    assert min(t[0] for t in orchestrator.absorption_reversal_engine.received_trades) == 970
    assert min(b[0] for b in orchestrator.absorption_reversal_engine.received_bars) == 970


def test_absorption_exception_is_isolated_and_leadership_still_runs():
    orchestrator = _diagnostic_orchestrator(absorption_error=RuntimeError("simulated detector failure"))
    contract, evidence, bars = _inputs()

    absorption, leadership = orchestrator._analyze_radar_diagnostics(
        1000.0, contract, 0.1, bars, evidence
    )

    assert absorption.status == "UNAVAILABLE"
    assert "RuntimeError" in absorption.rationale
    assert leadership.status == "READY"
    assert orchestrator.radar_absorption_errors == 1
    assert orchestrator.radar_leadership_errors == 0


def test_leadership_exception_is_isolated_after_absorption_succeeds():
    orchestrator = _diagnostic_orchestrator(leadership_error=RuntimeError("simulated leadership failure"))
    contract, evidence, bars = _inputs()

    absorption, leadership = orchestrator._analyze_radar_diagnostics(
        1000.0, contract, 0.1, bars, evidence
    )

    assert absorption.status == "READY"
    assert leadership.status == "UNAVAILABLE"
    assert "RuntimeError" in leadership.rationale
    assert orchestrator.radar_leadership_errors == 1


def test_radar_diagnostic_failure_does_not_mutate_core_evidence():
    orchestrator = _diagnostic_orchestrator(
        absorption_error=RuntimeError("simulated detector failure"),
        leadership_error=RuntimeError("simulated leadership failure"),
    )
    contract, evidence, bars = _inputs()
    original_signal = evidence.signal

    absorption, leadership = orchestrator._analyze_radar_diagnostics(
        1000.0, contract, 0.1, bars, evidence
    )

    assert absorption.status == "UNAVAILABLE"
    assert leadership.status == "UNAVAILABLE"
    assert evidence.signal == original_signal
