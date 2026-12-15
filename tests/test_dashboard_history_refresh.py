import asyncio
from types import SimpleNamespace

import pytest

from app.database import PredictionLedger
from app.feeds import MarketDataHub
from app.models import Signal
from app.orchestrator import PredictorOrchestrator


@pytest.mark.asyncio
async def test_dashboard_history_refresh_is_throttled_and_runs_on_contract_change(monkeypatch):
    ledger = PredictionLedger()
    hub = MarketDataHub()
    orchestrator = PredictorOrchestrator(hub, ledger)
    clock = {"now": 1000.0}
    cycles = {"count": 0}
    calls = {
        "scoreboard": 0,
        "predictions": 0,
        "trades": 0,
        "checkpoint_predictions": 0,
        "checkpoint_scoreboard": 0,
    }

    def count(name, result):
        def read(*args, **kwargs):
            calls[name] += 1
            return result
        return read

    ledger.get_scoreboard = count("scoreboard", None)
    ledger.get_recent_predictions = count("predictions", [])
    ledger.get_recent_trades = count("trades", [])
    ledger.get_checkpoint_predictions = count("checkpoint_predictions", [])
    ledger.get_checkpoint_scoreboard = count("checkpoint_scoreboard", [])

    def fake_evaluate_once(now=None, record_to_db=True):
        cycles["count"] += 1
        ticker = "KXBTC15M-FIRST" if cycles["count"] < 8 else "KXBTC15M-SECOND"
        return SimpleNamespace(
            contract=SimpleNamespace(ticker=ticker),
            final=SimpleNamespace(signal=Signal.WAIT),
        )

    async def fake_execute(*args, **kwargs):
        return None

    async def controlled_sleep(_seconds):
        clock["now"] += 1.0
        if cycles["count"] >= 25:
            orchestrator.stop()

    monkeypatch.setattr("app.orchestrator.time.time", lambda: clock["now"])
    monkeypatch.setattr("app.orchestrator.asyncio.sleep", controlled_sleep)
    orchestrator.evaluate_once = fake_evaluate_once
    orchestrator._publish_scoreboard_snapshot = lambda evaluated, *args, **kwargs: evaluated
    monkeypatch.setattr(orchestrator.executor, "evaluate_and_execute", fake_execute)
    orchestrator._schedule_settlement_reconciliation = lambda *args, **kwargs: None

    await orchestrator.run()

    # First cycle, contract rollover, and 15 seconds after rollover each refresh once.
    assert calls == {
        "scoreboard": 3,
        "predictions": 3,
        "trades": 3,
        "checkpoint_predictions": 3,
        "checkpoint_scoreboard": 3,
    }
    assert orchestrator._last_dashboard_history_refresh_ticker == "KXBTC15M-SECOND"

# Retargeted to current main after radar stability integration.
