from types import SimpleNamespace

from app.models import ContractInfo, FinalDecisionReport, Signal
from app.checkpoint_shadow_policy import build_checkpoint_shadow_candidate
from app.orchestrator import PredictorOrchestrator, _apply_actionability_interlock, _resolve_forecast


class FakeLedger:
    def __init__(self):
        self.rows = {}

    def get_checkpoint_predictions(self, contract_ticker, limit=10):
        return [dict(row) for (ticker, _kind), row in self.rows.items() if ticker == contract_ticker]

    def record_checkpoint_prediction(self, **kwargs):
        key = (kwargs["contract_ticker"], kwargs["checkpoint_type"])
        if key not in self.rows:
            row = dict(kwargs, id=len(self.rows) + 1, settled=False, settlement_source=None,
                       settlement_price=None, actual_outcome=None, won=None, payload=kwargs.get("payload") or {})
            self.rows[key] = row
        return dict(self.rows[key])


class FakeFinal:
    def __init__(self, signal, directional_signal=None):
        self.signal = signal
        self.directional_signal = signal if directional_signal is None else directional_signal
        self.confidence = 70.0
        self.up_probability = 0.70 if self.directional_signal == Signal.UP else 0.30 if self.directional_signal == Signal.DOWN else 0.50
        self.down_probability = 1.0 - self.up_probability
        self.rationale = "test verdict"

    def model_dump(self):
        return {"signal": self.signal.value, "confidence": self.confidence}


def _orchestrator():
    orchestrator = object.__new__(PredictorOrchestrator)
    orchestrator.ledger = FakeLedger()
    return orchestrator


def _contract(remaining, official=True):
    return ContractInfo(
        ticker="KXBTC15M-CHECKPOINT-SCHEDULE",
        strike_price=90000.0,
        strike_source="KALSHI_OFFICIAL" if official else "SYNTHETIC_OPEN_PROXY",
        open_timestamp=1000.0,
        close_timestamp=1900.0,
        seconds_remaining=remaining,
        checkpoint_seconds_remaining=remaining % 180.0,
        is_official_kalshi=official,
    )


def _radar(reversal=False, side=Signal.DOWN):
    return SimpleNamespace(
        effective_control=side,
        reversal_confirmed=reversal,
        model_dump=lambda: {"reversal_confirmed": reversal, "effective_control": side.value},
    )


def _evidence():
    return SimpleNamespace(live_price=90010.0, model_dump=lambda: {"live_price": 90010.0})


def test_checkpoint_lifecycle_records_10m_7m_and_conditional_5m_once():
    orchestrator = _orchestrator()
    contract = _contract(600.0)

    orchestrator._update_checkpoint_lifecycle(contract, FakeFinal(Signal.UP), _radar(), _evidence(), 1000.0, True)
    orchestrator._update_checkpoint_lifecycle(contract.model_copy(update={"seconds_remaining": 420.0}), FakeFinal(Signal.DOWN), _radar(), _evidence(), 1180.0, True)
    orchestrator._update_checkpoint_lifecycle(contract.model_copy(update={"seconds_remaining": 300.0}), FakeFinal(Signal.DOWN), _radar(), _evidence(), 1300.0, True)

    rows = {kind: row for (_ticker, kind), row in orchestrator.ledger.rows.items()}
    assert set(rows) == {"PRIMARY_10M", "CONFIRM_7M", "BACKUP_5M"}
    assert rows["PRIMARY_10M"]["signal"] == "UP"
    assert rows["CONFIRM_7M"]["status"] == "REVERSED"
    assert rows["BACKUP_5M"]["signal"] == "DOWN"
    assert rows["BACKUP_5M"]["status"] == "BACKUP_AFTER_UNCONFIRMED_PRIMARY_LOCKED"


def test_checkpoint_5m_backup_is_recorded_when_primary_was_pass():
    orchestrator = _orchestrator()
    contract = _contract(600.0)
    orchestrator._update_checkpoint_lifecycle(contract, FakeFinal(Signal.WAIT), _radar(), _evidence(), 1000.0, True)
    orchestrator._update_checkpoint_lifecycle(contract.model_copy(update={"seconds_remaining": 420.0}), FakeFinal(Signal.DOWN), _radar(), _evidence(), 1180.0, True)
    orchestrator._update_checkpoint_lifecycle(contract.model_copy(update={"seconds_remaining": 300.0}), FakeFinal(Signal.DOWN), _radar(), _evidence(), 1300.0, True)

    rows = {kind: row for (_ticker, kind), row in orchestrator.ledger.rows.items()}
    assert rows["PRIMARY_10M"]["signal"] == "WAIT"
    assert rows["BACKUP_5M"]["signal"] == "DOWN"
    assert rows["BACKUP_5M"]["status"] == "BACKUP_AFTER_PRIMARY_PASS_LOCKED"


def test_checkpoint_reversal_warning_is_separate_and_recorded_once():
    orchestrator = _orchestrator()
    contract = _contract(500.0)
    orchestrator._update_checkpoint_lifecycle(contract, FakeFinal(Signal.UP), _radar(), _evidence(), 1100.0, True)
    radar = _radar(reversal=True, side=Signal.DOWN)
    orchestrator._update_checkpoint_lifecycle(contract, FakeFinal(Signal.UP), radar, _evidence(), 1101.0, True)
    orchestrator._update_checkpoint_lifecycle(contract, FakeFinal(Signal.UP), radar, _evidence(), 1102.0, True)

    warnings = [row for (_ticker, kind), row in orchestrator.ledger.rows.items() if kind == "REVERSAL_WARNING"]
    assert len(warnings) == 1
    assert warnings[0]["signal"] == "DOWN"
    assert warnings[0]["reference_signal"] == "UP"


def test_checkpoint_lifecycle_never_records_proxy_lockout_or_nonpersistent_cycles():
    orchestrator = _orchestrator()
    final, radar, evidence = FakeFinal(Signal.UP), _radar(), _evidence()
    orchestrator._update_checkpoint_lifecycle(_contract(600.0, official=False), final, radar, evidence, 1000.0, True)
    orchestrator._update_checkpoint_lifecycle(_contract(600.0), final, radar, evidence, 1000.0, False)
    orchestrator._update_checkpoint_lifecycle(_contract(60.0), final, radar, evidence, 1000.0, True)
    assert orchestrator.ledger.rows == {}



def test_checkpoint_locks_qualified_forecast_even_when_actionability_waits():
    orchestrator = _orchestrator()
    contract = _contract(600.0)
    final = FakeFinal(Signal.WAIT, directional_signal=Signal.UP)

    orchestrator._update_checkpoint_lifecycle(contract, final, _radar(), _evidence(), 1000.0, True)
    orchestrator._update_checkpoint_lifecycle(contract.model_copy(update={"seconds_remaining": 420.0}), final, _radar(), _evidence(), 1180.0, True)

    rows = {kind: row for (_ticker, kind), row in orchestrator.ledger.rows.items()}
    assert rows["PRIMARY_10M"]["signal"] == "UP"
    assert rows["PRIMARY_10M"]["status"] == "LOCKED"
    assert rows["CONFIRM_7M"]["signal"] == "UP"
    assert rows["CONFIRM_7M"]["status"] == "CONFIRMED"


def test_checkpoint_uses_official_win_radar_when_model_direction_is_wait():
    orchestrator = _orchestrator()
    contract = _contract(600.0)
    final = FakeFinal(Signal.WAIT, directional_signal=Signal.WAIT)
    settlement_radar = SimpleNamespace(
        status="READY",
        signal=Signal.UP,
        confidence=64.0,
        up_probability=0.57,
        down_probability=0.43,
        rationale="Official BRTI probability favors UP.",
    )

    orchestrator._update_checkpoint_lifecycle(
        contract, final, _radar(), _evidence(), 1000.0, True,
        settlement_win_radar=settlement_radar,
    )

    primary = orchestrator.ledger.rows[(contract.ticker, "PRIMARY_10M")]
    assert primary["signal"] == "UP"
    assert primary["confidence"] == 64.0
    assert primary["up_prob"] == 0.57
    assert primary["down_prob"] == 0.43
    assert primary["status"] == "LOCKED"


def test_two_minute_settlement_checkpoint_uses_only_qualified_satsignal_direction_and_freezes_once():
    orchestrator = _orchestrator()
    contract = _contract(120.0)
    final = FakeFinal(Signal.WAIT, directional_signal=Signal.UP)
    final.confidence = 74.0
    final.up_probability = 0.74
    final.down_probability = 0.26
    radar = _radar()
    radar.kalshi_market_status = "READY"
    radar.kalshi_market_signal = Signal.DOWN
    radar.kalshi_yes_probability = 0.30
    radar.kalshi_quote_spread = 0.04
    radar.model_dump = lambda: {
        "effective_control": "WAIT",
        "reversal_confirmed": False,
        "kalshi_market_status": "READY",
        "kalshi_market_signal": "DOWN",
        "kalshi_yes_probability": 0.30,
        "kalshi_quote_spread": 0.04,
    }
    context = {
        "official_brti": {"price": 89990.0, "age_seconds": 0.5, "strike": 90000.0},
        "external_market_comparison": {
            "role": "INFORMATIONAL_ONLY",
            "signal": "DOWN",
            "yes_probability": 0.30,
        },
    }

    orchestrator._update_checkpoint_lifecycle(
        contract, final, radar, _evidence(), 1780.0, True,
        settlement_evidence_context=context,
    )

    row = orchestrator.ledger.rows[(contract.ticker, "SETTLEMENT_2M")]
    capture = row["payload"]["settlement_2m_evidence_v1"]
    assert row["signal"] == "UP"
    assert row["status"] == "RESEARCH_CAPTURED"
    assert row["confidence"] == 74.0
    assert row["up_prob"] == 0.74
    assert row["down_prob"] == 0.26
    assert capture["forecast_source"] == "FINAL_DECISION_DIRECTIONAL_SIGNAL"
    assert capture["forecast_direction"] == "UP"
    assert capture["actionability_signal"] == "WAIT"
    assert capture["kalshi_role"] == "COMPARISON_ONLY_NOT_A_DIRECTION_INPUT"
    assert capture["evidence_context"]["external_market_comparison"]["signal"] == "DOWN"

    later_opposite = FakeFinal(Signal.DOWN, directional_signal=Signal.DOWN)
    later_opposite.confidence = 91.0
    later_opposite.up_probability = 0.09
    later_opposite.down_probability = 0.91
    orchestrator._update_checkpoint_lifecycle(
        contract.model_copy(update={"seconds_remaining": 110.0}),
        later_opposite, radar, _evidence(), 1790.0, True,
        settlement_evidence_context={"external_market_comparison": {"signal": "UP"}},
    )

    frozen = orchestrator.ledger.rows[(contract.ticker, "SETTLEMENT_2M")]
    assert frozen["signal"] == "UP"
    assert frozen["confidence"] == 74.0
    assert frozen["payload"]["settlement_2m_evidence_v1"]["forecast_direction"] == "UP"


def test_two_minute_checkpoint_records_wait_when_evidence_gate_is_not_qualified():
    orchestrator = _orchestrator()
    contract = _contract(90.0)
    final = FakeFinal(Signal.WAIT, directional_signal=Signal.WAIT)
    final.confidence = 50.0
    final.up_probability = 0.50
    final.down_probability = 0.50

    orchestrator._update_checkpoint_lifecycle(
        contract, final, _radar(), _evidence(), 1810.0, True,
        settlement_evidence_context={"input_health": {"official_brti_fresh": True}},
    )

    row = orchestrator.ledger.rows[(contract.ticker, "SETTLEMENT_2M")]
    capture = row["payload"]["settlement_2m_evidence_v1"]
    assert row["signal"] == "WAIT"
    assert row["status"] == "RESEARCH_PASS"
    assert capture["forecast_direction"] == "WAIT"
    assert capture["late_capture"] is True
    assert capture["capture_target_seconds"] == 120.0


def test_actionability_interlock_preserves_early_direction_and_probabilities():
    final = FinalDecisionReport(
        signal=Signal.UP,
        directional_signal=Signal.UP,
        confidence=68.0,
        up_probability=0.63,
        down_probability=0.37,
        agreement_status="STRONG_CONSENSUS",
        agreement_details=["model evidence agrees"],
        rationale="model forecast UP",
    )

    blocked = _apply_actionability_interlock(final, "spot/BRTI disagreement")

    assert blocked.signal == Signal.WAIT
    assert blocked.directional_signal == Signal.UP
    assert blocked.confidence == 68.0
    assert blocked.up_probability == 0.63
    assert blocked.down_probability == 0.37
    assert blocked.agreement_status == "BLOCKED_BY_ACTIONABILITY_INTERLOCK"
    assert "Directional forecast remains UP" in blocked.rationale


def test_checkpoint_uses_model_probability_argmax_before_official_radar_when_direction_waits():
    orchestrator = _orchestrator()
    contract = _contract(600.0)
    final = FakeFinal(Signal.WAIT, directional_signal=Signal.WAIT)
    final.confidence = 58.0
    final.up_probability = 0.515
    final.down_probability = 0.485
    settlement_radar = SimpleNamespace(
        status="READY",
        signal=Signal.DOWN,
        confidence=66.0,
        up_probability=0.42,
        down_probability=0.58,
        rationale="Official BRTI radar favors DOWN.",
    )

    orchestrator._update_checkpoint_lifecycle(
        contract, final, _radar(), _evidence(), 1000.0, True,
        settlement_win_radar=settlement_radar,
    )

    primary = orchestrator.ledger.rows[(contract.ticker, "PRIMARY_10M")]
    assert primary["signal"] == "UP"
    assert primary["confidence"] == 58.0
    assert primary["up_prob"] == 0.515
    assert primary["down_prob"] == 0.485
    assert "Most likely settlement side from model probability: UP" in primary["rationale"]
    assert "Trade action remains separate" in primary["rationale"]


def test_engine_e_and_checkpoint_share_model_probability_forecast_resolution():
    final = FakeFinal(Signal.WAIT, directional_signal=Signal.WAIT)
    final.confidence = 58.0
    final.up_probability = 0.515
    final.down_probability = 0.485
    settlement_radar = SimpleNamespace(
        status="READY",
        signal=Signal.DOWN,
        confidence=66.0,
        up_probability=0.42,
        down_probability=0.58,
        rationale="Official BRTI radar favors DOWN.",
    )

    direction, source, confidence, up_probability, down_probability = _resolve_forecast(
        final, settlement_radar
    )

    assert direction == Signal.UP
    assert source == "MODEL_PROBABILITY"
    assert confidence == 58.0
    assert up_probability == 0.515
    assert down_probability == 0.485


def test_shadow_candidate_requires_fresh_official_brti_and_kalshi_agreement():
    evidence = {
        "official_brti_price": 90012.0,
        "official_brti_age_seconds": 0.4,
        "brti_conflict": False,
    }
    market = {
        "kalshi_market_status": "READY",
        "kalshi_market_signal": "UP",
    }

    candidate = build_checkpoint_shadow_candidate(
        "PRIMARY_10M", Signal.UP, 65.0, evidence, market
    )

    assert candidate["eligible"] is True
    assert candidate["signal"] == "UP"
    assert candidate["shadow_only"] is True
    assert candidate["policy_id"] == "CHECKPOINT_SHADOW_GUARD_V1"
    assert candidate["reasons"] == []


def test_shadow_candidate_rejects_stale_brti_conflict_or_opposing_kalshi():
    evidence = {
        "official_brti_price": 90012.0,
        "official_brti_age_seconds": 6.0,
        "brti_conflict": True,
    }
    market = {
        "kalshi_market_status": "READY",
        "kalshi_market_signal": "DOWN",
    }

    candidate = build_checkpoint_shadow_candidate(
        "CONFIRM_7M", Signal.UP, 80.0, evidence, market
    )

    assert candidate["eligible"] is False
    assert candidate["signal"] == "WAIT"
    assert "OFFICIAL_BRTI_NOT_FRESH" in candidate["reasons"]
    assert "SPOT_BRTI_CONFLICT_OR_UNKNOWN" in candidate["reasons"]
    assert "KALSHI_MARKET_DOES_NOT_CONFIRM" in candidate["reasons"]


def test_shadow_candidate_requires_confidence_floor_and_never_uses_missing_brti():
    candidate = build_checkpoint_shadow_candidate(
        "BACKUP_5M",
        Signal.DOWN,
        64.9,
        {"official_brti_price": None, "official_brti_age_seconds": None, "brti_conflict": False},
        {"kalshi_market_status": "READY", "kalshi_market_signal": "DOWN"},
    )

    assert candidate["eligible"] is False
    assert candidate["signal"] == "WAIT"
    assert "OFFICIAL_BRTI_PRICE_UNAVAILABLE" in candidate["reasons"]
    assert "OFFICIAL_BRTI_NOT_FRESH" in candidate["reasons"]
    assert "CONFIDENCE_BELOW_FLOOR" in candidate["reasons"]


def test_shadow_candidate_is_persisted_without_changing_official_checkpoint():
    orchestrator = _orchestrator()
    contract = _contract(600.0)
    evidence = SimpleNamespace(
        live_price=90010.0,
        model_dump=lambda: {
            "live_price": 90010.0,
            "official_brti_price": 90012.0,
            "official_brti_age_seconds": 0.4,
            "brti_conflict": False,
        },
    )
    radar = _radar(side=Signal.UP)
    radar.model_dump = lambda: {
        "effective_control": "UP",
        "kalshi_market_status": "READY",
        "kalshi_market_signal": "UP",
    }
    final = FakeFinal(Signal.UP)

    orchestrator._update_checkpoint_lifecycle(
        contract, final, radar, evidence, 1000.0, True
    )

    row = orchestrator.ledger.rows[(contract.ticker, "PRIMARY_10M")]
    candidate = row["payload"]["checkpoint_shadow_candidate_v1"]

    assert row["signal"] == "UP"
    assert row["up_prob"] == final.up_probability
    assert candidate["eligible"] is True
    assert candidate["signal"] == "UP"
    assert candidate["shadow_only"] is True

def test_market_direction_shadow_is_persisted_without_changing_checkpoint_forecast():
    orchestrator = _orchestrator()
    contract = _contract(600.0)
    final = FakeFinal(Signal.UP)
    market_shadow = SimpleNamespace(
        status="READY",
        signal=Signal.DOWN,
        score=-0.31,
        strength=31.0,
        evidence_quality=0.82,
        contributing_families=("aggressive_flow", "price_response"),
        rationale="Strike-independent market read: DOWN.",
    )

    orchestrator._update_checkpoint_lifecycle(
        contract, final, _radar(), _evidence(), 1000.0, True,
        market_direction_shadow=market_shadow,
    )

    row = orchestrator.ledger.rows[(contract.ticker, "PRIMARY_10M")]
    shadow = row["payload"]["market_direction_shadow_v1"]

    assert row["signal"] == "UP"
    assert row["up_prob"] == final.up_probability
    assert shadow["signal"] == "DOWN"
    assert shadow["shadow_only"] is True
    assert shadow["contributing_families"] == ["aggressive_flow", "price_response"]
