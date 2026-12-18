import pytest
from app.config import settings
from datetime import datetime, timezone
from app.database import PredictionLedger
from app.feeds import MarketDataHub
from app.models import ContractInfo, FinalDecisionReport, MarketRegime, PredictionRecord, Signal
from app.orchestrator import PredictorOrchestrator


def _official_contract(ticker: str, now: float, remaining: float = 800.0, strike: float = 90000.0):
    return ContractInfo(
        ticker=ticker,
        strike_price=strike,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=now - 10.0,
        close_timestamp=now + remaining,
        seconds_remaining=remaining,
        checkpoint_seconds_remaining=remaining % 180 or 180.0,
        is_official_kalshi=True,
        yes_bid_dollars=0.20,
        yes_ask_dollars=0.21,
        no_bid_dollars=0.79,
        no_ask_dollars=0.80,
    )


def _ready_hub(contract: ContractInfo, now: float, price: float = 90010.0):
    hub = MarketDataHub()
    hub.live_price = price
    hub.last_spot_ts = now
    hub.active_spot_source = "TEST_LIVE"
    hub.bids, hub.asks = [(price - 1.0, 2.0)], [(price + 1.0, 2.0)]
    hub.last_book_ts = now
    hub.last_book_source = "TEST_LIVE"
    hub.kalshi_contract = contract
    hub.last_kalshi_ts = now
    hub.brti_status = "LIVE"
    hub.official_brti_price = price
    hub.last_brti_ts = now
    return hub


def test_contract_rollover_resets_observation_throttle(tmp_path):
    ledger = PredictionLedger()
    now = 1_800_000_000.0
    first = _official_contract("KXBTC15M-FIRST", now)
    hub = _ready_hub(first, now)
    orchestrator = PredictorOrchestrator(hub, ledger)

    first_snapshot = orchestrator.evaluate_once(now=now)
    assert first_snapshot.contract.ticker == first.ticker
    first_obs = ledger.get_recent_prediction_observations(limit=10)
    assert len(first_obs) == 1
    assert first_obs[0]["contract_ticker"] == first.ticker
    # Keep the radar's actual historical read with the engine observation.
    # This supports later outcome analysis without changing live scoring.
    assert "radar_leadership" in first_obs[0]["payload"]
    assert "effective_control" in first_obs[0]["payload"]["radar_leadership"]
    assert "absorption_reversal" in first_obs[0]["payload"]

    next_now = now + 1.0
    second = _official_contract("KXBTC15M-SECOND", next_now, strike=90100.0)
    hub.kalshi_contract = second
    hub.last_kalshi_ts = next_now
    hub.live_price = 90110.0
    hub.last_spot_ts = next_now

    second_snapshot = orchestrator.evaluate_once(now=next_now)
    observations = ledger.get_recent_prediction_observations(limit=10)
    assert second_snapshot.contract.ticker == second.ticker
    assert {item["contract_ticker"] for item in observations} == {first.ticker, second.ticker}
    assert len(observations) == 2
    shadow_history = ledger.get_multi_exchange_reference_history(limit=10)
    assert {item["contract_ticker"] for item in shadow_history} == {first.ticker, second.ticker}
    # A new contract receives its first shadow sample immediately, even when
    # the prior contract's five-second logging interval has not elapsed.
    assert len(shadow_history) == 2
    # Observations are not scored predictions.
    assert ledger.get_recent_predictions(limit=10) == []
    assert ledger.get_scoreboard().total_predictions == 0


def test_final_lockout_creates_single_wait_lock_when_no_direction(tmp_path):
    ledger = PredictionLedger()
    now = 1_800_000_000.0
    contract = _official_contract("KXBTC15M-LOCKOUT", now, remaining=64.0)
    hub = _ready_hub(contract, now)
    orchestrator = PredictorOrchestrator(hub, ledger)

    snapshot = orchestrator.evaluate_once(now=now)

    records = ledger.get_recent_predictions()
    assert snapshot.contract.seconds_remaining == 64.0
    assert len(records) == 1
    assert records[0].contract_ticker == contract.ticker
    assert records[0].final_signal == Signal.WAIT
    assert ledger.has_official_prediction_lock(contract.ticker)
    assert ledger.get_scoreboard().total_predictions == 1


def test_synthetic_contract_never_creates_official_lock_or_observation(tmp_path):
    ledger = PredictionLedger()
    now = 1_800_000_000.0
    hub = MarketDataHub()
    hub.live_price = 90010.0
    hub.last_spot_ts = now
    hub.active_spot_source = "TEST_LIVE"
    orchestrator = PredictorOrchestrator(hub, ledger)

    snapshot = orchestrator.evaluate_once(now=now)

    assert snapshot.contract.is_official_kalshi is False
    assert snapshot.contract.strike_source == "SYNTHETIC_OPEN_PROXY"
    assert ledger.get_recent_predictions() == []
    assert ledger.get_recent_prediction_observations() == []


def _prediction(ticker: str, ts: float, signal: Signal) -> PredictionRecord:
    return PredictionRecord(
        contract_ticker=ticker,
        timestamp_iso=datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        epoch_ts=ts,
        strike_price=90000.0,
        btc_price_at_pred=90010.0,
        seconds_remaining=500.0,
        main_signal=signal,
        early_signal=signal,
        final_signal=signal,
        confidence=70.0,
        up_prob=0.70 if signal == Signal.UP else 0.30,
        down_prob=0.30 if signal == Signal.UP else 0.70,
        regime=MarketRegime.STABLE,
    )


def test_official_lock_is_idempotent_and_immutable_per_contract(tmp_path):
    ledger = PredictionLedger()
    ticker = "KXBTC15M-UNIQUE"
    first_id = ledger.record_prediction(_prediction(ticker, 100.0, Signal.UP))
    second_id = ledger.record_prediction(_prediction(ticker, 130.0, Signal.DOWN))

    records = ledger.get_recent_predictions()
    assert first_id == second_id
    assert len(records) == 1
    assert records[0].final_signal == Signal.UP
    assert records[0].epoch_ts == 100.0
    assert ledger.get_scoreboard().total_predictions == 1


def test_observations_do_not_inflate_scoreboard_and_lock_settles_once(tmp_path):
    ledger = PredictionLedger()
    ticker = "KXBTC15M-26NOV180030-30"
    for ts, sig in [(100.0, Signal.UP), (130.0, Signal.DOWN), (160.0, Signal.UP)]:
        ledger.record_prediction_observation(ticker, ts, 500.0, {"signal": sig.value, "prob": 0.7})
    ledger.record_prediction(_prediction(ticker, 100.0, Signal.UP))

    assert len(ledger.get_recent_prediction_observations(limit=10)) == 3
    assert ledger.get_scoreboard().total_predictions == 1
    assert ledger.settle_contract(ticker, 90020.0, official_result="UP", settlement_source="KALSHI_VERIFIED") == 1
    assert ledger.settle_contract(ticker, 90020.0, official_result="UP", settlement_source="KALSHI_VERIFIED") == 0
    sb = ledger.get_scoreboard()
    assert sb.final_scored == 1
    assert sb.final_wins == 1
    assert sb.final_losses == 0


def test_postgres_schema_reinitialization_preserves_official_lock():
    ledger = PredictionLedger()
    ticker = "KXBTC15M-POSTGRES-SCHEMA-RESTART"
    ledger.record_prediction(_prediction(ticker, 100.0, Signal.UP))

    ledger._init_db()

    rows = ledger.get_recent_predictions(limit=10)
    assert len(rows) == 1
    assert rows[0].contract_ticker == ticker
    assert rows[0].is_official_lock is True
    assert ledger.get_scoreboard().total_predictions == 1


def _final_report(signal: Signal) -> FinalDecisionReport:
    return FinalDecisionReport(
        signal=signal,
        confidence=72.0 if signal != Signal.WAIT else 0.0,
        up_probability=0.72 if signal == Signal.UP else 0.28 if signal == Signal.DOWN else 0.5,
        down_probability=0.28 if signal == Signal.UP else 0.72 if signal == Signal.DOWN else 0.5,
        agreement_status="TEST",
        rationale="Deterministic lifecycle test",
    )


def _evaluate_sequence(orchestrator, hub, ticker, start, signals, remaining=500.0):
    snapshots = []
    close_ts = start + remaining
    for offset, signal in enumerate(signals):
        ts = start + offset
        hub.kalshi_contract = ContractInfo(
            ticker=ticker,
            strike_price=90000.0,
            strike_source="KALSHI_OFFICIAL",
            open_timestamp=start - 10.0,
            close_timestamp=close_ts,
            seconds_remaining=close_ts - ts,
            checkpoint_seconds_remaining=(close_ts - ts) % 180 or 180.0,
            is_official_kalshi=True,
            yes_bid_dollars=0.20,
            yes_ask_dollars=0.21,
            no_bid_dollars=0.79,
            no_ask_dollars=0.80,
        )
        hub.last_kalshi_ts = ts
        hub.last_spot_ts = ts
        hub.live_price = 90010.0
        orchestrator.final_engine.decide = lambda *args, _signal=signal, **kwargs: _final_report(_signal)
        snapshots.append(orchestrator.evaluate_once(now=ts))
    return snapshots


def test_transient_directional_signal_is_not_officially_locked(tmp_path):
    ledger = PredictionLedger()
    now = 1_800_000_000.0
    contract = _official_contract("KXBTC15M-TRANSIENT", now)
    hub = _ready_hub(contract, now)
    orchestrator = PredictorOrchestrator(hub, ledger)

    _evaluate_sequence(orchestrator, hub, contract.ticker, now, [Signal.UP, Signal.WAIT])

    assert ledger.get_recent_predictions() == []
    assert not ledger.has_official_prediction_lock(contract.ticker)
    assert orchestrator._directional_lock_candidate_count == 0


def test_direction_reversal_resets_confirmation_and_requires_two_new_matches(tmp_path):
    ledger = PredictionLedger()
    now = 1_800_000_000.0
    contract = _official_contract("KXBTC15M-REVERSAL", now)
    hub = _ready_hub(contract, now)
    orchestrator = PredictorOrchestrator(hub, ledger)

    _evaluate_sequence(
        orchestrator, hub, contract.ticker, now,
        [Signal.UP, Signal.DOWN],
    )
    assert ledger.get_recent_predictions() == []
    assert orchestrator._directional_lock_candidate == Signal.DOWN
    assert orchestrator._directional_lock_candidate_count == 1

    _evaluate_sequence(orchestrator, hub, contract.ticker, now + 2.0, [Signal.DOWN])
    records = ledger.get_recent_predictions()
    assert len(records) == 1
    assert records[0].final_signal == Signal.DOWN


def test_two_consecutive_matching_directions_create_one_immutable_lock(tmp_path):
    ledger = PredictionLedger()
    now = 1_800_000_000.0
    contract = _official_contract("KXBTC15M-CONFIRMED", now)
    hub = _ready_hub(contract, now)
    orchestrator = PredictorOrchestrator(hub, ledger)

    _evaluate_sequence(orchestrator, hub, contract.ticker, now, [Signal.UP, Signal.UP, Signal.DOWN])

    records = ledger.get_recent_predictions()
    assert len(records) == 1
    assert records[0].final_signal == Signal.UP
    assert records[0].epoch_ts == now + 1.0
    assert ledger.get_scoreboard().total_predictions == 1


def test_unconfirmed_direction_at_final_lockout_becomes_wait(tmp_path):
    ledger = PredictionLedger()
    now = 1_800_000_000.0
    contract = _official_contract("KXBTC15M-CUTOFF", now, remaining=66.0)
    hub = _ready_hub(contract, now)
    orchestrator = PredictorOrchestrator(hub, ledger)

    _evaluate_sequence(
        orchestrator, hub, contract.ticker, now,
        [Signal.UP, Signal.WAIT], remaining=66.0,
    )

    records = ledger.get_recent_predictions()
    assert len(records) == 1
    assert records[0].final_signal == Signal.WAIT


def test_contract_rollover_resets_directional_confirmation(tmp_path):
    ledger = PredictionLedger()
    now = 1_800_000_000.0
    first = _official_contract("KXBTC15M-OLD", now)
    hub = _ready_hub(first, now)
    orchestrator = PredictorOrchestrator(hub, ledger)
    orchestrator.final_engine.decide = lambda *args, **kwargs: _final_report(Signal.UP)
    orchestrator.evaluate_once(now=now)
    assert orchestrator._directional_lock_candidate_count == 1

    next_now = now + 1.0
    second = _official_contract("KXBTC15M-NEW", next_now)
    hub.kalshi_contract = second
    hub.last_kalshi_ts = next_now
    hub.last_spot_ts = next_now
    hub.live_price = 90100.0
    orchestrator.evaluate_once(now=next_now)

    assert not ledger.has_official_prediction_lock(second.ticker)
    assert orchestrator._directional_lock_candidate_ticker == second.ticker
    assert orchestrator._directional_lock_candidate_count == 1


def test_rollover_feed_outage_cannot_carry_lock_confirmation_and_recovers_once(tmp_path):
    from app.config import settings

    ledger = PredictionLedger()
    start = 1_800_000_000.0
    first = _official_contract("KXBTC15M-ROLL-OLD", start)
    hub = _ready_hub(first, start)
    hub.bids, hub.asks = [(90009.0, 2.0)], [(90011.0, 2.0)]
    hub.last_book_ts = start
    hub.last_book_source = hub.active_spot_source
    orchestrator = PredictorOrchestrator(hub, ledger)

    # Keep the test deterministic while preserving the production feed gate:
    # a healthy cycle is directional, but any degraded feed must produce WAIT.
    orchestrator.final_engine.decide = (
        lambda ev, weakness, regime, early, contract, weights, **kwargs:
        _final_report(Signal.WAIT if weakness.feed_degraded else Signal.UP)
    )

    orchestrator.evaluate_once(now=start)
    first_lock_cycle = orchestrator.evaluate_once(now=start + 1.0)
    assert first_lock_cycle is not None
    assert ledger.has_official_prediction_lock(first.ticker)
    assert orchestrator._directional_lock_candidate_count == 0

    # New official contract arrives while both cached market feeds are stale.
    rollover_ts = start + 2.0
    second = _official_contract("KXBTC15M-ROLL-NEW", rollover_ts)
    hub.kalshi_contract = second
    hub.last_kalshi_ts = rollover_ts
    hub.last_spot_ts = rollover_ts - settings.stale_feed_threshold_sec - 1.0
    hub.last_book_ts = rollover_ts - settings.stale_feed_threshold_sec - 1.0

    stale = orchestrator.evaluate_once(now=rollover_ts)
    assert stale is not None
    assert stale.contract.ticker == second.ticker
    assert stale.final.signal == Signal.WAIT
    assert stale.engines.engine_a_evidence["status"] == "BLOCKED_STALE_INPUT"
    assert stale.engines.engine_c_regime["status"] == "BLOCKED_STALE_INPUT"
    assert stale.engines.engine_d_early["status"] == "BLOCKED_STALE_INPUT"
    assert stale.engines.engine_e_final["status"] == "BLOCKED_STALE_INPUT"
    assert orchestrator._directional_lock_candidate_ticker is None
    assert orchestrator._directional_lock_candidate_count == 0
    assert not ledger.has_official_prediction_lock(second.ticker)

    # First fresh cycle starts a brand-new confirmation; it cannot inherit the
    # prior contract's two UP decisions or the outage interval.
    recovered_ts = rollover_ts + 1.0
    hub.last_spot_ts = recovered_ts
    hub.last_book_ts = recovered_ts
    hub.last_kalshi_ts = recovered_ts
    hub.live_price = 90020.0
    recovered_once = orchestrator.evaluate_once(now=recovered_ts)
    assert recovered_once is not None
    assert recovered_once.engines.engine_a_evidence["status"] == "ACTIVE"
    assert recovered_once.engines.engine_c_regime["status"] == "ACTIVE"
    assert recovered_once.engines.engine_e_final["status"] == "ACTIVE"
    assert not ledger.has_official_prediction_lock(second.ticker)
    assert orchestrator._directional_lock_candidate_ticker == second.ticker
    assert orchestrator._directional_lock_candidate_count == 1

    recovered_twice = orchestrator.evaluate_once(now=recovered_ts + 1.0)
    assert recovered_twice is not None
    assert ledger.has_official_prediction_lock(second.ticker)
    assert orchestrator._directional_lock_candidate_count == 0

    records = ledger.get_recent_predictions(limit=10)
    assert len(records) == 2
    assert {record.contract_ticker for record in records} == {first.ticker, second.ticker}
    assert ledger.get_scoreboard().total_predictions == 2


@pytest.mark.parametrize("stale_input", ["spot", "book", "book_source"])
def test_stale_market_inputs_cannot_become_directional_lock_even_if_final_engine_signals_up(
    tmp_path, stale_input
):
    from app.config import settings

    ledger = PredictionLedger()
    now = 1_800_000_000.0
    contract = _official_contract(f"KXBTC15M-STALE-DIRECTION-{stale_input}", now, remaining=500.0)
    hub = _ready_hub(contract, now)
    orchestrator = PredictorOrchestrator(hub, ledger)
    # Simulate a downstream engine bug or override that emits UP despite
    # degraded inputs. The orchestrator's independent lock gate must stop it.
    orchestrator.final_engine.decide = lambda *args, **kwargs: _final_report(Signal.UP)

    if stale_input == "spot":
        hub.last_spot_ts = now - settings.stale_feed_threshold_sec - 1.0
    elif stale_input == "book":
        hub.last_book_ts = now - settings.stale_feed_threshold_sec - 1.0
    else:
        hub.last_book_source = "OTHER_SOURCE"

    stale = orchestrator.evaluate_once(now=now)

    assert stale is not None
    assert stale.final.signal == Signal.WAIT  # independent interlock hides stale-input directions
    assert stale.engines.engine_e_final["status"] == "BLOCKED_STALE_INPUT"
    assert stale.engines.engine_e_final["input_health"]["fresh"] is False
    assert orchestrator._directional_lock_candidate_count == 0
    assert not ledger.has_official_prediction_lock(contract.ticker)
    assert ledger.get_scoreboard().total_predictions == 0


def test_late_old_contract_settlement_does_not_change_new_contract_score_or_trade(tmp_path):
    from app.models import TradeRecord

    ledger = PredictionLedger()
    old_ticker = "KXBTC15M-26NOV180045-45"
    new_ticker = "KXBTC15M-26NOV181000-00"

    ledger.record_prediction(_prediction(old_ticker, 100.0, Signal.UP))
    ledger.record_prediction(_prediction(new_ticker, 200.0, Signal.DOWN))
    old_trade_id = ledger.record_trade(TradeRecord(
        mode="paper", contract_ticker=old_ticker,
        timestamp_iso="2027-01-01 00:00:00 UTC", side="YES",
        contracts=1, entry_price=0.20, quote_source="KALSHI_LIVE_BOOK",
        fee_paid=0.01, fair_prob_at_entry=0.70, net_edge=0.49,
        status="OPEN", notes="Older contract paper trade",
    ))
    new_trade_id = ledger.record_trade(TradeRecord(
        mode="paper", contract_ticker=new_ticker,
        timestamp_iso="2027-01-01 00:15:00 UTC", side="NO",
        contracts=1, entry_price=0.30, quote_source="KALSHI_LIVE_BOOK",
        fee_paid=0.01, fair_prob_at_entry=0.70, net_edge=0.39,
        status="OPEN", notes="Newer contract paper trade",
    ))

    assert ledger.settle_contract(
        old_ticker, settlement_price=None, official_result="UP",
        settlement_source="KALSHI_VERIFIED",
    ) == 1

    predictions = {p.contract_ticker: p for p in ledger.get_recent_predictions(limit=10)}
    assert predictions[old_ticker].settled is True
    assert predictions[old_ticker].actual_outcome == "UP"
    assert predictions[old_ticker].final_won is True
    assert predictions[new_ticker].settled is False
    assert predictions[new_ticker].actual_outcome is None

    trades = {t.id: t for t in ledger.get_recent_trades(limit=10)}
    assert trades[old_trade_id].status == "SETTLED"
    assert trades[old_trade_id].pnl_usd == pytest.approx(0.79)
    assert trades[new_trade_id].status == "OPEN"
    assert trades[new_trade_id].pnl_usd == pytest.approx(0.0)

    scoreboard = ledger.get_scoreboard()
    assert scoreboard.total_predictions == 2
    assert scoreboard.pending_predictions == 1
    assert scoreboard.final_scored == 1
    assert scoreboard.final_wins == 1
    assert scoreboard.final_losses == 0
    assert scoreboard.total_trades == 2
    assert scoreboard.realized_pnl_usd == pytest.approx(0.79)

    # A repeated late reconciliation cannot double-settle the old row or P&L.
    assert ledger.settle_contract(
        old_ticker, settlement_price=None, official_result="UP",
        settlement_source="KALSHI_VERIFIED",
    ) == 0
    assert ledger.get_scoreboard().realized_pnl_usd == pytest.approx(0.79)
    assert ledger.get_scoreboard().pending_predictions == 1
    assert {t.id: t for t in ledger.get_recent_trades(limit=10)}[new_trade_id].status == "OPEN"


def test_price_only_settlement_without_contract_strike_leaves_trade_open(tmp_path):
    from app.models import TradeRecord

    ledger = PredictionLedger()
    ticker = "KXBTC15M-TRADE-NO-STRIKE"
    trade_id = ledger.record_trade(TradeRecord(
        mode="paper", contract_ticker=ticker,
        timestamp_iso="2027-01-01 00:00:00 UTC", side="YES",
        contracts=1, entry_price=0.20, quote_source="KALSHI_LIVE_BOOK",
        fee_paid=0.01, fair_prob_at_entry=0.70, net_edge=0.49,
        status="OPEN", notes="No official prediction row or stored strike",
    ))

    assert ledger.settle_contract(
        ticker, settlement_price=91000.0, official_result=None,
        settlement_source="SPOT_CLOSE_PROXY",
    ) == 0

    trade = next(t for t in ledger.get_recent_trades(limit=10) if t.id == trade_id)
    assert trade.status == "OPEN"
    assert trade.pnl_usd == pytest.approx(0.0)


@pytest.mark.parametrize(
    "response_ticker,status,expected",
    [
        ("KXBTC15M-REQUESTED", "finalized", ("UP", None)),
        ("KXBTC15M-REQUESTED", "settled", ("UP", None)),  # legacy compatibility
        ("KXBTC15M-REQUESTED", "determined", None),       # not final
        ("KXBTC15M-DIFFERENT", "finalized", None),
    ],
)
@pytest.mark.asyncio
async def test_verified_settlement_requires_finalized_exact_market_ticker(
    monkeypatch, response_ticker, status, expected
):
    import app.feeds as feeds_module

    market = {
        "ticker": response_ticker,
        "status": status,
        "result": "yes",
        "expiration_value": None,
    }

    class FakeResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def json(self):
            return {"market": market}

    class FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        def get(self, _url, timeout):
            assert timeout == 6
            return FakeResponse()

    monkeypatch.setattr(feeds_module.aiohttp, "ClientSession", lambda: FakeSession())
    hub = MarketDataHub()

    result = await hub.fetch_verified_kalshi_settlement("KXBTC15M-REQUESTED")

    assert result == expected



def test_future_dated_market_feed_timestamps_are_not_treated_as_fresh():
    ledger = PredictionLedger()
    now = 1_800_000_000.0
    contract = _official_contract("KXBTC15M-FUTURE-FEED-TS", now)
    hub = _ready_hub(contract, now)
    hub.last_book_ts = now + 5.0
    hub.last_kalshi_ts = now + 5.0
    hub.last_brti_ts = now + 5.0
    orchestrator = PredictorOrchestrator(hub, ledger)

    snapshot = orchestrator.evaluate_once(now=now, record_to_db=False)

    assert snapshot is not None
    assert snapshot.final.signal == Signal.WAIT
    assert snapshot.engines.engine_e_final["input_health"]["fresh"] is False
    assert snapshot.engines.engine_f_forecast["status"] == "BLOCKED_STALE_INPUT"

def test_contract_rollover_resets_early_engine_checkpoint_guard(tmp_path):
    ledger = PredictionLedger()
    now = 1_800_000_000.0
    first = _official_contract("KXBTC15M-EARLY-GUARD-OLD", now)
    hub = _ready_hub(first, now)
    orchestrator = PredictorOrchestrator(hub, ledger)

    orchestrator.evaluate_once(now=now)
    # Simulate a successfully captured first-contract checkpoint. The next
    # official contract must be eligible for its own independent capture.
    orchestrator._early_checkpoint_recorded_ticker = first.ticker

    next_now = now + 1.0
    second = _official_contract("KXBTC15M-EARLY-GUARD-NEW", next_now)
    hub.kalshi_contract = second
    hub.last_kalshi_ts = next_now
    hub.last_spot_ts = next_now
    hub.last_book_ts = next_now
    hub.last_brti_ts = next_now
    hub.live_price = 90100.0

    snapshot = orchestrator.evaluate_once(now=next_now)

    assert snapshot.contract.ticker == second.ticker
    assert orchestrator._early_checkpoint_recorded_ticker is None


def test_early_engine_checkpoint_is_persisted_through_live_orchestrator_path(tmp_path):
    ledger = PredictionLedger()
    now = 1_800_000_000.0
    contract = _official_contract(
        "KXBTC15M-EARLY-INTEGRATION", now, remaining=600.0
    ).model_copy(update={
        "open_timestamp": now - 300.0,
        "close_timestamp": now + 600.0,
    })
    hub = _ready_hub(contract, now)
    orchestrator = PredictorOrchestrator(hub, ledger)

    try:
        snapshot = orchestrator.evaluate_once(now=now)

        assert snapshot is not None
        assert snapshot.contract.ticker == contract.ticker
        with ledger._connection() as conn:
            rows = conn.execute(
                "SELECT contract_ticker, seconds_remaining, signal "
                "FROM early_engine_checkpoints WHERE contract_ticker = ?",
                (contract.ticker,),
            ).fetchall()
        assert len(rows) == 1
        assert rows[0]["contract_ticker"] == contract.ticker
        assert rows[0]["seconds_remaining"] == 600.0
        assert rows[0]["signal"] in {"UP", "DOWN", "WAIT"}
        assert orchestrator._early_checkpoint_recorded_ticker == contract.ticker
    finally:
        # The CI suite shares a PostgreSQL database across tests. Remove only
        # this test's synthetic checkpoint so settlement-queue tests stay isolated.
        with ledger._connection() as conn:
            conn.execute(
                "DELETE FROM early_engine_checkpoints WHERE contract_ticker = ?",
                (contract.ticker,),
            )



def test_official_contract_persists_orchestrator_price_response_and_absorption_evidence():
    class CapturingLedger(PredictionLedger):
        def __init__(self):
            super().__init__()
            self.raw_radar_calls = []

        def record_radar_leadership_raw_observation(self, **kwargs):
            self.raw_radar_calls.append(kwargs)
            return super().record_radar_leadership_raw_observation(**kwargs)

    ledger = CapturingLedger()
    now = 1_800_000_100.0
    price = 90025.5
    contract = _official_contract("KXBTC15M-ORCHESTRATOR-EVIDENCE", now)
    hub = _ready_hub(contract, now, price=price)
    orchestrator = PredictorOrchestrator(hub, ledger)

    snapshot = orchestrator.evaluate_once(now=now)

    assert snapshot is not None
    assert len(ledger.raw_radar_calls) == 1
    captured = ledger.raw_radar_calls[0]
    evidence = captured["evidence_snapshot"]
    assert captured["contract_ticker"] == contract.ticker
    assert evidence["live_price"] == price
    assert "trade_delta_60s" in evidence
    assert "buying_pressure_pct" in evidence
    assert "selling_pressure_pct" in evidence
    assert "evidence_families" in evidence
    assert isinstance(evidence["evidence_families"], dict)
    assert "absorption" in evidence
    assert isinstance(evidence["absorption"], dict)
    assert evidence["absorption"]["status"] in {
        "READY", "INSUFFICIENT_HISTORY", "STALE_INPUTS", "UNAVAILABLE"
    }

    with ledger._connection() as conn:
        row = conn.execute(
            "SELECT evidence_snapshot_json FROM radar_leadership_raw_observations "
            "WHERE contract_ticker = ?",
            (contract.ticker,),
        ).fetchone()
    assert row is not None
    import json
    persisted = json.loads(row["evidence_snapshot_json"])
    assert persisted == evidence
    assert persisted["live_price"] == price


def test_settings_remain_unchanged_across_multiple_contract_rollovers(tmp_path):
    from dataclasses import FrozenInstanceError

    now = 1_800_000_100.0
    first = _official_contract("KXBTC15M-SETTINGS-0", now)
    hub = _ready_hub(first, now)
    orchestrator = PredictorOrchestrator(hub, PredictionLedger())
    original_settings = vars(settings).copy()
    settings_identity = id(settings)

    for index in range(3):
        cycle_ts = now + index
        contract = _official_contract(
            f"KXBTC15M-SETTINGS-{index}",
            cycle_ts,
            strike=90000.0 + index * 100.0,
        )
        hub.kalshi_contract = contract
        hub.last_kalshi_ts = cycle_ts
        hub.live_price = contract.strike_price + 10.0
        hub.last_spot_ts = cycle_ts
        hub.last_book_ts = cycle_ts
        hub.last_brti_ts = cycle_ts
        hub.official_brti_price = contract.strike_price + 10.0

        snapshot = orchestrator.evaluate_once(now=cycle_ts)

        assert snapshot.contract.ticker == contract.ticker
        assert id(settings) == settings_identity
        assert vars(settings) == original_settings

    with pytest.raises(FrozenInstanceError):
        settings.checkpoint_interval_sec = 900


def test_orchestrator_reuses_the_locked_trade_snapshot_without_a_second_copy(
    monkeypatch, tmp_path
):
    now = 1_800_000_200.0
    contract = _official_contract("KXBTC15M-SNAPSHOT-REUSE", now)
    hub = _ready_hub(contract, now)
    orchestrator = PredictorOrchestrator(hub, PredictionLedger())

    captured = {"states": []}
    original_snapshot = hub.snapshot_market_state

    def capture_snapshot():
        state = original_snapshot()
        captured["states"].append(state)
        return state

    monkeypatch.setattr(hub, "snapshot_market_state", capture_snapshot)

    original_analyze = orchestrator.evidence_engine.analyze

    def capture_evidence_inputs(*args, **kwargs):
        captured["evidence_trades"] = args[3]
        return original_analyze(*args, **kwargs)

    monkeypatch.setattr(
        orchestrator.evidence_engine, "analyze", capture_evidence_inputs
    )

    original_radar = orchestrator._analyze_radar_diagnostics

    def capture_radar_inputs(*args, **kwargs):
        captured["radar_trades"] = kwargs["trade_history"]
        return original_radar(*args, **kwargs)

    monkeypatch.setattr(
        orchestrator, "_analyze_radar_diagnostics", capture_radar_inputs
    )

    snapshot = orchestrator.evaluate_once(now=now)

    assert snapshot.contract.ticker == contract.ticker
    assert captured["states"]
    assert all(isinstance(state["trades"], list) for state in captured["states"])
    assert any(
        captured["evidence_trades"] is state["trades"]
        for state in captured["states"]
    )
    assert any(
        captured["radar_trades"] is state["trades"]
        for state in captured["states"]
    )
