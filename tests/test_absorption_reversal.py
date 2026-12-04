import inspect
import uuid

import pytest

def _kalshi_test_ticker():
    value = uuid.uuid4().int
    day = value % 28 + 1
    slot = (value >> 8) % 96
    hour, quarter = divmod(slot, 4)
    minute = quarter * 15
    return f"KXBTC15M-26NOV{day:02d}{hour:02d}{minute:02d}-{minute:02d}"


from app.database import PredictionLedger
from app.engines import AbsorptionReversalEngine
from app.models import ContractInfo, Signal


def _contract(**overrides):
    values = dict(
        ticker="KXBTC15M-ABSORB-TEST",
        strike_price=100000.0,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=900.0,
        close_timestamp=1800.0,
        seconds_remaining=800.0,
        checkpoint_seconds_remaining=80.0,
        is_official_kalshi=True,
    )
    values.update(overrides)
    return ContractInfo(**values)


def _market_case(flow_direction=1, recent_move=0.0):
    """Prior trend follows aggressor flow; current price is flat or reverses."""
    now = 1000.0
    base = 100000.0
    bars = []
    for index in range(15):
        bars.append((970 + index, base + (index * 2.0 * flow_direction), 1.0))
    prior_close = bars[-1][1]
    for index in range(16):
        bars.append((985 + index, prior_close + (index * recent_move), 1.0))

    buyer_is_maker = flow_direction < 0
    trades = [
        (986.0 + (index * 14.0 / 11.0), 100000.0, 0.01, buyer_is_maker)
        for index in range(12)
    ]
    return now, trades, bars


@pytest.mark.parametrize(
    "flow_direction,expected_bias,expected_class",
    [
        (1, Signal.DOWN, "BUYER_ABSORPTION"),
        (-1, Signal.UP, "SELLER_ABSORPTION"),
    ],
)
def test_absorption_watch_uses_failed_price_response_not_book_changes(
    flow_direction, expected_bias, expected_class
):
    now, trades, bars = _market_case(flow_direction, recent_move=0.0)
    report = AbsorptionReversalEngine().analyze(
        now, _contract(), trades, bars, spot_age_sec=0.2
    )

    assert report.status == "READY"
    assert report.absorption_detected is True
    assert report.classification == expected_class
    assert report.directional_bias == expected_bias
    assert report.reversal_watch is True
    assert report.reversal_confirmed is False
    assert report.reversal_signal == Signal.WAIT
    assert report.aligned_response_bps == pytest.approx(0.0)
    assert report.strength > 0
    assert report.confidence > 0


@pytest.mark.parametrize(
    "flow_direction,expected_bias,expected_class",
    [
        (1, Signal.DOWN, "BEARISH_REVERSAL_CONFIRMED"),
        (-1, Signal.UP, "BULLISH_REVERSAL_CONFIRMED"),
    ],
)
def test_reversal_requires_prior_trend_and_confirming_adverse_price_move(
    flow_direction, expected_bias, expected_class
):
    now, trades, bars = _market_case(flow_direction, recent_move=-2.0 * flow_direction)
    report = AbsorptionReversalEngine().analyze(
        now, _contract(), trades, bars, spot_age_sec=0.2
    )

    assert report.absorption_detected is True
    assert report.reversal_confirmed is True
    assert report.reversal_watch is False
    assert report.classification == expected_class
    assert report.directional_bias == expected_bias
    assert report.reversal_signal == expected_bias
    assert report.prior_price_return_bps * flow_direction > 1.0
    assert report.aligned_response_bps < -0.5


def test_adverse_price_move_without_prior_aligned_trend_is_not_a_confirmed_reversal():
    now = 1000.0
    base = 100000.0
    bars = [
        (970 + index, base - (index * 2.0), 1.0)
        for index in range(15)
    ]
    prior_close = bars[-1][1]
    bars.extend(
        (985 + index, prior_close - (index * 2.0), 1.0)
        for index in range(16)
    )
    # Aggressive buyers dominate, but the preceding trend was already down.
    trades = [
        (986.0 + (index * 14.0 / 11.0), 100000.0, 0.01, False)
        for index in range(12)
    ]

    report = AbsorptionReversalEngine().analyze(
        now, _contract(), trades, bars, spot_age_sec=0.2
    )

    assert report.status == "READY"
    assert report.absorption_detected is True
    assert report.classification == "BUYER_ABSORPTION"
    assert report.reversal_confirmed is False
    assert report.reversal_signal == Signal.WAIT
    assert report.prior_price_return_bps < 0
    assert report.aligned_response_bps < -0.5


def test_unknown_trade_side_is_excluded_instead_of_counted_as_aggressive_buying():
    now, trades, bars = _market_case(flow_direction=1, recent_move=0.0)
    trades[0] = (trades[0][0], trades[0][1], trades[0][2], None)

    report = AbsorptionReversalEngine().analyze(
        now, _contract(), trades, bars, spot_age_sec=0.2
    )

    assert report.status == "READY"
    assert report.trade_count_15s == 11
    assert report.buy_volume_15s == pytest.approx(0.11)
    assert report.sell_volume_15s == pytest.approx(0.0)
    assert report.classification == "BUYER_ABSORPTION"


def test_price_following_aggressive_flow_is_not_absorption():
    now, trades, bars = _market_case(flow_direction=1, recent_move=2.0)
    report = AbsorptionReversalEngine().analyze(
        now, _contract(), trades, bars, spot_age_sec=0.2
    )

    assert report.status == "READY"
    assert report.classification == "FLOW_ALIGNED"
    assert report.absorption_detected is False
    assert report.directional_bias == Signal.WAIT


def test_insufficient_trade_or_price_history_does_not_create_absorption():
    now, trades, bars = _market_case(flow_direction=1, recent_move=0.0)
    report = AbsorptionReversalEngine().analyze(
        now, _contract(), trades[:3], bars, spot_age_sec=0.2
    )

    assert report.status == "INSUFFICIENT_HISTORY"
    assert report.absorption_detected is False
    assert report.directional_bias == Signal.WAIT


def test_stale_spot_and_nonofficial_contracts_block_absorption_inference():
    now, trades, bars = _market_case(flow_direction=1, recent_move=0.0)
    stale = AbsorptionReversalEngine().analyze(
        now, _contract(), trades, bars, spot_age_sec=999.0
    )
    proxy = AbsorptionReversalEngine().analyze(
        now,
        _contract(is_official_kalshi=False, strike_source="SYNTHETIC_OPEN_PROXY"),
        trades,
        bars,
        spot_age_sec=0.2,
    )

    assert stale.status == "STALE_INPUTS"
    assert stale.absorption_detected is False
    assert proxy.status == "BLOCKED_NON_OFFICIAL_CONTRACT"
    assert proxy.absorption_detected is False


def test_order_book_is_not_an_input_to_the_absorption_reversal_detector():
    parameters = inspect.signature(AbsorptionReversalEngine.analyze).parameters
    assert "bids" not in parameters
    assert "asks" not in parameters
    assert "orderbook_imbalance" not in parameters


def test_absorption_research_observation_is_idempotent_and_graded_by_verified_result():
    ledger = PredictionLedger()
    ticker = _kalshi_test_ticker()
    payload = {
        "status": "READY",
        "classification": "BEARISH_REVERSAL_CONFIRMED",
        "directional_bias": "DOWN",
        "reversal_signal": "DOWN",
        "reversal_confirmed": True,
        "price_return_bps": -2.2,
        "prior_price_return_bps": 2.5,
    }
    first_id = ledger.record_absorption_reversal_observation(
        contract_ticker=ticker,
        epoch_ts=1_800_000_001.0,
        seconds_remaining=120.0,
        strike_price=100000.0,
        classification="BEARISH_REVERSAL_CONFIRMED",
        signal="DOWN",
        strength=82.0,
        confidence=91.0,
        reversal_confirmed=True,
        payload=payload,
    )
    duplicate_id = ledger.record_absorption_reversal_observation(
        contract_ticker=ticker,
        epoch_ts=1_800_000_006.0,
        seconds_remaining=115.0,
        strike_price=100000.0,
        classification="SELLER_ABSORPTION",
        signal="UP",
        strength=70.0,
        confidence=80.0,
        reversal_confirmed=False,
        payload={"classification": "changed"},
    )

    assert duplicate_id == first_id
    assert ticker in ledger.get_unsettled_contract_tickers()
    before = ledger.get_absorption_reversal_history(10, ticker)
    assert len(before) == 1
    assert before[0]["signal"] == "DOWN"
    assert before[0]["payload"]["classification"] == "BEARISH_REVERSAL_CONFIRMED"

    ledger.settle_contract(
        ticker,
        settlement_price=None,
        official_result="UP",
        settlement_source="KALSHI_VERIFIED",
    )
    after = ledger.get_absorption_reversal_history(10, ticker)
    assert after[0]["settled"] == 1
    assert after[0]["actual_outcome"] == "UP"
    assert after[0]["direction_correct"] == 0
    stats = ledger.get_absorption_reversal_stats()
    assert stats["observations_total"] >= 1
    assert stats["confirmed_reversals_scored"] >= 1


def test_price_proxy_settlement_uses_the_observation_contract_strike():
    ledger = PredictionLedger()
    ticker = "KXBTC15M-ABSORB-PROXY-" + uuid.uuid4().hex[:10]
    ledger.record_absorption_reversal_observation(
        contract_ticker=ticker,
        epoch_ts=1_800_000_011.0,
        seconds_remaining=90.0,
        strike_price=100000.0,
        classification="SELLER_ABSORPTION",
        signal="UP",
        strength=72.0,
        confidence=81.0,
        reversal_confirmed=False,
        payload={"test": "contract-specific strike"},
    )

    ledger.settle_contract(
        ticker,
        settlement_price=100001.0,
        official_result=None,
        settlement_source="SPOT_CLOSE_PROXY",
    )
    row = ledger.get_absorption_reversal_history(5, ticker)[0]
    assert row["actual_outcome"] == "UP"
    assert row["direction_correct"] == 1


def test_absorption_observation_rejects_proxy_tickers_and_invalid_signals():
    ledger = PredictionLedger()
    with pytest.raises(ValueError, match="official BTC 15-minute contract"):
        ledger.record_absorption_reversal_observation(
            contract_ticker="SYNTH-BTC15M-TEST",
            epoch_ts=1_800_000_000.0,
            seconds_remaining=90.0,
            strike_price=100000.0,
            classification="BUYER_ABSORPTION",
            signal="DOWN",
            strength=70.0,
            confidence=80.0,
            reversal_confirmed=False,
            payload={},
        )



def test_proxy_settlements_are_excluded_from_official_absorption_accuracy():
    ledger = PredictionLedger()
    ticker = "KXBTC15M-ABSORB-PROXY-STATS-" + uuid.uuid4().hex[:10]
    ledger.record_absorption_reversal_observation(
        contract_ticker=ticker,
        epoch_ts=1_800_000_021.0,
        seconds_remaining=60.0,
        strike_price=100000.0,
        classification="BUYER_ABSORPTION",
        signal="UP",
        strength=70.0,
        confidence=75.0,
        reversal_confirmed=False,
        payload={"test": "proxy cohort separation"},
    )

    ledger.settle_contract(
        ticker,
        settlement_price=100001.0,
        official_result=None,
        settlement_source="SPOT_CLOSE_PROXY",
    )
    stats = ledger.get_absorption_reversal_stats()

    assert stats["directional_scored"] == 0
    assert stats["directional_accuracy_pct"] is None
    assert stats["price_proxy_scored"] == 1
    assert stats["price_proxy_correct"] == 1


def test_absorption_observation_settlement_is_idempotent():
    ledger = PredictionLedger()
    ticker = "KXBTC15M-ABSORB-IDEMPOTENT-" + uuid.uuid4().hex[:10]
    ledger.record_absorption_reversal_observation(
        contract_ticker=ticker,
        epoch_ts=1_800_000_031.0,
        seconds_remaining=45.0,
        strike_price=100000.0,
        classification="SELLER_ABSORPTION",
        signal="DOWN",
        strength=65.0,
        confidence=72.0,
        reversal_confirmed=False,
        payload={"test": "settlement idempotency"},
    )

    first = ledger.settle_contract(
        ticker,
        settlement_price=None,
        official_result="DOWN",
        settlement_source="KALSHI_VERIFIED",
    )
    second = ledger.settle_contract(
        ticker,
        settlement_price=None,
        official_result="UP",
        settlement_source="KALSHI_VERIFIED",
    )
    row = ledger.get_absorption_reversal_history(5, ticker)[0]

    assert first == 0
    assert second == 0
    assert row["actual_outcome"] == "DOWN"
    assert row["direction_correct"] == 1
    assert row["settlement_source"] == "KALSHI_VERIFIED"
