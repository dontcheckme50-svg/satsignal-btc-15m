import inspect
import uuid

import pytest

from app.models import ContractInfo, Signal
from app.database import PredictionLedger
from app.win_radar import SettlementWinRadarEngine


def _contract(**overrides):
    values = dict(
        ticker="KXBTC15M-WIN-RADAR",
        strike_price=100000.0,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=1000.0,
        close_timestamp=1900.0,
        seconds_remaining=300.0,
        checkpoint_seconds_remaining=50.0,
        is_official_kalshi=True,
    )
    values.update(overrides)
    return ContractInfo(**values)


def _history(now=1600.0, start=1540.0, price=100500.0):
    return [(float(ts), price + (ts - start) * 0.15) for ts in range(int(start), int(now) + 1)]


def test_win_radar_uses_official_brti_and_strike_to_identify_up():
    report = SettlementWinRadarEngine().analyze(
        now=1600.0,
        contract=_contract(),
        brti_observations=_history(),
        official_brti_price=100509.0,
        official_brti_age_sec=0.2,
        volatility_annualized=0.25,
    )

    assert report.status == "READY"
    assert report.signal == Signal.UP
    assert report.up_probability > report.down_probability
    assert report.brti_price == 100509.0
    assert report.distance_from_strike == 509.0


def test_win_radar_identifies_down_when_official_brti_is_below_strike():
    history = [(ts, 99500.0 - ((ts - 1540) * 0.15)) for ts in range(1540, 1601)]
    report = SettlementWinRadarEngine().analyze(
        now=1600.0,
        contract=_contract(),
        brti_observations=history,
        official_brti_price=99491.0,
        official_brti_age_sec=0.2,
        volatility_annualized=0.25,
    )

    assert report.status == "READY"
    assert report.signal == Signal.DOWN
    assert report.down_probability > report.up_probability


def test_win_radar_has_no_trade_flow_or_order_book_inputs():
    parameters = inspect.signature(SettlementWinRadarEngine.analyze).parameters
    assert "trades" not in parameters
    assert "buying_pressure_pct" not in parameters
    assert "selling_pressure_pct" not in parameters
    assert "trade_delta_60s" not in parameters
    assert "cvd" not in parameters
    assert "bids" not in parameters
    assert "asks" not in parameters


def test_win_radar_does_not_substitute_spot_or_synthetic_price_for_missing_brti():
    report = SettlementWinRadarEngine().analyze(
        now=1600.0,
        contract=_contract(),
        brti_observations=_history(),
        official_brti_price=None,
        official_brti_age_sec=None,
        volatility_annualized=0.25,
    )

    assert report.status == "WAITING_FOR_OFFICIAL_BRTI"
    assert report.signal == Signal.WAIT
    assert report.up_probability == pytest.approx(0.5)


def test_win_radar_waits_for_contract_specific_history():
    report = SettlementWinRadarEngine().analyze(
        now=1600.0,
        contract=_contract(),
        brti_observations=[(1598.0, 100500.0), (1599.0, 100501.0), (1600.0, 100502.0)],
        official_brti_price=100502.0,
        official_brti_age_sec=0.1,
        volatility_annualized=0.25,
    )

    assert report.status == "BUILDING_HISTORY"
    assert report.signal == Signal.WAIT


def test_win_radar_blocks_nonofficial_contracts():
    report = SettlementWinRadarEngine().analyze(
        now=1600.0,
        contract=_contract(is_official_kalshi=False, strike_source="SYNTHETIC_OPEN_PROXY"),
        brti_observations=_history(),
        official_brti_price=100509.0,
        official_brti_age_sec=0.2,
        volatility_annualized=0.25,
    )

    assert report.status == "BLOCKED_NON_OFFICIAL_CONTRACT"
    assert report.signal == Signal.WAIT


def test_win_radar_filters_history_before_active_contract_open():
    old_and_current = [(900.0 + i, 110000.0) for i in range(61)] + _history()
    report = SettlementWinRadarEngine().analyze(
        now=1600.0,
        contract=_contract(),
        brti_observations=old_and_current,
        official_brti_price=100509.0,
        official_brti_age_sec=0.2,
        volatility_annualized=0.25,
    )

    assert report.status == "READY"
    assert report.observation_count == 61
    assert report.signal == Signal.UP



def test_win_radar_waits_when_strike_advantage_is_small_relative_to_remaining_risk():
    flat_history = [(float(ts), 100000.0 + (0.01 * (ts - 1540))) for ts in range(1540, 1601)]
    report = SettlementWinRadarEngine().analyze(
        now=1600.0,
        contract=_contract(seconds_remaining=600.0),
        brti_observations=flat_history,
        official_brti_price=100001.0,
        official_brti_age_sec=0.2,
        volatility_annualized=0.80,
    )

    assert report.status == "READY"
    assert report.signal == Signal.WAIT
    assert report.up_probability < 0.58
    assert report.down_probability < 0.58


def test_win_radar_rejects_mismatched_latest_history_and_official_price():
    report = SettlementWinRadarEngine().analyze(
        now=1600.0,
        contract=_contract(),
        brti_observations=_history(price=100500.0),
        official_brti_price=101000.0,
        official_brti_age_sec=0.2,
        volatility_annualized=0.25,
    )
    assert report.status == "BRTI_HISTORY_MISMATCH"
    assert report.signal == Signal.WAIT
    assert report.up_probability == pytest.approx(0.5)


def test_win_radar_rejects_contract_outside_active_window():
    report = SettlementWinRadarEngine().analyze(
        now=1900.0,
        contract=_contract(),
        brti_observations=_history(),
        official_brti_price=100509.0,
        official_brti_age_sec=0.2,
        volatility_annualized=0.25,
    )
    assert report.status == "CONTRACT_NOT_ACTIVE"
    assert report.signal == Signal.WAIT


def test_win_radar_rejects_invalid_contract_strike():
    report = SettlementWinRadarEngine().analyze(
        now=1600.0,
        contract=_contract(strike_price=0.0),
        brti_observations=_history(),
        official_brti_price=100509.0,
        official_brti_age_sec=0.2,
        volatility_annualized=0.25,
    )
    assert report.status == "INVALID_CONTRACT_DATA"
    assert report.signal == Signal.WAIT


def test_win_radar_ignores_malformed_history_rows():
    report = SettlementWinRadarEngine().analyze(
        now=1600.0,
        contract=_contract(),
        brti_observations=_history() + [None, ("bad", 100000.0), (1600.0, float("nan"))],
        official_brti_price=100509.0,
        official_brti_age_sec=0.2,
        volatility_annualized=0.25,
    )
    assert report.status == "READY"
    assert report.signal == Signal.UP


def test_brtI_short_term_trend_does_not_arbitrarily_change_probability():
    rising = [(float(ts), 100500.0 + (ts - 1540) * 0.15) for ts in range(1540, 1601)]
    falling = [(float(ts), 100518.0 - (ts - 1540) * 0.15) for ts in range(1540, 1601)]
    engine = SettlementWinRadarEngine()
    rising_report = engine.analyze(
        1600.0, _contract(), rising, rising[-1][1], 0.2, 0.25
    )
    falling_report = engine.analyze(
        1600.0, _contract(), falling, falling[-1][1], 0.2, 0.25
    )
    assert rising_report.up_probability == pytest.approx(falling_report.up_probability)
    assert rising_report.trend_15s_bps > falling_report.trend_15s_bps


def test_win_radar_probability_is_monotonic_with_brtI_distance_from_strike():
    engine = SettlementWinRadarEngine()
    near = engine.analyze(
        1600.0, _contract(), _history(price=100100.0), 100109.0, 0.2, 0.25
    )
    far = engine.analyze(
        1600.0, _contract(), _history(price=100500.0), 100509.0, 0.2, 0.25
    )
    assert near.status == far.status == "READY"
    assert far.up_probability > near.up_probability


def test_win_radar_observation_is_idempotent_and_scored_from_verified_result():
    ledger = PredictionLedger()
    ticker = "KXBTC15M-WIN-LEDGER-" + uuid.uuid4().hex[:10]
    payload = {"model": "test", "signal": "UP"}
    first = ledger.record_settlement_win_radar_observation(
        contract_ticker=ticker, epoch_ts=1800000001.0, seconds_remaining=120.0,
        strike_price=100000.0, brti_price=100100.0, up_probability=0.8,
        down_probability=0.2, signal="UP", evidence_quality=0.9,
        status="READY", payload=payload,
    )
    duplicate = ledger.record_settlement_win_radar_observation(
        contract_ticker=ticker, epoch_ts=1800000008.0, seconds_remaining=113.0,
        strike_price=100000.0, brti_price=99900.0, up_probability=0.2,
        down_probability=0.8, signal="DOWN", evidence_quality=0.8,
        status="READY", payload={"changed": True},
    )
    assert duplicate == first
    assert ticker in ledger.get_unsettled_contract_tickers()
    before = ledger.get_settlement_win_radar_history(10, ticker)
    assert len(before) == 1
    assert before[0]["signal"] == "UP"
    assert before[0]["payload"]["signal"] == "UP"

    ledger.settle_contract(
        ticker, settlement_price=None, official_result="UP",
        settlement_source="KALSHI_VERIFIED",
    )
    after = ledger.get_settlement_win_radar_history(10, ticker)
    assert after[0]["settled"] == 1
    assert after[0]["actual_outcome"] == "UP"
    assert after[0]["direction_correct"] == 1
    assert after[0]["brier_score"] == pytest.approx(0.04)
    stats = ledger.get_settlement_win_radar_stats()
    assert stats["official_verified"]["settled_observations"] >= 1
    assert stats["official_verified"]["brier_score"] is not None


def test_win_radar_wait_is_scored_for_probability_but_not_direction_accuracy():
    ledger = PredictionLedger()
    ticker = "KXBTC15M-WIN-WAIT-" + uuid.uuid4().hex[:10]
    ledger.record_settlement_win_radar_observation(
        contract_ticker=ticker, epoch_ts=1800000011.0, seconds_remaining=90.0,
        strike_price=100000.0, brti_price=100001.0, up_probability=0.55,
        down_probability=0.45, signal="WAIT", evidence_quality=0.75,
        status="READY", payload={},
    )
    ledger.settle_contract(
        ticker, settlement_price=None, official_result="DOWN",
        settlement_source="KALSHI_VERIFIED",
    )
    row = ledger.get_settlement_win_radar_history(5, ticker)[0]
    assert row["direction_correct"] is None
    assert row["brier_score"] == pytest.approx(0.3025)


def test_win_radar_proxy_grades_are_separate_from_verified_kalshi_stats():
    ledger = PredictionLedger()
    ticker = "KXBTC15M-WIN-PROXY-" + uuid.uuid4().hex[:10]
    ledger.record_settlement_win_radar_observation(
        contract_ticker=ticker, epoch_ts=1800000021.0, seconds_remaining=60.0,
        strike_price=100000.0, brti_price=100001.0, up_probability=0.7,
        down_probability=0.3, signal="UP", evidence_quality=0.8,
        status="READY", payload={},
    )
    ledger.settle_contract(
        ticker, settlement_price=99999.0, official_result=None,
        settlement_source="SPOT_CLOSE_PROXY",
    )
    row = ledger.get_settlement_win_radar_history(5, ticker)[0]
    assert row["actual_outcome"] == "DOWN"
    assert row["direction_correct"] == 0
    assert row["settlement_source"] == "SPOT_CLOSE_PROXY"
    stats = ledger.get_settlement_win_radar_stats()
    assert stats["price_proxy_separate"]["settled_observations"] >= 1


def test_win_radar_rejects_invalid_probability_payloads():
    ledger = PredictionLedger()
    with pytest.raises(ValueError, match="probabilities or quality"):
        ledger.record_settlement_win_radar_observation(
            contract_ticker="KXBTC15M-WIN-BAD-" + uuid.uuid4().hex[:8],
            epoch_ts=1800000031.0, seconds_remaining=60.0,
            strike_price=100000.0, brti_price=100001.0,
            up_probability=0.9, down_probability=0.9,
            signal="UP", evidence_quality=0.8, status="READY", payload={},
        )


def test_win_radar_rejects_nonofficial_ticker():
    ledger = PredictionLedger()
    with pytest.raises(ValueError, match="official BTC 15-minute"):
        ledger.record_settlement_win_radar_observation(
            contract_ticker="SYNTH-BTC15M-WIN-BAD",
            epoch_ts=1800000041.0, seconds_remaining=60.0,
            strike_price=100000.0, brti_price=100001.0,
            up_probability=0.6, down_probability=0.4,
            signal="UP", evidence_quality=0.8, status="READY", payload={},
        )
