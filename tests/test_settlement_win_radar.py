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


def test_win_radar_classifies_lead_cushion_without_changing_direction_or_probability():
    engine = SettlementWinRadarEngine()

    def analyze_at(price):
        history = [(float(ts), price) for ts in range(1540, 1601)]
        return engine.analyze(
            now=1600.0,
            contract=_contract(),
            brti_observations=history,
            official_brti_price=price,
            official_brti_age_sec=0.2,
            volatility_annualized=0.25,
        )

    # At 300s remaining and 25% annualized volatility, the expected
    # one-sigma move is roughly $76; choose distances on both sides of
    # the 0.25x and 0.75x classification boundaries.
    fragile = analyze_at(100010.0)
    contested = analyze_at(100035.0)
    strong = analyze_at(100070.0)

    assert fragile.status == contested.status == strong.status == "READY"
    assert fragile.signal == contested.signal == strong.signal == Signal.UP
    assert fragile.lead_strength == "FRAGILE"
    assert contested.lead_strength == "CONTESTED"
    assert strong.lead_strength == "STRONG"
    assert fragile.settlement_cushion_ratio < 0.25
    assert 0.25 <= contested.settlement_cushion_ratio < 0.75
    assert strong.settlement_cushion_ratio >= 0.75
    assert fragile.up_probability < contested.up_probability < strong.up_probability
    assert "not a calibrated survival probability" in strong.rationale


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



def test_win_radar_reports_most_likely_side_even_when_probability_edge_is_small():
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
    assert report.signal == Signal.UP
    assert report.up_probability > report.down_probability
    assert report.up_probability < 0.58
    assert report.down_probability < 0.58
    assert "Most likely settlement side: UP" in report.rationale
    assert "not a trade-entry authorization" in report.rationale


def test_win_radar_keeps_direction_when_evidence_quality_is_low():
    sparse_history = [
        (1590.0 + (i * 10.0 / 11.0), 100500.0 + (i * 10.0 / 11.0) * 0.15)
        for i in range(12)
    ]
    report = SettlementWinRadarEngine().analyze(
        now=1600.0,
        contract=_contract(),
        brti_observations=sparse_history,
        official_brti_price=sparse_history[-1][1],
        official_brti_age_sec=0.2,
        volatility_annualized=0.25,
    )

    assert report.status == "READY"
    assert report.signal == Signal.UP
    assert report.evidence_quality < 0.60
    assert "Data quality is" in report.rationale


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
    ticker = "KXBTC15M-26NOV301914-00"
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



def test_win_radar_stats_weight_contracts_equally_not_observation_rows():
    ledger = PredictionLedger()
    ticker_a = "KXBTC15M-WEIGHT-A-" + uuid.uuid4().hex[:8]
    ticker_b = "KXBTC15M-WEIGHT-B-" + uuid.uuid4().hex[:8]

    # Contract A has three samples, deliberately more than contract B.
    for epoch, seconds, probability in (
        (1800001001.0, 600.0, 0.8),
        (1800001051.0, 300.0, 0.7),
        (1800001091.0, 60.0, 0.6),
    ):
        ledger.record_settlement_win_radar_observation(
            contract_ticker=ticker_a, epoch_ts=epoch, seconds_remaining=seconds,
            strike_price=100000.0, brti_price=100100.0,
            up_probability=probability, down_probability=1.0-probability,
            signal="UP", evidence_quality=0.9, status="READY", payload={},
        )
    ledger.record_settlement_win_radar_observation(
        contract_ticker=ticker_b, epoch_ts=1800002001.0, seconds_remaining=60.0,
        strike_price=100000.0, brti_price=99900.0,
        up_probability=0.3, down_probability=0.7,
        signal="DOWN", evidence_quality=0.9, status="READY", payload={},
    )

    ledger.settle_contract(
        ticker_a, settlement_price=None, official_result="UP",
        settlement_source="KALSHI_VERIFIED",
    )
    ledger.settle_contract(
        ticker_b, settlement_price=None, official_result="DOWN",
        settlement_source="KALSHI_VERIFIED",
    )

    stats = ledger.get_settlement_win_radar_stats([ticker_a, ticker_b])
    verified = stats["official_verified"]
    assert verified["observation_level"]["settled_observations"] == 4
    # Backward-compatible flat fields remain available to existing API/UI clients.
    assert verified["settled_observations"] == 4
    assert verified["brier_score"] == verified["observation_level"]["brier_score"]
    assert verified["contract_level"]["settled_contracts"] == 2
    assert verified["contract_level"]["contracts_with_brier"] == 2
    # Contract A mean Brier=(.04+.09+.16)/3=.096666...;
    # Contract B Brier=.09; then each contract gets equal weight.
    assert verified["contract_level"]["contract_mean_brier_score"] == pytest.approx(
        (0.0966666667 + 0.09) / 2, abs=1e-6
    )
    assert verified["contract_level"]["latest_directional_accuracy_pct"] == 100.0
    assert verified["checkpoint_contract_level"]["10m"]["contracts_with_brier"] == 1
    assert verified["checkpoint_contract_level"]["5m"]["contracts_with_brier"] == 1
    assert verified["checkpoint_contract_level"]["1m"]["contracts_with_brier"] == 2
    assert stats["metric_policy"]["calibration_is_fitted"] is False


def test_win_radar_contract_metrics_keep_proxy_settlements_separate():
    ledger = PredictionLedger()
    ticker = "KXBTC15M-WEIGHT-PROXY-" + uuid.uuid4().hex[:8]
    ledger.record_settlement_win_radar_observation(
        contract_ticker=ticker, epoch_ts=1800003001.0, seconds_remaining=60.0,
        strike_price=100000.0, brti_price=100100.0,
        up_probability=0.7, down_probability=0.3,
        signal="UP", evidence_quality=0.9, status="READY", payload={},
    )
    ledger.settle_contract(
        ticker, settlement_price=100001.0, official_result=None,
        settlement_source="SPOT_CLOSE_PROXY",
    )
    stats = ledger.get_settlement_win_radar_stats([ticker])
    assert stats["official_verified"]["contract_level"]["settled_contracts"] == 0
    assert stats["price_proxy_separate"]["contract_level"]["settled_contracts"] == 1
    assert stats["price_proxy_separate"]["contract_level"]["calibration_eligible"] is False


def test_win_radar_backtest_rows_include_ready_status():
    ledger = PredictionLedger()
    ticker = "KXBTC15M-BACKTEST-STATUS-" + uuid.uuid4().hex[:8]
    ledger.record_settlement_win_radar_observation(
        contract_ticker=ticker, epoch_ts=1800004001.0, seconds_remaining=600.0,
        strike_price=100000.0, brti_price=100100.0,
        up_probability=0.7, down_probability=0.3,
        signal="UP", evidence_quality=0.9, status="READY",
        payload={"intelligence_shadow": {"status": "SHADOW_DIRECTIONAL", "signal": "UP"}},
    )
    ledger.settle_contract(
        ticker, settlement_price=None, official_result="UP",
        settlement_source="KALSHI_VERIFIED",
    )

    rows = ledger.get_settlement_win_radar_backtest_rows()
    matching = [row for row in rows if row["contract_ticker"] == ticker]
    assert len(matching) == 1
    assert matching[0]["status"] == "READY"
    assert matching[0]["settlement_source"] == "KALSHI_VERIFIED"
    assert matching[0]["payload"]["intelligence_shadow"]["signal"] == "UP"



def test_malformed_backtest_payload_json_is_returned_as_missing_payload():
    from app.database import _decode_payload_json

    assert _decode_payload_json('{"intelligence_shadow":') is None
    assert _decode_payload_json(None) is None
    assert _decode_payload_json('[]') is None
    assert _decode_payload_json('{"intelligence_shadow":{"signal":"UP"}}') == {
        "intelligence_shadow": {"signal": "UP"}
    }
