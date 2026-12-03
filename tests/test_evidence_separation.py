from app.engines import EvidenceEngine
from app.models import ContractInfo


def _observed_price_bars(now: float, base_price: float) -> list:
    import math
    return [
        (int(now - 60 + i), base_price + math.sin(i / 3.0) * 3.0 + i * 0.04, 1.0)
        for i in range(60)
    ]


def _contract(open_timestamp: float, seconds_remaining: float) -> ContractInfo:
    return ContractInfo(
        ticker="TEST-BTC-15M", strike_price=90000.0,
        strike_source="KALSHI_OFFICIAL", open_timestamp=open_timestamp,
        close_timestamp=open_timestamp + 900.0,
        seconds_remaining=seconds_remaining,
        checkpoint_seconds_remaining=60.0,
        is_official_kalshi=True,
    )


def test_valid_brti_changes_strike_probability_not_tape_evidence_score():
    now = 1_000_000.0
    contract = _contract(open_timestamp=now - 100.0, seconds_remaining=800.0)
    engine = EvidenceEngine()

    bars = _observed_price_bars(now, 90010.0)
    no_brti = engine.analyze(now, 90010.0, contract, [], bars, [], [])
    bullish_brti = engine.analyze(
        now, 90010.0, contract, [], bars, [], [],
        official_brti_price=90040.0, official_brti_age_sec=0.5,
    )
    bearish_brti = engine.analyze(
        now, 90010.0, contract, [], bars, [], [],
        official_brti_price=89980.0, official_brti_age_sec=0.5,
    )

    assert no_brti.raw_score == bullish_brti.raw_score == bearish_brti.raw_score
    assert no_brti.strike_z_score is None
    assert bullish_brti.strike_z_score is not None
    assert bullish_brti.strike_z_score > bearish_brti.strike_z_score


def test_eligible_synthetic_benchmark_is_supplemental_and_explicit():
    now = 1_000_000.0
    contract = _contract(open_timestamp=now - 100.0, seconds_remaining=800.0)
    engine = EvidenceEngine()

    baseline = engine.analyze(now, 90010.0, contract, [], [], [], [])
    synthetic_up = engine.analyze(
        now, 90010.0, contract, [], [], [], [],
        synthetic_benchmark_price=90040.0,
        synthetic_benchmark_age_sec=1.0,
        synthetic_benchmark_eligible=True,
    )
    synthetic_down = engine.analyze(
        now, 90010.0, contract, [], [], [], [],
        synthetic_benchmark_price=89980.0,
        synthetic_benchmark_age_sec=1.0,
        synthetic_benchmark_eligible=True,
    )

    assert synthetic_up.synthetic_benchmark_used is True
    assert synthetic_up.synthetic_benchmark_price == 90040.0
    assert baseline.strike_z_score is None
    assert synthetic_up.strike_z_score is None
    assert synthetic_up.raw_score == baseline.raw_score
    # Synthetic venues remain visible as observer evidence but never replace
    # the authoritative official BRTI strike reference.


def test_ineligible_or_stale_synthetic_benchmark_is_ignored():
    now = 1_000_000.0
    contract = _contract(open_timestamp=now - 100.0, seconds_remaining=800.0)
    engine = EvidenceEngine()

    baseline = engine.analyze(now, 90010.0, contract, [], [], [], [])
    ineligible = engine.analyze(
        now, 90010.0, contract, [], [], [], [],
        synthetic_benchmark_price=89900.0,
        synthetic_benchmark_age_sec=1.0,
        synthetic_benchmark_eligible=False,
    )
    stale = engine.analyze(
        now, 90010.0, contract, [], [], [], [],
        synthetic_benchmark_price=89900.0,
        synthetic_benchmark_age_sec=5.01,
        synthetic_benchmark_eligible=True,
    )

    assert ineligible.synthetic_benchmark_used is False
    assert stale.synthetic_benchmark_used is False
    assert ineligible.strike_z_score is None
    assert stale.strike_z_score is None


def test_synthetic_benchmark_cannot_outweigh_fresh_official_brti():
    now = 1_000_000.0
    contract = _contract(open_timestamp=now - 100.0, seconds_remaining=800.0)
    engine = EvidenceEngine()

    # Keep the spot/reference gap large enough to survive the engine's
    # six-decimal strike_z_score output rounding.
    bars = _observed_price_bars(now, 89000.0)
    baseline = engine.analyze(now, 89000.0, contract, [], bars, [], [])
    brti_only = engine.analyze(
        now, 89000.0, contract, [], bars, [], [],
        official_brti_price=91000.0, official_brti_age_sec=0.5,
    )
    both = engine.analyze(
        now, 89000.0, contract, [], bars, [], [],
        official_brti_price=91000.0, official_brti_age_sec=0.5,
        synthetic_benchmark_price=87000.0,
        synthetic_benchmark_age_sec=1.0,
        synthetic_benchmark_eligible=True,
    )

    # A conflicting synthetic venue is recorded but cannot shift the
    # official-BRTI strike-distance value.
    assert both.synthetic_benchmark_used is True
    assert both.strike_z_score == brti_only.strike_z_score
    assert baseline.strike_z_score is None



def test_evidence_engine_aggregates_trade_windows_without_changing_metrics():
    now = 1_000_000.0
    contract = _contract(open_timestamp=now - 100.0, seconds_remaining=800.0)
    trades = [
        (now - 100.0 + i, 90000.0, 0.01, bool(i % 2))
        for i in range(100)
    ]

    result = EvidenceEngine().analyze(
        now, 90010.0, contract, trades, [], [], [],
        trade_flow_history_complete=False,
    )

    # 60 prints in the inclusive trailing minute; the one-pass aggregation
    # preserves the previous pressure, delta, contract CVD, volume ratio,
    # and incomplete-window quality semantics.
    assert result.trade_count_60s == 60
    assert result.buying_pressure_pct == 50.0
    assert result.selling_pressure_pct == 50.0
    assert result.trade_delta_60s == 0.0
    assert result.cvd_contract == 0.0
    assert result.trade_volume_60s == 0.6
    assert result.volume_ratio == 0.99
    assert result.flow_sample_quality == 0.492
