"""Regression tests for the common SATSIGNAL signal semantics."""
from app.intelligence import (
    clamp_quality,
    direction_from_probability,
    direction_from_score,
    has_opposing_directional_votes,
    is_usable_evidence_family,
    opposes,
)
from app.models import Signal


def test_signed_score_direction_uses_a_symmetric_neutral_deadband():
    assert direction_from_score(18.0, 18.0) == Signal.UP
    assert direction_from_score(-18.0, 18.0) == Signal.DOWN
    assert direction_from_score(17.99, 18.0) == Signal.WAIT
    assert direction_from_score(-17.99, 18.0) == Signal.WAIT


def test_probability_direction_uses_a_symmetric_neutral_band():
    assert direction_from_probability(0.56) == Signal.UP
    assert direction_from_probability(0.44) == Signal.DOWN
    assert direction_from_probability(0.5599) == Signal.WAIT
    assert direction_from_probability(0.4401) == Signal.WAIT


def test_invalid_scores_and_probabilities_fail_neutral():
    assert direction_from_score(float("nan"), 18.0) == Signal.WAIT
    assert direction_from_probability(float("inf")) == Signal.WAIT
    assert direction_from_probability(1.2) == Signal.WAIT


def test_wait_never_counts_as_an_opposing_direction():
    assert not opposes(Signal.UP, Signal.WAIT)
    assert not opposes(Signal.WAIT, Signal.DOWN)
    assert not has_opposing_directional_votes([Signal.UP, Signal.WAIT])
    assert has_opposing_directional_votes([Signal.UP, Signal.WAIT, Signal.DOWN])


def test_quality_is_bounded_and_invalid_values_are_zero():
    assert clamp_quality(0.75) == 0.75
    assert clamp_quality(2.0) == 1.0
    assert clamp_quality(-1.0) == 0.0
    assert clamp_quality(float("nan")) == 0.0
    assert clamp_quality(None) == 0.0



def test_evidence_family_builder_bounds_score_and_quality_and_keeps_provenance():
    from app.intelligence import build_evidence_family

    family = build_evidence_family(
        contract_ticker="KXBTC15M-TEST",
        evaluated_at=1234.5,
        age_seconds=0.4,
        horizon_seconds=60.0,
        score=2.0,
        quality=1.7,
        source="spot_trade_tape",
        independence_group="AGGRESSOR_FLOW",
        components=["buy_sell_pressure_60s", "trade_delta_60s"],
    )

    assert family.contract_ticker == "KXBTC15M-TEST"
    assert family.evaluated_at == 1234.5
    assert family.age_seconds == 0.4
    assert family.horizon_seconds == 60.0
    assert family.score == 1.0
    assert family.signal == Signal.UP
    assert family.quality == 1.0
    assert family.independence_group == "AGGRESSOR_FLOW"
    assert family.components == ["buy_sell_pressure_60s", "trade_delta_60s"]


def test_evidence_engine_uses_the_shared_family_composite_for_its_vote():
    from app.engines import EvidenceEngine
    from app.models import ContractInfo

    now = 1000.0
    contract = ContractInfo(
        ticker="KXBTC15M-FAMILY-TEST",
        strike_price=100.0,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=700.0,
        close_timestamp=1600.0,
        seconds_remaining=600.0,
        checkpoint_seconds_remaining=300.0,
        is_official_kalshi=True,
    )
    trades = [(950.0 + i, 100.0, 0.02, False) for i in range(6)]
    bars = [(940 + i, 100.0 + i * 0.01, 0.01) for i in range(61)]

    metrics = EvidenceEngine().analyze(
        now=now,
        live_price=100.60,
        contract=contract,
        trades=trades,
        bars_1s=bars,
        bids=[(100.59, 3.0), (100.58, 2.0)],
        asks=[(100.61, 1.0), (100.62, 1.0)],
        official_brti_price=None,
        official_brti_age_sec=None,
        cvd_history_complete=False,
        trade_flow_history_complete=True,
        book_age_sec=0.1,
        book_source_matches=True,
    )

    families = metrics.evidence_families
    assert set(families) == {
        "aggressive_flow",
        "passive_liquidity",
        "price_response",
        "official_settlement_location",
    }
    assert all(item.contract_ticker == contract.ticker for item in families.values())
    assert all(item.evaluated_at == now for item in families.values())
    assert families["aggressive_flow"].independence_group == "AGGRESSOR_FLOW"
    assert "trade_delta_60s" in families["aggressive_flow"].components
    assert "contract_cvd" not in families["aggressive_flow"].components
    assert families["official_settlement_location"].source == "CF_BENCHMARKS_BRTI"
    assert families["official_settlement_location"].quality == 0.0
    assert families["passive_liquidity"].quality == 1.0
    assert families["passive_liquidity"].age_seconds == 0.1
    assert families["aggressive_flow"].age_seconds == 45.0
    assert families["official_settlement_location"].age_seconds is None

    # A stale/mismatched book must not be advertised as reliable liquidity.
    stale_book_metrics = EvidenceEngine().analyze(
        now=now,
        live_price=100.60,
        contract=contract,
        trades=trades,
        bars_1s=bars,
        bids=[(100.59, 3.0), (100.58, 2.0)],
        asks=[(100.61, 1.0), (100.62, 1.0)],
        official_brti_price=None,
        official_brti_age_sec=None,
        cvd_history_complete=False,
        trade_flow_history_complete=True,
        book_age_sec=0.1,
        book_source_matches=False,
    )
    assert stale_book_metrics.evidence_families["passive_liquidity"].quality == 0.0
    expected_family_score = (
        40.0 * families["aggressive_flow"].score * families["aggressive_flow"].quality
        + 31.25 * families["price_response"].score * families["price_response"].quality
        + 25.0 * families["passive_liquidity"].score * families["passive_liquidity"].quality
    )
    assert metrics.raw_score == round(max(-80.0, min(80.0, expected_family_score)), 1)
    assert metrics.signal == direction_from_score(metrics.raw_score, 18.0)


def test_evidence_family_validation_rejects_stale_future_and_cross_contract_data():
    from app.intelligence import build_evidence_family

    family = build_evidence_family(
        contract_ticker="KXBTC15M-CURRENT",
        evaluated_at=1000.0,
        age_seconds=0.5,
        horizon_seconds=60.0,
        score=0.4,
        quality=0.9,
        source="spot_trade_tape",
        independence_group="AGGRESSOR_FLOW",
        components=["buy_sell_pressure_60s"],
    )
    common = {
        "contract_ticker": "KXBTC15M-CURRENT",
        "now": 1001.0,
        "max_snapshot_age_seconds": 2.0,
        "max_source_age_seconds": 1.0,
        "min_quality": 0.5,
    }
    assert is_usable_evidence_family(family, **common)
    assert not is_usable_evidence_family(
        family, **{**common, "contract_ticker": "KXBTC15M-PREVIOUS"}
    )
    assert not is_usable_evidence_family(
        family, **{**common, "now": 1003.0}
    )
    assert not is_usable_evidence_family(
        family, **{**common, "now": 999.0}
    )
    assert not is_usable_evidence_family(
        family, **{**common, "max_source_age_seconds": 0.1}
    )
    assert not is_usable_evidence_family(
        family, **{**common, "min_quality": 0.95}
    )



def test_regime_engine_carries_family_quality_without_changing_regime_rules():
    from app.engines import RegimeEngine
    from app.models import EvidenceMetrics, MarketRegime, WeaknessReport

    evidence = EvidenceMetrics(
        live_price=100.0,
        distance_from_strike=1.0,
        distance_pct=1.0,
        buying_pressure_pct=65.0,
        selling_pressure_pct=35.0,
        trade_delta_60s=1.0,
        cvd_contract=1.0,
        volume_ratio=1.0,
        momentum_score=20.0,
        volatility_annualized=0.5,
        orderbook_imbalance=0.4,
        large_order_bias=0.3,
        structure_bias="BULLISH_HH_HL",
        raw_score=25.0,
        signal=Signal.UP,
        flow_sample_quality=0.8,
        volatility_history_sufficient=True,
    )
    weakness = WeaknessReport(
        weakness_score=0.0,
        family_quality={
            "aggressive_flow": 0.8,
            "passive_liquidity": 0.7,
            "price_response": 0.9,
        },
    )
    bars = [(float(i), 100.0 + i * 0.01, 0.1) for i in range(30)]

    report = RegimeEngine().analyze(evidence, weakness, bars)

    assert report.regime == MarketRegime.STABLE
    assert report.family_quality == weakness.family_quality
    assert report.min_confidence_required == 54.0


def test_evidence_family_builder_sanitizes_malformed_metadata_neutrally():
    from app.intelligence import build_evidence_family

    family = build_evidence_family(
        contract_ticker="KXBTC15M-INVALID",
        evaluated_at=float("nan"),
        age_seconds=-1.0,
        horizon_seconds=float("nan"),
        score=None,
        quality=float("nan"),
        source="unknown",
        independence_group="UNKNOWN",
        components=None,
    )
    assert family.evaluated_at == 0.0
    assert family.age_seconds is None
    assert family.horizon_seconds == 0.0
    assert family.score == 0.0
    assert family.signal == Signal.WAIT
    assert family.quality == 0.0
    assert family.components == []
