from types import SimpleNamespace

from app.intelligence import build_evidence_family
from app.market_direction import MarketDirectionEngine
from app.models import Signal


def _family(name, score, *, age=0.5, group=None, quality=0.9):
    groups = {
        "aggressive_flow": "AGGRESSOR_FLOW",
        "price_response": "PRICE_RESPONSE",
        "passive_liquidity": "RESTING_LIQUIDITY",
    }
    return build_evidence_family(
        contract_ticker="KXBTC15M-TEST",
        evaluated_at=100.0,
        age_seconds=age,
        horizon_seconds=60.0,
        score=score,
        quality=quality,
        source=name,
        independence_group=group or groups[name],
        components=[name],
    )


def _weakness(**overrides):
    values = {
        "weakness_score": 0.0,
        "family_quality": {
            "aggressive_flow": 0.9,
            "price_response": 0.9,
            "passive_liquidity": 0.9,
        },
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_market_direction_is_independent_of_contract_strike_and_brti():
    engine = MarketDirectionEngine()
    families = {
        "aggressive_flow": _family("aggressive_flow", 0.8),
        "price_response": _family("price_response", 0.7),
        "passive_liquidity": _family("passive_liquidity", 0.4),
    }
    report = engine.analyze(
        families, _weakness(), contract_ticker="KXBTC15M-TEST", now=100.5
    )

    # The engine has no strike/BRTI arguments by design: changing either
    # settlement reference cannot change its market-direction result.
    assert report.status == "READY"
    assert report.signal == Signal.UP
    assert report.score > 0.0


def test_market_direction_rejects_one_family_and_waits():
    report = MarketDirectionEngine().analyze(
        {"aggressive_flow": _family("aggressive_flow", 1.0)},
        _weakness(),
        contract_ticker="KXBTC15M-TEST",
        now=100.5,
    )

    assert report.status == "INSUFFICIENT_INDEPENDENT_EVIDENCE"
    assert report.signal == Signal.WAIT


def test_market_direction_rejects_duplicate_independence_groups():
    families = {
        "aggressive_flow": _family("aggressive_flow", 1.0, group="SAME"),
        "price_response": _family("price_response", 1.0, group="SAME"),
        "passive_liquidity": _family("passive_liquidity", -1.0, group="SAME"),
    }
    report = MarketDirectionEngine().analyze(
        families, _weakness(), contract_ticker="KXBTC15M-TEST", now=100.5
    )

    assert report.status == "INSUFFICIENT_INDEPENDENT_EVIDENCE"
    assert report.signal == Signal.WAIT


def test_market_direction_rejects_stale_or_cross_contract_evidence():
    stale = _family("aggressive_flow", 1.0, age=61.0)
    other_contract = build_evidence_family(
        contract_ticker="OTHER",
        evaluated_at=100.0,
        age_seconds=0.5,
        horizon_seconds=60.0,
        score=1.0,
        quality=0.9,
        source="price_response",
        independence_group="PRICE_RESPONSE",
        components=["price_response"],
    )
    report = MarketDirectionEngine().analyze(
        {
            "aggressive_flow": stale,
            "price_response": other_contract,
            "passive_liquidity": _family("passive_liquidity", 0.8),
        },
        _weakness(),
        contract_ticker="KXBTC15M-TEST",
        now=100.5,
    )

    assert report.status == "INSUFFICIENT_INDEPENDENT_EVIDENCE"
    assert report.signal == Signal.WAIT


def test_market_direction_weakness_reduces_strength_without_flipping_side():
    families = {
        "aggressive_flow": _family("aggressive_flow", 0.8),
        "price_response": _family("price_response", 0.7),
    }
    engine = MarketDirectionEngine()
    clean = engine.analyze(
        families, _weakness(weakness_score=0.0),
        contract_ticker="KXBTC15M-TEST", now=100.5,
    )
    weak = engine.analyze(
        families, _weakness(weakness_score=40.0),
        contract_ticker="KXBTC15M-TEST", now=100.5,
    )

    assert clean.signal == weak.signal == Signal.UP
    assert weak.strength < clean.strength


def test_market_direction_requires_weakness_adjusted_quality_for_two_families():
    families = {
        "aggressive_flow": _family("aggressive_flow", 1.0),
        "price_response": _family("price_response", 1.0),
    }
    report = MarketDirectionEngine().analyze(
        families,
        _weakness(family_quality={
            "aggressive_flow": 0.9,
            "price_response": 0.2,
        }),
        contract_ticker="KXBTC15M-TEST",
        now=100.5,
    )

    assert report.status == "INSUFFICIENT_INDEPENDENT_EVIDENCE"
    assert report.signal == Signal.WAIT
    assert report.contributing_families == ("aggressive_flow",)
