import pytest

from app.engines import EvidenceEngine
from app.models import ContractInfo


@pytest.mark.parametrize("direction", [1, -1])
def test_evidence_score_attribution_is_signed_and_sums_to_existing_score(direction):
    """Every displayed contribution matches the existing Engine A score math."""
    now = 2000.0
    live_price = 101000.0 if direction > 0 else 100880.0
    active_contract = ContractInfo(
        ticker=f"TEST-RADAR-ATTR-{direction}",
        strike_price=100000.0,
        strike_source="KALSHI_OFFICIAL",
        open_timestamp=now - 120.0,
        close_timestamp=now + 780.0,
        seconds_remaining=780.0,
        checkpoint_seconds_remaining=180.0,
        is_official_kalshi=True,
    )

    trades = [
        (
            now - 59.0 + index,
            live_price - ((59 - index) * direction),
            0.002,
            direction < 0,  # True means buyer was maker: aggressive sell.
        )
        for index in range(60)
    ]
    bars = [
        (
            int(now - 120 + index),
            live_price - ((120 - index) * direction),
            0.01,
        )
        for index in range(121)
    ]

    bids = [
        (live_price - 1.0 - index, 10.0 if index == 0 and direction > 0 else 2.0)
        for index in range(10)
    ]
    asks = [
        (live_price + 1.0 + index, 10.0 if index == 0 and direction < 0 else 2.0)
        for index in range(10)
    ]

    evidence = EvidenceEngine().analyze(
        now=now,
        live_price=live_price,
        contract=active_contract,
        trades=trades,
        bars_1s=bars,
        bids=bids,
        asks=asks,
        cvd_history_complete=True,
        trade_flow_history_complete=True,
    )

    components = (
        evidence.pressure_score_component,
        evidence.orderbook_score_component,
        evidence.large_order_score_component,
        evidence.momentum_score_component,
        evidence.cvd_score_component,
    )
    assert all(value * direction > 0 for value in components)
    assert evidence.raw_score_unclipped == pytest.approx(sum(components), abs=0.003)
    assert evidence.raw_score == pytest.approx(
        round(max(-80.0, min(80.0, evidence.raw_score_unclipped)), 1)
    )
