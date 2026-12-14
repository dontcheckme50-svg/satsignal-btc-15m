import pytest

from app.brti_settlement_leadership_shadow import BRTISettlementLeadershipShadow


def _run(**overrides):
    values = dict(
        now=200.0,
        contract_open_ts=0.0,
        strike_price=100.0,
        official_brti_price=102.0,
        official_brti_age_seconds=0.2,
        expected_remaining_move=4.0,
        brti_observations=[(100.0, 100.5), (120.0, 101.0), (140.0, 101.5), (160.0, 101.7), (180.0, 101.8), (200.0, 102.0)],
    )
    values.update(overrides)
    return BRTISettlementLeadershipShadow().analyze(**values)


def test_shadow_reports_up_lead_and_cushion_without_probability():
    report = _run()
    assert report["status"] == "READY"
    assert report["leader"] == "UP"
    assert report["lead_cushion_ratio"] == pytest.approx(0.5)
    assert report["lead_trend"] == "STRENGTHENING"
    assert "UP leads" in report["rationale"]
    assert "probability" not in report


def test_shadow_counts_side_changes_and_current_persistence():
    report = _run(
        now=200.0,
        official_brti_price=102.0,
        brti_observations=[(100.0, 99.0), (120.0, 101.0), (140.0, 99.5), (160.0, 101.0), (180.0, 101.5), (200.0, 102.0)],
    )
    assert report["side_changes"] == 3
    assert report["side_persistence_seconds"] == pytest.approx(40.0)


def test_shadow_reports_down_lead():
    report = _run(
        official_brti_price=98.0,
        brti_observations=[(140.0, 99.5), (160.0, 99.0), (180.0, 98.5), (200.0, 98.0)],
    )
    assert report["leader"] == "DOWN"
    assert report["lead_trend"] == "STRENGTHENING"


def test_shadow_waits_for_stale_official_brti():
    report = _run(official_brti_age_seconds=6.0)
    assert report["status"] == "WAIT"
    assert report["leader"] == "WAIT"


def test_shadow_waits_when_history_disagrees_with_official_tick():
    report = _run(official_brti_price=102.0, brti_observations=[(200.0, 103.0)])
    assert report["status"] == "WAIT"
    assert "disagree" in report["rationale"]


def test_shadow_ignores_pre_contract_observations():
    report = _run(
        contract_open_ts=150.0,
        brti_observations=[(100.0, 90.0), (160.0, 101.0), (180.0, 101.5), (200.0, 102.0)],
    )
    assert report["leader"] == "UP"
    assert report["side_changes"] == 0


def test_shadow_does_not_emit_trade_authorization_or_probabilities():
    report = _run()
    assert not any("probability" in key or "trade" in key for key in report)



def test_shadow_ignores_future_observations_and_uses_latest_nonfuture_tick():
    report = _run(
        now=200.0,
        official_brti_price=102.0,
        brti_observations=[
            (140.0, 101.0),
            (200.0, 102.0),
            (201.0, 90.0),
        ],
    )
    assert report["leader"] == "UP"
    # The 140s sample is exactly 60s before now and is valid comparison history.
    assert report["lead_trend"] == "STRENGTHENING"


def test_shadow_waits_when_latest_contract_path_sample_is_too_old():
    report = _run(
        now=200.0,
        official_brti_price=102.0,
        brti_observations=[(190.0, 102.0)],
    )
    assert report["status"] == "WAIT"
    assert "No fresh contract-scoped" in report["rationale"]


def test_shadow_waits_when_expected_move_is_nonpositive_or_nonfinite():
    for expected in (0.0, -1.0, float("nan"), float("inf")):
        report = _run(expected_remaining_move=expected)
        assert report["status"] == "WAIT"
        assert report["leader"] == "WAIT"


def test_shadow_waits_when_contract_open_is_after_current_time():
    report = _run(contract_open_ts=201.0, now=200.0)
    assert report["status"] == "WAIT"
    assert "Invalid active-contract" in report["rationale"]
