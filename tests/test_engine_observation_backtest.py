import pytest

from app.engine_observation_backtest import evaluate_engine_observations


def _observation(ticker, epoch, close, remaining, outcome="UP", final_signal="UP",
                 final_up=0.8, forecast_model="DOWN", forecast_up=0.3,
                 source="KALSHI_VERIFIED", settled=1):
    return {
        "contract_ticker": ticker,
        "epoch_ts": float(epoch),
        "seconds_remaining": float(remaining),
        "settlement_source": source,
        "settled": settled,
        "actual_outcome": outcome,
        "payload": {
            "contract": {
                "ticker": ticker,
                "is_official_kalshi": True,
                "strike_source": "KALSHI_OFFICIAL",
                "strike_price": 100000.0,
                "open_timestamp": float(close) - 900.0,
                "close_timestamp": float(close),
            },
            "evidence": {"signal": "UP"},
            "early": {"signal": "UP", "up_prob": 0.75},
            "final": {"signal": final_signal, "up_probability": final_up},
            # Forecast display signal may be overwritten by Engine E.
            "forecast": {"signal": "UP", "model_signal": forecast_model,
                         "up_probability": forecast_up},
            "weakness": {"weakness_score": 20.0},
            "regime": {"regime": "STABLE MARKET"},
        },
    }



def test_adaptive_opportunity_diagnostics_measure_first_core_agreement_vs_final_direction():
    early = _observation(
        "KXBTC15M-ADAPTIVE-A", 400.0, 1000.0, 600.0,
        outcome="UP", final_signal="WAIT", forecast_model="UP", forecast_up=0.75,
    )
    late = _observation(
        "KXBTC15M-ADAPTIVE-A", 700.0, 1000.0, 300.0,
        outcome="UP", final_signal="UP", forecast_model="UP", forecast_up=0.80,
    )

    report = evaluate_engine_observations([late, early])
    diagnostics = report["adaptive_opportunity_diagnostics"]

    assert diagnostics["diagnostic_only"] is True
    assert diagnostics["not_a_prediction_or_lock_rule"] is True
    assert diagnostics["milestones"]["first_evidence_direction"]["contracts"] == 1
    assert diagnostics["milestones"]["first_forecast_direction"]["contracts"] == 1
    assert diagnostics["milestones"]["first_core_agreement"]["contracts"] == 1
    assert diagnostics["milestones"]["first_core_agreement"]["accuracy_pct"] == 100.0
    assert diagnostics["milestones"]["first_core_agreement"]["mean_seconds_remaining"] == 600.0
    assert diagnostics["milestones"]["first_final_direction"]["contracts"] == 1
    assert diagnostics["milestones"]["first_final_direction"]["mean_seconds_remaining"] == 300.0
    assert diagnostics["delay_summaries"]["first_core_agreement_to_first_final_direction_delay_seconds"]["mean_delay_seconds"] == 300.0
    assert diagnostics["contracts"][0]["first_core_agreement_to_first_final_direction_delay_seconds"] == 300.0


def test_adaptive_opportunity_diagnostics_do_not_treat_disagreement_as_eligibility():
    row = _observation(
        "KXBTC15M-ADAPTIVE-B", 400.0, 1000.0, 600.0,
        outcome="DOWN", final_signal="WAIT", forecast_model="UP", forecast_up=0.75,
    )
    # The fixture defaults Evidence to UP; make the raw engines genuinely
    # disagree so this test verifies directional arbitration, not outcome scoring.
    row["payload"]["evidence"]["signal"] = "DOWN"
    report = evaluate_engine_observations([row])
    diagnostics = report["adaptive_opportunity_diagnostics"]

    assert diagnostics["milestones"]["first_core_agreement"]["contracts"] == 0
    assert diagnostics["milestones"]["first_final_direction"]["contracts"] == 0
    assert diagnostics["contracts"][0]["first_core_agreement"] is None
    assert diagnostics["contracts"][0]["first_final_direction"] is None


def test_adaptive_opportunity_diagnostics_measure_official_brti_and_control_milestones():
    row = _observation(
        "KXBTC15M-ADAPTIVE-C", 400.0, 1000.0, 600.0,
        outcome="UP", final_signal="UP", forecast_model="UP", forecast_up=0.80,
    )
    row["payload"]["contract"]["strike_price"] = 100000.0
    # The radar milestone requires proof that official BRTI was fresh in
    # this exact observation, not merely a READY radar status.
    row["payload"]["input_eligibility"] = {"official_brti_fresh": True}
    row["payload"]["settlement_win_radar"] = {
        "status": "READY", "signal": "UP", "up_probability": 0.80,
        "down_probability": 0.20, "evidence_quality": 0.90,
        "brti_price": 100100.0, "strike_price": 100000.0,
    }
    row["payload"]["radar_leadership"] = {
        "status": "READY", "effective_control": "UP",
        "reversal_confirmed": True, "evidence_quality": 0.90,
    }
    row["payload"]["final"]["agreement_status"] = "STRONG_CONSENSUS"

    report = evaluate_engine_observations([row])
    diagnostics = report["adaptive_opportunity_diagnostics"]

    assert diagnostics["milestones"]["first_official_brti_radar_ready"]["contracts"] == 1
    assert diagnostics["milestones"]["first_confirmed_radar_control"]["contracts"] == 1
    assert diagnostics["milestones"]["first_strong_consensus"]["contracts"] == 1
    assert diagnostics["delay_summaries"]["first_strong_consensus_to_first_final_direction_delay_seconds"]["mean_delay_seconds"] == 0.0
    assert diagnostics["contracts"][0]["agreement_status_counts"] == {"STRONG_CONSENSUS": 1}


def test_strong_consensus_wait_does_not_count_until_final_direction():
    waiting_consensus = _observation(
        "KXBTC15M-ADAPTIVE-E", 300.0, 1000.0, 700.0,
        outcome="UP", final_signal="WAIT", forecast_model="UP",
    )
    waiting_consensus["payload"]["final"]["agreement_status"] = "STRONG_CONSENSUS"
    directional_consensus = _observation(
        "KXBTC15M-ADAPTIVE-E", 600.0, 1000.0, 400.0,
        outcome="UP", final_signal="UP", forecast_model="UP",
    )
    directional_consensus["payload"]["final"]["agreement_status"] = "STRONG_CONSENSUS"

    report = evaluate_engine_observations([directional_consensus, waiting_consensus])
    diagnostics = report["adaptive_opportunity_diagnostics"]

    assert diagnostics["milestones"]["first_strong_consensus"]["contracts"] == 1
    assert diagnostics["milestones"]["first_strong_consensus"]["mean_seconds_remaining"] == 400.0
    assert diagnostics["contracts"][0]["first_strong_consensus"]["signal"] == "UP"


def test_adaptive_opportunity_diagnostics_track_first_arbiter_wait_states():
    blocked = _observation(
        "KXBTC15M-ADAPTIVE-D", 300.0, 1000.0, 700.0,
        final_signal="WAIT", forecast_model="UP",
    )
    blocked["payload"]["final"]["agreement_status"] = "BLOCKED_INPUTS"
    blocked["payload"]["final"]["rationale"] = "WAIT: Live inputs are stale."
    consensus = _observation(
        "KXBTC15M-ADAPTIVE-D", 600.0, 1000.0, 400.0,
        final_signal="UP", forecast_model="UP",
    )
    consensus["payload"]["final"]["agreement_status"] = "STRONG_CONSENSUS"

    report = evaluate_engine_observations([consensus, blocked])
    diagnostics = report["adaptive_opportunity_diagnostics"]
    contract = diagnostics["contracts"][0]

    assert contract["first_agreement_status"]["BLOCKED_INPUTS"]["seconds_remaining"] == 700.0
    assert contract["first_agreement_status"]["STRONG_CONSENSUS"]["seconds_remaining"] == 400.0
    assert diagnostics["agreement_status_first_seen"]["BLOCKED_INPUTS"] == {
        "contracts": 1, "mean_seconds_remaining": 700.0,
    }
    assert diagnostics["agreement_status_first_seen"]["STRONG_CONSENSUS"] == {
        "contracts": 1, "mean_seconds_remaining": 400.0,
    }


def test_adaptive_diagnostics_report_observed_feed_health_without_inventing_readiness():
    live = _observation(
        "KXBTC15M-ADAPTIVE-F", 300.0, 1000.0, 700.0,
        final_signal="WAIT", forecast_model="UP",
    )
    live["payload"]["feeds"] = [
        {"name": "CF_BENCHMARKS_BRTI", "status": "LIVE", "age_seconds": 0.8},
        {"name": "KALSHI", "status": "STALE", "age_seconds": 18.0},
    ]
    later = _observation(
        "KXBTC15M-ADAPTIVE-F", 600.0, 1000.0, 400.0,
        final_signal="UP", forecast_model="UP",
    )
    later["payload"]["feeds"] = [
        {"name": "CF_BENCHMARKS_BRTI", "status": "LIVE", "age_seconds": 0.7},
        {"name": "KALSHI", "status": "LIVE", "age_seconds": 1.0},
    ]

    report = evaluate_engine_observations([later, live])
    diagnostics = report["adaptive_opportunity_diagnostics"]
    contract = diagnostics["contracts"][0]

    assert contract["first_feed_status"]["CF_BENCHMARKS_BRTI"]["status"] == "LIVE"
    assert contract["first_feed_status"]["KALSHI"]["status"] == "STALE"
    assert contract["feed_status_counts"]["KALSHI"] == {"LIVE": 1, "STALE": 1}
    assert diagnostics["feed_status_first_seen"]["KALSHI"] == {
        "contracts": 1, "statuses": {"STALE": 1},
    }
    assert contract["first_feed_status_by_state"]["KALSHI"]["STALE"]["seconds_remaining"] == 700.0
    assert contract["first_feed_status_by_state"]["KALSHI"]["LIVE"]["seconds_remaining"] == 400.0
    assert diagnostics["feed_status_transitions_first_seen"]["KALSHI"] == {
        "LIVE": {"contracts": 1, "mean_seconds_remaining": 400.0},
        "STALE": {"contracts": 1, "mean_seconds_remaining": 700.0},
    }
    # Feed status observations are reported separately; they do not imply
    # the complete live arbiter input contract was fresh or actionable.
    assert diagnostics["diagnostic_only"] is True


def test_engine_backtest_uses_only_verified_official_settled_contracts():
    rows = [
        _observation("KXBTC15M-A", 400.0, 1000.0, 600.0),
        _observation("KXBTC15M-B", 1400.0, 2000.0, 600.0, source="SPOT_PROXY"),
        _observation("SYNTH-BTC15M-C", 2400.0, 3000.0, 600.0),
        _observation("KXBTC15M-D", 3400.0, 4000.0, 600.0, settled=0),
    ]
    report = evaluate_engine_observations(rows)
    assert report["accepted_observations"] == 1
    assert report["rejected_observations"] == 3
    assert report["independent_contracts"] == 1
    assert report["walk_forward_status"] == "INSUFFICIENT_CONTRACTS"
    assert report["walk_forward_summary"] is None


def test_engine_backtest_splits_all_observations_by_contract_chronologically():
    rows = [
        _observation("KXBTC15M-A", 400.0, 1000.0, 600.0),
        _observation("KXBTC15M-A", 700.0, 1000.0, 300.0),
        _observation("KXBTC15M-B", 1400.0, 2000.0, 600.0),
        _observation("KXBTC15M-C", 2400.0, 3000.0, 600.0),
        _observation("KXBTC15M-C", 2700.0, 3000.0, 300.0),
        _observation("KXBTC15M-D", 3400.0, 4000.0, 600.0),
    ]
    report = evaluate_engine_observations(rows, holdout_fraction=0.25)
    assert report["train_contracts"] == ["KXBTC15M-A", "KXBTC15M-B", "KXBTC15M-C"]
    assert report["holdout_contracts"] == ["KXBTC15M-D"]
    assert report["models"]["train"]["final"]["observations"] == 5
    assert report["models"]["holdout"]["final"]["observations"] == 1
    assert report["walk_forward_status"] == "READY"
    folds = report["walk_forward_folds"]
    assert [fold["test_contract"] for fold in folds] == ["KXBTC15M-C", "KXBTC15M-D"]
    assert folds[0]["prior_contracts"] == ["KXBTC15M-A", "KXBTC15M-B"]
    assert folds[1]["prior_contracts"] == ["KXBTC15M-A", "KXBTC15M-B", "KXBTC15M-C"]
    assert all(fold["test_contract"] not in fold["prior_contracts"] for fold in folds)
    assert report["walk_forward_summary"]["models"]["final"]["observations"] == 3


def test_engine_backtest_scores_wait_probabilities_but_not_directional_accuracy():
    rows = [
        _observation("KXBTC15M-A", 940.0, 1000.0, 60.0,
                     outcome="DOWN", final_signal="WAIT", final_up=0.55),
        _observation("KXBTC15M-B", 1940.0, 2000.0, 60.0,
                     outcome="UP", final_signal="UP", final_up=0.8),
        _observation("KXBTC15M-C", 2940.0, 3000.0, 60.0,
                     outcome="DOWN", final_signal="DOWN", final_up=0.2),
    ]
    report = evaluate_engine_observations(rows)
    train = report["models"]["train"]["final"]
    assert train["observations"] == 2
    assert train["probability_observations"] == 2
    assert train["directional_calls"] == 1
    assert train["coverage_pct"] == 50.0
    assert train["brier_score"] == 0.17125
    assert train["log_loss"] == 0.510826
    assert train["expected_calibration_error"] == 0.375
    assert train["calibration_bins"][2]["count"] == 1
    assert train["calibration_bins"][4]["count"] == 1


def test_engine_backtest_uses_forecast_model_signal_not_display_signal():
    rows = [
        _observation("KXBTC15M-A", 940.0, 1000.0, 60.0,
                     outcome="DOWN", forecast_model="DOWN", forecast_up=0.2),
    ]
    report = evaluate_engine_observations(rows)
    forecast = report["models"]["train"]["forecast"]
    assert forecast["directional_calls"] == 1
    assert forecast["directional_accuracy_pct"] == 100.0


def test_engine_backtest_rejects_post_close_or_contract_mismatched_observations():
    post_close = _observation("KXBTC15M-A", 1001.0, 1000.0, 0.0)
    mismatch = _observation("KXBTC15M-B", 100.0, 1000.0, 900.0)
    mismatch["payload"]["contract"]["ticker"] = "KXBTC15M-OTHER"
    report = evaluate_engine_observations([post_close, mismatch])
    assert report["accepted_observations"] == 0
    assert report["rejected_observations"] == 2


def test_engine_backtest_rejects_invalid_holdout_fraction():
    with pytest.raises(ValueError):
        evaluate_engine_observations([], holdout_fraction=1.0)



def test_family_diagnostics_require_fresh_quality_and_never_mark_family_as_vote():
    rows = [
        _observation("KXBTC15M-A", 940.0, 1000.0, 60.0, outcome="UP"),
        _observation("KXBTC15M-B", 1940.0, 2000.0, 60.0, outcome="DOWN"),
    ]
    for row, signal in zip(rows, ("UP", "UP")):
        row["payload"]["evidence"]["evidence_families"] = {
            "aggressive_flow": {
                "contract_ticker": row["contract_ticker"],
                "evaluated_at": row["epoch_ts"],
                "age_seconds": 1.0,
                "score": 0.5,
                "signal": signal,
                "quality": 0.8,
                "source": "spot_trade_tape",
                "independence_group": "AGGRESSOR_FLOW",
                "components": ["buy_sell_pressure_60s", "trade_delta_60s"],
            }
        }
        row["payload"]["weakness"] = {"family_quality": {"aggressive_flow": 0.7}}

    # A third stale observation is ignored by family attribution.
    stale = _observation("KXBTC15M-C", 2940.0, 3000.0, 60.0, outcome="DOWN")
    stale["payload"]["evidence"]["evidence_families"] = {
        "aggressive_flow": {
            "contract_ticker": stale["contract_ticker"],
            "evaluated_at": stale["epoch_ts"],
            "age_seconds": 75.0,
            "score": 0.5,
            "signal": "UP",
            "quality": 1.0,
            "source": "spot_trade_tape",
            "independence_group": "AGGRESSOR_FLOW",
            "components": ["buy_sell_pressure_60s", "trade_delta_60s"],
        }
    }

    report = evaluate_engine_observations(rows + [stale])
    family = report["family_diagnostics"]["train"]["aggressive_flow"]
    assert family["observations"] == 2
    assert family["directional_calls"] == 2
    assert family["directional_accuracy_pct"] == 50.0
    assert family["is_independent_vote"] is False



def test_engine_backtest_rejects_malformed_historical_payloads_without_crashing():
    malformed_contract = _observation("KXBTC15M-A", 400.0, 1000.0, 600.0)
    malformed_contract["payload"]["contract"] = "not-an-object"
    malformed_json = _observation("KXBTC15M-B", 1400.0, 2000.0, 600.0)
    malformed_json["payload"] = "{not valid json"
    report = evaluate_engine_observations([malformed_contract, malformed_json])
    assert report["accepted_observations"] == 0
    assert report["rejected_observations"] == 2


def test_radar_and_absorption_diagnostics_are_scored_separately_from_engine_votes():
    rows = [
        _observation("KXBTC15M-A", 400.0, 1000.0, 600.0, outcome="UP"),
        _observation("KXBTC15M-B", 1400.0, 2000.0, 600.0, outcome="UP"),
        _observation("KXBTC15M-C", 2400.0, 3000.0, 600.0, outcome="DOWN"),
        _observation("KXBTC15M-D", 3400.0, 4000.0, 600.0, outcome="DOWN"),
    ]
    for row in rows:
        row["payload"]["radar_leadership"] = {
            "status": "READY",
            "dominant_aggressor": "UP",
            "provisional_leader": "UP",
            "leadership_state": "UP_LEAD",
            "provisional_quality": 0.8,
            "effective_control": "UP",
            "reversal_confirmed": True,
            "evidence_quality": 0.9,
            "kalshi_market_status": "READY",
            "kalshi_market_signal": "UP",
            "kalshi_yes_probability": 0.75,
            "kalshi_quote_spread": 0.02,
            "cross_venue_status": "READY",
            "cross_venue_signal": "UP",
            "cross_venue_venue_count": 3,
            "cross_venue_agreement_ratio": 0.8,
        }
        row["payload"]["absorption_reversal"] = {
            "status": "READY",
            "reversal_signal": "UP",
            "reversal_confirmed": True,
            "trade_sample_quality": 0.9,
        }
        row["payload"]["settlement_win_radar"] = {
            "status": "READY",
            "signal": "UP",
            "up_probability": 0.8,
            "evidence_quality": 0.9,
        }

    # Engine B/settlement checks may disqualify a reversal; it must not be
    # scored as a confirmed reversal merely because its signal field is UP.
    rows[1]["payload"]["radar_leadership"]["reversal_confirmed"] = False
    rows[1]["payload"]["absorption_reversal"]["reversal_confirmed"] = False

    report = evaluate_engine_observations(rows, holdout_fraction=0.25)
    radar = report["radar_diagnostics"]["train"]

    assert radar["dominant_aggressor"]["directional_calls"] == 3
    assert radar["provisional_leader"]["directional_calls"] == 3
    assert radar["confirmed_control"]["directional_calls"] == 2
    assert radar["cross_venue_flow"]["directional_calls"] == 3
    assert radar["kalshi_market"]["directional_calls"] == 3
    assert radar["confirmed_absorption_reversal"]["directional_calls"] == 2
    assert radar["official_brti_settlement_radar"]["directional_calls"] == 3
    assert radar["official_brti_settlement_radar"]["brier_score"] == 0.24
    assert radar["cross_venue_flow"]["is_independent_vote"] is False
    assert radar["confirmed_control"]["diagnostic_only"] is True


def test_backtest_stratifies_final_performance_by_regime_and_weakness_context():
    rows = [
        _observation("KXBTC15M-A", 400.0, 1000.0, 600.0, outcome="UP", final_signal="UP"),
        _observation("KXBTC15M-B", 1400.0, 2000.0, 600.0, outcome="DOWN", final_signal="UP"),
        _observation("KXBTC15M-C", 2400.0, 3000.0, 600.0, outcome="DOWN", final_signal="DOWN"),
        _observation("KXBTC15M-D", 3400.0, 4000.0, 600.0, outcome="DOWN", final_signal="WAIT"),
    ]
    for row, regime, weakness_score in zip(
        rows,
        ("STABLE MARKET", "STABLE MARKET", "SHAKY MARKET", "HIGH-RISK REVERSAL"),
        (10.0, 15.0, 35.0, 70.0),
    ):
        row["payload"]["regime"] = {"regime": regime}
        row["payload"]["weakness"] = {"weakness_score": weakness_score}

    report = evaluate_engine_observations(rows, holdout_fraction=0.25)
    context = report["context_diagnostics"]["train"]

    stable = context["by_regime"]["STABLE MARKET"]
    shaky = context["by_regime"]["SHAKY MARKET"]
    low_weakness = context["by_weakness_score"]["0-19"]
    medium_weakness = context["by_weakness_score"]["20-39"]

    assert stable["observations"] == 2
    assert stable["directional_accuracy_pct"] == 50.0
    assert shaky["directional_accuracy_pct"] == 100.0
    assert low_weakness["directional_calls"] == 2
    assert low_weakness["directional_accuracy_pct"] == 50.0
    assert medium_weakness["directional_accuracy_pct"] == 100.0
    assert context["diagnostic_only"] is True
    assert stable["is_directional_vote"] is False


def test_adaptive_diagnostics_measure_exact_engine_input_eligibility_gates():
    blocked = _observation(
        "KXBTC15M-ELIGIBILITY-A", 300.0, 1000.0, 700.0,
        final_signal="WAIT", forecast_model="UP",
    )
    blocked["payload"]["input_eligibility"] = {
        "spot_fresh": True,
        "book_fresh": True,
        "book_source_matches_spot": True,
        "official_contract_fresh": False,
        "official_brti_fresh": True,
        "research_inputs_fresh": True,
        "engine_inputs_fresh": False,
    }
    eligible = _observation(
        "KXBTC15M-ELIGIBILITY-A", 600.0, 1000.0, 400.0,
        final_signal="UP", forecast_model="UP",
    )
    eligible["payload"]["input_eligibility"] = {
        "spot_fresh": True,
        "book_fresh": True,
        "book_source_matches_spot": True,
        "official_contract_fresh": True,
        "official_brti_fresh": True,
        "research_inputs_fresh": True,
        "engine_inputs_fresh": True,
    }

    report = evaluate_engine_observations([eligible, blocked])
    diagnostics = report["adaptive_opportunity_diagnostics"]
    contract = diagnostics["contracts"][0]

    assert contract["first_engine_inputs_blocked"]["seconds_remaining"] == 700.0
    assert contract["first_engine_inputs_blocked"]["official_contract_fresh"] is False
    assert contract["first_engine_inputs_fresh"]["seconds_remaining"] == 400.0
    assert contract["first_engine_inputs_fresh"]["official_brti_fresh"] is True
    assert diagnostics["input_eligibility_first_seen"] == {
        "first_engine_inputs_fresh": {
            "contracts": 1, "mean_seconds_remaining": 400.0,
        },
        "first_engine_inputs_blocked": {
            "contracts": 1, "mean_seconds_remaining": 700.0,
        },
    }


def test_feed_live_labels_do_not_substitute_for_persisted_input_eligibility():
    row = _observation(
        "KXBTC15M-ELIGIBILITY-B", 300.0, 1000.0, 700.0,
        final_signal="WAIT", forecast_model="UP",
    )
    row["payload"]["feeds"] = [
        {"name": "CF_BENCHMARKS_BRTI", "status": "LIVE", "age_seconds": 0.5},
        {"name": "KALSHI", "status": "LIVE", "age_seconds": 0.5},
    ]

    report = evaluate_engine_observations([row])
    contract = report["adaptive_opportunity_diagnostics"]["contracts"][0]

    assert contract["first_engine_inputs_fresh"] is None
    assert contract["first_engine_inputs_blocked"] is None


def test_adaptive_diagnostics_track_first_transition_of_each_required_input_gate():
    blocked = _observation(
        "KXBTC15M-GATE-TIMELINE", 300.0, 1000.0, 700.0,
        final_signal="WAIT", forecast_model="UP",
    )
    blocked["payload"]["input_eligibility"] = {
        "spot_fresh": True,
        "book_fresh": False,
        "book_source_matches_spot": False,
        "official_contract_fresh": False,
        "official_brti_fresh": True,
        "research_inputs_fresh": True,
        "engine_inputs_fresh": False,
    }
    later = _observation(
        "KXBTC15M-GATE-TIMELINE", 600.0, 1000.0, 400.0,
        final_signal="UP", forecast_model="UP",
    )
    later["payload"]["input_eligibility"] = {
        "spot_fresh": True,
        "book_fresh": True,
        "book_source_matches_spot": True,
        "official_contract_fresh": True,
        "official_brti_fresh": True,
        "research_inputs_fresh": True,
        "engine_inputs_fresh": True,
    }

    report = evaluate_engine_observations([later, blocked])
    diagnostics = report["adaptive_opportunity_diagnostics"]
    contract = diagnostics["contracts"][0]

    assert contract["input_gate_first_seen"]["book_fresh"]["false"]["seconds_remaining"] == 700.0
    assert contract["input_gate_first_seen"]["book_fresh"]["true"]["seconds_remaining"] == 400.0
    assert contract["input_gate_first_seen"]["official_contract_fresh"]["false"]["seconds_remaining"] == 700.0
    assert contract["input_gate_first_seen"]["official_contract_fresh"]["true"]["seconds_remaining"] == 400.0
    assert diagnostics["input_gate_first_seen"]["book_fresh"] == {
        "false": {"contracts": 1, "mean_seconds_remaining": 700.0},
        "true": {"contracts": 1, "mean_seconds_remaining": 400.0},
    }


def test_adaptive_diagnostics_with_no_rows_returns_empty_gate_summaries():
    report = evaluate_engine_observations([])
    diagnostics = report["adaptive_opportunity_diagnostics"]

    assert diagnostics["contract_count"] == 0
    assert diagnostics["input_gate_first_seen"]["official_brti_fresh"] == {
        "false": {"contracts": 0, "mean_seconds_remaining": None},
        "true": {"contracts": 0, "mean_seconds_remaining": None},
    }

def test_adaptive_diagnostics_preserve_first_timestamp_for_repeated_gate_states():
    snapshots = []
    for epoch, remaining, book_fresh in (
        (300.0, 700.0, False),
        (400.0, 600.0, False),
        (500.0, 500.0, True),
        (600.0, 400.0, True),
    ):
        row = _observation(
            "KXBTC15M-GATE-FIRST-SEEN", epoch, 1000.0, remaining,
            final_signal="WAIT", forecast_model="UP",
        )
        row["payload"]["input_eligibility"] = {
            "spot_fresh": True,
            "book_fresh": book_fresh,
            "book_source_matches_spot": True,
            "official_contract_fresh": True,
            "official_brti_fresh": True,
            "research_inputs_fresh": True,
            "engine_inputs_fresh": False,
        }
        snapshots.append(row)

    report = evaluate_engine_observations(snapshots)
    diagnostics = report["adaptive_opportunity_diagnostics"]
    gates = diagnostics["contracts"][0]["input_gate_first_seen"]

    assert gates["book_fresh"]["false"]["seconds_remaining"] == 700.0
    assert gates["book_fresh"]["true"]["seconds_remaining"] == 500.0



def test_official_brti_radar_milestone_requires_persisted_freshness_gate():
    stale = _observation(
        "KXBTC15M-ADAPTIVE-BRTI-FRESHNESS", 300.0, 1000.0, 700.0,
        outcome="UP", final_signal="WAIT", forecast_model="UP",
    )
    stale["payload"]["contract"]["strike_price"] = 100000.0
    stale["payload"]["settlement_win_radar"] = {
        "status": "READY", "signal": "UP", "up_probability": 0.80,
        "down_probability": 0.20, "evidence_quality": 0.90,
        "brti_price": 100100.0, "strike_price": 100000.0,
    }
    stale["payload"]["input_eligibility"] = {"official_brti_fresh": False}

    fresh = _observation(
        "KXBTC15M-ADAPTIVE-BRTI-FRESHNESS", 600.0, 1000.0, 400.0,
        outcome="UP", final_signal="UP", forecast_model="UP",
    )
    fresh["payload"]["contract"]["strike_price"] = 100000.0
    fresh["payload"]["settlement_win_radar"] = dict(stale["payload"]["settlement_win_radar"])
    fresh["payload"]["input_eligibility"] = {"official_brti_fresh": True}

    report = evaluate_engine_observations([fresh, stale])
    diagnostics = report["adaptive_opportunity_diagnostics"]
    contract = diagnostics["contracts"][0]

    assert contract["first_official_brti_radar_ready"]["seconds_remaining"] == 400.0
    assert diagnostics["milestones"]["first_official_brti_radar_ready"]["contracts"] == 1


def _early_candidate_observation(ticker="KXBTC15M-EARLY-CANDIDATE", radar_leader="UP"):
    row = _observation(
        ticker, 200.0, 1000.0, 800.0,
        outcome="UP", final_signal="WAIT", forecast_model="WAIT",
    )
    row["payload"]["early"] = {"signal": "WAIT", "up_prob": 0.5}
    row["payload"]["evidence"].update({
        "momentum_30s_available": False,
        "evidence_families": {
            "aggressive_flow": {
                "contract_ticker": ticker, "evaluated_at": 200.0,
                "age_seconds": 1.0, "score": 1.0, "quality": 0.40,
            },
            "price_response": {
                "contract_ticker": ticker, "evaluated_at": 200.0,
                "age_seconds": 1.0, "score": 1.0, "quality": 0.80,
            },
            "passive_liquidity": {
                "contract_ticker": ticker, "evaluated_at": 200.0,
                "age_seconds": 1.0, "score": 0.10, "quality": 0.60,
            },
        },
    })
    row["payload"]["weakness"].update({
        "weakness_score": 0.0,
        "feed_degraded": False,
        "absorption_bias_score": 0.0,
        "family_quality": {
            "aggressive_flow": 0.40,
            "price_response": 0.80,
            "passive_liquidity": 0.60,
        },
    })
    row["payload"]["radar_leadership"] = {
        "status": "EARLY_READ",
        "provisional_leader": radar_leader,
        "provisional_quality": 0.80,
        "evidence_quality": 0.80,
    }
    return row


def test_adaptive_early_candidate_uses_qualified_15s_leadership_without_30s_momentum():
    row = _early_candidate_observation()
    report = evaluate_engine_observations([row])
    candidate = report["early_intelligence_candidate_diagnostics"]["train"]

    assert candidate["research_only"] is True
    assert candidate["live_engine_changed"] is False
    assert candidate["baseline_early"]["directional_calls"] == 0
    assert candidate["adaptive_candidate"]["directional_calls"] == 1
    assert candidate["adaptive_candidate"]["calls"][0]["signal"] == "UP"
    assert candidate["adaptive_candidate"]["calls"][0]["path"] == "15S_LEADERSHIP_CONFIRMED"


def test_adaptive_candidate_preserves_existing_early_engine_direction_without_radar():
    row = _early_candidate_observation(radar_leader="DOWN")
    row["payload"]["early"] = {"signal": "UP", "up_prob": 0.74, "confidence": 74.0}
    row["payload"]["radar_leadership"]["status"] = "INSUFFICIENT_HISTORY"
    report = evaluate_engine_observations([row])
    candidate = report["early_intelligence_candidate_diagnostics"]["train"]

    assert candidate["baseline_early"]["directional_calls"] == 1
    assert candidate["adaptive_candidate"]["directional_calls"] == 1
    assert candidate["adaptive_candidate"]["calls"][0]["signal"] == "UP"
    assert candidate["adaptive_candidate"]["calls"][0]["path"] == "EXISTING_EARLY_ENGINE"


def test_adaptive_candidate_does_not_bypass_mature_baseline_gate():
    row = _early_candidate_observation()
    row["payload"]["evidence"]["momentum_30s_available"] = True
    row["payload"]["evidence"]["evidence_families"]["aggressive_flow"]["quality"] = 0.80
    row["payload"]["weakness"]["family_quality"]["aggressive_flow"] = 0.80
    report = evaluate_engine_observations([row])
    candidate = report["early_intelligence_candidate_diagnostics"]["train"]

    assert candidate["baseline_early"]["directional_calls"] == 0
    assert candidate["adaptive_candidate"]["directional_calls"] == 0


def test_adaptive_early_candidate_rejects_opposing_15s_leadership():
    row = _early_candidate_observation(radar_leader="DOWN")
    report = evaluate_engine_observations([row])
    candidate = report["early_intelligence_candidate_diagnostics"]["train"]

    assert candidate["adaptive_candidate"]["directional_calls"] == 0


def test_adaptive_early_candidate_rejects_degraded_feed_even_with_radar_agreement():
    row = _early_candidate_observation()
    row["payload"]["weakness"]["feed_degraded"] = True
    report = evaluate_engine_observations([row])
    candidate = report["early_intelligence_candidate_diagnostics"]["train"]

    assert candidate["adaptive_candidate"]["directional_calls"] == 0


def test_adaptive_early_candidate_rejects_stale_family_snapshot():
    row = _early_candidate_observation()
    row["payload"]["evidence"]["evidence_families"]["aggressive_flow"]["age_seconds"] = 61.0
    report = evaluate_engine_observations([row])
    candidate = report["early_intelligence_candidate_diagnostics"]["train"]

    assert candidate["adaptive_candidate"]["directional_calls"] == 0




def test_adaptive_early_candidate_rejects_unready_radar_status():
    row = _early_candidate_observation()
    row["payload"]["radar_leadership"]["status"] = "INSUFFICIENT_HISTORY"
    report = evaluate_engine_observations([row])
    candidate = report["early_intelligence_candidate_diagnostics"]["train"]

    assert candidate["adaptive_candidate"]["directional_calls"] == 0



def test_adaptive_early_candidate_fails_closed_when_feed_health_is_missing():
    row = _early_candidate_observation()
    del row["payload"]["weakness"]["feed_degraded"]
    report = evaluate_engine_observations([row])
    candidate = report["early_intelligence_candidate_diagnostics"]["train"]

    assert candidate["adaptive_candidate"]["directional_calls"] == 0


def test_adaptive_early_candidate_fails_closed_when_weakness_snapshot_is_incomplete():
    row = _early_candidate_observation()
    del row["payload"]["weakness"]["weakness_score"]
    report = evaluate_engine_observations([row])
    candidate = report["early_intelligence_candidate_diagnostics"]["train"]

    assert candidate["adaptive_candidate"]["directional_calls"] == 0

def test_backtest_excludes_test_mode_observations_even_if_settlement_is_marked_verified():
    row = _observation(
        "KXBTC15M-TEST-LIFECYCLE", 900.0, 1000.0, 900.0,
        outcome="UP", final_signal="UP",
    )
    row["payload"]["final"]["agreement_status"] = "TEST"
    row["payload"]["final"]["rationale"] = "Deterministic lifecycle test"

    report = evaluate_engine_observations([row])

    assert report["accepted_observations"] == 0
    assert report["rejected_observations"] == 1
    assert report["independent_contracts"] == 0
    assert report["split_status"] == "INSUFFICIENT_CONTRACTS_FOR_HOLDOUT"



def test_adaptive_early_candidate_rejects_low_radar_evidence_quality():
    row = _early_candidate_observation()
    row["payload"]["radar_leadership"]["evidence_quality"] = 0.44
    report = evaluate_engine_observations([row])
    candidate = report["early_intelligence_candidate_diagnostics"]["train"]

    assert candidate["adaptive_candidate"]["directional_calls"] == 0


def test_adaptive_early_candidate_fails_closed_when_radar_evidence_quality_is_missing():
    row = _early_candidate_observation()
    del row["payload"]["radar_leadership"]["evidence_quality"]
    report = evaluate_engine_observations([row])
    candidate = report["early_intelligence_candidate_diagnostics"]["train"]

    assert candidate["adaptive_candidate"]["directional_calls"] == 0



def test_backtest_reports_rejection_reasons_without_weakening_validation():
    valid = _observation("KXBTC15M-DIAG-A", 400.0, 1000.0, 600.0)

    malformed_json = _observation("KXBTC15M-DIAG-B", 400.0, 1000.0, 600.0)
    malformed_json["payload"] = "{not-json"

    test_mode = _observation("KXBTC15M-DIAG-C", 400.0, 1000.0, 600.0)
    test_mode["payload"]["final"]["agreement_status"] = "SIMULATION"

    ticker_mismatch = _observation("KXBTC15M-DIAG-D", 400.0, 1000.0, 600.0)
    ticker_mismatch["payload"]["contract"]["ticker"] = "KXBTC15M-WRONG"

    time_mismatch = _observation("KXBTC15M-DIAG-E", 400.0, 1000.0, 550.0)

    rows = [valid, malformed_json, test_mode, ticker_mismatch, time_mismatch]
    report = evaluate_engine_observations(rows)

    assert report["accepted_observations"] == 1
    assert report["rejected_observations"] == 4
    assert report["rejection_diagnostics"] == {
        "counts": {
            "contract_ticker_mismatch": 1,
            "malformed_payload_json": 1,
            "remaining_time_mismatch": 1,
            "test_or_simulation_observation": 1,
        },
        "accepted": 1,
        "rejected": 4,
        "total": 5,
        "diagnostic_only": True,
        "validation_rules_unchanged": True,
    }


def test_backtest_rejection_diagnostics_identify_unverified_settlement_and_strike():
    unverified = _observation(
        "KXBTC15M-DIAG-F", 400.0, 1000.0, 600.0,
        source="UNVERIFIED",
    )
    bad_strike = _observation("KXBTC15M-DIAG-G", 400.0, 1000.0, 600.0)
    bad_strike["payload"]["contract"]["strike_source"] = "BINANCE_SPOT"

    report = evaluate_engine_observations([unverified, bad_strike])

    assert report["accepted_observations"] == 0
    assert report["rejection_diagnostics"]["counts"] == {
        "non_official_strike_source": 1,
        "unverified_settlement_source": 1,
    }
