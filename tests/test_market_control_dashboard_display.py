from pathlib import Path

from app.models import RadarLeadershipReport, Signal


def test_market_control_dashboard_renders_correlated_evidence_families_separately():
    source = (Path(__file__).parents[1] / "app" / "main.py").read_text(encoding="utf-8")

    assert 'id="radar-family-breakdown"' in source
    assert 'id="radar-absorption-adjustment"' in source
    assert 'id="radar-control-persistence-summary"' in source
    for family in ("aggressive_flow", "price_response", "passive_liquidity"):
        assert family in source
    assert "Diagnostic-only evidence-family display" in source
    assert "not independent probabilities" in source


def test_market_control_dashboard_displays_family_payload_without_changing_report_defaults():
    report = RadarLeadershipReport(
        effective_control=Signal.UP,
        evidence_families={
            "aggressive_flow": {
                "score": 0.5,
                "weight": 0.4,
                "contribution": 20.0,
                "signal": "UP",
                "components": ["buy_sell_pressure", "trade_delta_60s"],
                "status": "READY",
            }
        },
        absorption_adjustment=0.0,
    )

    payload = report.model_dump()
    assert payload["effective_control"] == Signal.UP
    assert payload["evidence_families"]["aggressive_flow"]["contribution"] == 20.0
    assert payload["absorption_adjustment"] == 0.0
    assert payload["control_stability_state"] == "WAIT_MARGIN_OR_CONFLICT"


def test_dashboard_control_flags_are_declared_before_first_render_use():
    source = (Path(__file__).parents[1] / "app" / "main.py").read_text(encoding="utf-8")
    control_decl = source.index('const controlReady = leadership.status === "READY"')
    persistence_use = source.index('controlReady ? " · confirmed control"')
    developing_use = source.index('developingOnly ? " · developing only"')
    assert control_decl < persistence_use
    assert control_decl < developing_use
    assert source.count('const controlReady = leadership.status === "READY"') == 1
    assert source.count('const developingOnly = !controlReady') == 1
