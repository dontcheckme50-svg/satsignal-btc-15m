import asyncio, math, time, logging
from threading import RLock
from typing import Callable, List, Optional
from app.probability import normal_cdf
from app.config import settings
from app.integrity import RuntimeIntegrityGuard
from app.database import PredictionLedger
from app.engines import AbsorptionReversalEngine, EarlyPredictionEngine, EvidenceEngine, FinalDecisionEngine, ForecastEngine, RadarLeadershipEngine, RegimeEngine, WeaknessEngine
from app.win_radar import SettlementWinRadarEngine
from app.win_radar_intelligence import SettlementWinRadarIntelligenceEngine
from app.structure_hold import StructureHoldEngine
from app.forecast_stability import ForecastStabilityFilter, gate_actionable_signal
from app.checkpoint_shadow_policy import build_checkpoint_shadow_candidate
from app.market_direction import MarketDirectionEngine
from app.early_direction_persistence import EarlyDirectionPersistenceMonitor
from app.execution import ExecutionManager
from app.feeds import MarketDataHub, iso_now, safe_age_seconds
from app.resource_monitor import get_resource_metrics
from app.models import AbsorptionReversalReport, CheckpointPrediction, CheckpointScoreboard, ContractInfo, DashboardSnapshot, EngineStatusSummary, ForecastReport, PredictionRecord, RadarLeadershipReport, Scoreboard, SettlementWinRadarIntelligenceReport, SettlementWinRadarReport, StructureHoldReport, EarlyDirectionPersistenceReport, Signal

logger = logging.getLogger(__name__)


class _LedgerTimingProxy:
    """Record bounded per-method latency for synchronous ledger calls."""

    def __init__(self, ledger):
        self._ledger = ledger
        self._lock = RLock()
        self._timings = {}

    def __getattr__(self, name):
        target = getattr(self._ledger, name)
        if not callable(target):
            return target

        def timed_call(*args, **kwargs):
            started = time.perf_counter()
            try:
                return target(*args, **kwargs)
            finally:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                with self._lock:
                    metric = self._timings.setdefault(
                        name, {"calls": 0, "last_ms": 0.0, "max_ms": 0.0}
                    )
                    metric["calls"] += 1
                    metric["last_ms"] = round(elapsed_ms, 3)
                    metric["max_ms"] = round(max(metric["max_ms"], elapsed_ms), 3)

        return timed_call

    def snapshot_timings(self):
        with self._lock:
            return {name: dict(metric) for name, metric in self._timings.items()}


def _apply_actionability_interlock(final, reason: str):
    """Block trading permission without destroying the directional forecast."""
    direction = getattr(final, "directional_signal", final.signal)
    return final.model_copy(update={
        "signal": Signal.WAIT,
        "agreement_status": "BLOCKED_BY_ACTIONABILITY_INTERLOCK",
        "agreement_details": list(final.agreement_details) + [
            "Actionability interlock withheld trade permission; model forecast retained."
        ],
        "rationale": (
            f"Trade action WAIT: {reason}. Directional forecast remains "
            f"{direction.value} with model probabilities "
            f"{final.up_probability:.3f}/{final.down_probability:.3f}."
        ),
    })

def _resolve_forecast(final, settlement_win_radar=None):
    """Resolve one consistent forecast side/source for checkpoints and Engine E UI."""
    model_direction = getattr(final, "directional_signal", final.signal)
    if model_direction in (Signal.UP, Signal.DOWN):
        return (
            model_direction, "MODEL_DIRECTION", final.confidence,
            final.up_probability, final.down_probability,
        )

    try:
        up_probability = float(final.up_probability)
        down_probability = float(final.down_probability)
    except (TypeError, ValueError, OverflowError):
        up_probability = down_probability = float("nan")

    if (
        math.isfinite(up_probability)
        and math.isfinite(down_probability)
        and 0.0 <= up_probability <= 1.0
        and 0.0 <= down_probability <= 1.0
        and abs(up_probability - down_probability) > 1e-9
    ):
        probability_direction = Signal.UP if up_probability > down_probability else Signal.DOWN
        return (
            probability_direction, "MODEL_PROBABILITY", final.confidence,
            final.up_probability, final.down_probability,
        )

    if (
        settlement_win_radar is not None
        and settlement_win_radar.status == "READY"
        and settlement_win_radar.signal in (Signal.UP, Signal.DOWN)
    ):
        return (
            settlement_win_radar.signal, "OFFICIAL_BRTI",
            settlement_win_radar.confidence,
            settlement_win_radar.up_probability,
            settlement_win_radar.down_probability,
        )

    return (
        Signal.WAIT, "WAIT", final.confidence,
        final.up_probability, final.down_probability,
    )

class PredictorOrchestrator:
    def __init__(self, hub: MarketDataHub, ledger: PredictionLedger):
        self.hub = hub
        self.ledger = _LedgerTimingProxy(ledger)
        # Execution retains the raw ledger; prediction-cycle ledger calls are timed.
        # Evaluation runs in a worker thread while API requests can lock forecasts.
        # Serialize mutations of checkpoint candidates and the published snapshot.
        self._state_lock = RLock()
        self.executor = ExecutionManager(hub, ledger)
        self.evidence_engine = EvidenceEngine()
        self.weakness_engine = WeaknessEngine()
        self.market_direction_engine = MarketDirectionEngine()
        self.absorption_reversal_engine = AbsorptionReversalEngine()
        self.radar_leadership_engine = RadarLeadershipEngine()
        self.settlement_win_radar_engine = SettlementWinRadarEngine()
        self.settlement_win_radar_intelligence_engine = SettlementWinRadarIntelligenceEngine()
        self.structure_hold_engine = StructureHoldEngine()
        # Time-based smoothing/hysteresis prevents one-second direction churn.
        self._forecast_stability_filter = ForecastStabilityFilter()
        self.regime_engine = RegimeEngine()
        self.early_engine = EarlyPredictionEngine()
        self.early_direction_persistence_monitor = EarlyDirectionPersistenceMonitor()
        # Research-only legacy comparator; never feeds forecast or lock logic.
        self.early_direction_persistence_baseline_monitor = EarlyDirectionPersistenceMonitor(
            brti_min_abs_z_score=None
        )
        self.final_engine = FinalDecisionEngine()
        self.forecast_engine = ForecastEngine()
        # Engine F auto-lock qualification is intentionally separate from Engine E.
        self._engine_f_lock_candidate_ticker: Optional[str] = None
        self._engine_f_lock_candidate: Signal = Signal.WAIT
        self._engine_f_lock_candidate_count: int = 0
        self._early_checkpoint_recorded_ticker: Optional[str] = None
        self.active_contract: Optional[ContractInfo] = None
        # A directional lock requires two consecutive one-second decisions
        # for the same official contract and direction.
        self._directional_lock_candidate_ticker: Optional[str] = None
        self._directional_lock_candidate: Signal = Signal.WAIT
        self._directional_lock_candidate_count: int = 0
        self.last_logged_ts: float = 0.0
        self.last_multi_exchange_logged_ts: float = 0.0
        self.last_absorption_logged_ts: float = 0.0
        self.last_absorption_logged_ticker: Optional[str] = None
        self.latest_snapshot: Optional[DashboardSnapshot] = None
        self.latest_baseline_z_prob: Optional[float] = None
        # Dashboard history is intentionally refreshed less often than live evidence.
        self._last_dashboard_history_refresh_ts: Optional[float] = None
        self._last_dashboard_history_refresh_ticker: Optional[str] = None
        self._listeners: List[Callable[[DashboardSnapshot], None]] = []
        self._running = False
        # Runtime health telemetry: failures are isolated and the loop remains alive.
        self.last_cycle_started_ts: Optional[float] = None
        self.last_cycle_success_ts: Optional[float] = None
        self.last_cycle_duration_sec: Optional[float] = None
        self.last_cycle_error: Optional[str] = None
        self.consecutive_cycle_errors: int = 0
        self.total_cycle_errors: int = 0
        self.last_execution_error: Optional[str] = None
        self.last_settlement_error: Optional[str] = None
        self.last_checkpoint_error: Optional[str] = None
        self._settlement_task: Optional[asyncio.Task] = None
        # Rotate bounded settlement batches so an old unresolved contract
        # cannot permanently starve newer contracts later in the backlog.
        self._settlement_cursor_ticker: Optional[str] = None
        self._reconcile_cycle_counter: int = 0
        self._last_settlement_batch = {
            "last_attempt_ts": None,
            "pending_count": 0,
            "attempted_count": 0,
            "verified_count": 0,
            "unresolved_count": 0,
            "first_ticker": None,
            "last_ticker": None,
        }

    def _reset_directional_lock_candidate(self) -> None:
        self._directional_lock_candidate_ticker = None
        self._directional_lock_candidate = Signal.WAIT
        self._directional_lock_candidate_count = 0

    def _reset_engine_f_lock_candidate(self) -> None:
        self._engine_f_lock_candidate_ticker = None
        self._engine_f_lock_candidate = Signal.WAIT
        self._engine_f_lock_candidate_count = 0

    def _update_checkpoint_lifecycle(
        self,
        contract: ContractInfo,
        final,
        radar_leadership: RadarLeadershipReport,
        evidence,
        now: float,
        record_to_db: bool,
        settlement_win_radar=None,
        market_direction_shadow=None,
        settlement_evidence_context: Optional[dict] = None,
        brti_source_timestamp_epoch: Optional[float] = None,
        brti_received_timestamp_epoch: Optional[float] = None,
    ) -> None:
        """Persist immutable scheduled forecasts and the research-only 2m settlement evidence snapshot."""
        if (
            not record_to_db
            or not contract.is_official_kalshi
            or contract.strike_source != "KALSHI_OFFICIAL"
            or not contract.ticker.startswith("KXBTC15M")
        ):
            return
        remaining = float(contract.seconds_remaining)
        if not math.isfinite(remaining) or remaining < settings.final_lockout_seconds:
            return

        existing_rows = self.ledger.get_checkpoint_predictions(
            contract_ticker=contract.ticker, limit=10
        )
        records = {row["checkpoint_type"]: row for row in existing_rows}

        def forecast_source() -> str:
            return _resolve_forecast(final, settlement_win_radar)[1]

        def forecast_direction() -> Signal:
            return _resolve_forecast(final, settlement_win_radar)[0]

        def forecast_metrics():
            return _resolve_forecast(final, settlement_win_radar)[2:]

        def forecast_rationale() -> str:
            direction, source, _confidence, up_probability, down_probability = (
                _resolve_forecast(final, settlement_win_radar)
            )
            if source == "MODEL_DIRECTION":
                return final.rationale
            if source == "MODEL_PROBABILITY":
                probability = max(float(up_probability), float(down_probability))
                edge_pp = max(0.0, (probability - 0.5) * 100.0)
                return (
                    f"Most likely settlement side from model probability: {direction.value} "
                    f"at {probability * 100.0:.1f}% (edge {edge_pp:.1f} percentage "
                    "points over 50%). Trade action remains separate and may still be WAIT. "
                    f"{final.rationale}"
                )
            if source == "OFFICIAL_BRTI":
                return settlement_win_radar.rationale
            return final.rationale

        def persist(
            checkpoint_type: str,
            signal: Signal,
            status: str,
            rationale: str,
            reference_signal: Optional[Signal] = None,
            capture_target_seconds: Optional[float] = None,
            late_capture: bool = False,
        ) -> None:
            if checkpoint_type == "SETTLEMENT_2M":
                forecast_confidence = float(final.confidence)
                forecast_up_prob = float(final.up_probability)
                forecast_down_prob = float(final.down_probability)
            else:
                forecast_confidence, forecast_up_prob, forecast_down_prob = forecast_metrics()
            evidence_payload = evidence.model_dump()
            radar_payload = radar_leadership.model_dump()
            payload = {
                "capture_target_seconds": capture_target_seconds,
                "late_capture": late_capture,
                "final": final.model_dump(),
                "evidence": evidence_payload,
                "radar_leadership": radar_payload,
                "input_health": {
                    "official_brti_age_seconds": getattr(evidence, "official_brti_age_seconds", None),
                    "brti_source_timestamp_epoch": brti_source_timestamp_epoch,
                    "brti_received_timestamp_epoch": brti_received_timestamp_epoch,
                    "brti_source_to_receipt_delay_seconds": (
                        round(
                            brti_received_timestamp_epoch - brti_source_timestamp_epoch, 6
                        )
                        if brti_received_timestamp_epoch is not None
                        and brti_source_timestamp_epoch is not None else None
                    ),
                },
            }
            if checkpoint_type == "SETTLEMENT_2M":
                payload["settlement_2m_evidence_v1"] = {
                    "policy_id": "SETTLEMENT_2M_EVIDENCE_ONLY_V1",
                    "forecast_direction": signal.value,
                    "forecast_source": "FINAL_DECISION_DIRECTIONAL_SIGNAL",
                    "actionability_signal": final.signal.value,
                    "model_confidence": float(final.confidence),
                    "up_probability": float(final.up_probability),
                    "down_probability": float(final.down_probability),
                    "capture_target_seconds": capture_target_seconds,
                    "captured_seconds_remaining": round(remaining, 1),
                    "late_capture": late_capture,
                    "kalshi_role": "COMPARISON_ONLY_NOT_A_DIRECTION_INPUT",
                    "evidence_context": settlement_evidence_context or {},
                }
            if market_direction_shadow is not None:
                payload["market_direction_shadow_v1"] = {
                    "status": market_direction_shadow.status,
                    "signal": market_direction_shadow.signal.value,
                    "score": market_direction_shadow.score,
                    "strength": market_direction_shadow.strength,
                    "evidence_quality": market_direction_shadow.evidence_quality,
                    "contributing_families": list(market_direction_shadow.contributing_families),
                    "rationale": market_direction_shadow.rationale,
                    "shadow_only": True,
                }
            if checkpoint_type in {"PRIMARY_10M", "CONFIRM_7M", "BACKUP_5M"}:
                payload["checkpoint_shadow_candidate_v1"] = build_checkpoint_shadow_candidate(
                    checkpoint_type,
                    signal,
                    forecast_confidence,
                    evidence_payload,
                    radar_payload,
                )
            row = self.ledger.record_checkpoint_prediction(
                contract_ticker=contract.ticker,
                checkpoint_type=checkpoint_type,
                timestamp_iso=iso_now(now),
                epoch_ts=now,
                strike_price=contract.strike_price,
                btc_price_at_pred=evidence.live_price,
                seconds_remaining=round(remaining, 1),
                signal=signal.value,
                confidence=forecast_confidence,
                up_prob=forecast_up_prob,
                down_prob=forecast_down_prob,
                status=status,
                reference_signal=reference_signal.value if reference_signal else None,
                rationale=rationale,
                payload=payload,
            )
            records[checkpoint_type] = row

        primary = records.get("PRIMARY_10M")
        if primary is None and 420.0 < remaining <= 600.0:
            signal = forecast_direction()
            late = remaining < 585.0
            status = "LOCKED" if signal in (Signal.UP, Signal.DOWN) else "PASS"
            if late:
                status = "LATE_" + status
            persist(
                "PRIMARY_10M", signal, status,
                f"10-minute primary forecast captured with {remaining:.1f}s remaining; actionability is recorded separately. {forecast_rationale()}",
                capture_target_seconds=600.0,
                late_capture=late,
            )
            primary = records.get("PRIMARY_10M")

        confirmation = records.get("CONFIRM_7M")
        if confirmation is None and remaining <= 420.0 and remaining > 300.0:
            primary_signal = Signal(primary["signal"]) if primary else Signal.WAIT
            current_signal = forecast_direction()
            if primary is None:
                status = "NO_PRIMARY"
                rationale = "7-minute confirmation window reached without a recorded 10-minute primary checkpoint."
            elif primary_signal == Signal.WAIT:
                status = "PRIMARY_PASS"
                rationale = "Primary checkpoint was WAIT; this 7-minute read is not a confirmation of a directional lock."
            elif current_signal == primary_signal:
                status = "CONFIRMED"
                rationale = f"7-minute forecast independently confirms the immutable primary {primary_signal.value} direction; actionability controls remain separate."
            elif current_signal in (Signal.UP, Signal.DOWN):
                status = "REVERSED"
                rationale = f"7-minute confirmation opposes the immutable primary {primary_signal.value} checkpoint."
            else:
                status = "NOT_CONFIRMED"
                rationale = f"7-minute confirmation is WAIT; primary {primary_signal.value} remains unchanged but unconfirmed."
            late = remaining < 405.0
            if late:
                rationale += f" Confirmation was captured late at {remaining:.1f}s remaining."
            persist(
                "CONFIRM_7M", current_signal, status, rationale,
                reference_signal=primary_signal if primary else None,
                capture_target_seconds=420.0,
                late_capture=late,
            )
            confirmation = records.get("CONFIRM_7M")

        primary = records.get("PRIMARY_10M")
        backup = records.get("BACKUP_5M")
        if backup is None and remaining <= 300.0 and remaining > settings.final_lockout_seconds:
            primary_signal = Signal(primary["signal"]) if primary else Signal.WAIT
            confirmation_status = confirmation.get("status") if confirmation else None
            should_backup = (
                primary is None
                or primary_signal == Signal.WAIT
                or confirmation_status != "CONFIRMED"
            )
            if should_backup:
                if primary is None:
                    reason = "no primary checkpoint was recorded"
                    status = "BACKUP_NO_PRIMARY"
                elif primary_signal == Signal.WAIT:
                    reason = "the primary checkpoint was PASS/WAIT"
                    status = "BACKUP_AFTER_PRIMARY_PASS"
                else:
                    reason = "the primary checkpoint was not confirmed at seven minutes"
                    status = "BACKUP_AFTER_UNCONFIRMED_PRIMARY"
                backup_signal = forecast_direction()
                if backup_signal == Signal.WAIT:
                    status += "_PASS"
                else:
                    status += "_LOCKED"
                late = remaining < 285.0
                if late:
                    status = "LATE_" + status
                persist(
                    "BACKUP_5M", backup_signal, status,
                    f"5-minute backup captured because {reason}. {forecast_rationale()}",
                    reference_signal=primary_signal if primary else None,
                    capture_target_seconds=300.0,
                    late_capture=late,
                )
                backup = records.get("BACKUP_5M")

        # First qualifying evaluation at or below 120 seconds captures one
        # immutable, research-only settlement forecast. It uses the qualified
        # evidence-derived directional_signal, never the trade-action signal
        # and never Kalshi YES/NO market sentiment.
        settlement_2m = records.get("SETTLEMENT_2M")
        if (
            settlement_2m is None
            and remaining <= 120.0
            and remaining > settings.final_lockout_seconds
        ):
            settlement_signal = getattr(final, "directional_signal", Signal.WAIT)
            if settlement_signal not in (Signal.UP, Signal.DOWN):
                settlement_signal = Signal.WAIT
            late = remaining < 105.0
            status = (
                "RESEARCH_CAPTURED"
                if settlement_signal in (Signal.UP, Signal.DOWN)
                else "RESEARCH_PASS"
            )
            persist(
                "SETTLEMENT_2M",
                settlement_signal,
                status,
                (
                    f"Two-minute settlement evidence captured with {remaining:.1f}s remaining. "
                    "Direction comes only from SATSIGNAL's qualified evidence-derived "
                    "directional forecast; trade actionability is stored separately. "
                    "Kalshi YES/NO odds are comparison-only and cannot choose or veto this side. "
                    f"{final.rationale}"
                ),
                capture_target_seconds=120.0,
                late_capture=late,
            )
            settlement_2m = records.get("SETTLEMENT_2M")

        primary = records.get("PRIMARY_10M")
        backup = records.get("BACKUP_5M")
        reference_signal = Signal(primary["signal"]) if primary else (
            Signal(backup["signal"]) if backup else Signal.WAIT
        )
        reversal_side = radar_leadership.effective_control
        if (
            "REVERSAL_WARNING" not in records
            and reference_signal in (Signal.UP, Signal.DOWN)
            and radar_leadership.reversal_confirmed
            and reversal_side in (Signal.UP, Signal.DOWN)
            and reversal_side != reference_signal
        ):
            persist(
                "REVERSAL_WARNING", reversal_side, "WARNING",
                f"Emergency reversal warning: confirmed radar control changed against the checkpoint direction {reference_signal.value}.",
                reference_signal=reference_signal,
                capture_target_seconds=None,
            )

    def _analyze_radar_diagnostics(
        self,
        now: float,
        contract: ContractInfo,
        spot_age_sec: Optional[float],
        observed_bars: List[tuple],
        evidence,
        multi_exchange_snapshot: Optional[dict] = None,
        kalshi_quote_age_sec: Optional[float] = None,
        trade_history: Optional[List[tuple]] = None,
    ):
        """Run bounded, fail-open radar diagnostics without risking core signals."""
        # The detector needs two adjacent 15-second windows only. Avoid copying
        # and rescanning the entire 50,000-trade feed buffer on every cycle.
        cutoff = now - (2.0 * self.absorption_reversal_engine.WINDOW_SECONDS)
        recent_trades = []
        trade_history = trade_history if trade_history is not None else self.hub.snapshot_trade_history()
        for trade in reversed(trade_history):
            try:
                trade_ts = float(trade[0])
            except (TypeError, ValueError, IndexError, OverflowError):
                continue
            if trade_ts < cutoff:
                break
            if trade_ts <= now:
                recent_trades.append(trade)
        recent_trades.reverse()
        recent_bars = [bar for bar in observed_bars if bar[0] >= cutoff]

        started = time.perf_counter()
        try:
            absorption = self.absorption_reversal_engine.analyze(
                now=now,
                contract=contract,
                trades=recent_trades,
                bars_1s=recent_bars,
                spot_age_sec=spot_age_sec,
            )
        except Exception as exc:
            self.radar_absorption_errors = getattr(self, "radar_absorption_errors", 0) + 1
            logger.exception("Radar absorption diagnostic failed; core radar cycle continues")
            absorption = AbsorptionReversalReport(
                status="UNAVAILABLE",
                classification="UNAVAILABLE",
                rationale=f"Diagnostic error isolated: {type(exc).__name__}",
            )
        self.last_radar_absorption_duration_ms = round(
            (time.perf_counter() - started) * 1000.0, 3
        )

        started = time.perf_counter()
        try:
            leadership = self.radar_leadership_engine.analyze(
                evidence, absorption, contract,
                multi_exchange_snapshot=multi_exchange_snapshot,
                kalshi_quote_age_sec=kalshi_quote_age_sec,
                now=now,
            )
        except Exception as exc:
            self.radar_leadership_errors = getattr(self, "radar_leadership_errors", 0) + 1
            logger.exception("Radar leadership diagnostic failed; core radar cycle continues")
            leadership = RadarLeadershipReport(
                status="UNAVAILABLE",
                rationale=f"Diagnostic error isolated: {type(exc).__name__}",
            )
        self.last_radar_leadership_duration_ms = round(
            (time.perf_counter() - started) * 1000.0, 3
        )
        return absorption, leadership

    def _snapshot_market_state(self) -> dict:
        snapshot = getattr(self.hub, "snapshot_market_state", None)
        if callable(snapshot):
            return snapshot()
        # Lightweight compatibility for isolated unit-test hubs.
        return {
            "last_kalshi_ts": getattr(self.hub, "last_kalshi_ts", None),
            "kalshi_contract": getattr(self.hub, "kalshi_contract", None),
        }

    def _fresh_kalshi_yes_probability(
        self, contract: ContractInfo, now: float, market_state: Optional[dict] = None
    ) -> Optional[float]:
        """Return a two-sided, fresh Kalshi YES midpoint for benchmark scoring only."""
        state = market_state if market_state is not None else self._snapshot_market_state()
        age = safe_age_seconds(state["last_kalshi_ts"], now)
        active_market = state["kalshi_contract"]
        if (
            age is None or age > 12.0
            or active_market is None
            or active_market.ticker != contract.ticker
        ):
            return None
        values = (
            contract.yes_bid_dollars, contract.yes_ask_dollars,
            contract.no_bid_dollars, contract.no_ask_dollars,
        )
        yes_bid, yes_ask, no_bid, no_ask = values
        if yes_bid is not None and yes_ask is not None:
            bid, ask = float(yes_bid), float(yes_ask)
            if math.isfinite(bid) and math.isfinite(ask) and 0.0 <= bid <= ask <= 1.0:
                return round((bid + ask) / 2.0, 4)
        if no_bid is not None and no_ask is not None:
            bid, ask = float(no_bid), float(no_ask)
            if math.isfinite(bid) and math.isfinite(ask) and 0.0 <= bid <= ask <= 1.0:
                return round(1.0 - ((bid + ask) / 2.0), 4)
        return None

    def _maybe_auto_lock_engine_f(
        self,
        contract: ContractInfo,
        forecast: ForecastReport,
        ev,
        weakness,
        research_inputs_fresh: bool,
        now: float,
        record_to_db: bool,
        market_state: Optional[dict] = None,
    ) -> Optional[dict]:
        """Persist F's first stable research direction; this is not a trade lock."""
        if not record_to_db:
            return None
        if not contract.is_official_kalshi or contract.strike_source != "KALSHI_OFFICIAL":
            self._reset_engine_f_lock_candidate()
            return None
        existing = self.ledger.get_forecast_lock(contract.ticker)
        if existing:
            self._reset_engine_f_lock_candidate()
            return existing

        raw_model_signal = forecast.model_signal
        qualified = (
            research_inputs_fresh
            and forecast.research_eligible
            and raw_model_signal in (Signal.UP, Signal.DOWN)
            and forecast.confidence >= 60.0
            and contract.seconds_remaining > 120.0
        )
        if not qualified:
            self._reset_engine_f_lock_candidate()
            return None

        if (
            self._engine_f_lock_candidate_ticker == contract.ticker
            and self._engine_f_lock_candidate == raw_model_signal
        ):
            self._engine_f_lock_candidate_count += 1
        else:
            self._engine_f_lock_candidate_ticker = contract.ticker
            self._engine_f_lock_candidate = raw_model_signal
            self._engine_f_lock_candidate_count = 1

        if self._engine_f_lock_candidate_count < 3:
            return None

        return self.ledger.record_forecast_lock({
            "contract_ticker": contract.ticker,
            "timestamp_iso": iso_now(now),
            "epoch_ts": now,
            "signal": raw_model_signal.value,
            "forecast_mode": forecast.research_mode,
            "kalshi_yes_probability": self._fresh_kalshi_yes_probability(contract, now, market_state),
            "confidence": forecast.confidence,
            "up_prob": forecast.up_probability,
            "down_prob": forecast.down_probability,
            "pre_calibration_up_prob": forecast.pre_calibration_up_probability,
            "strike_price": contract.strike_price,
            "btc_price_at_lock": ev.live_price,
        })

    def _maybe_record_early_engine_checkpoint(
        self, contract: ContractInfo, early, inputs_fresh: bool,
        now: float, record_to_db: bool,
    ) -> Optional[int]:
        """Capture Engine D once in the final minute of its first five-minute window."""
        if (
            not record_to_db or not inputs_fresh or not early.active_window
            or not contract.is_official_kalshi
            or contract.strike_source != "KALSHI_OFFICIAL"
            or not contract.ticker.startswith("KXBTC15M")
            or self._early_checkpoint_recorded_ticker == contract.ticker
        ):
            return None
        elapsed = float(contract.close_timestamp) - float(contract.seconds_remaining) - float(contract.open_timestamp)
        window_end = float(settings.early_window_seconds)
        if not max(0.0, window_end - 60.0) <= elapsed <= window_end:
            return None
        try:
            checkpoint_id = self.ledger.record_early_engine_checkpoint(
                contract_ticker=contract.ticker,
                timestamp_iso=iso_now(now),
                epoch_ts=now,
                seconds_remaining=contract.seconds_remaining,
                strike_price=contract.strike_price,
                signal=early.signal.value,
                confidence=early.confidence,
                up_prob=early.up_prob,
                down_prob=early.down_prob,
            )
        except Exception:
            # Research checkpoint persistence must never interrupt the live
            # prediction cycle. Leave the guard unset so the next fresh cycle
            # can retry; the database UNIQUE constraint prevents duplicates.
            logger.exception(
                "Failed to persist Early Engine checkpoint for %s; will retry",
                contract.ticker,
            )
            return None
        self._early_checkpoint_recorded_ticker = contract.ticker
        return checkpoint_id

    def register_listener(self, cb: Callable[[DashboardSnapshot], None]) -> None:
        self._listeners.append(cb)

    def _resolve_active_contract(self, now: float, live_price: float, market_state: Optional[dict] = None) -> ContractInfo:
        state = market_state if market_state is not None else self.hub.snapshot_market_state()
        kc = state["kalshi_contract"]
        contract_refresh_ts = state["last_kalshi_contract_ts"] or state["last_kalshi_ts"]
        kalshi_age = safe_age_seconds(contract_refresh_ts, now)
        # Keep a previously verified official contract identity/strike available
        # for research while its refresh is old, but never accept a future-dated
        # or otherwise invalid Kalshi timestamp. Actionability remains separately
        # blocked by official_contract_fresh in evaluate_once().
        if (
            kc is not None
            and kc.is_official_kalshi
            and kc.strike_source == "KALSHI_OFFICIAL"
            and kc.open_timestamp <= now < kc.close_timestamp
            and kalshi_age is not None
        ):
            rem = max(0.0, kc.close_timestamp - now)
            cp_rem = rem % settings.checkpoint_interval_sec
            if cp_rem < 1.0:
                cp_rem = float(settings.checkpoint_interval_sec)
            return ContractInfo(ticker=kc.ticker, strike_price=kc.strike_price, strike_source="KALSHI_OFFICIAL", open_timestamp=kc.open_timestamp, close_timestamp=kc.close_timestamp, seconds_remaining=rem, checkpoint_seconds_remaining=cp_rem, is_official_kalshi=True, yes_bid_dollars=kc.yes_bid_dollars, yes_ask_dollars=kc.yes_ask_dollars, no_bid_dollars=kc.no_bid_dollars, no_ask_dollars=kc.no_ask_dollars)
        window_open = math.floor(now / 900.0) * 900.0
        window_close = window_open + 900.0
        ticker = f"SYNTH-BTC15M-{int(window_close)}"
        rem = max(0.0, window_close - now)
        strike = self.active_contract.strike_price if (self.active_contract and self.active_contract.ticker == ticker) else live_price
        cp_rem = rem % settings.checkpoint_interval_sec
        if cp_rem < 1.0:
            cp_rem = float(settings.checkpoint_interval_sec)
        return ContractInfo(ticker=ticker, strike_price=strike, strike_source="SYNTHETIC_OPEN_PROXY", open_timestamp=window_open, close_timestamp=window_close, seconds_remaining=rem, checkpoint_seconds_remaining=cp_rem, is_official_kalshi=False)

    async def reconcile_unsettled_contracts(self, current_ticker: str, fallback_price: Optional[float] = None) -> None:
        # fallback_price is retained for call compatibility only. A later live spot
        # price must never be attributed to an already-closed contract.
        # Keep reconciliation bounded so a historical backlog cannot stall the
        # prediction loop for dozens of sequential HTTP timeouts.
        # PostgreSQL calls must not run on the asyncio event loop. In
        # particular, settlement uses an advisory transaction lock and can
        # wait behind another writer for several seconds.
        unsettled_tickers = await asyncio.to_thread(
            self.ledger.get_unsettled_contract_tickers
        )
        pending = [
            ticker for ticker in unsettled_tickers
            if ticker != current_ticker
        ]
        pending_count = len(pending)
        if not pending:
            self._settlement_cursor_ticker = None
            self._last_settlement_batch = {
                "last_attempt_ts": time.time(),
                "pending_count": 0,
                "attempted_count": 0,
                "verified_count": 0,
                "unresolved_count": 0,
                "first_ticker": None,
                "last_ticker": None,
            }
            return
        start_index = 0
        if self._settlement_cursor_ticker in pending:
            start_index = (pending.index(self._settlement_cursor_ticker) + 1) % len(pending)
        batch = [
            pending[(start_index + offset) % len(pending)]
            for offset in range(min(10, len(pending)))
        ]
        self._settlement_cursor_ticker = batch[-1]
        semaphore = asyncio.Semaphore(5)

        async def verify(ticker: str):
            async with semaphore:
                try:
                    return ticker, await self.hub.fetch_verified_kalshi_settlement(ticker)
                except Exception as exc:
                    logger.warning("Settlement verification failed for %s: %s", ticker, exc)
                    return ticker, None

        results = await asyncio.gather(*(verify(ticker) for ticker in batch))
        verified_count = 0
        for old_ticker, verified in results:
            if verified is not None:
                outcome, exp_val = verified
                # Keep the transaction and its advisory-lock wait off
                # the event loop so feeds, health endpoints, and prediction
                # scheduling continue while the verified settlement is stored.
                await asyncio.to_thread(
                    self.ledger.settle_contract,
                    old_ticker,
                    settlement_price=exp_val,
                    official_result=outcome,
                    settlement_source="KALSHI_VERIFIED",
                )
                verified_count += 1

        unresolved_count = len(results) - verified_count
        self._last_settlement_batch = {
            "last_attempt_ts": time.time(),
            "pending_count": pending_count,
            "attempted_count": len(batch),
            "verified_count": verified_count,
            "unresolved_count": unresolved_count,
            "first_ticker": batch[0],
            "last_ticker": batch[-1],
        }
        logger.info(
            "Kalshi settlement batch: pending=%d attempted=%d verified=%d unresolved=%d ticker_range=%s..%s",
            pending_count, len(batch), verified_count, unresolved_count,
            batch[0], batch[-1],
        )

    def evaluate_once(self, now: Optional[float] = None, record_to_db: bool = True) -> Optional[DashboardSnapshot]:
        with self._state_lock:
            return self._evaluate_once_unlocked(now=now, record_to_db=record_to_db)

    def _evaluate_once_unlocked(self, now: Optional[float] = None, record_to_db: bool = True) -> Optional[DashboardSnapshot]:
        ts = now if now is not None else time.time()
        market_state = self.hub.snapshot_market_state()
        live_price = market_state["live_price"]
        if live_price is None or live_price <= 0: return None
        new_contract = self._resolve_active_contract(ts, live_price, market_state)
        if self.active_contract is not None and new_contract.ticker != self.active_contract.ticker:
            # Do not settle a synthetic contract using a price from the next
            # contract window. Synthetic contracts lack an official outcome.
            self.last_logged_ts = 0.0
            self.last_absorption_logged_ts = 0.0
            self.last_absorption_logged_ticker = new_contract.ticker
            # Start a fresh shadow-history cadence for each official contract.
            self.last_multi_exchange_logged_ts = 0.0
            self._reset_directional_lock_candidate()
            self._reset_engine_f_lock_candidate()
            self._early_checkpoint_recorded_ticker = None
        self.active_contract = new_contract
        spot_age = safe_age_seconds(market_state["last_spot_ts"], ts)
        book_age = safe_age_seconds(market_state["last_book_ts"], ts)
        book_source_matches = bool(
            market_state["active_spot_source"]
            and market_state["last_book_source"] == market_state["active_spot_source"]
        )
        book_fresh = (
            book_age is not None
            and 0.0 <= book_age <= settings.stale_feed_threshold_sec
            and book_source_matches
        )
        contract_refresh_ts = market_state["last_kalshi_contract_ts"] or market_state["last_kalshi_ts"]
        kalshi_age = safe_age_seconds(contract_refresh_ts, ts)
        official_contract_fresh = bool(
            new_contract.is_official_kalshi
            and kalshi_age is not None
            and 0.0 <= kalshi_age <= 12.0
        )
        brti_age = safe_age_seconds(market_state["last_brti_ts"], ts)
        brti_is_fresh = (
            market_state["brti_status"] == "LIVE"
            and market_state["official_brti_price"] is not None
            and math.isfinite(float(market_state["official_brti_price"]))
            and float(market_state["official_brti_price"]) > 0
            and brti_age is not None
            and 0.0 <= brti_age <= settings.stale_feed_threshold_sec
        )
        official_brti_price = market_state["official_brti_price"] if brti_is_fresh else None

        # A directional verdict requires the complete data-integrity contract:
        # fresh spot, matching live book, fresh official Kalshi contract metadata,
        # and fresh official CF Benchmarks BRTI. Kalshi YES/NO odds do not select
        # the forecast direction. Binance/synthetic venues cannot
        # substitute for missing official benchmark data.
        # Research may continue from fresh spot/tape and a still-active,
        # previously verified official contract identity. A stale Kalshi quote
        # refresh or missing matching depth must not erase Engine F's independent
        # research vote. Those feeds remain mandatory for actionable decisions.
        research_inputs_fresh = bool(
            spot_age is not None
            and 0.0 <= spot_age <= settings.stale_feed_threshold_sec
            and new_contract.is_official_kalshi
            and new_contract.strike_source == "KALSHI_OFFICIAL"
            and new_contract.open_timestamp <= ts < new_contract.close_timestamp
        )
        engine_inputs_fresh = bool(
            research_inputs_fresh and book_fresh and official_contract_fresh and brti_is_fresh
        )
        evidence_bids = list(market_state["bids"]) if book_fresh else []
        evidence_asks = list(market_state["asks"]) if book_fresh else []
        multi_reference = self.hub.get_multi_exchange_snapshot(now=ts, market_state=market_state)
        multi_reference["strike_price"] = new_contract.strike_price
        reference_price = multi_reference.get("reference_price")
        multi_reference["reference_vs_strike_bps"] = (
            round((float(reference_price) - float(new_contract.strike_price)) / float(new_contract.strike_price) * 10000.0, 4)
            if reference_price is not None and new_contract.strike_price > 0 else None
        )
        if record_to_db and ts - self.last_multi_exchange_logged_ts >= 5.0:
            try:
                self.ledger.record_multi_exchange_reference(
                    epoch_ts=ts,
                    contract_ticker=new_contract.ticker,
                    strike_price=new_contract.strike_price,
                    primary_spot_price=multi_reference.get("primary_spot_price"),
                    official_brti_price=multi_reference.get("official_brti_price"),
                    snapshot=multi_reference,
                )
                self.last_multi_exchange_logged_ts = ts
            except Exception:
                logger.exception("Failed to persist multi-exchange shadow observation")
        # Bound bar history by age as well as timestamp; old candles must not
        # leak into momentum, volatility, or regime calculations after feed gaps.
        # snapshot_market_state already copies these histories while holding
        # the feed lock. Reuse those detached lists instead of allocating a
        # second full copy every prediction cycle (including up to 50k trades).
        bar_history = market_state["bars_1s"]
        trade_history = market_state["trades"]
        brti_history = market_state["brti_history"]
        observed_bars = [bar for bar in bar_history if new_contract.open_timestamp <= bar[0] and ts - 300.0 <= bar[0] <= ts]
        synthetic_quality = multi_reference.get("quality") or {}
        synthetic_age = multi_reference.get("reference_age_seconds")
        synthetic_eligible = bool(
            multi_reference.get("status") == "LIVE"
            and synthetic_quality.get("eligible") is True
            and isinstance(synthetic_age, (int, float))
            and math.isfinite(float(synthetic_age))
            and 0.0 <= float(synthetic_age) <= 5.0
        )
        ev = self.evidence_engine.analyze(
            ts, live_price, new_contract, trade_history,
            observed_bars, evidence_bids, evidence_asks,
            official_brti_price=official_brti_price,
            official_brti_age_sec=brti_age if brti_is_fresh else None,
            synthetic_benchmark_price=reference_price if synthetic_eligible else None,
            synthetic_benchmark_age_sec=float(synthetic_age) if synthetic_eligible else None,
            synthetic_benchmark_eligible=synthetic_eligible,
            cvd_history_complete=self.hub.is_contract_cvd_history_complete(
                new_contract.open_timestamp, now=ts, market_state=market_state
            ),
            trade_flow_history_complete=self.hub.is_trade_flow_window_complete(
                window_seconds=60.0, now=ts, market_state=market_state
            ),
            book_age_sec=book_age,
            book_source_matches=book_source_matches,
        )
        weakness = self.weakness_engine.analyze(
            ev, spot_age, book_age,
            book_source_matches=book_source_matches,
            require_official_brti=True,
        )
        # Strike-independent market read is captured for research only. It has
        # no path into forecast, arbitration, locks, or execution.
        try:
            market_direction_shadow = self.market_direction_engine.analyze(
                ev.evidence_families,
                weakness,
                contract_ticker=new_contract.ticker,
                now=ts,
            )
        except Exception:
            # Research-only failures must never interrupt the live forecast cycle.
            logger.exception("Market-direction shadow engine failed; core cycle continues")
            market_direction_shadow = None
        # Independent research: compare 15s aggressive trade flow with the
        # observed spot-price response and the preceding 15s trend. This
        # report is diagnostic only and is not supplied to Engine E/F scoring.
        # Keep diagnostic work bounded to the detector's two 15-second
        # windows and isolate its failures from the core prediction pipeline.
        absorption_reversal, radar_leadership = self._analyze_radar_diagnostics(
            ts, new_contract, spot_age, observed_bars, ev,
            multi_exchange_snapshot=multi_reference,
            kalshi_quote_age_sec=kalshi_age,
            trade_history=trade_history,
        )
        # Preserve the one-second raw inputs needed to replay the radar's
        # time-based hysteresis against verified contract settlements. This
        # compact research ledger is isolated from live decisions and locks.
        raw_radar_writer = getattr(
            self.ledger, "record_radar_leadership_raw_observation", None
        )
        if (
            record_to_db
            and new_contract.is_official_kalshi
            and new_contract.strike_source == "KALSHI_OFFICIAL"
            and callable(raw_radar_writer)
        ):
            try:
                raw_radar_writer(
                    contract_ticker=new_contract.ticker,
                    epoch_ts=ts,
                    seconds_remaining=max(0.0, new_contract.seconds_remaining),
                    strike_price=new_contract.strike_price,
                    close_timestamp=new_contract.close_timestamp,
                    radar_status=radar_leadership.status,
                    raw_provisional_leader=getattr(
                        radar_leadership.raw_provisional_leader, "value",
                        radar_leadership.raw_provisional_leader or "WAIT",
                    ),
                    raw_leadership_state=(
                        radar_leadership.raw_leadership_state or "UNAVAILABLE"
                    ),
                    provisional_quality=radar_leadership.provisional_quality,
                    raw_effective_control=getattr(
                        radar_leadership.raw_effective_control, "value",
                        radar_leadership.raw_effective_control or "WAIT",
                    ),
                    raw_control_margin=radar_leadership.raw_control_margin,
                    evidence_quality=radar_leadership.evidence_quality,
                    absorption_detected=bool(
                        absorption_reversal.status == "READY"
                        and absorption_reversal.absorption_detected
                    ),
                    reversal_confirmed=radar_leadership.reversal_confirmed,
                    reversal_direction=getattr(
                        absorption_reversal.directional_bias, "value",
                        absorption_reversal.directional_bias or "WAIT",
                    ),
                    official_brti_fresh=bool(brti_is_fresh),
                    official_brti_price=official_brti_price if brti_is_fresh else None,
                    evidence_snapshot={
                        "live_price": ev.live_price,
                        "buying_pressure_pct": ev.buying_pressure_pct,
                        "selling_pressure_pct": ev.selling_pressure_pct,
                        "trade_delta_60s": ev.trade_delta_60s,
                        "trade_count_60s": ev.trade_count_60s,
                        "trade_volume_60s": ev.trade_volume_60s,
                        "flow_sample_quality": ev.flow_sample_quality,
                        "momentum_score": ev.momentum_score,
                        "momentum_30s_available": ev.momentum_30s_available,
                        "momentum_120s_available": ev.momentum_120s_available,
                        "orderbook_imbalance": ev.orderbook_imbalance,
                        "large_order_bias": ev.large_order_bias,
                        "structure_bias": ev.structure_bias,
                        "structure_history_sufficient": ev.structure_history_sufficient,
                        "evidence_families": {
                            name: family.model_dump(mode="json")
                            for name, family in (ev.evidence_families or {}).items()
                        },
                        "absorption": absorption_reversal.model_dump(mode="json"),
                    },
                )
            except Exception:
                logger.exception(
                    "Raw radar research persistence failed; live decision cycle continues"
                )
        # Early structure hold/failure engine: active-contract official BRTI
        # swing structure, confirmed radar leadership, and confirmed absorption.
        # Its score is supplied to Engine D/F and the final arbiter; it is not
        # a dashboard-only diagnostic and never substitutes spot for BRTI.
        try:
            structure_hold = self.structure_hold_engine.analyze(
                now=ts,
                contract=new_contract,
                brti_observations=brti_history,
                official_brti_price=official_brti_price,
                official_brti_age_sec=brti_age if brti_is_fresh else None,
                radar_leadership=radar_leadership,
                absorption=absorption_reversal,
            )
        except Exception as exc:
            logger.exception("Structure hold engine failed; core cycle continues")
            structure_hold = StructureHoldReport(
                status="UNAVAILABLE",
                rationale=f"Structure hold error isolated: {type(exc).__name__}",
            )
        # Independent settlement-outcome radar: official BRTI path + strike +
        # remaining time only. It is intentionally not passed to Engine E/F.
        try:
            settlement_win_radar = self.settlement_win_radar_engine.analyze(
                now=ts,
                contract=new_contract,
                brti_observations=brti_history,
                official_brti_price=official_brti_price,
                official_brti_age_sec=brti_age if brti_is_fresh else None,
                volatility_annualized=(
                    ev.volatility_annualized if ev.volatility_history_sufficient else None
                ),
            )
        except Exception as exc:
            logger.exception("Settlement win radar failed; core prediction cycle continues")
            settlement_win_radar = SettlementWinRadarReport(
                status="UNAVAILABLE",
                rationale=f"Win-radar diagnostic error isolated: {type(exc).__name__}",
            )
        regime = self.regime_engine.analyze(ev, weakness, observed_bars)
        try:
            settlement_win_radar_intelligence = self.settlement_win_radar_intelligence_engine.analyze(
                contract=new_contract,
                baseline=settlement_win_radar,
                leadership=radar_leadership,
                absorption=absorption_reversal,
                structure=structure_hold,
                weakness=weakness,
                regime=regime,
            )
        except Exception as exc:
            logger.exception("Settlement win-radar shadow intelligence failed; baseline remains unchanged")
            settlement_win_radar_intelligence = SettlementWinRadarIntelligenceReport(
                status="UNAVAILABLE",
                rationale=f"Shadow intelligence error isolated: {type(exc).__name__}",
            )
        if (
            record_to_db
            and new_contract.is_official_kalshi
            and new_contract.strike_source == "KALSHI_OFFICIAL"
            and settlement_win_radar.status == "READY"
            and settlement_win_radar.brti_price is not None
            and settlement_win_radar.strike_price is not None
        ):
            try:
                self.ledger.record_settlement_win_radar_observation(
                    contract_ticker=new_contract.ticker,
                    epoch_ts=ts,
                    seconds_remaining=max(0.0, new_contract.seconds_remaining),
                    strike_price=settlement_win_radar.strike_price,
                    brti_price=settlement_win_radar.brti_price,
                    up_probability=settlement_win_radar.up_probability,
                    down_probability=settlement_win_radar.down_probability,
                    signal=settlement_win_radar.signal.value,
                    evidence_quality=settlement_win_radar.evidence_quality,
                    status=settlement_win_radar.status,
                    payload={**settlement_win_radar.model_dump(), "structure_hold": structure_hold.model_dump(), "radar_leadership": radar_leadership.model_dump(), "absorption_reversal": absorption_reversal.model_dump(), "weakness": weakness.model_dump(), "regime": regime.model_dump(), "intelligence_shadow": settlement_win_radar_intelligence.model_dump()},
                )
            except Exception:
                logger.exception("Failed to persist settlement win radar observation; core prediction cycle continues")
        if (
            record_to_db
            and new_contract.is_official_kalshi
            and new_contract.strike_source == "KALSHI_OFFICIAL"
            and absorption_reversal.status == "READY"
            and absorption_reversal.absorption_detected
            and (
                self.last_absorption_logged_ticker != new_contract.ticker
                or ts - self.last_absorption_logged_ts >= 10.0
            )
        ):
            try:
                self.ledger.record_absorption_reversal_observation(
                    contract_ticker=new_contract.ticker,
                    epoch_ts=ts,
                    seconds_remaining=round(new_contract.seconds_remaining, 1),
                    strike_price=new_contract.strike_price,
                    classification=absorption_reversal.classification,
                    signal=absorption_reversal.directional_bias.value,
                    strength=absorption_reversal.strength,
                    confidence=absorption_reversal.confidence,
                    reversal_confirmed=absorption_reversal.reversal_confirmed,
                    payload=absorption_reversal.model_dump(),
                )
                self.last_absorption_logged_ts = ts
                self.last_absorption_logged_ticker = new_contract.ticker
            except Exception:
                logger.exception("Failed to persist absorption/reversal research observation")
        early = self.early_engine.analyze(ev, weakness, new_contract, structure_hold=structure_hold)
        try:
            persistence_state = self.early_direction_persistence_monitor.update(
                contract_ticker=new_contract.ticker,
                now=ts,
                seconds_remaining=new_contract.seconds_remaining,
                early_signal=early.signal,
                early_active=early.active_window,
                early_confidence=early.confidence,
                brti_price=official_brti_price,
                brti_z_score=ev.strike_z_score,
                strike_price=new_contract.strike_price,
                brti_fresh=brti_is_fresh,
                structure=structure_hold,
                leadership=radar_leadership,
                absorption=absorption_reversal,
                feed_degraded=not research_inputs_fresh or not brti_is_fresh,
            )
            early_direction_persistence = EarlyDirectionPersistenceReport(**vars(persistence_state))
        except Exception as exc:
            logger.exception("Early direction persistence monitor failed; live forecast continues")
            early_direction_persistence = EarlyDirectionPersistenceReport(
                contract_ticker=new_contract.ticker,
                status="UNAVAILABLE",
                rationale=f"Persistence monitor error isolated: {type(exc).__name__}",
            )
        # Same inputs and timestamp as the primary monitor; research only.
        try:
            baseline_state = self.early_direction_persistence_baseline_monitor.update(
                contract_ticker=new_contract.ticker,
                now=ts,
                seconds_remaining=new_contract.seconds_remaining,
                early_signal=early.signal,
                early_active=early.active_window,
                early_confidence=early.confidence,
                brti_price=official_brti_price,
                brti_z_score=ev.strike_z_score,
                strike_price=new_contract.strike_price,
                brti_fresh=brti_is_fresh,
                structure=structure_hold,
                leadership=radar_leadership,
                absorption=absorption_reversal,
                feed_degraded=not research_inputs_fresh or not brti_is_fresh,
            )
            early_direction_persistence_baseline = EarlyDirectionPersistenceReport(
                **vars(baseline_state)
            )
        except Exception as exc:
            logger.exception("Legacy persistence shadow monitor failed; live forecast continues")
            early_direction_persistence_baseline = EarlyDirectionPersistenceReport(
                contract_ticker=new_contract.ticker,
                status="UNAVAILABLE",
                rationale=f"Legacy shadow monitor error isolated: {type(exc).__name__}",
            )
        self._maybe_record_early_engine_checkpoint(
            new_contract, early, engine_inputs_fresh, ts, record_to_db
        )

        # Engine F is a separate scoring model on the same validated market
        # inputs, not an independent exchange feed. It can vote only when the
        # complete, fresh official input contract is satisfied.
        structure_model_active = bool(structure_hold.status == "READY" and structure_hold.quality >= 0.55 and structure_hold.signal in (Signal.UP, Signal.DOWN))
        forecast_calibration = self.ledger.get_forecast_calibration()
        decision_weights = self.ledger.get_engine_weights()
        if structure_model_active:
            # Existing calibration belongs to the previous scoring cohort.
            # Keep evidence/regime weights but start the changed probability
            # model at identity calibration until new verified settlements accrue.
            forecast_calibration = {}
            decision_weights = {
                **decision_weights,
                "calibration_slope": 1.0,
                "calibration_intercept": 0.0,
            }
        forecast_model = self.forecast_engine.forecast(
            ev, weakness, new_contract,
            inputs_fresh=engine_inputs_fresh,
            calibration=forecast_calibration,
            research_inputs_fresh=research_inputs_fresh,
            structure_score=structure_hold.score if structure_model_active else 0.0,
            structure_quality=structure_hold.quality if structure_model_active else 0.0,
        )
        final = self.final_engine.decide(
            ev, weakness, regime, early, new_contract,
            decision_weights,
            forecast=forecast_model,
            inputs_fresh=engine_inputs_fresh,
            radar_leadership=radar_leadership,
            settlement_win_radar=settlement_win_radar,
            structure_hold=structure_hold,
        )

        # Last-resort data-integrity interlock. Prediction continues through
        # contract close; ExecutionManager separately enforces the final-entry
        # lockout. A spot/BRTI disagreement is allowed only when Engine E has
        # explicitly released the strict official-BRTI consensus override.
        interlock_reason = None
        if not new_contract.is_official_kalshi or new_contract.strike_source != "KALSHI_OFFICIAL":
            interlock_reason = "official Kalshi contract/strike is unavailable"
        elif not engine_inputs_fresh:
            interlock_reason = "live inputs are stale or degraded"
        elif not brti_is_fresh:
            interlock_reason = "official CF Benchmarks BRTI is stale or unavailable"
        elif ev.brti_conflict and not final.benchmark_override:
            interlock_reason = "spot and official BRTI disagree across the strike without strict settlement consensus"
        if interlock_reason:
            # Preserve the forecast; block only the trade/action verdict.
            final = _apply_actionability_interlock(final, interlock_reason)

        # Stability is an observational/display layer only. Preserve the
        # qualified model verdict, calibrated probabilities, checkpoint inputs,
        # and official lock lifecycle exactly as calculated above.
        raw_up_probability = float(final.up_probability)
        raw_down_probability = float(final.down_probability)
        stability = self._forecast_stability_filter.update(
            new_contract.ticker,
            final.directional_signal,
            raw_up_probability,
            ts,
        )
        stable_up_probability = stability.smoothed_up_probability
        stable_down_probability = round(1.0 - stable_up_probability, 4)
        stable_confidence = round(float(final.confidence), 1)  # Preserve model confidence; smoothing is display-only.
        final = final.model_copy(update={
            "raw_up_probability": raw_up_probability,
            "raw_down_probability": raw_down_probability,
            "stability_signal": stability.signal,
            "stability_up_probability": stable_up_probability,
            "stability_down_probability": stable_down_probability,
            "stability_confidence": stable_confidence,
            "stability_status": stability.status,
            "stability_candidate_seconds": stability.candidate_seconds,
        })

        # The 10m/7m/5m checkpoint ledger is independent of the final
        # immutable scoreboard lock. It records only official contracts and
        # never changes the current UP/DOWN/WAIT verdict.
        try:
            self._update_checkpoint_lifecycle(
                new_contract, final, radar_leadership, ev, ts, record_to_db,
                settlement_win_radar=settlement_win_radar,
                market_direction_shadow=market_direction_shadow,
                brti_source_timestamp_epoch=(
                    float(market_state["last_brti_ts"])
                    if market_state.get("last_brti_ts") else None
                ),
                brti_received_timestamp_epoch=(
                    float(market_state["last_brti_received_ts"])
                    if market_state.get("last_brti_received_ts") else None
                ),
                settlement_evidence_context={
                    "weakness": weakness.model_dump(),
                    "regime": regime.model_dump(),
                    "early": early.model_dump(),
                    "forecast_engine": forecast_model.model_dump(),
                    "structure_hold": structure_hold.model_dump(),
                    "settlement_win_radar": settlement_win_radar.model_dump(),
                    "settlement_win_radar_intelligence": settlement_win_radar_intelligence.model_dump(),
                    "absorption_reversal": absorption_reversal.model_dump(),
                    "market_direction_shadow_v1": (
                        {
                            "status": market_direction_shadow.status,
                            "signal": market_direction_shadow.signal.value,
                            "score": market_direction_shadow.score,
                            "strength": market_direction_shadow.strength,
                            "evidence_quality": market_direction_shadow.evidence_quality,
                            "contributing_families": list(market_direction_shadow.contributing_families),
                            "rationale": market_direction_shadow.rationale,
                            "shadow_only": True,
                        }
                        if market_direction_shadow is not None else None
                    ),
                    "multi_exchange_reference": multi_reference,
                    "input_health": {
                        "spot_age_seconds": spot_age,
                        "book_age_seconds": book_age,
                        "book_source_matches_spot": book_source_matches,
                        "official_contract_age_seconds": kalshi_age,
                        "official_contract_fresh": official_contract_fresh,
                        "official_brti_age_seconds": brti_age,
                        "official_brti_fresh": brti_is_fresh,
                        "research_inputs_fresh": research_inputs_fresh,
                        "engine_inputs_fresh": engine_inputs_fresh,
                        "volatility_history_sufficient": ev.volatility_history_sufficient,
                        "feed_degraded": weakness.feed_degraded,
                    },
                    "feed_statuses": [
                        feed.model_dump() for feed in self.hub.get_feed_statuses()
                    ],
                    "external_market_comparison": {
                        "source": "KALSHI_YES_NO_QUOTE",
                        "role": "INFORMATIONAL_ONLY",
                        "status": radar_leadership.kalshi_market_status,
                        "signal": radar_leadership.kalshi_market_signal.value,
                        "yes_probability": radar_leadership.kalshi_yes_probability,
                        "quote_spread": radar_leadership.kalshi_quote_spread,
                    },
                },
            )
            self.last_checkpoint_error = None
        except Exception as exc:
            self.last_checkpoint_error = f"{type(exc).__name__}: {exc}"
            logger.exception("Checkpoint persistence failed; live prediction cycle continues")

        # Apply hysteresis only after immutable checkpoint capture. The raw
        # directional forecast and checkpoint evidence remain unchanged, while
        # the actionable verdict and official lock require a stable matching side.
        raw_action_signal = final.signal
        gated_action_signal = gate_actionable_signal(raw_action_signal, stability.signal)
        if gated_action_signal != raw_action_signal:
            final = final.model_copy(update={
                "signal": gated_action_signal,
                "agreement_status": "STABILITY_PENDING",
                "agreement_details": list(final.agreement_details) + [
                    "Actionability withheld until time-based direction stability confirms the model side."
                ],
                "rationale": (
                    f"WAIT: {raw_action_signal.value} model direction has not passed "
                    f"stability confirmation ({stability.status}; "
                    f"candidate held {stability.candidate_seconds:.1f}s). "
                    f"Raw model probabilities remain visible."
                ),
            })

        # Publish one actionable verdict across E and F. Keep F's raw model
        # vote separately for diagnostics; never present it as a second
        # competing trade instruction when the arbiter has withheld a verdict.
        forecast = forecast_model.model_copy(update={
            "model_signal": forecast_model.signal,
            "signal": final.signal if final.signal in (Signal.UP, Signal.DOWN) else Signal.WAIT,
        })
        self._maybe_auto_lock_engine_f(
            new_contract, forecast, ev, weakness, research_inputs_fresh, ts, record_to_db,
            market_state=market_state,
        )
        self.latest_baseline_z_prob = (
            float(normal_cdf(EvidenceEngine._strike_z_score(
                official_brti_price, new_contract.strike_price,
                new_contract.seconds_remaining, ev.volatility_annualized,
            )))
            if (
                official_brti_price is not None
                and ev.volatility_history_sufficient
                and ev.volatility_annualized > 0
            )
            else None
        )
        if record_to_db and new_contract.is_official_kalshi and (self.last_logged_ts == 0.0 or ts - self.last_logged_ts >= 30.0):
            # Save changing engine state as an observation, not a scored prediction.
            observation_payload = {
                "contract": new_contract.model_dump(),
                "evidence": ev.model_dump(),
                "weakness": weakness.model_dump(),
                "absorption_reversal": absorption_reversal.model_dump(),
                "settlement_win_radar": settlement_win_radar.model_dump(),
                # Persist the radar leadership read beside the engine votes so
                # historical observations can validate whether radar alignment
                # or confirmed reversal improves decisions before it is allowed
                # to influence the actionable verdict.
                "radar_leadership": radar_leadership.model_dump(),
                "regime": regime.model_dump(),
                "early": early.model_dump(),
                "early_direction_persistence": early_direction_persistence.model_dump(),
                "early_direction_persistence_baseline": early_direction_persistence_baseline.model_dump(),
                # Store Engine F's raw research vote separately from the
                # arbiter-overwritten display signal for leakage-safe scoring.
                "forecast": forecast.model_dump(),
                "final": final.model_dump(),
                # Persist the exact input-freshness gates used in this cycle.
                # These fields are observational only; they do not alter any
                # engine, arbiter, checkpoint, or lock decision.
                "input_eligibility": {
                    "evaluated_at_ts": ts,
                    "spot_fresh": bool(
                        spot_age is not None
                        and 0.0 <= spot_age <= settings.stale_feed_threshold_sec
                    ),
                    "spot_age_seconds": None if spot_age is None else round(spot_age, 3),
                    "book_fresh": bool(book_fresh),
                    "book_age_seconds": None if book_age is None else round(book_age, 3),
                    "book_source_matches_spot": bool(book_source_matches),
                    "official_contract_fresh": bool(official_contract_fresh),
                    "kalshi_age_seconds": None if kalshi_age is None else round(kalshi_age, 3),
                    "official_brti_fresh": bool(brti_is_fresh),
                    # Preserve source and local receipt clocks independently.
                    # This is historical observability only; it does not alter
                    # freshness gates or any forecast/decision path.
                    "brti_source_timestamp_epoch": (
                        float(market_state["last_brti_ts"])
                        if market_state.get("last_brti_ts") else None
                    ),
                    "brti_received_timestamp_epoch": (
                        float(market_state["last_brti_received_ts"])
                        if market_state.get("last_brti_received_ts") else None
                    ),
                    "brti_age_seconds": None if brti_age is None else round(brti_age, 3),
                    "brti_source_to_receipt_delay_seconds": (
                        round(
                            float(market_state["last_brti_received_ts"])
                            - float(market_state["last_brti_ts"]), 6
                        )
                        if market_state.get("last_brti_received_ts")
                        and market_state.get("last_brti_ts") else None
                    ),
                    "research_inputs_fresh": bool(research_inputs_fresh),
                    "engine_inputs_fresh": bool(engine_inputs_fresh),
                },
                "feeds": [feed.model_dump() for feed in self.hub.get_feed_statuses()],
            }
            self.ledger.record_prediction_observation(
                contract_ticker=new_contract.ticker,
                epoch_ts=ts,
                seconds_remaining=round(new_contract.seconds_remaining, 1),
                payload=observation_payload,
            )
            self.last_logged_ts = ts

        spot_side_at_lock = "UP" if live_price > new_contract.strike_price else "DOWN" if live_price < new_contract.strike_price else "AT_STRIKE"
        brti_side_at_lock = (
            "UP" if official_brti_price > new_contract.strike_price
            else "DOWN" if official_brti_price < new_contract.strike_price
            else "AT_STRIKE"
        ) if official_brti_price is not None else None
        if brti_side_at_lock is None:
            brti_cohort = "BRTI_UNAVAILABLE"
        elif "AT_STRIKE" in (spot_side_at_lock, brti_side_at_lock):
            brti_cohort = "NEUTRAL"
        elif spot_side_at_lock == brti_side_at_lock:
            brti_cohort = f"AGREE_{spot_side_at_lock}"
        else:
            brti_cohort = "DISAGREE"

        # Official directional locks require two consecutive evaluations
        # agreeing on the same direction and a fresh official BRTI reference.
        # A spot/BRTI cross-strike conflict is lock-eligible only when the
        # FinalDecisionEngine explicitly records its strict Engine-F + BRTI
        # Settlement-Radar consensus. Research output remains visible even
        # when the immutable official lock is not yet authorized.
        strict_brti_consensus = bool(
            final.benchmark_override
            and final.agreement_status == "STRONG_CONSENSUS"
        )
        official_brti_lock_eligible = bool(
            brti_is_fresh
            and (not ev.brti_conflict or strict_brti_consensus)
        )
        if record_to_db:
            if not new_contract.is_official_kalshi or self.ledger.has_official_prediction_lock(new_contract.ticker):
                self._reset_directional_lock_candidate()
            elif (
                final.signal in (Signal.UP, Signal.DOWN)
                and engine_inputs_fresh
                and official_brti_lock_eligible
            ):
                if (
                    self._directional_lock_candidate_ticker == new_contract.ticker
                    and self._directional_lock_candidate == final.signal
                ):
                    self._directional_lock_candidate_count += 1
                else:
                    self._directional_lock_candidate_ticker = new_contract.ticker
                    self._directional_lock_candidate = final.signal
                    self._directional_lock_candidate_count = 1
            else:
                self._reset_directional_lock_candidate()

            confirmed_direction = (
                engine_inputs_fresh
                and official_brti_lock_eligible
                and new_contract.is_official_kalshi
                and self._directional_lock_candidate_ticker == new_contract.ticker
                and self._directional_lock_candidate in (Signal.UP, Signal.DOWN)
                and self._directional_lock_candidate_count >= 2
                and final.signal == self._directional_lock_candidate
            )
            at_final_lockout = new_contract.seconds_remaining <= settings.final_lockout_seconds
            lock_signal = (
                final.signal if confirmed_direction
                else Signal.WAIT if at_final_lockout
                else None
            )
            if (
                new_contract.is_official_kalshi
                and lock_signal is not None
                and not self.ledger.has_official_prediction_lock(new_contract.ticker)
            ):
                self.ledger.record_prediction(PredictionRecord(
                    contract_ticker=new_contract.ticker,
                    timestamp_iso=iso_now(ts),
                    epoch_ts=ts,
                    strike_price=new_contract.strike_price,
                    btc_price_at_pred=live_price,
                    seconds_remaining=round(new_contract.seconds_remaining, 1),
                    main_signal=ev.signal,
                    early_signal=early.signal,
                    final_signal=lock_signal,
                    confidence=final.confidence if lock_signal != Signal.WAIT else 0.0,
                    up_prob=final.up_probability if lock_signal != Signal.WAIT else 0.5,
                    down_prob=final.down_probability if lock_signal != Signal.WAIT else 0.5,
                    pre_calibration_up_prob=(
                        final.pre_calibration_up_probability
                        if lock_signal != Signal.WAIT else 0.5
                    ),
                    regime=regime.regime,
                    brti_cohort=brti_cohort,
                    brti_side_at_lock=brti_side_at_lock,
                    spot_side_at_lock=spot_side_at_lock,
                ))
                self._reset_directional_lock_candidate()
        # Engine outputs are recomputed from this cycle, but their dashboard
        # status must also disclose whether the underlying live inputs are usable.
        # In particular, live_price remains cached during a spot-feed outage;
        # a recent snapshot timestamp must not make that cached price look fresh.
        engine_input_health = {
            "contract_ticker": new_contract.ticker,
            "evaluated_at_ts": ts,
            "spot_age_seconds": None if spot_age is None else round(spot_age, 3),
            "book_age_seconds": None if book_age is None else round(book_age, 3),
            "book_source_matches_spot": book_source_matches,
            "kalshi_age_seconds": None if kalshi_age is None else round(kalshi_age, 3),
            "brti_age_seconds": None if brti_age is None else round(brti_age, 3),
            "official_contract_fresh": official_contract_fresh,
            "official_brti_fresh": brti_is_fresh,
            "fresh": engine_inputs_fresh,
            "research_fresh": research_inputs_fresh,
        }
        engine_block_status = "ACTIVE" if engine_inputs_fresh else "BLOCKED_STALE_INPUT"
        forecast_engine_status = (
            "BLOCKED_STALE_INPUT" if not research_inputs_fresh
            else "WAIT_INSUFFICIENT_EVIDENCE" if forecast.model_signal == Signal.WAIT
            else "TAPE_ONLY_RESEARCH_READY" if forecast.research_eligible and forecast.research_mode == "TAPE_ONLY"
            else "RESEARCH_READY" if forecast.research_eligible
            else "RESEARCH_ONLY_BRTI_UNAVAILABLE" if not brti_is_fresh
            else "WAIT_BELOW_RESEARCH_THRESHOLD"
        )
        engine_e_forecast = _resolve_forecast(final, settlement_win_radar)
        engines_summary = EngineStatusSummary(
            engine_a_evidence={"status": engine_block_status, "signal": ev.signal.value, "raw_score": ev.raw_score, "structure": ev.structure_bias, "input_health": engine_input_health},
            engine_b_weakness={"status": "DEGRADED_FEED" if weakness.feed_degraded else "ACTIVE", "weakness_score": weakness.weakness_score, "flags": weakness.flags, "input_health": engine_input_health},
            engine_c_regime={"status": engine_block_status, "regime": regime.regime.value, "min_confidence_required": regime.min_confidence_required, "chop_index": regime.chop_index, "input_health": engine_input_health},
            engine_d_early={"status": "BLOCKED_STALE_INPUT" if not engine_inputs_fresh else ("ACTIVE_WINDOW" if early.active_window else "MONITORING"), "signal": early.signal.value, "confidence": early.confidence, "input_health": engine_input_health},
            engine_e_final={"status": "BLOCKED_STALE_INPUT" if not engine_inputs_fresh else "ACTIVE", "signal": engine_e_forecast[0].value, "directional_signal": engine_e_forecast[0].value, "model_directional_signal": final.directional_signal.value, "forecast_source": engine_e_forecast[1], "actionability": final.signal.value, "confidence": engine_e_forecast[2], "up_probability": engine_e_forecast[3], "down_probability": engine_e_forecast[4], "agreement": final.agreement_status, "input_health": engine_input_health},
            engine_f_forecast={"status": forecast_engine_status, "signal": forecast.signal.value, "model_signal": forecast.model_signal.value if forecast.model_signal else None, "research_eligible": forecast.research_eligible, "research_mode": forecast.research_mode, "confidence": forecast.confidence, "calibration_samples": forecast.calibration_samples, "separate_model": True, "input_independence": "SHARED_VALIDATED_EVIDENCE", "arbitrated": True, "input_health": engine_input_health},
        )
        stored_forecast_lock = self.ledger.get_forecast_lock(new_contract.ticker) if new_contract.is_official_kalshi else None
        if stored_forecast_lock:
            forecast = forecast.model_copy(update={
                "locked": True,
                "locked_signal": Signal(stored_forecast_lock["signal"]),
                "locked_at_iso": stored_forecast_lock["timestamp_iso"],
                "locked_confidence": float(stored_forecast_lock["confidence"]),
                "lock_ticker": stored_forecast_lock["contract_ticker"],
            })
        # Dashboard history is hydrated after the decision cycle in run(). Reuse the
        # last published history for this same contract so PostgreSQL history reads
        # cannot delay the live evidence/radar/checkpoint/lock decision path.
        prior = self.latest_snapshot
        same_contract = prior is not None and prior.contract.ticker == new_contract.ticker
        self.latest_snapshot = DashboardSnapshot(
            server_time_iso=iso_now(ts), contract=new_contract,
            feeds=self.hub.get_feed_statuses(), evidence=ev, weakness=weakness,
            absorption_reversal=absorption_reversal, radar_leadership=radar_leadership,
            settlement_win_radar=settlement_win_radar,
            settlement_win_radar_intelligence=settlement_win_radar_intelligence,
            structure_hold=structure_hold, early_direction_persistence=early_direction_persistence,
            regime=regime, early=early,
            final=final, engines=engines_summary, forecast=forecast,
            checkpoint_predictions=prior.checkpoint_predictions if same_contract else [],
            checkpoint_scoreboard=prior.checkpoint_scoreboard if same_contract else [],
            scoreboard=prior.scoreboard if same_contract else Scoreboard(),
            recent_predictions=prior.recent_predictions if same_contract else [],
            recent_trades=prior.recent_trades if same_contract else [],
        )
        return self.latest_snapshot

    def lock_forecast(self) -> dict:
        with self._state_lock:
            return self._lock_forecast_unlocked()

    def _lock_forecast_unlocked(self) -> dict:
        """Manually freeze Engine F's current directional forecast for this contract."""
        snap = self.latest_snapshot
        if snap is None:
            raise ValueError("Forecast is not ready yet")
        if not snap.contract.is_official_kalshi or snap.contract.strike_source != "KALSHI_OFFICIAL":
            raise ValueError("A manual forecast lock requires an official Kalshi contract")
        if snap.contract.seconds_remaining <= settings.final_lockout_seconds:
            raise ValueError("Forecast lock is disabled during the final settlement window")
        market_state = self._snapshot_market_state()
        active_market = market_state["kalshi_contract"]
        if (
            active_market is None
            or active_market.ticker != snap.contract.ticker
            or active_market.open_timestamp != snap.contract.open_timestamp
            or active_market.close_timestamp != snap.contract.close_timestamp
            or active_market.strike_price != snap.contract.strike_price
        ):
            raise ValueError("The active official Kalshi contract has changed; refresh before locking")
        health = snap.engines.engine_f_forecast.get("input_health", {})
        if not health.get("research_fresh"):
            raise ValueError("Engine F research inputs or official contract are stale")
        if not snap.forecast.research_eligible or snap.forecast.model_signal not in (Signal.UP, Signal.DOWN):
            raise ValueError("Engine F has not produced a qualified independent UP/DOWN research forecast")
        row = self.ledger.record_forecast_lock({
            "contract_ticker": snap.contract.ticker,
            "timestamp_iso": iso_now(),
            "epoch_ts": time.time(),
            "signal": snap.forecast.model_signal.value,
            "forecast_mode": snap.forecast.research_mode,
            "kalshi_yes_probability": self._fresh_kalshi_yes_probability(snap.contract, time.time(), market_state),
            "confidence": snap.forecast.confidence,
            "up_prob": snap.forecast.up_probability,
            "down_prob": snap.forecast.down_probability,
            "pre_calibration_up_prob": snap.forecast.pre_calibration_up_probability,
            "strike_price": snap.contract.strike_price,
            "btc_price_at_lock": snap.evidence.live_price,
        })
        # Use the row returned from PostgreSQL, so repeated requests display the
        # original immutable per-contract lock rather than a newer forecast.
        updated_forecast = snap.forecast.model_copy(update={
            "locked": True,
            "locked_signal": Signal(row["signal"]),
            "locked_at_iso": row["timestamp_iso"],
            "locked_confidence": float(row["confidence"]),
            "lock_ticker": row["contract_ticker"],
        })
        # Publish a replacement snapshot atomically; readers never observe
        # a partially mutated DashboardSnapshot.
        self.latest_snapshot = snap.model_copy(update={"forecast": updated_forecast})
        return row

    def _schedule_settlement_reconciliation(
        self, current_ticker: str, fallback_price: Optional[float] = None
    ) -> None:
        if fallback_price is None:
            fallback_price = getattr(self.hub, "live_price", None) or 0.0
        # Settlement is independent of spot-feed health. Count every worker
        # loop, including loops that cannot produce a prediction snapshot.
        self._reconcile_cycle_counter += 1
        if self._reconcile_cycle_counter < 10:
            return
        self._reconcile_cycle_counter = 0
        if self._settlement_task is None or self._settlement_task.done():
            self._settlement_task = asyncio.create_task(
                self._settlement_worker(current_ticker, fallback_price),
                name="settlement-reconciliation",
            )

    async def _settlement_worker(self, current_ticker: str, fallback_price: float) -> None:
        try:
            await self.reconcile_unsettled_contracts(current_ticker, fallback_price)
            self.last_settlement_error = None
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.last_settlement_error = f"{type(exc).__name__}: {exc}"
            logger.exception("Background settlement reconciliation failed")

    async def shutdown_background_tasks(self) -> None:
        task = self._settlement_task
        if task is not None and not task.done():
            task.cancel()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        self._settlement_task = None

    def get_runtime_health(self) -> dict:
        now = time.time()
        cycle_age = None if self.last_cycle_success_ts is None else round(now - self.last_cycle_success_ts, 2)
        # Evaluate health against one atomic market-state snapshot so a source
        # switch cannot mix an old book with a new spot timestamp.
        health_snapshotter = getattr(self.hub, "snapshot_runtime_health", None)
        if callable(health_snapshotter):
            market_state = health_snapshotter()
        else:
            # Compatibility for test doubles and older hub implementations.
            snapshotter = getattr(self.hub, "snapshot_market_state", None)
            if callable(snapshotter):
                market_state = snapshotter()
            else:
                market_state = {
                    "active_spot_source": getattr(self.hub, "active_spot_source", "NONE"),
                    "last_spot_ts": getattr(self.hub, "last_spot_ts", None),
                    "latest_trade_ts": max(
                        (float(row[0]) for row in (getattr(self.hub, "trades", []) or []) if row and row[0] is not None),
                        default=None,
                    ),
                    "latest_trade_bar_ts": max(
                        (float(row[0]) for row in (getattr(self.hub, "bars_1s", []) or []) if row and row[0] is not None),
                        default=None,
                    ),
                    "trade_stream_source": getattr(self.hub, "trade_stream_source", "UNKNOWN"),
                    "last_book_ts": getattr(self.hub, "last_book_ts", None),
                    "last_book_source": getattr(self.hub, "last_book_source", None),
                    "bid_levels": len(getattr(self.hub, "bids", []) or []),
                    "ask_levels": len(getattr(self.hub, "asks", []) or []),
                    "last_kalshi_ts": getattr(self.hub, "last_kalshi_ts", None),
                    "last_brti_ts": getattr(self.hub, "last_brti_ts", None),
                    "brti_status": getattr(self.hub, "brti_status", "UNAVAILABLE"),
                    "official_brti_price": getattr(self.hub, "official_brti_price", None),
                    "trade_stream_integrity_ok": getattr(self.hub, "trade_stream_integrity_ok", False),
                }
        spot_age = safe_age_seconds(market_state.get("last_spot_ts"), now)
        book_age = safe_age_seconds(market_state.get("last_book_ts"), now)
        kalshi_age = safe_age_seconds(market_state.get("last_kalshi_ts"), now)
        # Report the exact timestamp ages used by the evidence engine. A live
        # spot quote does not prove that timestamped trade bars are arriving.
        latest_trade_ts = market_state.get("latest_trade_ts")
        latest_trade_bar_ts = market_state.get("latest_trade_bar_ts")
        if "latest_trade_ts" not in market_state:
            trade_rows = market_state.get("trades") or []
            latest_trade_ts = max((float(row[0]) for row in trade_rows if row and row[0] is not None), default=None)
        if "latest_trade_bar_ts" not in market_state:
            bar_rows = market_state.get("bars_1s") or []
            latest_trade_bar_ts = max((float(row[0]) for row in bar_rows if row and row[0] is not None), default=None)
        trade_age = safe_age_seconds(latest_trade_ts, now)
        trade_bar_age = safe_age_seconds(latest_trade_bar_ts, now)
        trade_bar_fresh = (
            trade_bar_age is not None
            and 0.0 <= trade_bar_age <= settings.stale_feed_threshold_sec
        )
        spot_fresh = spot_age is not None and 0.0 <= spot_age <= settings.stale_feed_threshold_sec
        active_spot_source = market_state.get("active_spot_source") or "NONE"
        book_source_matches = bool(
            active_spot_source
            and market_state.get("last_book_source") == active_spot_source
        )
        book_fresh = (
            book_age is not None
            and 0.0 <= book_age <= settings.stale_feed_threshold_sec
            and book_source_matches
        )
        kalshi_fresh = kalshi_age is not None and 0.0 <= kalshi_age <= 12.0
        brti_age = safe_age_seconds(market_state.get("last_brti_ts"), now)
        brti_status = market_state.get("brti_status", "UNAVAILABLE")
        brti_price = market_state.get("official_brti_price")
        brti_fresh = (
            brti_status == "LIVE"
            and brti_price is not None
            and math.isfinite(float(brti_price))
            and float(brti_price) > 0
            and brti_age is not None
            and 0.0 <= brti_age <= settings.stale_feed_threshold_sec
        )
        official_contract_active = bool(
            self.active_contract is not None
            and self.active_contract.is_official_kalshi
            and self.active_contract.open_timestamp <= now < self.active_contract.close_timestamp
        )
        market_data_ready = bool(
            spot_fresh and book_fresh and kalshi_fresh
            and brti_fresh and official_contract_active
        )
        input_block_reasons = []
        if not spot_fresh:
            input_block_reasons.append("SPOT_STALE_OR_UNAVAILABLE")
        if not trade_bar_fresh:
            input_block_reasons.append("TRADE_BARS_STALE_OR_UNAVAILABLE")
        if not book_fresh:
            input_block_reasons.append(
                "ORDER_BOOK_SOURCE_MISMATCH" if not book_source_matches
                else "ORDER_BOOK_STALE_OR_UNAVAILABLE"
            )
        if not kalshi_fresh:
            input_block_reasons.append("KALSHI_CONTRACT_QUOTE_STALE_OR_UNAVAILABLE")
        if not brti_fresh:
            input_block_reasons.append("OFFICIAL_BRTI_STALE_OR_UNAVAILABLE")
        if not official_contract_active:
            input_block_reasons.append("OFFICIAL_CONTRACT_NOT_ACTIVE")
        integrity_guard = RuntimeIntegrityGuard.evaluate({
            "cycle_age_seconds": cycle_age,
            "last_cycle_error": self.last_cycle_error,
            "consecutive_cycle_errors": self.consecutive_cycle_errors,
            "spot_fresh": spot_fresh,
            "book_fresh": book_fresh,
            "kalshi_fresh": kalshi_fresh,
            "brti_fresh": brti_fresh,
            "official_contract_active": official_contract_active,
            "book_source_matches": book_source_matches,
            "active_spot_source": active_spot_source,
            "trade_stream_integrity_ok": market_state.get("trade_stream_integrity_ok", False),
            "bid_levels": market_state.get("bid_levels", len(market_state.get("bids") or [])),
            "ask_levels": market_state.get("ask_levels", len(market_state.get("asks") or [])),
        })
        if not self._running:
            health = "STOPPED"
        elif self.last_cycle_success_ts is None:
            health = "DEGRADED" if self.consecutive_cycle_errors else "WARMING_UP"
        elif (
            self.consecutive_cycle_errors
            or self.last_execution_error
            or self.last_settlement_error
            or getattr(self, "last_checkpoint_error", None)
            or cycle_age is None
            or cycle_age > 5.0
        ):
            health = "DEGRADED"
        else:
            health = "HEALTHY"
        return {
            "running": self._running,
            "resource_metrics": get_resource_metrics(),
            "has_snapshot": self.latest_snapshot is not None,
            "last_cycle_started_ts": self.last_cycle_started_ts,
            "last_cycle_success_ts": self.last_cycle_success_ts,
            "last_cycle_age_seconds": cycle_age,
            "last_cycle_duration_seconds": self.last_cycle_duration_sec,
            "ledger_call_timings": (
                self.ledger.snapshot_timings()
                if callable(getattr(getattr(self, "ledger", None), "snapshot_timings", None))
                else {}
            ),
            "radar_absorption_duration_ms": getattr(self, "last_radar_absorption_duration_ms", None),
            "radar_leadership_duration_ms": getattr(self, "last_radar_leadership_duration_ms", None),
            "radar_absorption_errors": getattr(self, "radar_absorption_errors", 0),
            "radar_leadership_errors": getattr(self, "radar_leadership_errors", 0),
            "last_cycle_error": self.last_cycle_error,
            "consecutive_cycle_errors": self.consecutive_cycle_errors,
            "total_cycle_errors": self.total_cycle_errors,
            "last_execution_error": self.last_execution_error,
            "last_settlement_error": self.last_settlement_error,
            "last_checkpoint_error": getattr(self, "last_checkpoint_error", None),
            "settlement_reconciliation_running": bool(getattr(self, "_settlement_task", None) is not None and not getattr(self, "_settlement_task").done()),
            "settlement_batch": dict(getattr(self, "_last_settlement_batch", {}) or {}),
            "settlement_lookup_diagnostics": (
                self.hub.get_settlement_diagnostics()
                if callable(getattr(self.hub, "get_settlement_diagnostics", None))
                else None
            ),
            "market_data_health": "READY" if market_data_ready else "DEGRADED",
            "market_data_ready": market_data_ready,
            "spot_age_seconds": None if spot_age is None else round(spot_age, 2),
            "latest_trade_age_seconds": None if trade_age is None else round(trade_age, 2),
            "latest_trade_bar_age_seconds": None if trade_bar_age is None else round(trade_bar_age, 2),
            "trade_bar_fresh": trade_bar_fresh,
            "trade_stream_source": market_state.get("trade_stream_source", "UNKNOWN"),
            "trade_stream_integrity_ok": bool(market_state.get("trade_stream_integrity_ok", False)),
            "evidence_freshness_threshold_seconds": settings.stale_feed_threshold_sec,
            "market_data_block_reasons": input_block_reasons,
            "radar_input_health": {
                "spot": {"age_seconds": None if spot_age is None else round(spot_age, 2), "fresh": spot_fresh},
                "trades": {"age_seconds": None if trade_age is None else round(trade_age, 2), "fresh": trade_age is not None and 0.0 <= trade_age <= settings.stale_feed_threshold_sec},
                "trade_bars": {"age_seconds": None if trade_bar_age is None else round(trade_bar_age, 2), "fresh": trade_bar_fresh},
                "order_book": {"age_seconds": None if book_age is None else round(book_age, 2), "fresh": book_fresh, "source_matches_spot": book_source_matches},
                "kalshi": {"age_seconds": None if kalshi_age is None else round(kalshi_age, 2), "fresh": kalshi_fresh},
                "official_brti": {"age_seconds": None if brti_age is None else round(brti_age, 2), "fresh": brti_fresh, "status": brti_status},
                "cycle": {"age_seconds": cycle_age, "duration_seconds": self.last_cycle_duration_sec},
            },
            "order_book_age_seconds": None if book_age is None else round(book_age, 2),
            "order_book_source_matches_spot": book_source_matches,
            "kalshi_age_seconds": None if kalshi_age is None else round(kalshi_age, 2),
            "brti_age_seconds": None if brti_age is None else round(brti_age, 2),
            "official_contract_active": official_contract_active,
            "official_brti_status": brti_status,
            "official_brti_fresh": brti_fresh,
            "integrity_guard": integrity_guard,
            "health": health,
        }

    def _publish_scoreboard_snapshot(
        self, evaluated_snapshot: DashboardSnapshot, scoreboard,
        recent_predictions, recent_trades, checkpoint_predictions=None,
        checkpoint_scoreboard=None,
    ) -> DashboardSnapshot:
        """Refresh all dashboard history without overwriting a newer market snapshot."""
        with self._state_lock:
            current = self.latest_snapshot
            if current is not None and current.contract.ticker != evaluated_snapshot.contract.ticker:
                # A newer contract has already been published. Never roll the
                # dashboard backward to the older cycle's snapshot.
                return current
            base = current if current is not None else evaluated_snapshot
            history_update = {
                "scoreboard": scoreboard,
                "recent_predictions": recent_predictions,
                "recent_trades": recent_trades,
            }
            if checkpoint_predictions is not None:
                history_update["checkpoint_predictions"] = checkpoint_predictions
            if checkpoint_scoreboard is not None:
                history_update["checkpoint_scoreboard"] = checkpoint_scoreboard
            published = base.model_copy(update=history_update)
            self.latest_snapshot = published
            return published

    async def run(self) -> None:
        self._running = True
        while self._running:
            cycle_started = time.time()
            self.last_cycle_started_ts = cycle_started
            snap = None
            try:
                # The prediction cycle is isolated: one exception must not terminate
                # the long-lived background worker.
                # Prediction evaluation performs synchronous PostgreSQL work. Keep it off the
                # asyncio event loop so HTTP endpoints and feed workers remain responsive.
                snap = await asyncio.to_thread(self.evaluate_once, now=cycle_started)
                cycle_finished = time.time()
                self.last_cycle_duration_sec = round(cycle_finished - cycle_started, 4)
                # A cycle without usable live market data is not a successful
                # prediction snapshot. Keep the last true success/error state so
                # health can accurately transition to WARMING_UP or DEGRADED.
                if snap is not None:
                    self.last_cycle_success_ts = cycle_finished
                    self.last_cycle_error = None
                    self.consecutive_cycle_errors = 0
            except Exception as exc:
                self.last_cycle_error = f"{type(exc).__name__}: {exc}"
                self.consecutive_cycle_errors += 1
                self.total_cycle_errors += 1
                self.last_cycle_duration_sec = round(time.time() - cycle_started, 4)
                logger.exception("SATSignal prediction cycle failed; worker will continue")
            if snap is not None:
                try:
                    await self.executor.evaluate_and_execute(
                        cycle_started, snap.contract, snap.final,
                        baseline_z_prob=self.latest_baseline_z_prob,
                    )
                    self.last_execution_error = None
                except Exception as exc:
                    self.last_execution_error = f"{type(exc).__name__}: {exc}"
                    logger.exception("SATSignal execution evaluation failed; prediction worker continues")
                history_now = time.time()
                history_ticker = snap.contract.ticker
                history_due = (
                    self._last_dashboard_history_refresh_ts is None
                    or self._last_dashboard_history_refresh_ticker != history_ticker
                    or history_now - self._last_dashboard_history_refresh_ts >= 15.0
                )
                if history_due:
                    # Throttle failed reads too; a database outage must not turn
                    # every live prediction cycle into another five-query burst.
                    self._last_dashboard_history_refresh_ts = history_now
                    self._last_dashboard_history_refresh_ticker = history_ticker
                    try:
                        # History is independent of the live decision cadence.
                        # Keep PostgreSQL work off the event loop.
                        (
                            scoreboard, recent_predictions, recent_trades,
                            checkpoint_rows, checkpoint_scoreboard_rows,
                        ) = await asyncio.gather(
                            asyncio.to_thread(self.ledger.get_scoreboard),
                            asyncio.to_thread(self.ledger.get_recent_predictions, limit=20),
                            asyncio.to_thread(self.ledger.get_recent_trades, limit=15),
                            asyncio.to_thread(
                                self.ledger.get_checkpoint_predictions,
                                contract_ticker=history_ticker, limit=10,
                            ),
                            asyncio.to_thread(self.ledger.get_checkpoint_scoreboard),
                        )
                        checkpoint_predictions = [
                            CheckpointPrediction(**row) for row in checkpoint_rows
                        ]
                        checkpoint_scoreboard = [
                            CheckpointScoreboard(**row) for row in checkpoint_scoreboard_rows
                        ]
                        # Publish a replacement object; API readers may be
                        # serializing the previous snapshot concurrently.
                        snap = self._publish_scoreboard_snapshot(
                            snap, scoreboard, recent_predictions, recent_trades,
                            checkpoint_predictions, checkpoint_scoreboard,
                        )
                    except Exception:
                        logger.exception("Could not refresh scoreboard/history for snapshot")
                for cb in list(self._listeners):
                    try:
                        cb(snap)
                    except Exception:
                        logger.exception("Snapshot listener failed; other listeners will still be notified")
            market_state = self.hub.snapshot_market_state()
            market = market_state["kalshi_contract"]
            now = time.time()
            current_ticker = (
                market.ticker
                if market is not None
                and market.is_official_kalshi
                and market.open_timestamp <= now < market.close_timestamp
                else ""
            )
            self._schedule_settlement_reconciliation(current_ticker, market_state["live_price"] or 0.0)
            await asyncio.sleep(1.0)

    def stop(self) -> None:
        self._running = False
        if self._settlement_task is not None and not self._settlement_task.done():
            self._settlement_task.cancel()
