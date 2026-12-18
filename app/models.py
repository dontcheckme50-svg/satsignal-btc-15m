from enum import Enum
from typing import Dict, List, Optional
from pydantic import BaseModel, Field

class Signal(str, Enum):
    UP = "UP"
    DOWN = "DOWN"
    WAIT = "WAIT"

class MarketRegime(str, Enum):
    STABLE = "STABLE MARKET"
    SHAKY = "SHAKY MARKET"
    HIGH_RISK_REVERSAL = "HIGH-RISK REVERSAL"

class FeedStatus(BaseModel):
    name: str
    status: str
    last_updated_iso: Optional[str] = None
    age_seconds: Optional[float] = None
    detail: str = ""
    diagnostics: dict = Field(default_factory=dict)

class ContractInfo(BaseModel):
    ticker: str
    strike_price: float
    strike_source: str
    open_timestamp: float
    close_timestamp: float
    seconds_remaining: float
    checkpoint_seconds_remaining: float
    is_official_kalshi: bool
    yes_bid_dollars: Optional[float] = None
    yes_ask_dollars: Optional[float] = None
    no_bid_dollars: Optional[float] = None
    no_ask_dollars: Optional[float] = None

class EvidenceFamilySnapshot(BaseModel):
    """One normalized evidence family; correlated inputs share one family vote."""
    contract_ticker: str
    evaluated_at: float
    age_seconds: Optional[float] = None
    horizon_seconds: float
    score: float
    signal: Signal
    quality: float
    source: str
    independence_group: str
    components: List[str] = Field(default_factory=list)


class EvidenceMetrics(BaseModel):
    live_price: float
    distance_from_strike: float
    distance_pct: float
    buying_pressure_pct: float
    selling_pressure_pct: float
    trade_delta_60s: float
    cvd_contract: float
    cvd_contract_complete: bool = False
    cvd_bias_score: float = 0.0
    rsi_history_sufficient: bool = False
    volatility_history_sufficient: bool = False
    volatility_observed_bars: int = 0
    volatility_observed_span_seconds: float = 0.0
    momentum_30s_available: bool = False
    momentum_120s_available: bool = False
    structure_history_sufficient: bool = False
    volume_ratio: float
    momentum_score: float
    rsi_14: Optional[float] = None
    volatility_annualized: float
    orderbook_imbalance: float
    large_order_bias: float
    structure_bias: str
    raw_score: float
    signal: Signal
    # Quality of the 60-second aggressive trade sample; 0..1. This prevents
    # small-sample buy/sell percentages from being treated as decisive flow.
    trade_count_60s: int = 0
    trade_volume_60s: float = 0.0
    flow_sample_quality: float = 0.0
    trade_flow_history_complete: bool = False
    official_brti_price: Optional[float] = None
    official_brti_age_seconds: Optional[float] = None
    brti_distance_from_strike: Optional[float] = None
    brti_spot_spread_bps: Optional[float] = None
    brti_conflict: bool = False
    # Strike-distance evidence used by the final probability engine.
    # Synthetic benchmark fields are explicitly separate from official BRTI.
    strike_z_score: Optional[float] = None
    synthetic_benchmark_price: Optional[float] = None
    synthetic_benchmark_age_seconds: Optional[float] = None
    synthetic_benchmark_used: bool = False
    # Diagnostic family-level view; not yet an additional decision vote.
    evidence_families: Dict[str, EvidenceFamilySnapshot] = Field(default_factory=dict)

class WeaknessReport(BaseModel):
    weakness_score: float
    # Source-specific reliability estimates consumed by later arbitration.
    family_quality: Dict[str, float] = Field(default_factory=dict)
    flags: List[str] = Field(default_factory=list)
    absorption_detected: bool = False
    # Signed pressure-response divergence: +1 = sellers absorbed by bids
    # (bullish response); -1 = buyers absorbed by asks (bearish response).
    absorption_bias_score: float = 0.0
    volume_divergence: bool = False
    momentum_fading: bool = False
    feed_degraded: bool = False


class AbsorptionReversalReport(BaseModel):
    status: str = "INSUFFICIENT_HISTORY"
    classification: str = "INSUFFICIENT_HISTORY"
    directional_bias: Signal = Signal.WAIT
    reversal_signal: Signal = Signal.WAIT
    absorption_detected: bool = False
    reversal_watch: bool = False
    reversal_confirmed: bool = False
    strength: float = 0.0
    confidence: float = 0.0
    buy_volume_15s: float = 0.0
    sell_volume_15s: float = 0.0
    trade_count_15s: int = 0
    flow_dominance: float = 0.0
    trade_sample_quality: float = 0.0
    price_return_bps: Optional[float] = None
    prior_price_return_bps: Optional[float] = None
    aligned_response_bps: Optional[float] = None
    rationale: str = "Waiting for sufficient aligned trade-flow and price history."


class SettlementWinRadarReport(BaseModel):
    status: str = "WAITING_FOR_OFFICIAL_BRTI"
    signal: Signal = Signal.WAIT
    up_probability: float = 0.5
    down_probability: float = 0.5
    confidence: float = 0.0
    brti_price: Optional[float] = None
    strike_price: Optional[float] = None
    distance_from_strike: Optional[float] = None
    distance_bps: Optional[float] = None
    expected_remaining_move: Optional[float] = None
    settlement_cushion_ratio: Optional[float] = None
    lead_strength: str = "UNAVAILABLE"
    z_score: Optional[float] = None
    seconds_remaining: Optional[float] = None
    trend_15s_bps: Optional[float] = None
    trend_60s_bps: Optional[float] = None
    evidence_quality: float = 0.0
    observation_count: int = 0
    observation_span_seconds: float = 0.0
    rationale: str = "Waiting for official BRTI observations."

class StructureHoldReport(BaseModel):
    """Live hold/failure assessment from the official active-contract BRTI path."""
    status: str = "BUILDING_HISTORY"
    state: str = "UNCERTAIN"
    signal: Signal = Signal.WAIT
    score: float = 0.0
    quality: float = 0.0
    trend_15s_bps: Optional[float] = None
    trend_60s_bps: Optional[float] = None
    higher_high: bool = False
    higher_low: bool = False
    lower_high: bool = False
    lower_low: bool = False
    break_up_confirmed: bool = False
    break_down_confirmed: bool = False
    observation_count: int = 0
    observation_span_seconds: float = 0.0
    rationale: str = "Waiting for enough fresh official BRTI structure history."


class RadarLeadershipReport(BaseModel):
    status: str = "INSUFFICIENT_HISTORY"
    dominant_aggressor: Signal = Signal.WAIT
    # Stable, contract-scoped display values are distinct from the raw rolling read.
    provisional_leader: Signal = Signal.WAIT
    leadership_state: str = "NO_CLEAR_LEADER"
    provisional_quality: float = 0.0
    raw_provisional_leader: Signal = Signal.WAIT
    raw_leadership_state: str = "NO_CLEAR_LEADER"
    provisional_candidate: Signal = Signal.WAIT
    provisional_stability_state: str = "NO_CLEAR_LEADER"
    provisional_candidate_seconds: float = 0.0
    effective_control: Signal = Signal.WAIT
    raw_effective_control: Signal = Signal.WAIT
    raw_control_margin: float = 0.0
    control_candidate: Signal = Signal.WAIT
    control_stability_state: str = "WAIT_MARGIN_OR_CONFLICT"
    control_candidate_seconds: float = 0.0
    up_control_score: float = 0.0
    down_control_score: float = 0.0
    # Signed, smoothed margin aligned to effective_control; zero while control is withheld.
    control_margin: float = 0.0
    absorption_state: str = "UNKNOWN"
    reversal_confirmed: bool = False
    evidence_quality: float = 0.0
    # Kalshi YES is the market-implied UP probability for this BTC-above-strike contract.
    # It is descriptive external context only. FinalDecisionEngine may display
    # agreement/disagreement but must never use this quote to create, veto, or
    # rewrite SATSIGNAL's evidence-driven directional forecast.
    kalshi_market_status: str = "UNAVAILABLE"
    kalshi_market_signal: Signal = Signal.WAIT
    kalshi_yes_probability: Optional[float] = None
    kalshi_quote_spread: Optional[float] = None
    # Cross-venue pressure is a one-vote-per-venue median consensus, never a
    # sum of raw venue volumes.
    cross_venue_status: str = "UNAVAILABLE"
    cross_venue_signal: Signal = Signal.WAIT
    cross_venue_venue_count: int = 0
    cross_venue_agreement_ratio: float = 0.0
    cross_venue_median_delta_ratio: Optional[float] = None
    cross_venue_sources: List[str] = Field(default_factory=list)
    # Diagnostic family breakdown. Correlated inputs are grouped; this is not a new decision vote.
    evidence_families: Dict[str, dict] = Field(default_factory=dict)
    absorption_adjustment: float = 0.0
    rationale: str = "Waiting for sufficient flow and price-response evidence."

class RegimeReport(BaseModel):
    regime: MarketRegime
    volatility_percentile: float
    chop_index: float
    min_confidence_required: float
    explanation: str
    # Source-specific reliability carried forward from Engine B; descriptive only.
    family_quality: Dict[str, float] = Field(default_factory=dict)

class EarlyPredictionReport(BaseModel):
    active_window: bool
    signal: Signal
    confidence: float
    up_prob: float
    down_prob: float
    rationale: str

class FinalDecisionReport(BaseModel):
    # Actionable verdict after all controls; may remain WAIT during a conflict.
    signal: Signal
    # Probability-qualified forecast direction before actionability controls.
    directional_signal: Signal = Signal.WAIT
    # Raw per-cycle model probabilities retained for calibration/diagnostics.
    raw_up_probability: Optional[float] = None
    raw_down_probability: Optional[float] = None
    # Probability after evidence shrinkage but before historical calibration.
    pre_calibration_up_probability: Optional[float] = None
    # Temporally smoothed probabilities drive the stable dashboard presentation.
    stability_status: str = "UNINITIALIZED"
    stability_candidate_seconds: float = 0.0
    # Display-only smoothed values; never feed checkpoint or official-lock logic.
    stability_signal: Signal = Signal.WAIT
    stability_up_probability: Optional[float] = None
    stability_down_probability: Optional[float] = None
    stability_confidence: Optional[float] = None
    confidence: float
    up_probability: float
    down_probability: float
    agreement_status: str
    agreement_details: List[str] = Field(default_factory=list)
    # True only when the strict OFFICIAL_BRTI Engine-F + Settlement-Radar
    # arbitration path resolved a spot/BRTI cross-strike disagreement.
    benchmark_override: bool = False
    rationale: str

class ForecastReport(BaseModel):
    # signal is the externally actionable, arbitrated verdict; model_signal
    # preserves Engine F's unfiltered research vote for diagnostics.
    signal: Signal = Signal.WAIT
    model_signal: Optional[Signal] = None
    # True only when Engine F's own research evidence supports an immutable
    # research lock; this does not grant trade/actionability permission.
    research_eligible: bool = False
    research_mode: str = "UNAVAILABLE"
    confidence: float = 0.0
    up_probability: float = 0.5
    down_probability: float = 0.5
    pre_calibration_up_probability: Optional[float] = None
    rationale: str = "Forecast engine warming up"
    calibration_samples: int = 0
    locked: bool = False
    locked_signal: Optional[Signal] = None
    locked_at_iso: Optional[str] = None
    locked_confidence: Optional[float] = None
    lock_ticker: Optional[str] = None


class EngineStatusSummary(BaseModel):
    engine_a_evidence: dict
    engine_b_weakness: dict
    engine_c_regime: dict
    engine_d_early: dict
    engine_e_final: dict
    engine_f_forecast: dict = Field(default_factory=dict)

class PredictionRecord(BaseModel):
    id: Optional[int] = None
    is_official_lock: bool = True
    contract_ticker: str
    timestamp_iso: str
    epoch_ts: float
    strike_price: float
    btc_price_at_pred: float
    seconds_remaining: float
    main_signal: Signal
    early_signal: Signal
    final_signal: Signal
    confidence: float
    up_prob: float
    down_prob: float
    pre_calibration_up_prob: Optional[float] = None
    regime: MarketRegime
    brti_cohort: str = "UNKNOWN"
    brti_side_at_lock: Optional[str] = None
    spot_side_at_lock: Optional[str] = None
    settled: bool = False
    settlement_source: Optional[str] = None
    settlement_price: Optional[float] = None
    actual_outcome: Optional[str] = None
    final_won: Optional[bool] = None
    main_won: Optional[bool] = None
    early_won: Optional[bool] = None

class TradeRecord(BaseModel):
    id: Optional[int] = None
    mode: str
    contract_ticker: str
    timestamp_iso: str
    side: str
    contracts: int
    entry_price: float
    quote_source: str
    fee_paid: float
    fair_prob_at_entry: float
    net_edge: float
    status: str
    pnl_usd: float = 0.0
    notes: str = ""

class Scoreboard(BaseModel):
    total_predictions: int = 0
    pending_predictions: int = 0
    total_settled: int = 0
    verified_settled_predictions: int = 0
    unverified_settled_predictions: int = 0
    excluded_non_kalshi_ticker_predictions: int = 0
    final_scored: int = 0
    final_wins: int = 0
    final_losses: int = 0
    final_accuracy_pct: float = 0.0
    main_scored: int = 0
    main_wins: int = 0
    main_losses: int = 0
    main_accuracy_pct: float = 0.0
    early_scored: int = 0
    early_wins: int = 0
    early_losses: int = 0
    early_accuracy_pct: float = 0.0
    early_checkpoint_scored: int = 0
    early_checkpoint_wins: int = 0
    early_checkpoint_losses: int = 0
    early_checkpoint_accuracy_pct: float = 0.0
    forecast_scored: int = 0
    forecast_wins: int = 0
    forecast_losses: int = 0
    forecast_accuracy_pct: float = 0.0
    forecast_brti_scored: int = 0
    forecast_brti_wins: int = 0
    forecast_brti_losses: int = 0
    forecast_brti_accuracy_pct: float = 0.0
    forecast_tape_scored: int = 0
    forecast_tape_wins: int = 0
    forecast_tape_losses: int = 0
    forecast_tape_accuracy_pct: float = 0.0
    kalshi_market_scored: int = 0
    kalshi_market_wins: int = 0
    kalshi_market_losses: int = 0
    kalshi_market_accuracy_pct: float = 0.0
    brier_score: Optional[float] = None
    waits_issued: int = 0
    trading_mode: str = "paper"
    bankroll_usd: float = 1000.0
    realized_pnl_usd: float = 0.0
    total_trades: int = 0
    daily_loss_locked: bool = False

class CheckpointPrediction(BaseModel):
    id: int
    contract_ticker: str
    checkpoint_type: str
    timestamp_iso: str
    epoch_ts: float
    strike_price: float
    btc_price_at_pred: float
    seconds_remaining: float
    signal: Signal
    confidence: float
    up_prob: float
    down_prob: float
    status: str
    reference_signal: Optional[Signal] = None
    rationale: str = ""
    settled: bool = False
    settlement_source: Optional[str] = None
    settlement_price: Optional[float] = None
    actual_outcome: Optional[Signal] = None
    won: Optional[bool] = None
    payload: dict = Field(default_factory=dict)


class CheckpointScoreboard(BaseModel):
    checkpoint_type: str
    total: int = 0
    passes: int = 0
    pending: int = 0
    wins: int = 0
    losses: int = 0
    verified_scored: int = 0
    unverified_settled: int = 0
    accuracy_pct: Optional[float] = None
    brier_score: Optional[float] = None
    shadow_policy_observed: int = 0
    shadow_passes: int = 0
    shadow_eligible: int = 0
    shadow_pending: int = 0
    shadow_scored: int = 0
    shadow_wins: int = 0
    shadow_losses: int = 0
    shadow_accuracy_pct: Optional[float] = None
    shadow_coverage_pct: Optional[float] = None




class SettlementWinRadarIntelligenceReport(BaseModel):
    """Uncalibrated shadow evidence alignment; never a win probability."""
    status: str = "WAITING_FOR_BASELINE"
    signal: Signal = Signal.WAIT
    up_alignment: float = 0.5
    down_alignment: float = 0.5
    signed_alignment: float = 0.0
    qualified_sources: int = 0
    up_votes: int = 0
    down_votes: int = 0
    directional_conflict: bool = False
    high_chop: bool = False
    chop_index: float = 0.0
    reversal_risk: bool = False
    reversal_confirmed: bool = False
    momentum_fading: bool = False
    volume_divergence: bool = False
    component_votes: Dict[str, str] = Field(default_factory=dict)
    ignored_sources: List[str] = Field(default_factory=list)
    rationale: str = "Waiting for a valid official-BRTI baseline."

class EarlyDirectionPersistenceReport(BaseModel):
    """Research-only assessment of whether the first qualified early signal persists."""
    contract_ticker: str = ""
    original_signal: Signal = Signal.WAIT
    status: str = "WAIT"
    persistence_score: Optional[float] = None
    evidence_coverage: float = 0.0
    observations: int = 0
    seconds_since_first_signal: float = 0.0
    opposing_seconds: float = 0.0
    seconds_remaining: float = 0.0
    rationale: str = "Waiting for the first qualified early UP/DOWN direction."


class DashboardSnapshot(BaseModel):
    server_time_iso: str
    contract: ContractInfo
    feeds: List[FeedStatus]
    evidence: EvidenceMetrics
    weakness: WeaknessReport
    regime: RegimeReport
    early: EarlyPredictionReport
    final: FinalDecisionReport
    engines: EngineStatusSummary
    forecast: ForecastReport = Field(default_factory=ForecastReport)
    absorption_reversal: AbsorptionReversalReport = Field(default_factory=AbsorptionReversalReport)
    radar_leadership: RadarLeadershipReport = Field(default_factory=RadarLeadershipReport)
    settlement_win_radar: SettlementWinRadarReport = Field(default_factory=SettlementWinRadarReport)
    settlement_win_radar_intelligence: SettlementWinRadarIntelligenceReport = Field(default_factory=SettlementWinRadarIntelligenceReport)
    structure_hold: StructureHoldReport = Field(default_factory=StructureHoldReport)
    early_direction_persistence: EarlyDirectionPersistenceReport = Field(default_factory=EarlyDirectionPersistenceReport)
    checkpoint_predictions: List[CheckpointPrediction] = Field(default_factory=list)
    checkpoint_scoreboard: List[CheckpointScoreboard] = Field(default_factory=list)
    scoreboard: Scoreboard
    recent_predictions: List[PredictionRecord]
    recent_trades: List[TradeRecord]
