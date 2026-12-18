import math
from typing import List, Optional, Tuple
import numpy as np
from app.probability import normal_cdf
from app.config import settings
from app.intelligence import (
    build_evidence_family, clamp_quality, direction_from_probability,
    direction_from_score, is_usable_evidence_family, opposes,
)
from app.models import StructureHoldReport, ContractInfo, EarlyPredictionReport, EvidenceMetrics, FinalDecisionReport, ForecastReport, MarketRegime, RadarLeadershipReport, RegimeReport, SettlementWinRadarReport, Signal, WeaknessReport
from app.radar_stability import RadarLeadershipStabilityFilter

class EvidenceEngine:
    def analyze(self, now: float, live_price: float, contract: ContractInfo, trades: List[Tuple[float, float, float, bool]], bars_1s: List[Tuple[int, float, float]], bids: List[Tuple[float, float]], asks: List[Tuple[float, float]], official_brti_price: Optional[float] = None, official_brti_age_sec: Optional[float] = None, synthetic_benchmark_price: Optional[float] = None, synthetic_benchmark_age_sec: Optional[float] = None, synthetic_benchmark_eligible: bool = False, cvd_history_complete: bool = False, trade_flow_history_complete: Optional[bool] = None, book_age_sec: Optional[float] = None, book_source_matches: bool = True) -> EvidenceMetrics:
        dist = live_price - contract.strike_price
        dist_pct = (dist / contract.strike_price * 100.0) if contract.strike_price > 0 else 0.0
        # Aggregate the active-contract, 10-minute, and 60-second windows in
        # one pass. The hub retains up to 50,000 trades; repeated list
        # comprehensions here made every one-second cycle scan that buffer
        # several times and allocated multiple temporary lists.
        recent_trade_count = 0
        recent_buy_volume = 0.0
        recent_sell_volume = 0.0
        recent_first_ts = None
        recent_last_ts = None
        contract_cvd = 0.0
        contract_total_volume = 0.0
        ten_minute_volume = 0.0
        ten_minute_first_ts = None
        cutoff_60s = now - 60.0
        cutoff_10m = now - 600.0
        for trade in trades:
            trade_ts, _trade_price, trade_volume, is_sell = trade
            if trade_ts < contract.open_timestamp or trade_ts > now:
                continue
            contract_total_volume += trade_volume
            contract_cvd += -trade_volume if is_sell else trade_volume
            if trade_ts >= cutoff_10m:
                ten_minute_volume += trade_volume
                if ten_minute_first_ts is None or trade_ts < ten_minute_first_ts:
                    ten_minute_first_ts = trade_ts
            if trade_ts >= cutoff_60s:
                recent_trade_count += 1
                if is_sell:
                    recent_sell_volume += trade_volume
                else:
                    recent_buy_volume += trade_volume
                if recent_first_ts is None or trade_ts < recent_first_ts:
                    recent_first_ts = trade_ts
                if recent_last_ts is None or trade_ts > recent_last_ts:
                    recent_last_ts = trade_ts

        buy_vol_60s = recent_buy_volume
        sell_vol_60s = recent_sell_volume
        tot_vol_60s = buy_vol_60s + sell_vol_60s
        trade_count_60s = recent_trade_count
        buy_pct, sell_pct = (round((buy_vol_60s / tot_vol_60s) * 100.0, 1), round((sell_vol_60s / tot_vol_60s) * 100.0, 1)) if tot_vol_60s > 0 else (50.0, 50.0)
        # Do not let one print create a 100% buy/sell "signal". Pressure is
        # fully weighted only after both a minimum trade count and volume have
        # been observed in the active contract's trailing 60-second window.
        count_quality = min(1.0, trade_count_60s / 5.0)
        volume_quality = min(1.0, tot_vol_60s / 0.05) if tot_vol_60s > 0 else 0.0
        flow_sample_quality = round(count_quality * volume_quality, 3)
        # Production orchestration supplies a sequence-verified flag. When the
        # active feed cannot prove a complete trailing window (e.g. Coinbase
        # fallback without heartbeat/backfill, startup, reconnect, or sequence
        # gap), retain observed prints with capped, coverage-adjusted weight;
        # integrity remains unverified and cannot qualify a full-window read.
        if trade_flow_history_complete is False:
            # A sequence gap means this is not a verified complete 60-second
            # window, but it does not make every observed trade disappear.
            # Retain a capped, coverage-adjusted research weight while keeping
            # the integrity flag separate for actionability and disclosure.
            observed_span = (
                recent_last_ts - recent_first_ts
                if recent_trade_count >= 2 and recent_first_ts is not None and recent_last_ts is not None
                else 0.0
            )
            observed_coverage = float(np.clip(observed_span / 60.0, 0.0, 1.0))
            partial_integrity_factor = 0.50 * observed_coverage
            flow_sample_quality = round(flow_sample_quality * partial_integrity_factor, 3)
        delta_60s = round(buy_vol_60s - sell_vol_60s, 4)
        # Full-contract CVD remains diagnostic unless stream continuity is verified.
        cvd = contract_cvd
        cvd_bias_score = (
            math.tanh((cvd / contract_total_volume) * 2.0)
            if cvd_history_complete and contract_total_volume > 0 else 0.0
        )
        # Normalize volume against observed active-contract history, not a
        # fixed ten-minute denominator during startup.
        if ten_minute_first_ts is not None:
            observed_seconds = min(600.0, now - ten_minute_first_ts)
            avg_1m_vol = (
                ten_minute_volume / (observed_seconds / 60.0)
                if observed_seconds >= 60.0 else 0.0
            )
        else:
            avg_1m_vol = 0.0
        vol_ratio = round(tot_vol_60s / avg_1m_vol, 2) if avg_1m_vol > 1e-6 else 1.0
        bid_depth, ask_depth = sum(q for _, q in bids[:10]), sum(q for _, q in asks[:10])
        obi = (bid_depth - ask_depth) / (bid_depth + ask_depth) if (bid_depth + ask_depth) > 0 else 0.0
        all_sizes = [q for _, q in bids[:10]] + [q for _, q in asks[:10]]
        med_sz = float(np.median(all_sizes)) if all_sizes else 0.0
        large_bids = sum(q for _, q in bids[:10] if med_sz > 0 and q >= 2.5 * med_sz)
        large_asks = sum(q for _, q in asks[:10] if med_sz > 0 and q >= 2.5 * med_sz)
        large_bias = (large_bids - large_asks) / (large_bids + large_asks) if (large_bids + large_asks) > 0 else 0.0
        # Only recent, source-observed bars may influence short-horizon signals.
        # Rebuild a one-second time series so sparse trade bars do not make
        # "last 30 observations" silently mean an arbitrary number of seconds.
        valid_bars = [b for b in bars_1s if contract.open_timestamp <= b[0] and now - 300.0 <= b[0] <= now]
        prices = self._resample_prices_to_seconds(valid_bars, now, live_price)
        # Do not scale a 10-second move as if it were a 30s or 120s move.
        # Each horizon must have enough actual, timestamped trade bars.
        observed_30 = sorted({int(b[0]) for b in valid_bars if now - 30.0 <= b[0] <= now})
        observed_60 = sorted({int(b[0]) for b in valid_bars if now - 60.0 <= b[0] <= now})
        observed_120 = sorted({int(b[0]) for b in valid_bars if now - 120.0 <= b[0] <= now})
        observed_30s, observed_60s, observed_120s = len(observed_30), len(observed_60), len(observed_120)
        span_30s = float(observed_30[-1] - observed_30[0]) if observed_30s >= 2 else 0.0
        span_60s = float(observed_60[-1] - observed_60[0]) if observed_60s >= 2 else 0.0
        span_120s = float(observed_120[-1] - observed_120[0]) if observed_120s >= 2 else 0.0
        latest_observation_age = float(now - max(observed_60)) if observed_60s else None
        recent_observation_present = (
            latest_observation_age is not None
            and 0.0 <= latest_observation_age <= settings.stale_feed_threshold_sec
        )
        momentum_30s_available = (
            len(prices) >= 30 and observed_30s >= 10
            and span_30s >= 20.0 and recent_observation_present
        )
        momentum_120s_available = (
            len(prices) >= 120 and observed_120s >= 30
            and span_120s >= 90.0 and recent_observation_present
        )
        structure_history_sufficient = (
            observed_60s >= 30 and span_60s >= 45.0 and recent_observation_present
        )
        p_30s = prices[-30] if momentum_30s_available else live_price
        p_120s = prices[-120] if momentum_120s_available else live_price
        ret_30s = (live_price - p_30s) / p_30s if momentum_30s_available and p_30s > 0 else 0.0
        ret_120s = (live_price - p_120s) / p_120s if momentum_120s_available and p_120s > 0 else 0.0
        mom_score = float(np.clip((ret_30s * 18000.0) + (ret_120s * 9000.0), -100.0, 100.0))

        # RSI and annualized volatility are unavailable until a real sample
        # exists. Never substitute a made-up neutral RSI or fixed 45% vol.
        rsi_history_sufficient = len(prices[-60:]) >= 15 and observed_60s >= 15 and span_60s >= 20.0 and recent_observation_present
        rsi_14 = self._compute_rsi(prices[-60:], period=14) if rsi_history_sufficient else None
        volatility_history_sufficient = len(prices) >= 60 and observed_60s >= 30 and span_60s >= 45.0 and recent_observation_present
        volatility_observed_bars = observed_60s
        ann_vol = self._compute_annualized_vol(prices[-60:]) if volatility_history_sufficient else 0.0
        structure = self._detect_structure(prices[-90:]) if structure_history_sufficient else "INSUFFICIENT_HISTORY"
        brti_age = official_brti_age_sec
        brti_valid = (
            official_brti_price is not None
            and math.isfinite(float(official_brti_price))
            and float(official_brti_price) > 0
            and brti_age is not None
            and math.isfinite(float(brti_age))
            and 0.0 <= float(brti_age) <= settings.stale_feed_threshold_sec
        )
        brti_distance = (float(official_brti_price) - contract.strike_price) if brti_valid else None
        brti_z = (
            self._strike_z_score(float(official_brti_price), contract.strike_price, contract.seconds_remaining, ann_vol)
            if brti_valid and volatility_history_sufficient and ann_vol > 0 else None
        )
        synthetic_age = synthetic_benchmark_age_sec
        synthetic_valid = (
            synthetic_benchmark_eligible
            and synthetic_benchmark_price is not None
            and math.isfinite(float(synthetic_benchmark_price))
            and float(synthetic_benchmark_price) > 0
            and synthetic_age is not None
            and math.isfinite(float(synthetic_age))
            and 0.0 <= float(synthetic_age) <= 5.0
        )
        # Official CF Benchmarks BRTI is the authoritative strike-distance
        # reference. Spot, synthetic venues, and their order flow remain
        # independent observers; none may replace BRTI when it is unavailable.
        strike_z = brti_z if brti_z is not None else None
        brti_spread_bps = (
            ((float(official_brti_price) - live_price) / live_price) * 10000.0
            if brti_valid and live_price > 0 else None
        )
        brti_conflict = bool(
            brti_valid
            and dist * float(brti_distance) < 0
            and abs(dist / contract.strike_price * 10000.0) >= 0.5
            and abs(float(brti_distance) / contract.strike_price * 10000.0) >= 0.5
        )
        # Build the normalized family observations first. Engine A's composite
        # score is derived from these same family values that Engine D consumes;
        # correlated tape, liquidity, and price-response measurements therefore
        # cannot acquire different weights in the two engines.
        structure_component = (
            1.0 if structure == "BULLISH_HH_HL"
            else -1.0 if structure == "BEARISH_LH_LL" else 0.0
        )
        flow_pressure = (buy_pct - sell_pct) / 100.0
        flow_cvd_component = cvd_bias_score if cvd_history_complete else 0.0
        flow_score = 0.75 * flow_pressure + 0.25 * flow_cvd_component
        liquidity_score = 0.65 * obi + 0.35 * large_bias
        price_response_score = (
            0.80 * float(np.clip(mom_score / 100.0, -1.0, 1.0))
            + 0.20 * structure_component
        )
        flow_age_seconds = (
            now - recent_last_ts if recent_last_ts is not None else None
        )
        flow_family_quality = (
            flow_sample_quality * max(0.0, 1.0 - flow_age_seconds / 60.0)
            if flow_age_seconds is not None else 0.0
        )
        liquidity_family_quality = float(
            (bid_depth + ask_depth) > 0
            and book_source_matches
            and book_age_sec is not None
            and math.isfinite(float(book_age_sec))
            and 0.0 <= float(book_age_sec) <= settings.stale_feed_threshold_sec
        )
        price_response_quality = (
            1.0 if momentum_30s_available else (
                0.5 if (
                    structure_history_sufficient
                    and latest_observation_age is not None
                    and 0.0 <= latest_observation_age <= settings.stale_feed_threshold_sec
                ) else 0.0
            )
        )
        # Keep the legacy 18-point Evidence threshold while deriving the score
        # from one contribution per family. Dividing this composite by 50 gives
        # Engine D's matching family logit before its absorption/weakness checks.
        raw_score = float(np.clip(
            40.0 * flow_score * flow_family_quality
            + 31.25 * price_response_score * price_response_quality
            + 25.0 * liquidity_score * liquidity_family_quality,
            -80.0, 80.0,
        ))
        sig = direction_from_score(raw_score, 18.0)
        settlement_score = math.tanh(float(strike_z)) if strike_z is not None else 0.0
        evidence_families = {
            "aggressive_flow": build_evidence_family(
                contract_ticker=contract.ticker, evaluated_at=now,
                age_seconds=flow_age_seconds,
                horizon_seconds=60.0, score=flow_score,
                quality=flow_family_quality,
                source="spot_trade_tape",
                independence_group="AGGRESSOR_FLOW",
                components=["buy_sell_pressure_60s", "trade_delta_60s"]
                + (["contract_cvd"] if cvd_history_complete else []),
            ),
            "passive_liquidity": build_evidence_family(
                contract_ticker=contract.ticker, evaluated_at=now,
                age_seconds=book_age_sec,
                horizon_seconds=0.0, score=liquidity_score,
                quality=liquidity_family_quality,
                source="spot_order_book",
                independence_group="RESTING_LIQUIDITY",
                components=["orderbook_imbalance", "large_order_bias"],
            ),
            "price_response": build_evidence_family(
                contract_ticker=contract.ticker, evaluated_at=now,
                age_seconds=latest_observation_age,
                horizon_seconds=120.0, score=price_response_score,
                quality=price_response_quality,
                source="active_contract_trade_bars",
                independence_group="PRICE_RESPONSE",
                components=["momentum_30s", "momentum_120s", "price_structure"],
            ),
            "official_settlement_location": build_evidence_family(
                contract_ticker=contract.ticker, evaluated_at=now,
                age_seconds=brti_age if brti_valid else None,
                horizon_seconds=max(0.0, contract.seconds_remaining),
                score=settlement_score,
                quality=1.0 if (brti_valid and volatility_history_sufficient) else (
                    0.5 if brti_valid else 0.0
                ),
                source="CF_BENCHMARKS_BRTI",
                independence_group="OFFICIAL_SETTLEMENT_REFERENCE",
                components=["official_brti_vs_kalshi_strike", "observed_volatility"],
            ),
        }
        return EvidenceMetrics(live_price=round(live_price, 2), distance_from_strike=round(dist, 2), distance_pct=round(dist_pct, 4), buying_pressure_pct=buy_pct, selling_pressure_pct=sell_pct, trade_delta_60s=delta_60s, cvd_contract=round(cvd, 4), cvd_bias_score=round(cvd_bias_score, 4), volume_ratio=vol_ratio, momentum_score=round(mom_score, 1), rsi_14=round(rsi_14, 1) if rsi_14 is not None else None, volatility_annualized=ann_vol, orderbook_imbalance=round(obi, 3), large_order_bias=round(large_bias, 3), structure_bias=structure, raw_score=round(raw_score, 1), signal=sig, trade_count_60s=trade_count_60s, trade_volume_60s=round(tot_vol_60s, 4), flow_sample_quality=flow_sample_quality, trade_flow_history_complete=bool(trade_flow_history_complete), cvd_contract_complete=bool(cvd_history_complete), rsi_history_sufficient=rsi_history_sufficient, volatility_history_sufficient=volatility_history_sufficient, volatility_observed_bars=volatility_observed_bars, volatility_observed_span_seconds=span_60s, momentum_30s_available=momentum_30s_available, momentum_120s_available=momentum_120s_available, structure_history_sufficient=structure_history_sufficient, official_brti_price=round(float(official_brti_price), 2) if brti_valid else None, official_brti_age_seconds=round(float(brti_age), 3) if brti_valid else None, brti_distance_from_strike=round(float(brti_distance), 2) if brti_valid else None, brti_spot_spread_bps=round(brti_spread_bps, 3) if brti_spread_bps is not None else None, brti_conflict=brti_conflict, strike_z_score=round(strike_z, 6) if strike_z is not None else None, synthetic_benchmark_price=round(float(synthetic_benchmark_price), 2) if synthetic_valid else None, synthetic_benchmark_age_seconds=round(float(synthetic_age), 3) if synthetic_valid else None, synthetic_benchmark_used=synthetic_valid, evidence_families=evidence_families)

    @staticmethod
    def _resample_prices_to_seconds(
        bars: List[Tuple[int, float, float]], now: float, live_price: float
    ) -> List[float]:
        """Return at most 301 one-second prices, carrying the last observed trade forward."""
        end_sec = int(now)
        start_sec = max(end_sec - 300, min((int(bar[0]) for bar in bars), default=end_sec))
        observed = {}
        for ts, price, _volume in bars:
            sec, value = int(ts), float(price)
            if start_sec <= sec <= end_sec and math.isfinite(value) and value > 0:
                observed[sec] = value
        observed[end_sec] = float(live_price)
        result = []
        last_price = float(live_price)
        for sec in range(start_sec, end_sec + 1):
            if sec in observed:
                last_price = observed[sec]
            result.append(last_price)
        return result

    @staticmethod
    def _compute_rsi(prices: List[float], period: int = 14) -> Optional[float]:
        if len(prices) < period + 1: return None
        deltas = np.diff(prices)
        avg_gain = float(np.mean(np.where(deltas > 0, deltas, 0.0)[-period:]))
        avg_loss = float(np.mean(np.where(deltas < 0, -deltas, 0.0)[-period:]))
        if avg_loss == 0: return 100.0 if avg_gain > 0 else 50.0
        return 100.0 - (100.0 / (1.0 + (avg_gain / avg_loss)))

    @staticmethod
    def _compute_annualized_vol(prices: List[float]) -> float:
        if len(prices) < 10: return 0.0
        arr = np.array(prices, dtype=float)
        log_rets = np.diff(np.log(arr[arr > 0]))
        if len(log_rets) < 5: return 0.0
        # Do not impose a synthetic volatility floor. A zero-variance observed
        # sample is not enough to estimate a directional strike probability.
        measured = float(np.std(log_rets)) * math.sqrt(365.25 * 86400.0)
        return float(np.clip(measured, 0.0, 2.50))

    @staticmethod
    def _detect_structure(prices: List[float]) -> str:
        if len(prices) < 30: return "COMPRESSION"
        third = len(prices) // 3
        p1, p2, p3 = prices[:third], prices[third:2*third], prices[2*third:]
        # A higher-high/higher-low trend must progress across all three
        # segments. Comparing only the first and last lows/highs can label a
        # lower low or a higher high as a valid trend continuation.
        if max(p3) > max(p2) > max(p1) and min(p3) > min(p2) > min(p1):
            return "BULLISH_HH_HL"
        if min(p3) < min(p2) < min(p1) and max(p3) < max(p2) < max(p1):
            return "BEARISH_LH_LL"
        return "COMPRESSION"

    @staticmethod
    def _strike_z_score(spot: float, strike: float, secs_rem: float, ann_vol: float) -> float:
        if strike <= 0 or spot <= 0: return 0.0
        denom = ann_vol * math.sqrt(max(secs_rem, 5.0) / (365.25 * 86400.0))
        return (math.log(spot / strike) / denom) if denom > 1e-8 else 0.0

class WeaknessEngine:
    def analyze(
        self,
        ev: EvidenceMetrics,
        spot_age_sec: Optional[float],
        book_age_sec: Optional[float] = None,
        book_source_matches: bool = True,
        require_official_brti: bool = False,
    ) -> WeaknessReport:
        flags, penalty, absorption, absorption_bias, vol_div, mom_fade, feed_bad = [], 0.0, False, 0.0, False, False, False
        if spot_age_sec is None or not 0.0 <= spot_age_sec <= settings.stale_feed_threshold_sec:
            feed_bad = True; penalty += 50.0; flags.append(f"Delayed, future-dated, or missing spot feed ({spot_age_sec}s age)")
        if not book_source_matches:
            feed_bad = True; penalty += 25.0; flags.append("Order-book source does not match the active spot feed")
        elif book_age_sec is None or not 0.0 <= book_age_sec <= settings.stale_feed_threshold_sec:
            feed_bad = True; penalty += 25.0; flags.append(f"Delayed, future-dated, or missing order-book feed ({book_age_sec}s age)")
        brti_age = ev.official_brti_age_seconds
        brti_valid = (
            ev.official_brti_price is not None
            and math.isfinite(float(ev.official_brti_price))
            and float(ev.official_brti_price) > 0
            and brti_age is not None
            and math.isfinite(float(brti_age))
            and 0.0 <= float(brti_age) <= settings.stale_feed_threshold_sec
        )
        if require_official_brti and not brti_valid:
            feed_bad = True
            penalty += 50.0
            flags.append("Official CF Benchmarks BRTI is stale or unavailable; no substitute feed is permitted")
        if not ev.cvd_contract_complete:
            flags.append("Contract CVD history is partial; cumulative flow is diagnostic only")
        if clamp_quality(ev.flow_sample_quality) < 0.5:
            penalty += 12.0
            flags.append(
                f"Low trade-flow sample quality ({ev.trade_count_60s} trades / "
                f"{ev.trade_volume_60s:.4f} BTC in 60s); buy/sell pressure is underweighted"
            )
        if ev.brti_conflict:
            penalty += 20.0; flags.append("Official BRTI and spot are on opposite sides of the Kalshi strike")
        # Treat pressure/price divergence as an absorption proxy only when
        # both the trade sample and short-horizon price history are adequate.
        # The signed bias records the direction of the passive side absorbing
        # aggressive flow; it is not inferred from a single large print.
        absorption_sample_valid = (
            ev.flow_sample_quality >= 0.4
            and ev.momentum_30s_available
            and ev.trade_count_60s >= 5
            and ev.trade_volume_60s >= 0.05
        )
        if absorption_sample_valid and ev.buying_pressure_pct >= 62.0 and ev.momentum_score <= -10.0:
            absorption = True
            absorption_bias = -1.0
            penalty += 25.0
            flags.append("Bearish absorption proxy: aggressive buying is failing to lift price")
        elif absorption_sample_valid and ev.selling_pressure_pct >= 62.0 and ev.momentum_score >= 10.0:
            absorption = True
            absorption_bias = 1.0
            penalty += 25.0
            flags.append("Bullish absorption proxy: aggressive selling is failing to push price lower")
        if abs(ev.momentum_score) > 30.0 and ev.volume_ratio < 0.65:
            vol_div = True; penalty += 20.0; flags.append(f"Low-volume drift ({ev.volume_ratio}x baseline volume)")
        if (ev.orderbook_imbalance > 0.35 and ev.trade_delta_60s < -0.5) or (ev.orderbook_imbalance < -0.35 and ev.trade_delta_60s > 0.5):
            penalty += 18.0; flags.append("Book-to-tape conflict (resting depth opposes aggressive trades)")
        if ev.rsi_14 is not None and ((ev.rsi_14 >= 78.0 and ev.momentum_score > 0) or (ev.rsi_14 <= 22.0 and ev.momentum_score < 0)):
            mom_fade = True; penalty += 15.0; flags.append(f"Extreme RSI ({ev.rsi_14}) exhaustion risk")
        if not ev.volatility_history_sufficient:
            flags.append("Insufficient observed active-contract history for volatility/strike-probability estimation")
        if 46.0 <= ev.buying_pressure_pct <= 54.0 and abs(ev.momentum_score) < 12.0:
            penalty += 15.0; flags.append("Balanced/indecisive order flow")
        # Preserve source-specific reliability separately from the aggregate
        # weakness penalty. This is descriptive metadata for later arbitration,
        # not an extra directional vote or a new veto.
        family_quality = {
            name: clamp_quality(snapshot.quality)
            for name, snapshot in ev.evidence_families.items()
        }
        if "aggressive_flow" in family_quality:
            family_quality["aggressive_flow"] = min(
                family_quality["aggressive_flow"],
                clamp_quality(ev.flow_sample_quality),
            )
        if "passive_liquidity" in family_quality and (
            not book_source_matches
            or book_age_sec is None
            or not math.isfinite(float(book_age_sec))
            or not 0.0 <= float(book_age_sec) <= settings.stale_feed_threshold_sec
        ):
            family_quality["passive_liquidity"] = 0.0
        if "price_response" in family_quality and not (
            ev.momentum_30s_available or ev.structure_history_sufficient
        ):
            family_quality["price_response"] = 0.0
        if "official_settlement_location" in family_quality and not brti_valid:
            family_quality["official_settlement_location"] = 0.0
        return WeaknessReport(weakness_score=round(min(100.0, penalty), 1), flags=flags, absorption_detected=absorption, absorption_bias_score=absorption_bias, volume_divergence=vol_div, momentum_fading=mom_fade, feed_degraded=feed_bad, family_quality=family_quality)


class AbsorptionReversalEngine:
    """Research-only detector for aggressive flow that fails to move price.

    The detector uses timestamped aggressor trades and observed spot-price bars.
    It does not consume order-book imbalance, does not modify WeaknessEngine,
    and never emits an actionable trading decision.
    """

    WINDOW_SECONDS = 15.0
    MIN_TRADES = 6
    MIN_VOLUME_BTC = 0.03
    MIN_TRADE_SPAN_SECONDS = 5.0
    MIN_PRICE_BARS = 8
    MIN_PRICE_SPAN_SECONDS = 7.0
    MIN_FLOW_DOMINANCE = 0.35
    MAX_ALIGNED_RESPONSE_BPS = 0.8
    MIN_PRIOR_TREND_BPS = 1.0
    MIN_ADVERSE_MOVE_BPS = 0.5

    @staticmethod
    def _return_bps(samples: List[Tuple[int, float, float]]) -> Optional[float]:
        if len(samples) < AbsorptionReversalEngine.MIN_PRICE_BARS:
            return None
        ordered = sorted(samples, key=lambda item: item[0])
        span = float(ordered[-1][0] - ordered[0][0])
        first, last = float(ordered[0][1]), float(ordered[-1][1])
        if (
            span < AbsorptionReversalEngine.MIN_PRICE_SPAN_SECONDS
            or not math.isfinite(first) or not math.isfinite(last)
            or first <= 0 or last <= 0
        ):
            return None
        return ((last - first) / first) * 10000.0

    @staticmethod
    def _empty(
        status: str,
        classification: str,
        rationale: str,
    ) -> "AbsorptionReversalReport":
        from app.models import AbsorptionReversalReport
        return AbsorptionReversalReport(
            status=status,
            classification=classification,
            rationale=rationale,
        )

    def analyze(
        self,
        now: float,
        contract: ContractInfo,
        trades: List[Tuple[float, float, float, bool]],
        bars_1s: List[Tuple[int, float, float]],
        spot_age_sec: Optional[float],
    ) -> "AbsorptionReversalReport":
        from app.models import AbsorptionReversalReport

        if (
            not contract.is_official_kalshi
            or contract.strike_source != "KALSHI_OFFICIAL"
        ):
            return self._empty(
                "BLOCKED_NON_OFFICIAL_CONTRACT",
                "NOT_AVAILABLE",
                "Absorption/reversal research is recorded only against an official Kalshi BTC 15-minute contract.",
            )

        if (
            spot_age_sec is None
            or not math.isfinite(float(spot_age_sec))
            or not 0.0 <= float(spot_age_sec) <= settings.stale_feed_threshold_sec
        ):
            return self._empty(
                "STALE_INPUTS",
                "NOT_AVAILABLE",
                "Spot input is stale or unavailable; no absorption or reversal inference is made.",
            )

        window_start = now - self.WINDOW_SECONDS
        prior_start = now - (2.0 * self.WINDOW_SECONDS)
        valid_trades = []
        for trade in trades:
            try:
                ts, _price, volume, buyer_is_maker = trade
                ts, volume = float(ts), float(volume)
                # Trade-side polarity must be explicit. Coercing None, strings,
                # or integers with bool() can silently turn unknown feed data
                # into aggressive buying/selling and corrupt absorption labels.
                if not isinstance(buyer_is_maker, bool):
                    continue
                if (
                    contract.open_timestamp <= ts <= now
                    and window_start <= ts <= now
                    and math.isfinite(ts) and math.isfinite(volume)
                    and volume > 0
                ):
                    valid_trades.append((ts, volume, buyer_is_maker))
            except (TypeError, ValueError, IndexError, OverflowError):
                continue

        valid_bars = []
        for bar in bars_1s:
            try:
                ts, price, volume = bar
                ts, price = int(ts), float(price)
                if (
                    contract.open_timestamp <= ts <= now
                    and prior_start <= ts <= now
                    and math.isfinite(price) and price > 0
                ):
                    valid_bars.append((ts, price, float(volume)))
            except (TypeError, ValueError, IndexError, OverflowError):
                continue

        recent_bars = [bar for bar in valid_bars if bar[0] >= window_start]
        prior_bars = [bar for bar in valid_bars if prior_start <= bar[0] < window_start]
        recent_return = self._return_bps(recent_bars)
        prior_return = self._return_bps(prior_bars)

        trade_count = len(valid_trades)
        buy_volume = sum(volume for _ts, volume, buyer_is_maker in valid_trades if not buyer_is_maker)
        sell_volume = sum(volume for _ts, volume, buyer_is_maker in valid_trades if buyer_is_maker)
        total_volume = buy_volume + sell_volume
        trade_span = (
            max(item[0] for item in valid_trades) - min(item[0] for item in valid_trades)
            if trade_count >= 2 else 0.0
        )
        latest_bar_age = now - max((bar[0] for bar in recent_bars), default=-math.inf)

        if latest_bar_age < 0 or latest_bar_age > settings.stale_feed_threshold_sec:
            return self._empty(
                "STALE_INPUTS",
                "NOT_AVAILABLE",
                "The latest observed price bar is stale; no absorption or reversal inference is made.",
            )

        if (
            trade_count < self.MIN_TRADES
            or total_volume < self.MIN_VOLUME_BTC
            or trade_span < self.MIN_TRADE_SPAN_SECONDS
            or recent_return is None
            or prior_return is None
        ):
            return AbsorptionReversalReport(
                status="INSUFFICIENT_HISTORY",
                classification="INSUFFICIENT_HISTORY",
                buy_volume_15s=round(buy_volume, 6),
                sell_volume_15s=round(sell_volume, 6),
                trade_count_15s=trade_count,
                price_return_bps=None if recent_return is None else round(recent_return, 4),
                prior_price_return_bps=None if prior_return is None else round(prior_return, 4),
                rationale=(
                    "Insufficient aligned 15-second trade and price history. "
                    "The detector requires adequate aggressor volume, trade coverage, "
                    "and observed price bars in both the current and preceding windows."
                ),
            )

        dominance = abs(buy_volume - sell_volume) / total_volume if total_volume > 0 else 0.0
        flow_signal = direction_from_score(buy_volume - sell_volume, 1e-12)
        flow_direction = 1 if flow_signal == Signal.UP else -1 if flow_signal == Signal.DOWN else 0
        trade_quality = min(1.0, trade_count / 12.0)
        volume_quality = min(1.0, total_volume / 0.06)
        trade_coverage = min(1.0, trade_span / 10.0)
        price_coverage = min(1.0, len(recent_bars) / 12.0) * min(1.0, len(prior_bars) / 12.0)
        sample_quality = float(np.clip(
            trade_quality * volume_quality * trade_coverage * price_coverage,
            0.0, 1.0,
        ))

        if flow_direction == 0 or dominance < self.MIN_FLOW_DOMINANCE:
            return AbsorptionReversalReport(
                status="READY",
                classification="BALANCED_FLOW",
                buy_volume_15s=round(buy_volume, 6),
                sell_volume_15s=round(sell_volume, 6),
                trade_count_15s=trade_count,
                flow_dominance=round(dominance, 4),
                trade_sample_quality=round(sample_quality, 4),
                price_return_bps=round(recent_return, 4),
                prior_price_return_bps=round(prior_return, 4),
                rationale="No sufficiently dominant aggressive side; order-book changes alone are not treated as absorption.",
            )

        aligned_response = flow_direction * recent_return
        if aligned_response > self.MAX_ALIGNED_RESPONSE_BPS:
            return AbsorptionReversalReport(
                status="READY",
                classification="FLOW_ALIGNED",
                buy_volume_15s=round(buy_volume, 6),
                sell_volume_15s=round(sell_volume, 6),
                trade_count_15s=trade_count,
                flow_dominance=round(dominance, 4),
                trade_sample_quality=round(sample_quality, 4),
                price_return_bps=round(recent_return, 4),
                prior_price_return_bps=round(prior_return, 4),
                aligned_response_bps=round(aligned_response, 4),
                rationale="Aggressive trade flow and observed price response are moving in the same direction; absorption is not detected.",
            )

        absorption_signal = Signal.DOWN if flow_direction > 0 else Signal.UP
        resistance = float(np.clip(
            (self.MAX_ALIGNED_RESPONSE_BPS - aligned_response) / 2.0,
            0.0, 1.0,
        ))
        strength = float(np.clip(
            100.0 * (0.45 * dominance + 0.35 * resistance + 0.20 * sample_quality),
            0.0, 100.0,
        ))
        reversal_confirmed = bool(
            prior_return * flow_direction >= self.MIN_PRIOR_TREND_BPS
            and aligned_response <= -self.MIN_ADVERSE_MOVE_BPS
        )
        classification = (
            "BEARISH_REVERSAL_CONFIRMED" if flow_direction > 0
            else "BULLISH_REVERSAL_CONFIRMED"
        ) if reversal_confirmed else (
            "BUYER_ABSORPTION" if flow_direction > 0 else "SELLER_ABSORPTION"
        )
        confidence = float(np.clip(
            50.0 + 30.0 * sample_quality + 15.0 * dominance + (5.0 if reversal_confirmed else 0.0),
            0.0, 95.0,
        ))
        rationale = (
            "Aggressive buying is present, but the observed spot price has turned down after an earlier upward move."
            if flow_direction > 0 and reversal_confirmed else
            "Aggressive selling is present, but the observed spot price has turned up after an earlier downward move."
            if flow_direction < 0 and reversal_confirmed else
            "Aggressive buying is not producing the expected upward price response; bearish reversal pressure is on watch."
            if flow_direction > 0 else
            "Aggressive selling is not producing the expected downward price response; bullish reversal pressure is on watch."
        )
        return AbsorptionReversalReport(
            status="READY",
            classification=classification,
            directional_bias=absorption_signal,
            reversal_signal=absorption_signal if reversal_confirmed else Signal.WAIT,
            absorption_detected=True,
            reversal_watch=not reversal_confirmed,
            reversal_confirmed=reversal_confirmed,
            strength=round(strength, 1),
            confidence=round(confidence, 1),
            buy_volume_15s=round(buy_volume, 6),
            sell_volume_15s=round(sell_volume, 6),
            trade_count_15s=trade_count,
            flow_dominance=round(dominance, 4),
            trade_sample_quality=round(sample_quality, 4),
            price_return_bps=round(recent_return, 4),
            prior_price_return_bps=round(prior_return, 4),
            aligned_response_bps=round(aligned_response, 4),
            rationale=rationale,
        )


class RadarLeadershipEngine:
    """Trade-flow leadership plus a separate, informational Kalshi market read.

    Raw rolling reads are preserved for diagnostics. Production calls pass the
    evaluation timestamp so contract-scoped hysteresis prevents one-second
    leadership churn before the values reach the dashboard or FinalDecision.
    Kalshi odds never enter the stability filter.
    """

    def __init__(self) -> None:
        self._stability_filter = RadarLeadershipStabilityFilter()

    def _stabilize_report(
        self,
        report: RadarLeadershipReport,
        contract: ContractInfo,
        absorption: "AbsorptionReversalReport",
        now: Optional[float],
    ) -> RadarLeadershipReport:
        raw_provisional = report.provisional_leader
        raw_control = report.effective_control
        raw_margin = report.control_margin
        raw_leadership_state = report.leadership_state
        raw_fields = {
            "raw_provisional_leader": raw_provisional,
            "raw_leadership_state": raw_leadership_state,
            "raw_effective_control": raw_control,
            "raw_control_margin": raw_margin,
        }
        if now is None:
            return report.model_copy(update=raw_fields)

        stable = self._stability_filter.update(
            contract_ticker=contract.ticker,
            now=now,
            raw_provisional_signal=raw_provisional,
            provisional_quality=report.provisional_quality,
            provisional_context_state=raw_leadership_state,
            raw_effective_control=raw_control,
            raw_control_margin=raw_margin,
            evidence_quality=report.evidence_quality,
            inputs_ready=(
                report.status == "READY"
                and report.evidence_quality >= self.MIN_SAMPLE_QUALITY
            ),
            absorption_detected=bool(
                getattr(absorption, "status", None) == "READY"
                and getattr(absorption, "absorption_detected", False)
            ),
            reversal_confirmed=report.reversal_confirmed,
            reversal_direction=getattr(absorption, "directional_bias", Signal.WAIT),
        )
        return report.model_copy(update={
            **raw_fields,
            "provisional_leader": stable.provisional_leader,
            "leadership_state": stable.provisional_state,
            "provisional_candidate": stable.provisional_candidate,
            "provisional_stability_state": stable.provisional_state,
            "provisional_candidate_seconds": stable.provisional_candidate_seconds,
            "effective_control": stable.effective_control,
            "control_candidate": stable.control_candidate,
            "control_stability_state": stable.control_state,
            "control_candidate_seconds": stable.control_candidate_seconds,
            "control_margin": stable.control_margin,
            "rationale": (
                report.rationale
                + f" Persistence: leader={stable.provisional_state}; "
                + f"control={stable.control_state}."
            ),
        })

    MIN_KALSHI_DIRECTIONAL_PROBABILITY = 0.60
    MAX_KALSHI_QUOTE_SPREAD = 0.08
    MIN_CROSS_VENUE_AGE_SEC = 5.0
    MIN_CROSS_VENUE_TRADES_15S = 3
    MIN_CROSS_VENUE_DELTA_RATIO = 0.12
    MIN_CROSS_VENUE_AGREEMENT = 2.0 / 3.0
    MIN_SAMPLE_QUALITY = 0.45
    MIN_EARLY_SAMPLE_QUALITY = 0.35
    MIN_REVERSAL_SAMPLE_QUALITY = 0.45
    MIN_CONTROL_MARGIN = 12.0
    MIN_PROVISIONAL_MARGIN = 8.0

    @classmethod
    def _kalshi_market_read(
        cls, contract: ContractInfo, quote_age_sec: Optional[float] = None
    ) -> dict:
        """Read the YES quote as implied UP probability; reject missing/wide quotes."""
        quote_side = "YES"
        try:
            bid = float(contract.yes_bid_dollars)
            ask = float(contract.yes_ask_dollars)
        except (TypeError, ValueError, OverflowError):
            try:
                no_bid = float(contract.no_bid_dollars)
                no_ask = float(contract.no_ask_dollars)
                if not math.isfinite(no_bid) or not math.isfinite(no_ask) or not 0.0 <= no_bid <= no_ask <= 1.0:
                    raise ValueError("invalid NO quote")
                bid, ask = no_bid, no_ask
                quote_side = "NO_COMPLEMENT"
            except (TypeError, ValueError, OverflowError):
                return {
                    "kalshi_market_status": "UNAVAILABLE",
                    "kalshi_market_signal": Signal.WAIT,
                    "kalshi_yes_probability": None,
                    "kalshi_quote_spread": None,
                }
        if (
            not math.isfinite(bid) or not math.isfinite(ask)
            or bid < 0.0 or ask > 1.0 or bid > ask
        ):
            status = "INVALID_QUOTES"
            probability = spread = None
            signal = Signal.WAIT
        else:
            spread = ask - bid
            probability = 1.0 - ((bid + ask) / 2.0) if quote_side == "NO_COMPLEMENT" else (bid + ask) / 2.0
            if spread > cls.MAX_KALSHI_QUOTE_SPREAD:
                status = "WIDE_SPREAD"
                signal = Signal.WAIT
            elif (
                quote_age_sec is None
                or not math.isfinite(float(quote_age_sec))
                or float(quote_age_sec) < 0.0
                or float(quote_age_sec) > settings.stale_feed_threshold_sec
            ):
                status = "STALE"
                signal = Signal.WAIT
            else:
                status = "READY"
                signal = (
                    Signal.UP if probability >= cls.MIN_KALSHI_DIRECTIONAL_PROBABILITY
                    else Signal.DOWN if probability <= 1.0 - cls.MIN_KALSHI_DIRECTIONAL_PROBABILITY
                    else Signal.WAIT
                )
        return {
            "kalshi_market_status": status,
            "kalshi_market_signal": signal,
            "kalshi_yes_probability": round(probability, 4) if probability is not None else None,
            "kalshi_quote_spread": round(spread, 4) if spread is not None else None,
        }

    @classmethod
    def _cross_venue_flow_read(cls, snapshot: Optional[dict]) -> dict:
        """Build a one-vote-per-venue 15s trade-flow consensus; never sum venue volumes."""
        if not isinstance(snapshot, dict):
            return {
                "cross_venue_status": "UNAVAILABLE",
                "cross_venue_signal": Signal.WAIT,
                "cross_venue_venue_count": 0,
                "cross_venue_agreement_ratio": 0.0,
                "cross_venue_median_delta_ratio": None,
                "cross_venue_sources": [],
            }

        venue_items = snapshot.get("venues")
        if not isinstance(venue_items, list):
            venue_items = []
        votes = []
        for venue in venue_items:
            if not isinstance(venue, dict):
                continue
            name = str(venue.get("venue") or "UNKNOWN")
            flow = venue.get("trade_flow")
            if not isinstance(flow, dict):
                continue
            windows = flow.get("windows")
            if not isinstance(windows, dict):
                continue
            window = windows.get("15")
            if not isinstance(window, dict):
                continue
            age = flow.get("latest_trade_age_seconds")
            ratio = window.get("delta_ratio")
            count = window.get("classified_trade_count", 0)
            classified = window.get("classified_volume_btc", 0.0)
            try:
                age, ratio = float(age), float(ratio)
                count, classified = int(count), float(classified)
            except (TypeError, ValueError, OverflowError):
                continue
            if (
                not math.isfinite(age) or age < 0.0 or age > cls.MIN_CROSS_VENUE_AGE_SEC
                or not math.isfinite(ratio) or not -1.0 <= ratio <= 1.0
                or count < cls.MIN_CROSS_VENUE_TRADES_15S
                or not math.isfinite(classified) or classified <= 0.0
            ):
                continue
            side = direction_from_score(ratio, cls.MIN_CROSS_VENUE_DELTA_RATIO)
            votes.append((name, ratio, side))

        venue_count = len(votes)
        up_count = sum(1 for _, _, side in votes if side == Signal.UP)
        down_count = sum(1 for _, _, side in votes if side == Signal.DOWN)
        signal = Signal.WAIT
        winning_count = max(up_count, down_count)
        agreement = winning_count / venue_count if venue_count else 0.0
        if (
            venue_count >= 2
            and winning_count >= 2
            and agreement >= cls.MIN_CROSS_VENUE_AGREEMENT
        ):
            signal = Signal.UP if up_count > down_count else Signal.DOWN
        return {
            "cross_venue_status": "READY" if venue_count >= 2 else "INSUFFICIENT_VENUES",
            "cross_venue_signal": signal,
            "cross_venue_venue_count": venue_count,
            "cross_venue_agreement_ratio": round(agreement, 4),
            "cross_venue_median_delta_ratio": (
                round(float(np.median([ratio for _, ratio, _ in votes])), 4) if votes else None
            ),
            "cross_venue_sources": [name for name, _, _ in votes],
        }

    @staticmethod
    def _early_read(absorption):
        """Return (leader, state, quality) only from a usable 15s tape/price read."""
        from app.models import Signal

        quality = clamp_quality(getattr(absorption, "trade_sample_quality", 0.0) or 0.0)
        if (
            getattr(absorption, "status", None) != "READY"
            or quality < RadarLeadershipEngine.MIN_EARLY_SAMPLE_QUALITY
        ):
            return Signal.WAIT, "NO_CLEAR_LEADER", quality

        classification = getattr(absorption, "classification", "")
        aligned = getattr(absorption, "aligned_response_bps", None)
        if getattr(absorption, "absorption_detected", False):
            # Keep the aggressor visible when price is still moving with its
            # flow, but flag weak progress. Show the passive side only after
            # price actually moves against the aggressor; otherwise WAIT.
            if aligned is not None and math.isfinite(float(aligned)):
                buy_volume = float(getattr(absorption, "buy_volume_15s", 0.0) or 0.0)
                sell_volume = float(getattr(absorption, "sell_volume_15s", 0.0) or 0.0)
                if float(aligned) > 0.10:
                    if buy_volume > sell_volume:
                        return Signal.UP, "ABSORPTION_WARNING", quality
                    if sell_volume > buy_volume:
                        return Signal.DOWN, "ABSORPTION_WARNING", quality
                if float(aligned) < -0.10:
                    return absorption.directional_bias, "ABSORPTION_WARNING", quality
            return Signal.WAIT, "ABSORPTION_WARNING", quality

        if classification == "FLOW_ALIGNED":
            buy_volume = float(getattr(absorption, "buy_volume_15s", 0.0) or 0.0)
            sell_volume = float(getattr(absorption, "sell_volume_15s", 0.0) or 0.0)
            if buy_volume > sell_volume and aligned is not None and float(aligned) > 0:
                return Signal.UP, "BUILDING", quality
            if sell_volume > buy_volume and aligned is not None and float(aligned) > 0:
                return Signal.DOWN, "BUILDING", quality

        return Signal.WAIT, "NO_CLEAR_LEADER", quality

    def analyze(
        self,
        ev: EvidenceMetrics,
        absorption: "AbsorptionReversalReport",
        contract: ContractInfo,
        multi_exchange_snapshot: Optional[dict] = None,
        kalshi_quote_age_sec: Optional[float] = None,
        now: Optional[float] = None,
    ) -> RadarLeadershipReport:
        from app.models import RadarLeadershipReport

        if not contract.is_official_kalshi or contract.strike_source != "KALSHI_OFFICIAL":
            self._stability_filter.reset()
            return RadarLeadershipReport(
                status="BLOCKED_NON_OFFICIAL_CONTRACT",
                rationale="Leadership research requires the active official Kalshi BTC 15-minute contract.",
            )

        market_read = self._kalshi_market_read(contract, kalshi_quote_age_sec)
        cross_venue_read = self._cross_venue_flow_read(multi_exchange_snapshot)
        provisional, leadership_state, provisional_quality = self._early_read(absorption)
        quality = float(np.clip(ev.flow_sample_quality, 0.0, 1.0))
        if quality < self.MIN_SAMPLE_QUALITY or not ev.momentum_30s_available:
            if provisional != Signal.WAIT:
                return self._stabilize_report(RadarLeadershipReport(
                    status="EARLY_READ",
                    provisional_leader=provisional,
                    leadership_state=leadership_state,
                    provisional_quality=round(provisional_quality, 3),
                    evidence_quality=round(quality, 3),
                    absorption_state=getattr(absorption, "classification", "UNKNOWN"),
                    rationale=(
                        f"{provisional.value} is developing from the recent 15-second trade/price response; "
                        "confirmed control is still waiting for the longer evidence window."
                    ),
                    **market_read,
                    **cross_venue_read,
                ), contract, absorption, now)
            return self._stabilize_report(RadarLeadershipReport(
                status="INSUFFICIENT_HISTORY",
                leadership_state=leadership_state,
                provisional_quality=round(provisional_quality, 3),
                evidence_quality=round(quality, 3),
                absorption_state=getattr(absorption, "classification", "UNKNOWN"),
                rationale="No reliable early leader yet: the 15-second tape/price sample is insufficient or inconclusive, and the longer evidence window is still warming.",
                **market_read,
                **cross_venue_read,
            ), contract, absorption, now)

        signed_pressure = (ev.buying_pressure_pct - ev.selling_pressure_pct) / 100.0
        signed_delta = math.tanh(float(ev.trade_delta_60s) / max(0.05, abs(float(ev.trade_delta_60s)) + 0.05))
        signed_momentum = float(np.clip(ev.momentum_score / 100.0, -1.0, 1.0))
        signed_book = float(np.clip(ev.orderbook_imbalance, -1.0, 1.0))
        structure = (
            1.0 if ev.structure_bias == "BULLISH_HH_HL"
            else -1.0 if ev.structure_bias == "BEARISH_LH_LL"
            else 0.0
        )

        # Group correlated measurements into three diagnostic families. Pressure and
        # delta share the trade tape; momentum and structure share price history.
        # These family views explain the existing composite without adding votes.
        aggressor_score = 0.40 * signed_pressure + 0.60 * signed_delta
        aggressive_family_score = (0.20 * signed_pressure + 0.20 * signed_delta) / 0.40
        price_response_family_score = (0.30 * signed_momentum + 0.15 * structure) / 0.45
        passive_liquidity_family_score = signed_book
        family_specs = {
            "aggressive_flow": {
                "score": aggressive_family_score,
                "weight": 0.40,
                "components": ["buy_sell_pressure", "trade_delta_60s"],
            },
            "price_response": {
                "score": price_response_family_score,
                "weight": 0.45,
                "components": ["momentum_score", "price_structure"],
            },
            "passive_liquidity": {
                "score": passive_liquidity_family_score,
                "weight": 0.15,
                "components": ["orderbook_imbalance"],
            },
        }
        evidence_families = {}
        for family_name, spec in family_specs.items():
            family_score = float(np.clip(spec["score"], -1.0, 1.0))
            evidence_families[family_name] = {
                "score": round(family_score, 4),
                "weight": spec["weight"],
                "contribution": round(family_score * spec["weight"] * 100.0, 2),
                "signal": direction_from_score(family_score, 0.08).value,
                "components": spec["components"],
                "status": "READY",
            }
        # Preserve the original live composite expression exactly; family
        # diagnostics are explanatory only and never feed back into scoring.
        control_score = (
            0.20 * signed_pressure
            + 0.20 * signed_delta
            + 0.30 * signed_momentum
            + 0.15 * structure
            + 0.15 * signed_book
        ) * 100.0

        absorption_state = "NONE"
        reversal_confirmed = False
        absorption_adjustment = 0.0
        if absorption.status == "READY" and absorption.absorption_detected:
            absorption_state = absorption.classification
            reversal_confirmed = bool(
                absorption.reversal_confirmed
                and absorption.trade_sample_quality >= self.MIN_REVERSAL_SAMPLE_QUALITY
            )
            absorption_weight = float(np.clip(
                (absorption.strength / 100.0)
                * absorption.trade_sample_quality, 0.0, 1.0
            ))
            if absorption.directional_bias == Signal.DOWN:
                absorption_adjustment -= 25.0 * absorption_weight
                if reversal_confirmed:
                    absorption_adjustment -= 15.0 * absorption_weight
            elif absorption.directional_bias == Signal.UP:
                absorption_adjustment += 25.0 * absorption_weight
                if reversal_confirmed:
                    absorption_adjustment += 15.0 * absorption_weight
            control_score += absorption_adjustment

        up_score = float(np.clip(50.0 + control_score / 2.0, 0.0, 100.0))
        down_score = 100.0 - up_score
        margin = up_score - down_score
        dominant_aggressor = direction_from_score(aggressor_score, 0.08)

        if reversal_confirmed and absorption.directional_bias in (Signal.UP, Signal.DOWN):
            effective_control = absorption.directional_bias
        elif direction_from_score(margin, self.MIN_CONTROL_MARGIN) != Signal.WAIT:
            effective_control = direction_from_score(margin, self.MIN_CONTROL_MARGIN)
        else:
            effective_control = Signal.WAIT

        if absorption.absorption_detected and not reversal_confirmed:
            effective_control = Signal.WAIT

        # When the 15-second detector has a valid read, it leads the early
        # display. Otherwise the longer score can provide a provisional read.
        if (
            provisional == Signal.WAIT and not absorption.absorption_detected
            and direction_from_score(margin, self.MIN_PROVISIONAL_MARGIN) != Signal.WAIT
        ):
            provisional = direction_from_score(margin, self.MIN_PROVISIONAL_MARGIN)
            leadership_state = "BUILDING"
            provisional_quality = quality
        if effective_control != Signal.WAIT:
            leadership_state = "CONFIRMED"
        elif absorption.absorption_detected and leadership_state != "ABSORPTION_WARNING":
            leadership_state = "ABSORPTION_WARNING"
        elif provisional == Signal.WAIT:
            leadership_state = "NO_CLEAR_LEADER"

        rationale = (
            f"Developing leader: {provisional.value}; "
            f"confirmed control: {effective_control.value if effective_control != Signal.WAIT else 'WAIT (control is unconfirmed)'}. "
            f"Dominant aggressor: {dominant_aggressor.value}; control margin {margin:+.1f}; "
            f"60s evidence quality {quality:.2f}; early sample quality {provisional_quality:.2f}. "
            f"Absorption: {absorption_state}."
        )
        return self._stabilize_report(RadarLeadershipReport(
            status="READY",
            dominant_aggressor=dominant_aggressor,
            provisional_leader=provisional,
            leadership_state=leadership_state,
            provisional_quality=round(provisional_quality, 3),
            effective_control=effective_control,
            up_control_score=round(up_score, 1),
            down_control_score=round(down_score, 1),
            control_margin=round(margin, 1),
            absorption_state=absorption_state,
            reversal_confirmed=reversal_confirmed,
            evidence_quality=round(quality, 3),
            evidence_families=evidence_families,
            absorption_adjustment=round(absorption_adjustment, 2),
            rationale=rationale,
            **market_read,
            **cross_venue_read,
        ), contract, absorption, now)

class RegimeEngine:
    def analyze(self, ev: EvidenceMetrics, weakness: WeaknessReport, bars_1s: List[Tuple[int, float, float]]) -> RegimeReport:
        prices = [b[1] for b in bars_1s[-180:]]
        chop = self._choppiness_ratio(prices)
        vol_pct = min(100.0, round((ev.volatility_annualized / 1.20) * 100.0, 1))
        flow_quality = clamp_quality(ev.flow_sample_quality)
        family_quality = {
            name: clamp_quality(value)
            for name, value in weakness.family_quality.items()
        }
        if "aggressive_flow" not in family_quality:
            family_quality["aggressive_flow"] = flow_quality
        if len(prices) < 15 or not ev.volatility_history_sufficient:
            return RegimeReport(
                regime=MarketRegime.SHAKY,
                volatility_percentile=vol_pct,
                chop_index=round(chop, 3),
                min_confidence_required=59.0,
                explanation="Insufficient active-contract price history; stable-market classification is not yet justified.",
                family_quality=family_quality,
            )
        if weakness.absorption_detected or (ev.volatility_annualized > 0.95 and chop > 0.72) or weakness.weakness_score >= 55.0:
            return RegimeReport(regime=MarketRegime.HIGH_RISK_REVERSAL, volatility_percentile=vol_pct, chop_index=round(chop, 3), min_confidence_required=66.0, explanation="Elevated reversal/absorption hazard; strict probability hurdle enforced.", family_quality=family_quality)
        if chop > 0.58 or weakness.weakness_score >= 30.0 or ev.volume_ratio < 0.75 or flow_quality < 0.5:
            return RegimeReport(regime=MarketRegime.SHAKY, volatility_percentile=vol_pct, chop_index=round(chop, 3), min_confidence_required=59.0, explanation="Two-way chop or mixed flow; moderate probability hurdle required.", family_quality=family_quality)
        return RegimeReport(regime=MarketRegime.STABLE, volatility_percentile=vol_pct, chop_index=round(chop, 3), min_confidence_required=54.0, explanation="Clean directional structure with coherent volume and volatility.", family_quality=family_quality)

    @staticmethod
    def _choppiness_ratio(prices: List[float]) -> float:
        if len(prices) < 15: return 0.5
        path_len = float(np.sum(np.abs(np.diff(prices))))
        if path_len <= 1e-9: return 0.5
        return float(np.clip(1.0 - (abs(prices[-1] - prices[0]) / path_len), 0.0, 1.0))

class EarlyPredictionEngine:
    def analyze(self, ev: EvidenceMetrics, weakness: WeaknessReport, contract: ContractInfo, structure_hold: Optional[StructureHoldReport] = None) -> EarlyPredictionReport:
        in_early_window = max(0.0, 900.0 - contract.seconds_remaining) <= settings.early_window_seconds
        structure_quality = clamp_quality(structure_hold.quality) if structure_hold is not None else 0.0
        structure_qualified = bool(
            structure_hold is not None
            and structure_hold.status == "READY"
            and structure_quality >= 0.55
            and structure_hold.signal in (Signal.UP, Signal.DOWN)
        )
        # Only a fully qualified structure report may affect this engine.
        structure_score = (
            float(np.clip(structure_hold.score, -1.0, 1.0))
            if structure_qualified else 0.0
        )
        if not structure_qualified:
            structure_quality = 0.0

        # This engine is intentionally independent of strike-distance probability.
        # FinalDecisionEngine already models distance-to-strike; reusing it here
        # would count the same price-location evidence twice and inflate confidence.
        # Use only short-horizon tape, momentum, order-book and structure evidence.
        family_snapshots = ev.evidence_families or {}
        if family_snapshots:
            # Production path: consume one normalized contribution per
            # independent family. Correlated tape metrics and correlated
            # momentum/structure metrics are not separate additive votes.
            evaluated_at = contract.close_timestamp - contract.seconds_remaining
            source_limits = {
                "aggressive_flow": 60.0,
                "passive_liquidity": settings.stale_feed_threshold_sec,
                "price_response": settings.stale_feed_threshold_sec,
            }
            family_scores = {}
            family_qualities = {}
            for name, source_limit in source_limits.items():
                snapshot = family_snapshots.get(name)
                usable = bool(
                    snapshot is not None
                    and is_usable_evidence_family(
                        snapshot,
                        contract_ticker=contract.ticker,
                        now=evaluated_at,
                        max_snapshot_age_seconds=settings.stale_feed_threshold_sec,
                        max_source_age_seconds=source_limit,
                    )
                )
                family_scores[name] = float(snapshot.score) if usable else 0.0
                family_qualities[name] = (
                    clamp_quality(weakness.family_quality.get(name, snapshot.quality))
                    if usable else 0.0
                )
            flow_quality = family_qualities["aggressive_flow"]
            flow_component = family_scores["aggressive_flow"] * flow_quality
            price_response_component = family_scores["price_response"] * family_qualities["price_response"]
            liquidity_component = family_scores["passive_liquidity"] * family_qualities["passive_liquidity"]
            early_logit = (
                0.80 * flow_component
                + 0.625 * price_response_component
                + 0.50 * liquidity_component
                + 0.15 * float(np.clip(weakness.absorption_bias_score, -1.0, 1.0))
                + 0.55 * structure_score * structure_quality
            )
            early_direction_threshold = max(0.10, 0.36 - 0.25 * structure_quality)
        else:
            # Compatibility path for historical/unit-test inputs created
            # before family snapshots existed. Correlated measurements are
            # combined into their family contributions before summation.
            delta_scale = max(0.75, abs(ev.trade_delta_60s) + 0.75)
            flow_component = (
                0.55 * math.tanh(ev.trade_delta_60s / delta_scale)
                + 0.35 * ((ev.buying_pressure_pct - ev.selling_pressure_pct) / 100.0)
            ) * ev.flow_sample_quality
            price_response_component = (
                0.40 * float(np.clip(ev.momentum_score / 100.0, -1.0, 1.0))
                + 0.20 * (
                    1.0 if ev.structure_bias == "BULLISH_HH_HL"
                    else -1.0 if ev.structure_bias == "BEARISH_LH_LL" else 0.0
                )
            )
            liquidity_component = 0.20 * float(np.clip(ev.orderbook_imbalance, -1.0, 1.0))
            flow_quality = clamp_quality(ev.flow_sample_quality)
            early_logit = (
                flow_component + price_response_component + liquidity_component
                + 0.30 * float(np.clip(weakness.absorption_bias_score, -1.0, 1.0))
                + 0.55 * structure_score * structure_quality
            )
            early_direction_threshold = 1e-9
        # Signed absorption bias is already included above; the weakness score
        # below reduces confidence without erasing the directional response.
        if weakness.momentum_fading:
            early_logit *= 0.70
        penalty_factor = 1.0 - min(0.65, max(0.0, weakness.weakness_score) / 140.0)
        early_logit *= penalty_factor

        up_prob = round(float(np.clip(normal_cdf(early_logit), 0.05, 0.95)), 4)
        down_prob = round(1.0 - up_prob, 4)
        confidence = round(max(up_prob, down_prob) * 100.0, 1)
        if weakness.feed_degraded or (not ev.momentum_30s_available and not structure_qualified) or (flow_quality < 0.5 and not structure_qualified) or confidence < 55.0:
            sig, rationale = Signal.WAIT, "Early flow sample or 30-second momentum history is insufficient, or market feeds are degraded."
        else:
            early_signal = direction_from_score(early_logit, early_direction_threshold)
            if early_signal == Signal.UP:
                sig, rationale = Signal.UP, (
                    f"Early evidence-family balance favors upside "
                    f"(aggressive flow {flow_component:+.2f}, "
                    f"price response {price_response_component:+.2f}, "
                    f"liquidity {liquidity_component:+.2f})."
                )
            elif early_signal == Signal.DOWN:
                sig, rationale = Signal.DOWN, (
                    f"Early evidence-family balance favors downside "
                    f"(aggressive flow {flow_component:+.2f}, "
                    f"price response {price_response_component:+.2f}, "
                    f"liquidity {liquidity_component:+.2f})."
                )
            else:
                sig, rationale = Signal.WAIT, "Early evidence is neutral inside the shared directional deadband."
        return EarlyPredictionReport(
            active_window=in_early_window, signal=sig, confidence=confidence,
            up_prob=up_prob, down_prob=down_prob, rationale=rationale
        )

class ForecastEngine:
    """Independent Engine F model vote; the orchestrator arbitrates actionability."""

    def forecast(
        self,
        ev: EvidenceMetrics,
        weakness: WeaknessReport,
        contract: ContractInfo,
        inputs_fresh: bool = False,
        calibration: Optional[dict] = None,
        research_inputs_fresh: Optional[bool] = None,
        structure_score: float = 0.0,
        structure_quality: float = 0.0,
    ) -> ForecastReport:
        z = (
            float(ev.strike_z_score)
            if ev.strike_z_score is not None and math.isfinite(float(ev.strike_z_score))
            else None
        )
        if research_inputs_fresh is None:
            research_inputs_fresh = inputs_fresh
        calibration_samples = 0
        model_signal = Signal.WAIT
        up = down = 0.5
        pre_calibration_up = 0.5
        confidence = 50.0
        rationale = "WAIT: Engine F has no valid market evidence."

        brti_age = ev.official_brti_age_seconds
        brti_feed_valid = (
            ev.official_brti_price is not None
            and math.isfinite(float(ev.official_brti_price))
            and float(ev.official_brti_price) > 0
            and brti_age is not None
            and math.isfinite(float(brti_age))
            and 0.0 <= float(brti_age) <= settings.stale_feed_threshold_sec
        )
        brti_probability_valid = brti_feed_valid and z is not None and ev.volatility_history_sufficient
        directional_research_allowed = False
        # Prediction/research continues through the full active contract.
        # The paper execution layer separately enforces the final-entry lockout.
        contract_valid = bool(
            contract.is_official_kalshi
            and contract.strike_source == "KALSHI_OFFICIAL"
            and contract.seconds_remaining > 0.0
        )

        # Keep Engine F's independent research calculation alive when the
        # official BRTI probability cannot be estimated. A tape-only vote can be
        # locked and scored as a separate research cohort, but is never an
        # actionable replacement for the official benchmark.
        if not research_inputs_fresh or not contract_valid:
            rationale = "WAIT: Engine F research inputs or official contract are not fresh."
        elif brti_probability_valid and research_inputs_fresh:
            structure_q = clamp_quality(structure_quality)
            # Transition smoothly from the established Engine F weights when
            # structure history is unavailable to the structure-aware weights
            # when it is qualified; weights always sum to one.
            z_weight = 0.60 - 0.35 * structure_q
            evidence_weight = 0.30 - 0.10 * structure_q
            structure_weight = 0.45 * structure_q
            raw = (
                z_weight * z
                + evidence_weight * (float(ev.raw_score) / 100.0)
                + 0.10 * float(np.clip(weakness.absorption_bias_score, -1.0, 1.0))
                + structure_weight * float(np.clip(structure_score, -1.0, 1.0))
            )
            probability = float(np.clip(normal_cdf(raw), 0.02, 0.98))
            shrink = min(0.75, max(0.0, float(weakness.weakness_score) / 120.0))
            up = round(0.5 + (probability - 0.5) * (1.0 - shrink), 4)
            pre_calibration_up = up

            # Calibration is trained on official-BRTI forecast locks only.
            # Old Engine F calibration was fitted before this structure-aware
            # scoring version. Do not apply it to a changed model cohort.
            if structure_q > 0.0:
                calibration = {}
            else:
                calibration = calibration or {}
            slope = float(np.clip(calibration.get("calibration_slope", 1.0), 0.25, 2.5))
            intercept = float(np.clip(calibration.get("calibration_intercept", 0.0), -1.0, 1.0))
            clipped_up = float(np.clip(up, 0.02, 0.98))
            probability_logit = math.log(clipped_up / (1.0 - clipped_up))
            calibrated_logit = intercept + slope * probability_logit
            up = round(float(1.0 / (1.0 + math.exp(-float(np.clip(calibrated_logit, -12.0, 12.0))))), 4)
            calibration_samples = int(calibration.get("calibration_samples", 0))
            rationale_prefix = "Engine F structure-aware official-BRTI model (new model cohort; uncalibrated)" if structure_q > 0.0 else "Engine F model vote"
        elif not brti_feed_valid or (brti_feed_valid and not brti_probability_valid):
            directional_research_allowed = True
            # When BRTI is unavailable OR volatility history is too short to
            # estimate its strike probability, retain a separate tape-only
            # research vote. This never substitutes spot/tape for official
            # BRTI actionability and never uses BRTI-trained calibration.
            family_snapshots = ev.evidence_families or {}
            if family_snapshots:
                # Production path: use one contribution per validated family.
                # Do not add raw_score, momentum, delta, or absorption again:
                # those are already represented by these correlated families.
                evaluated_at = contract.close_timestamp - contract.seconds_remaining
                family_limits = {
                    "aggressive_flow": 60.0,
                    "price_response": settings.stale_feed_threshold_sec,
                    "passive_liquidity": settings.stale_feed_threshold_sec,
                }
                family_weights = {
                    "aggressive_flow": 0.45,
                    "price_response": 0.35,
                    "passive_liquidity": 0.20,
                }
                raw = 0.0
                for family_name, family_weight in family_weights.items():
                    snapshot = family_snapshots.get(family_name)
                    if snapshot is None or not is_usable_evidence_family(
                        snapshot,
                        contract_ticker=contract.ticker,
                        now=evaluated_at,
                        max_snapshot_age_seconds=settings.stale_feed_threshold_sec,
                        max_source_age_seconds=family_limits[family_name],
                        min_quality=0.50,
                    ):
                        continue
                    family_quality = clamp_quality(
                        weakness.family_quality.get(family_name, snapshot.quality)
                    )
                    raw += family_weight * float(snapshot.score) * family_quality
            else:
                # Compatibility for pre-family historical/unit-test snapshots:
                # raw_score is already the combined evidence-family score.
                # Never add its correlated momentum/flow components again.
                raw = 0.75 * float(np.clip(ev.raw_score / 100.0, -1.0, 1.0))
            probability = float(np.clip(normal_cdf(raw), 0.02, 0.98))
            # BRTI absence is a disclosure/quality penalty, not permission to
            # pretend another price feed is the official benchmark.
            shrink = min(0.75, max(0.0, float(weakness.weakness_score) / 160.0))
            up = round(0.5 + (probability - 0.5) * (1.0 - shrink), 4)
            pre_calibration_up = up
            rationale_prefix = (
                "Engine F tape-only research vote (NOT ACTIONABLE: official BRTI unavailable)"
                if not brti_feed_valid else
                "Engine F tape-only research vote (NOT ACTIONABLE: insufficient volatility history for official BRTI probability)"
            )
        else:
            rationale = "WAIT: Engine F has degraded or stale official market inputs."

        if directional_research_allowed or (brti_probability_valid and research_inputs_fresh):
            down = round(1.0 - up, 4)
            confidence = round(max(up, down) * 100.0, 1)
            model_signal = direction_from_probability(up, 0.06)
            if model_signal == Signal.UP:
                rationale = f"{rationale_prefix} UP ({confidence:.1f}%): observed market evidence."
            elif model_signal == Signal.DOWN:
                rationale = f"{rationale_prefix} DOWN ({confidence:.1f}%): observed market evidence."
            else:
                rationale = (
                    "WAIT: Engine F edge is below its directional threshold."
                    if brti_feed_valid else
                    "WAIT: BRTI unavailable and tape-only evidence has no directional edge."
                )
        else:
            up = down = 0.5
            pre_calibration_up = 0.5
            confidence = 50.0
            model_signal = Signal.WAIT

        research_eligible = bool(
            research_inputs_fresh
            and contract_valid
            and model_signal in (Signal.UP, Signal.DOWN)
            and confidence >= 60.0
        )
        research_mode = (
            "OFFICIAL_BRTI" if brti_probability_valid
            else "TAPE_ONLY" if directional_research_allowed
            else "UNAVAILABLE"
        )
        return ForecastReport(
            signal=model_signal,
            model_signal=model_signal,
            research_eligible=research_eligible,
            research_mode=research_mode,
            confidence=confidence,
            up_probability=up,
            down_probability=down,
            pre_calibration_up_probability=pre_calibration_up,
            rationale=rationale,
            calibration_samples=calibration_samples,
        )


class FinalDecisionEngine:
    """Central arbitration layer: only a fully aligned, fresh evidence set can issue a verdict."""

    def decide(
        self,
        ev: EvidenceMetrics,
        weakness: WeaknessReport,
        regime: RegimeReport,
        early: EarlyPredictionReport,
        contract: ContractInfo,
        weights: dict,
        forecast: Optional[ForecastReport] = None,
        inputs_fresh: bool = False,
        radar_leadership: Optional[RadarLeadershipReport] = None,
        settlement_win_radar: Optional[SettlementWinRadarReport] = None,
        structure_hold: Optional[StructureHoldReport] = None,
    ) -> FinalDecisionReport:
        z_terminal = (
            float(ev.strike_z_score)
            if ev.strike_z_score is not None and math.isfinite(float(ev.strike_z_score))
            else None
        )
        if z_terminal is None:
            up_prob = down_prob = 0.5
            pre_calibration_up_prob = 0.5
        else:
            # Probability is based on official-BRTI strike odds plus bounded
            # evidence/absorption drift. Structure Hold is a fast control
            # signal; it may veto actionability, but must not swing the
            # settlement probability by a large additive amount.
            # Use the radar's measured price-control margin as the bounded
            # flow/response adjustment when its longer sample is qualified.
            # It replaces (rather than stacks on) the legacy absorption-bias
            # term, avoiding a second vote from the same trade-flow family.
            control_adjustment = 0.20 * float(
                np.clip(weakness.absorption_bias_score, -1.0, 1.0)
            )
            if (
                radar_leadership is not None
                and radar_leadership.status == "READY"
                and radar_leadership.evidence_quality >= RadarLeadershipEngine.MIN_SAMPLE_QUALITY
                and radar_leadership.effective_control in (Signal.UP, Signal.DOWN)
                and math.isfinite(float(radar_leadership.control_margin))
            ):
                signed_control_margin = float(np.clip(
                    radar_leadership.control_margin / 100.0, -1.0, 1.0
                ))
                control_adjustment = 0.20 * signed_control_margin * float(
                    np.clip(radar_leadership.evidence_quality, 0.0, 1.0)
                )
                if (
                    radar_leadership.reversal_confirmed
                    and radar_leadership.absorption_state not in ("NONE", "UNKNOWN")
                ):
                    control_adjustment = float(np.clip(
                        control_adjustment * 1.25, -0.25, 0.25
                    ))
            micro_drift_z = (
                (ev.raw_score / 100.0) * 0.40 * weights.get("evidence", 1.0)
                + control_adjustment
            )
            raw_up_prob = float(np.clip(normal_cdf(z_terminal + micro_drift_z), 0.02, 0.98))
            shrink = min(0.70, weakness.weakness_score / 130.0)
            up_prob = round(0.5 + (raw_up_prob - 0.5) * (1.0 - shrink), 4)
            pre_calibration_up_prob = up_prob

            calibration_slope = float(np.clip(weights.get("calibration_slope", 1.0), 0.25, 2.5))
            calibration_intercept = float(np.clip(weights.get("calibration_intercept", 0.0), -1.0, 1.0))
            clipped_prob = float(np.clip(up_prob, 0.02, 0.98))
            probability_logit = math.log(clipped_prob / (1.0 - clipped_prob))
            calibrated_logit = calibration_intercept + calibration_slope * probability_logit
            up_prob = round(float(1.0 / (1.0 + math.exp(-float(np.clip(calibrated_logit, -12.0, 12.0))))), 4)
            down_prob = round(1.0 - up_prob, 4)

        forecast_signal = forecast.signal if forecast is not None else Signal.WAIT
        # The settlement radar is an independent BRTI-only confirmation model.
        # It may help arbitrate a spot/tape-vs-BRTI basis disagreement, but only
        # when Engine F is also in OFFICIAL_BRTI mode and both models agree.
        benchmark_signal = Signal.WAIT
        benchmark_probability = 0.5
        benchmark_confirmed = bool(
            settlement_win_radar is not None
            and settlement_win_radar.status == "READY"
            and settlement_win_radar.signal in (Signal.UP, Signal.DOWN)
            and settlement_win_radar.evidence_quality >= 0.60
            and settlement_win_radar.brti_price is not None
            and settlement_win_radar.strike_price is not None
            and math.isclose(
                float(settlement_win_radar.strike_price),
                float(contract.strike_price),
                rel_tol=0.0,
                abs_tol=0.01,
            )
        )
        if benchmark_confirmed:
            benchmark_signal = settlement_win_radar.signal
            benchmark_probability = (
                settlement_win_radar.up_probability
                if benchmark_signal == Signal.UP
                else settlement_win_radar.down_probability
            )
            benchmark_confirmed = benchmark_probability >= 0.58
            if not benchmark_confirmed:
                benchmark_signal = Signal.WAIT

        # Radar is a conservative control check, not another independent score.
        # Only a READY, adequate-quality confirmed absorption reversal participates.
        # A provisional leader or unconfirmed absorption must never veto a
        # directional vote or create one on its own.
        radar_signal = Signal.WAIT
        radar_confirmed = bool(
            radar_leadership is not None
            and radar_leadership.status == "READY"
            and radar_leadership.effective_control in (Signal.UP, Signal.DOWN)
            and radar_leadership.reversal_confirmed
            and radar_leadership.evidence_quality >= RadarLeadershipEngine.MIN_SAMPLE_QUALITY
        )
        if radar_confirmed:
            radar_signal = radar_leadership.effective_control

        kalshi_market_signal = Signal.WAIT
        kalshi_market_confirmed = bool(
            inputs_fresh
            and radar_leadership is not None
            and radar_leadership.kalshi_market_status == "READY"
            and radar_leadership.kalshi_market_signal in (Signal.UP, Signal.DOWN)
        )
        if kalshi_market_confirmed:
            kalshi_market_signal = radar_leadership.kalshi_market_signal

        cross_venue_signal = Signal.WAIT
        cross_venue_confirmed = bool(
            inputs_fresh
            and radar_leadership is not None
            and radar_leadership.cross_venue_status == "READY"
            and radar_leadership.cross_venue_signal in (Signal.UP, Signal.DOWN)
            and radar_leadership.cross_venue_venue_count >= 2
            and radar_leadership.cross_venue_agreement_ratio >= RadarLeadershipEngine.MIN_CROSS_VENUE_AGREEMENT
        )
        if cross_venue_confirmed:
            cross_venue_signal = radar_leadership.cross_venue_signal

        structure_signal = structure_hold.signal if structure_hold is not None else Signal.WAIT
        structure_confirmed = bool(
            structure_hold is not None
            and structure_hold.status == "READY"
            and structure_hold.quality >= 0.60
            and structure_signal in (Signal.UP, Signal.DOWN)
        )
        structure_conflict = structure_confirmed and opposes(structure_signal, ev.signal)

        components = [("Evidence", ev.signal)]
        if benchmark_confirmed:
            components.append(("Official BRTI Settlement Radar", benchmark_signal))
        if early.active_window:
            components.append(("Early family check", early.signal))
        components.append(("Forecast", forecast_signal))
        if structure_confirmed:
            components.append(("Structure Hold", structure_signal))
        if radar_confirmed:
            components.append(("Radar Control", radar_signal))
        if cross_venue_confirmed:
            components.append(("Cross-Venue Flow", cross_venue_signal))
        component_text = [f"{name}={signal.value}" for name, signal in components]

        # Evidence and Forecast are the core independent engines. During the
        # configured early window, Engine D must agree with Engine A's family
        # interpretation, but is not counted as a separate directional vote
        # because both consume the same source families. An early WAIT is
        # insufficient evidence, not silent approval. Confirmed Radar control
        # is a one-way safety gate: it can withhold a conflicting direction,
        # but cannot supply a missing directional vote.
        core_agrees = (
            ev.signal in (Signal.UP, Signal.DOWN)
            and forecast_signal in (Signal.UP, Signal.DOWN)
            and ev.signal == forecast_signal
        )
        early_required_but_neutral = early.active_window and early.signal == Signal.WAIT
        # Engine D and Engine A consume the same normalized evidence families.
        # D is therefore a consistency check on the family interpretation, not
        # an independent directional vote to count a second time.
        early_agrees = (
            not early.active_window or early.signal == Signal.WAIT
            or ev.signal == Signal.WAIT or early.signal == ev.signal
        )
        # WAIT is an absence of a directional vote, not an opposing vote.
        # Kalshi's YES/NO market read is intentionally NOT a decision control:
        # it is informational confirmation only, never a direction or veto.
        radar_agrees = not radar_confirmed or not opposes(radar_signal, ev.signal)
        structure_agrees = not structure_confirmed or not opposes(structure_signal, ev.signal)
        cross_venue_agrees = not cross_venue_confirmed or not opposes(cross_venue_signal, ev.signal)
        radar_conflict = radar_confirmed and opposes(radar_signal, ev.signal)
        structure_conflict = structure_confirmed and opposes(structure_signal, ev.signal)
        cross_venue_conflict = cross_venue_confirmed and opposes(cross_venue_signal, ev.signal)
        # Normal consensus requires the tape evidence and Engine F to agree.
        # During a verified spot/BRTI cross-strike disagreement, do not freeze
        # the whole engine: permit a stricter official-settlement path when
        # Engine F's OFFICIAL_BRTI model and the independent BRTI-only radar
        # agree, and the calibrated final probability independently clears the
        # regime hurdle. This does not let spot or a synthetic feed replace BRTI.
        benchmark_model_agrees = bool(
            benchmark_confirmed
            and forecast is not None
            and forecast.research_mode == "OFFICIAL_BRTI"
            and forecast.research_eligible
            and forecast.confidence >= 60.0
            and forecast_signal == benchmark_signal
        )
        benchmark_direction_probability = (
            up_prob if benchmark_signal == Signal.UP
            else down_prob if benchmark_signal == Signal.DOWN
            else 0.5
        )
        benchmark_override = bool(
            ev.brti_conflict
            and benchmark_model_agrees
            and benchmark_direction_probability >= max(
                0.60, regime.min_confidence_required / 100.0
            )
        )
        # A qualified official-BRTI structure + Engine F agreement is a
        # distinct early settlement path. Its qualification must use Engine F's
        # own official-BRTI directional probability, not the separate spot/tape
        # probability above (which intentionally no longer includes Structure
        # Hold as a large additive score).
        structure_direction_probability = (
            float(forecast.up_probability) if forecast is not None and structure_signal == Signal.UP
            else float(forecast.down_probability) if forecast is not None and structure_signal == Signal.DOWN
            else 0.5
        )
        forecast_probability_total = (
            float(forecast.up_probability) + float(forecast.down_probability)
            if forecast is not None
            and math.isfinite(float(forecast.up_probability))
            and math.isfinite(float(forecast.down_probability))
            else 0.0
        )
        forecast_probabilities_valid = bool(
            forecast is not None
            and 0.0 <= float(forecast.up_probability) <= 1.0
            and 0.0 <= float(forecast.down_probability) <= 1.0
            and 0.98 <= forecast_probability_total <= 1.02
        )
        structure_override = bool(
            structure_confirmed
            and forecast is not None
            and forecast_probabilities_valid
            and forecast.research_mode == "OFFICIAL_BRTI"
            and forecast.model_signal in (Signal.UP, Signal.DOWN)
            and forecast.confidence >= 55.0
            and forecast_signal == structure_signal
            and structure_direction_probability >= max(
                0.60, regime.min_confidence_required / 100.0
            )
        )
        if structure_override and forecast is not None:
            # Keep the returned probability/confidence aligned with the
            # official-BRTI model that actually qualified this override.
            up_prob = round(float(forecast.up_probability) / forecast_probability_total, 4)
            down_prob = round(1.0 - up_prob, 4)
        decision_signal = ev.signal if core_agrees else (
            benchmark_signal if benchmark_override else
            structure_signal if structure_override else Signal.WAIT
        )
        # When either official-BRTI path resolves a spot/tape disagreement,
        # compare all confirmed controls against that selected settlement side.
        if benchmark_override or structure_override:
            selected_control_direction = benchmark_signal if benchmark_override else structure_signal
            early_agrees = not early.active_window or early.signal == Signal.WAIT or early.signal == selected_control_direction
            radar_agrees = not radar_confirmed or not opposes(radar_signal, selected_control_direction)
            structure_agrees = structure_override or not structure_confirmed or not opposes(structure_signal, selected_control_direction)
            cross_venue_agrees = not cross_venue_confirmed or not opposes(cross_venue_signal, selected_control_direction)
            radar_conflict = radar_confirmed and opposes(radar_signal, selected_control_direction)
            structure_conflict = structure_confirmed and not structure_override and opposes(structure_signal, selected_control_direction)
            cross_venue_conflict = cross_venue_confirmed and opposes(cross_venue_signal, selected_control_direction)
        selected_direction = benchmark_signal if benchmark_override else structure_signal if structure_override else ev.signal
        # Evidence and Forecast are the independent core models. Confirmed
        # Radar, Structure Hold, and cross-venue flow remain SATSIGNAL evidence
        # controls. Kalshi's quoted market direction is informational only.
        has_opposing_votes = (
            not (benchmark_override or structure_override) and opposes(ev.signal, forecast_signal)
        )
        control_conflicts = []
        if radar_conflict:
            control_conflicts.append("Confirmed Radar Control")
        if structure_conflict:
            control_conflicts.append("Structure Hold/Failure")
        if cross_venue_conflict:
            control_conflicts.append("Cross-Venue Flow")
        early_family_mismatch = bool(
            early.active_window
            and early.signal in (Signal.UP, Signal.DOWN)
            and selected_direction in (Signal.UP, Signal.DOWN)
            and early.signal != selected_direction
        )
        actionable_consensus = (
            (core_agrees or benchmark_override or structure_override)
            and not early_required_but_neutral
            and early_agrees and radar_agrees and structure_agrees
            and cross_venue_agrees
        )

        if actionable_consensus:
            supporting = ["Evidence", "Forecast"]
            if radar_confirmed:
                supporting.append("confirmed Radar Control")
            if cross_venue_confirmed:
                supporting.append("cross-venue Flow")
            if benchmark_override and not core_agrees:
                supporting = ["Engine F official-BRTI model", "Official BRTI Settlement Radar"]
                phrase = supporting[0] + " and " + supporting[1]
                details = [
                    phrase + " independently agree: " + benchmark_signal.value + ".",
                    "Spot/tape direction differs across the strike; official BRTI remains the settlement reference.",
                ]
            elif structure_override and not core_agrees:
                supporting = ["Engine F official-BRTI model", "Structure Hold/Failure"]
                phrase = supporting[0] + " and " + supporting[1]
                details = [
                    phrase + " agree: " + structure_signal.value + ".",
                    "Official BRTI higher-high/higher-low or lower-high/lower-low structure supports the selected settlement side.",
                ]
            else:
                if len(supporting) == 2:
                    phrase = supporting[0] + " and " + supporting[1]
                else:
                    phrase = ", ".join(supporting[:-1]) + ", and " + supporting[-1]
                details = [phrase + " agree: " + ev.signal.value + "."]
            if early.active_window:
                details.append("Early family check aligns: " + early.signal.value + ".")
            agreement = "STRONG_CONSENSUS"
        elif has_opposing_votes:
            agreement = "CONFLICTED"
            details = [
                "Independent core models disagree: Evidence="
                + ev.signal.value + ", Forecast=" + forecast_signal.value
                + "; arbiter withheld a directional verdict."
            ]
            if control_conflicts:
                details.append("Additional safety-control conflicts: " + ", ".join(control_conflicts) + ".")
        elif control_conflicts:
            agreement = "CONTROL_CONFLICT"
            details = [
                "A confirmed safety control opposes the selected direction; the control withheld actionability."
            ]
            details.extend(control_conflicts)
        elif early_required_but_neutral:
            agreement = "INSUFFICIENT_EARLY_EVIDENCE"
            details = ["Engine D is active but has no directional family reading; the early consistency check is not satisfied."]
        elif early_family_mismatch:
            agreement = "EARLY_FAMILY_MISMATCH"
            details = [
                "Engine D's family-weighted reading differs from Engine A's combined evidence direction; this is a consistency mismatch, not an independent opposing vote."
            ]
        else:
            agreement = "INSUFFICIENT_EVIDENCE"
            details = ["Evidence or Forecast lacks a directional vote; arbiter withheld a verdict."]
        details.extend(component_text)
        if kalshi_market_confirmed and selected_direction in (Signal.UP, Signal.DOWN):
            if kalshi_market_signal == selected_direction:
                details.append(
                    f"Kalshi market read agrees with SATSIGNAL's independent {selected_direction.value} "
                    "direction; this is confirmation only."
                )
            else:
                details.append(
                    f"Kalshi market read implies {kalshi_market_signal.value}, but SATSIGNAL's own "
                    f"evidence selects {selected_direction.value}; Kalshi cannot override this decision."
                )
        if weakness.flags:
            details.extend(weakness.flags[:3])

        confidence = round(max(up_prob, down_prob) * 100.0, 1)
        final_sig = Signal.WAIT
        rationale = "WAIT: No single direction is supported by all required engines."
        brti_age = ev.official_brti_age_seconds
        brti_feed_valid = (
            ev.official_brti_price is not None
            and math.isfinite(float(ev.official_brti_price))
            and float(ev.official_brti_price) > 0
            and brti_age is not None
            and math.isfinite(float(brti_age))
            and 0.0 <= float(brti_age) <= settings.stale_feed_threshold_sec
        )
        volatility_probability_ready = (
            brti_feed_valid and z_terminal is not None
            and ev.volatility_history_sufficient
            and math.isfinite(float(ev.volatility_annualized))
            and float(ev.volatility_annualized) > 0
        )

        # Keep the dashboard's agreement label aligned with actionability.
        # Raw engine votes may agree while the market-data contract is invalid;
        # that is diagnostic consensus, not permission to trade or lock.
        if not contract.is_official_kalshi or contract.strike_source != "KALSHI_OFFICIAL":
            agreement = "BLOCKED_CONTRACT"
            details = ["Engine votes are diagnostic only: verified official Kalshi contract/strike unavailable."] + component_text
        elif not inputs_fresh or weakness.feed_degraded or not brti_feed_valid:
            agreement = "BLOCKED_INPUTS"
            details = ["Engine votes are diagnostic only: fresh spot, matching book, official Kalshi market, and official BRTI are all required."] + component_text
        elif not volatility_probability_ready:
            agreement = "BLOCKED_VOLATILITY_HISTORY"
            details = ["Official BRTI is fresh, but active-contract volatility history is insufficient for a directional probability."] + component_text

        if not contract.is_official_kalshi or contract.strike_source != "KALSHI_OFFICIAL":
            rationale = "WAIT: Verified official Kalshi contract and strike unavailable."
        elif not inputs_fresh or weakness.feed_degraded or not brti_feed_valid:
            rationale = "WAIT: Live inputs are stale or degraded (or missing); official BRTI cannot be substituted."
        elif not volatility_probability_ready:
            rationale = "WAIT: Official BRTI is available, but observed active-contract volatility history is insufficient."
        elif not actionable_consensus:
            if cross_venue_conflict:
                rationale = (
                    f"WAIT: Fresh cross-venue 15s flow consensus is {cross_venue_signal.value}, opposing "
                    f"the Evidence direction {ev.signal.value}; venue disagreement must clear."
                )
            elif structure_conflict:
                rationale = (
                    f"WAIT: Structure Hold assessment is {structure_hold.state} ({structure_signal.value}), opposing "
                    f"the selected direction {selected_direction.value}; structure conflict must clear."
                )
            elif radar_conflict:
                rationale = (
                    f"WAIT: Confirmed Radar Control is {radar_signal.value}, opposing "
                    f"the Evidence/Forecast direction {ev.signal.value}; control conflict must clear."
                )
            elif early_family_mismatch:
                rationale = (
                    f"WAIT: Early family check is {early.signal.value} while Engine A's "
                    f"combined evidence is {selected_direction.value}; require the two "
                    "interpretations to converge before a directional verdict."
                )
            else:
                rationale = (
                    "WAIT: Conflicting engine evidence; arbiter withheld an UP/DOWN verdict."
                    if has_opposing_votes
                    else "WAIT: One or more required engines lack sufficient directional evidence."
                )
        elif confidence < regime.min_confidence_required:
            rationale = f"WAIT: Calibrated probability {confidence}% is below the {regime.regime.value} hurdle ({regime.min_confidence_required}%)."
        elif decision_signal == Signal.UP and up_prob > 0.5:
            final_sig = Signal.UP
            rationale = (
                f"UP ({confidence:.1f}% model probability): "
                "Evidence and Engine F align using official BRTI."
                if core_agrees else
                f"UP ({confidence:.1f}% model probability): Engine F and the official-BRTI Settlement Radar agree; spot/tape divergence is disclosed."
                if benchmark_override else
                f"UP ({confidence:.1f}% model probability): Engine F and Structure Hold agree on official-BRTI price structure; spot/tape divergence is disclosed."
            )
        elif decision_signal == Signal.DOWN and down_prob > 0.5:
            final_sig = Signal.DOWN
            rationale = (
                f"DOWN ({confidence:.1f}% model probability): "
                "Evidence and Engine F align using official BRTI."
                if core_agrees else
                f"DOWN ({confidence:.1f}% model probability): Engine F and the official-BRTI Settlement Radar agree; spot/tape divergence is disclosed."
                if benchmark_override else
                f"DOWN ({confidence:.1f}% model probability): Engine F and Structure Hold agree on official-BRTI price structure; spot/tape divergence is disclosed."
            )
        else:
            rationale = "WAIT: Consensus direction is not supported by the calibrated official-BRTI probability."

        directional_sig = Signal.WAIT
        directional_eligible = bool(
            contract.is_official_kalshi
            and contract.strike_source == "KALSHI_OFFICIAL"
            and inputs_fresh
            and not weakness.feed_degraded
            and volatility_probability_ready
            and confidence >= regime.min_confidence_required
        )
        if directional_eligible:
            if up_prob > 0.5:
                directional_sig = Signal.UP
            elif down_prob > 0.5:
                directional_sig = Signal.DOWN

        return FinalDecisionReport(
            signal=final_sig,
            directional_signal=directional_sig,
            pre_calibration_up_probability=pre_calibration_up_prob,
            confidence=confidence,
            up_probability=up_prob,
            down_probability=down_prob,
            agreement_status=agreement,
            agreement_details=details,
            benchmark_override=bool(
                benchmark_override
                and final_sig == benchmark_signal
                and agreement == "STRONG_CONSENSUS"
            ),
            rationale=rationale,
        )
